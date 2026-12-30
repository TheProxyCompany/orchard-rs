//! Model registry for tracking loaded models and their state.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use hf_hub::api::tokio::ApiBuilder;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{oneshot, Mutex, Notify, RwLock};

use crate::engine::lifecycle::ActiveWorkGuard;
use crate::error::Error;
use crate::formatter::ChatFormatter;
use crate::ipc::client::IPCClient;
use crate::model::operations::{ModelLoadOptions, ModelLoadRequest, ModelOperations};
use crate::model::resolver::{ModelResolver, ResolvedModel};

/// Model load state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelLoadState {
    /// Model not yet requested
    Idle,
    /// Downloading from HuggingFace
    Downloading,
    /// Loading weights into engine
    Loading,
    /// Waiting for engine activation
    Activating,
    /// Ready for inference
    Ready,
    /// Failed to load
    Failed,
}

impl std::fmt::Display for ModelLoadState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Idle => write!(f, "IDLE"),
            Self::Downloading => write!(f, "DOWNLOADING"),
            Self::Loading => write!(f, "LOADING"),
            Self::Activating => write!(f, "ACTIVATING"),
            Self::Ready => write!(f, "READY"),
            Self::Failed => write!(f, "FAILED"),
        }
    }
}

/// Information about a loaded model.
#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub model_id: String,
    pub model_path: String,
    pub formatter: Option<Arc<ChatFormatter>>,
    pub capabilities: Option<HashMap<String, Vec<i32>>>,
    pub minimum_memory_bytes: Option<u64>,
}

impl ModelInfo {
    pub(crate) fn supports_audio_streaming(&self) -> bool {
        self.capabilities.as_ref().is_some_and(|caps| {
            caps.get("text_to_speech_streaming")
                .is_some_and(|value| value.as_slice() == [1])
        })
    }
    /// Whether the engine that loaded this model accepts `tokens` layout segments.
    pub fn takes_token_segments(&self) -> bool {
        self.capabilities
            .as_ref()
            .is_some_and(|c| c.contains_key("token_segments"))
    }

    /// Whether the engine that loaded this model completes its text stream.
    ///
    /// The state events of a reply hold back text that could still become a stop
    /// sequence. An engine that advertises `released_text` hands that text over in
    /// the final delta when a reply ends without a stop (token limit, cancel), so
    /// the message `content_delta` spans are the whole message. An engine without
    /// it never sends that text as a span.
    pub fn releases_held_text(&self) -> bool {
        self.capabilities
            .as_ref()
            .is_some_and(|c| c.contains_key("released_text"))
    }

    pub fn require_formatter(&self) -> std::result::Result<&ChatFormatter, crate::error::Error> {
        self.formatter.as_deref().ok_or_else(|| {
            crate::error::Error::ModelNotReady(format!(
                "Model '{}' does not have a chat formatter",
                self.model_id
            ))
        })
    }
}

/// Entry in the model registry tracking a model's state.
pub struct ModelEntry {
    pub state: ModelLoadState,
    pub info: Option<ModelInfo>,
    pub error: Option<String>,
    pub notify: Arc<Notify>,
    pub resolved: Option<ResolvedModel>,
    pub bytes_downloaded: Option<u64>,
    pub bytes_total: Option<u64>,
    /// Activation completion waiters (set when ACTIVATING)
    pub activation_waiters: Vec<oneshot::Sender<Result<(), String>>>,
}

impl Default for ModelEntry {
    fn default() -> Self {
        Self {
            state: ModelLoadState::Idle,
            info: None,
            error: None,
            notify: Arc::new(Notify::new()),
            resolved: None,
            bytes_downloaded: None,
            bytes_total: None,
            activation_waiters: Vec::new(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct RemoteRepoFile {
    rfilename: String,
    #[serde(default)]
    size: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct RemoteRepoInfo {
    siblings: Vec<RemoteRepoFile>,
}

/// Registry of loaded models.
pub struct ModelRegistry {
    entries: Arc<RwLock<HashMap<String, ModelEntry>>>,
    resolver: Mutex<ModelResolver>,
    alias_cache: RwLock<HashMap<String, String>>,
    local_source_inspection_cache: RwLock<HashMap<String, ResolvedModel>>,
    /// IPC client for sending management commands to PIE
    ipc_client: RwLock<Option<Arc<IPCClient>>>,
    /// Deduplicate descriptor preparation; model residency belongs to PIE.
    #[cfg(feature = "duplex")]
    duplex_sources: Arc<Mutex<()>>,
    #[cfg(feature = "diarization")]
    diarization_sources: Arc<Mutex<()>>,
}

impl ModelRegistry {
    /// Create a new model registry.
    pub fn new() -> Result<Self, Error> {
        Ok(Self {
            entries: Arc::new(RwLock::new(HashMap::new())),
            resolver: Mutex::new(ModelResolver::new()?),
            alias_cache: RwLock::new(HashMap::new()),
            local_source_inspection_cache: RwLock::new(HashMap::new()),
            ipc_client: RwLock::new(None),
            #[cfg(feature = "duplex")]
            duplex_sources: Arc::new(Mutex::new(())),
            #[cfg(feature = "diarization")]
            diarization_sources: Arc::new(Mutex::new(())),
        })
    }

    /// Open a persistent native PIE session after actual engine activation.
    #[cfg(feature = "duplex")]
    pub async fn duplex(
        &self,
        model_id: &str,
        options: crate::duplex::DuplexOptions,
    ) -> Result<crate::duplex::DuplexSession, Error> {
        options.validate()?;
        let _work = ActiveWorkGuard::acquire()?;
        let info = self
            .ensure_prepared(&ModelLoadRequest {
                model: model_id.into(),
                options: ModelLoadOptions::Duplex(options.clone()),
            })
            .await?;
        let ipc = self
            .ipc_client
            .read()
            .await
            .clone()
            .ok_or(Error::NotConnected)?;
        crate::duplex::DuplexSession::open(ipc, info, options).await
    }

    /// Resolve files and publish a descriptor. No tensor, codec, device or model
    /// thread is created here; Loading is intentionally not Ready.
    #[cfg(feature = "duplex")]
    async fn prepare_duplex_source(
        &self,
        model_id: &str,
        force_reload: bool,
    ) -> Result<(ModelLoadState, String), Error> {
        let preparation = Arc::clone(&self.duplex_sources).lock_owned().await;
        if force_reload {
            self.unload_duplex(model_id).await?;
        }
        {
            let entries = self.entries.read().await;
            if let Some(entry) = entries.get(model_id) {
                let cancelled = entry.state == ModelLoadState::Failed
                    && entry.error.as_deref() == Some("Cancelled");
                if entry.state != ModelLoadState::Idle && !cancelled {
                    return Ok((entry.state, model_id.to_owned()));
                }
            }
        }
        self.alias_cache
            .write()
            .await
            .insert(model_id.to_lowercase(), model_id.to_owned());
        {
            let mut entries = self.entries.write().await;
            let entry = entries.entry(model_id.to_owned()).or_default();
            entry.state = ModelLoadState::Downloading;
            entry.error = None;
            entry.info = None;
            entry.notify.notify_waiters();
        }
        let entries = Arc::clone(&self.entries);
        let model_id = model_id.to_owned();
        // An admitted preparation must outlive the caller's timeout/cancellation.
        // Otherwise Downloading remains set with no task left to finish it.
        tokio::spawn(async move {
            let _preparation = preparation;
            let prepared = crate::duplex::engine_source(&model_id).await;
            let mut entries = entries.write().await;
            let entry = entries.get_mut(&model_id).expect("descriptor entry exists");
            // Explicit download cancellation still wins over a late result.
            if entry.state == ModelLoadState::Failed && entry.error.as_deref() == Some("Cancelled")
            {
                return Err(Error::ModelNotReady("Cancelled".into()));
            }
            match prepared {
                Ok((directory, bytes)) => {
                    entry.info = Some(ModelInfo {
                        model_id: model_id.clone(),
                        model_path: directory.to_string_lossy().into_owned(),
                        formatter: None,
                        capabilities: None,
                        minimum_memory_bytes: None,
                    });
                    entry.bytes_total = Some(bytes);
                    entry.bytes_downloaded = Some(bytes);
                    entry.state = ModelLoadState::Loading;
                    entry.notify.notify_waiters();
                    Ok((ModelLoadState::Loading, model_id))
                }
                Err(error) => {
                    entry.state = ModelLoadState::Failed;
                    entry.error = Some(error.to_string());
                    entry.notify.notify_waiters();
                    Err(error)
                }
            }
        })
        .await
        .map_err(|error| Error::Internal(format!("Duplex descriptor preparation: {error}")))?
    }

    /// Unload through PIE so it closes/quiesces sessions before releasing tensors.
    #[cfg(feature = "duplex")]
    pub async fn unload_duplex(&self, model_id: &str) -> Result<(), Error> {
        let ipc = self
            .ipc_client
            .read()
            .await
            .clone()
            .ok_or(Error::NotConnected)?;
        let response = ipc
            .send_management_command_async(
                json!({"type":"unload_model","requested_id":model_id}),
                Duration::from_secs(30),
            )
            .await?;
        if response["status"] != "ok" {
            return Err(Error::Other(format!(
                "PIE did not confirm duplex unload: {response}"
            )));
        }
        if let Some(entry) = self.entries.write().await.get_mut(model_id) {
            entry.state = ModelLoadState::Idle;
            entry.info = None;
            entry.notify.notify_waiters();
        }
        Ok(())
    }

    /// Open an engine-owned eight-speaker Nemotron3 session.
    #[cfg(feature = "diarization")]
    pub async fn diarization(
        &self,
        model_id: &str,
        options: crate::diarization::DiarizationOptions,
    ) -> Result<crate::diarization::DiarizationSession, Error> {
        let _work = ActiveWorkGuard::acquire()?;
        let info = self
            .ensure_prepared(&ModelLoadRequest {
                model: model_id.into(),
                options: ModelLoadOptions::Diarization(options.clone()),
            })
            .await?;
        let ipc = self
            .ipc_client
            .read()
            .await
            .clone()
            .ok_or(Error::NotConnected)?;
        crate::diarization::DiarizationSession::open(ipc, info, model_id.to_owned(), options).await
    }

    #[cfg(feature = "diarization")]
    async fn prepare_diarization_source(
        &self,
        model_id: &str,
        options: &crate::diarization::DiarizationOptions,
        force_reload: bool,
    ) -> Result<(ModelLoadState, String), Error> {
        options.validate()?;
        let preparation = Arc::clone(&self.diarization_sources).lock_owned().await;
        let key = crate::diarization::runtime_key(model_id, options);
        if force_reload {
            self.unload_diarization(model_id).await?;
        }
        {
            let entries = self.entries.read().await;
            if let Some(entry) = entries.get(&key) {
                let cancelled = entry.state == ModelLoadState::Failed
                    && entry.error.as_deref() == Some("Cancelled");
                if entry.state != ModelLoadState::Idle && !cancelled {
                    return Ok((entry.state, key));
                }
            }
        }
        {
            let mut aliases = self.alias_cache.write().await;
            aliases.insert(key.to_lowercase(), key.clone());
            aliases
                .entry(model_id.to_lowercase())
                .or_insert_with(|| key.clone());
        }
        {
            let mut entries = self.entries.write().await;
            let entry = entries.entry(key.clone()).or_default();
            entry.state = ModelLoadState::Downloading;
            entry.error = None;
            entry.info = None;
            entry.notify.notify_waiters();
        }
        let entries = Arc::clone(&self.entries);
        let model_id = model_id.to_owned();
        let options = options.clone();
        // Descriptor preparation is admitted work, even if its original caller
        // is cancelled. This task owns no model tensors or native library.
        tokio::spawn(async move {
            let _preparation = preparation;
            let prepared = crate::diarization::engine_source(&model_id, &options).await;
            let mut entries = entries.write().await;
            let entry = entries
                .get_mut(&key)
                .expect("diarization descriptor entry exists");
            if entry.state == ModelLoadState::Failed && entry.error.as_deref() == Some("Cancelled")
            {
                return Err(Error::ModelNotReady("Cancelled".into()));
            }
            match prepared {
                Ok((directory, bytes)) => {
                    entry.info = Some(ModelInfo {
                        model_id: key.clone(),
                        model_path: directory.to_string_lossy().into_owned(),
                        formatter: None,
                        capabilities: None,
                        minimum_memory_bytes: None,
                    });
                    entry.bytes_total = Some(bytes);
                    entry.bytes_downloaded = Some(bytes);
                    entry.state = ModelLoadState::Loading;
                    entry.notify.notify_waiters();
                    Ok((ModelLoadState::Loading, key))
                }
                Err(error) => {
                    entry.state = ModelLoadState::Failed;
                    entry.error = Some(error.to_string());
                    entry.notify.notify_waiters();
                    Err(error)
                }
            }
        })
        .await
        .map_err(|error| Error::Internal(format!("Diarization descriptor preparation: {error}")))?
    }

    /// PIE quiesces every matching variant's sessions before releasing its model.
    #[cfg(feature = "diarization")]
    pub async fn unload_diarization(&self, model_id: &str) -> Result<(), Error> {
        let prefix = format!("{model_id}:diarization:");
        let keys = self
            .entries
            .read()
            .await
            .keys()
            .filter(|key| key.as_str() == model_id || key.starts_with(&prefix))
            .cloned()
            .collect::<Vec<_>>();
        if keys.is_empty() {
            return Ok(());
        }
        let ipc = self
            .ipc_client
            .read()
            .await
            .clone()
            .ok_or(Error::NotConnected)?;
        for key in keys {
            let response = ipc
                .send_management_command_async(
                    json!({"type":"unload_model","requested_id":key}),
                    Duration::from_secs(30),
                )
                .await?;
            if response["status"] != "ok" {
                return Err(Error::Other(format!(
                    "PIE did not confirm diarization unload: {response}"
                )));
            }
            if let Some(entry) = self.entries.write().await.get_mut(&key) {
                entry.state = ModelLoadState::Idle;
                entry.info = None;
                entry.error = None;
                entry.notify.notify_waiters();
            }
        }
        Ok(())
    }

    /// Set the IPC client for sending management commands to PIE.
    pub async fn set_ipc_client(&self, client: Arc<IPCClient>) {
        let mut ipc = self.ipc_client.write().await;
        if ipc.as_ref().is_some_and(|previous| {
            Arc::ptr_eq(previous, &client) || previous.is_same_live_daemon(&client)
        }) {
            drop(ipc);
            return;
        }
        if let Some(previous) = ipc.replace(client) {
            let mut entries = self.entries.write().await;
            for entry in entries.values_mut() {
                if matches!(
                    entry.state,
                    ModelLoadState::Ready | ModelLoadState::Activating
                ) && entry.info.is_some()
                {
                    entry.state = ModelLoadState::Loading;
                    entry.error = None;
                    for waiter in entry.activation_waiters.drain(..) {
                        let _ = waiter.send(Err("PIE connection changed during activation".into()));
                    }
                    entry.notify.notify_waiters();
                }
            }
            drop(entries);
            drop(ipc);
            tokio::task::spawn_blocking(move || drop(previous));
        }
    }

    pub(crate) async fn handle_connection_event(&self, channel: u64, event: &str, payload: &Value) {
        let ipc = self.ipc_client.read().await;
        if ipc.as_ref().map(|client| client.response_channel_id()) != Some(channel) {
            return;
        }
        match event {
            "model_loaded" => self.handle_model_loaded(payload).await,
            "model_load_failed" => self.handle_model_load_failed(payload).await,
            "engine_died" => self.handle_engine_died(payload).await,
            _ => (),
        }
    }

    /// Ensure a model is loaded and ready.
    ///
    /// This will:
    /// 1. Resolve the model identifier
    /// 2. Download if needed
    /// 3. Load the formatter
    /// 4. Send load_model command to PIE
    /// 5. Wait for engine activation
    pub async fn ensure_loaded(&self, requested_model_id: &str) -> Result<ModelInfo, Error> {
        let _work = ActiveWorkGuard::acquire()?;
        let (_state, canonical_id) = self
            .schedule_model(requested_model_id, false)
            .await
            .map_err(Error::ModelNotReady)?;

        self.activate_scheduled_model(requested_model_id, &canonical_id)
            .await
    }

    async fn activate_scheduled_model(
        &self,
        requested_model_id: &str,
        canonical_id: &str,
    ) -> Result<ModelInfo, Error> {
        // Wait for local readiness (download + formatter)
        let (state, info, error) = self
            .await_model(canonical_id, None)
            .await
            .map_err(Error::ModelNotReady)?;

        if state == ModelLoadState::Failed {
            return Err(Error::ModelNotReady(error.unwrap_or_else(|| {
                format!("Model '{}' failed to load", canonical_id)
            })));
        }

        if state == ModelLoadState::Ready {
            return info
                .ok_or_else(|| Error::ModelNotReady("Model ready but info missing".to_string()));
        }

        // At this point we have LOADING state with info - need to activate on PIE
        let info = info.ok_or_else(|| {
            Error::ModelNotReady(format!("Model '{}' info missing", canonical_id))
        })?;

        // Check if already activating or ready
        {
            let entries = self.entries.read().await;
            if let Some(entry) = entries.get(canonical_id) {
                if entry.state == ModelLoadState::Ready {
                    return entry
                        .info
                        .clone()
                        .ok_or_else(|| Error::ModelNotReady("Ready but no info".to_string()));
                }
            }
        }

        // Send load_model command and wait for activation
        let activation_rx = self
            .send_load_model_command(requested_model_id, canonical_id, &info)
            .await
            .map_err(Error::ModelNotReady)?;

        // Wait for activation to complete
        match activation_rx.await {
            Ok(Ok(())) => {
                // Activation succeeded, get the ready info
                self.get_if_ready(canonical_id).await.ok_or_else(|| {
                    Error::ModelNotReady(format!("Model '{}' failed to activate", canonical_id))
                })
            }
            Ok(Err(e)) => Err(Error::ModelNotReady(e)),
            Err(_) => Err(Error::ModelNotReady(format!(
                "Activation channel closed for '{}'",
                canonical_id
            ))),
        }
    }

    /// Resolve a model identifier and schedule any required local download work.
    pub async fn resolve_or_download(
        &self,
        requested_model_id: &str,
    ) -> Result<(ModelLoadState, String), String> {
        self.schedule_model(requested_model_id, false).await
    }

    /// Send the load_model command to PIE.
    async fn send_load_model_command(
        &self,
        requested_id: &str,
        canonical_id: &str,
        info: &ModelInfo,
    ) -> Result<oneshot::Receiver<Result<(), String>>, String> {
        // Create activation channel
        let (tx, rx) = oneshot::channel();

        // Set up activation state
        {
            let mut entries = self.entries.write().await;
            let entry = entries
                .get_mut(canonical_id)
                .ok_or_else(|| format!("Model '{}' not in registry", canonical_id))?;

            match entry.state {
                ModelLoadState::Ready => {
                    let _ = tx.send(Ok(()));
                    return Ok(rx);
                }
                ModelLoadState::Failed => {
                    let message = entry
                        .error
                        .clone()
                        .unwrap_or_else(|| format!("Model '{}' failed to load", canonical_id));
                    let _ = tx.send(Err(message));
                    return Ok(rx);
                }
                ModelLoadState::Activating => {
                    entry.activation_waiters.push(tx);
                    return Ok(rx);
                }
                _ => {
                    entry.state = ModelLoadState::Activating;
                    entry.activation_waiters.push(tx);
                }
            }
        }

        // Get IPC client
        let ipc = {
            let guard = self.ipc_client.read().await;
            guard
                .clone()
                .ok_or_else(|| "IPC client not set".to_string())?
        };

        // Build and send the command
        let command = json!({
            "type": "load_model",
            "requested_id": requested_id,
            "canonical_id": canonical_id,
            "model_path": info.model_path,
            "wait_for_completion": false,
        });

        let response = match ipc
            .send_management_command_async(command, Duration::from_secs(30))
            .await
        {
            Ok(response) => response,
            Err(e) => {
                // Fail the entry we just marked ACTIVATING; leaving it parked
                // there would hang this waiter and every later ensure_loaded.
                let message = format!("Failed to send load_model command: {}", e);
                self.fail_activation(canonical_id, &message).await;
                return Err(message);
            }
        };

        // Check response status
        let status = response
            .get("status")
            .and_then(|v| v.as_str())
            .unwrap_or("");

        match status {
            "ok" => {
                // Immediate success - extract capabilities and mark ready
                let capabilities = self.parse_capabilities(&response);
                let minimum_memory_bytes = self.parse_minimum_memory_bytes(&response);
                self.complete_activation(canonical_id, capabilities, minimum_memory_bytes)
                    .await;
            }
            "accepted" => {
                // Async activation - wait for model_loaded event
                tracing::debug!(
                    "Model '{}' activation accepted, waiting for model_loaded event",
                    canonical_id
                );
            }
            _ => {
                let message = response
                    .get("message")
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown error");
                self.fail_activation(
                    canonical_id,
                    &format!("Engine rejected load_model: {}", message),
                )
                .await;
                return Err(format!(
                    "Engine rejected load_model for '{}': {}",
                    requested_id, message
                ));
            }
        }

        Ok(rx)
    }

    /// Parse capabilities from management response.
    fn parse_capabilities(&self, response: &Value) -> Option<HashMap<String, Vec<i32>>> {
        response
            .get("data")
            .and_then(|d| d.get("load_model"))
            .and_then(|lm| lm.get("capabilities"))
            .and_then(|c| c.as_object())
            .map(|obj| {
                obj.iter()
                    .filter_map(|(k, v)| {
                        let vals: Vec<i32> = if let Some(arr) = v.as_array() {
                            arr.iter()
                                .filter_map(|x| x.as_i64().map(|n| n as i32))
                                .collect()
                        } else {
                            vec![v.as_i64()? as i32]
                        };
                        Some((k.clone(), vals))
                    })
                    .collect()
            })
    }

    fn parse_minimum_memory_bytes(&self, response: &Value) -> Option<u64> {
        response
            .get("data")
            .and_then(|d| d.get("load_model"))
            .and_then(|lm| lm.get("minimum_memory_bytes"))
            .and_then(|value| value.as_u64())
    }

    /// Complete activation successfully.
    async fn complete_activation(
        &self,
        model_id: &str,
        capabilities: Option<HashMap<String, Vec<i32>>>,
        minimum_memory_bytes: Option<u64>,
    ) {
        let mut entries = self.entries.write().await;
        if let Some(entry) = entries.get_mut(model_id) {
            if let Some(ref mut info) = entry.info {
                if let Some(capabilities) = capabilities {
                    info.capabilities = Some(capabilities);
                }
                if minimum_memory_bytes.is_some() {
                    info.minimum_memory_bytes = minimum_memory_bytes;
                }
            }
            entry.state = ModelLoadState::Ready;
            entry.notify.notify_waiters();

            // Signal activation complete
            for tx in entry.activation_waiters.drain(..) {
                let _ = tx.send(Ok(()));
            }
        }
    }

    /// Fail activation with error.
    async fn fail_activation(&self, model_id: &str, error: &str) {
        let mut entries = self.entries.write().await;
        if let Some(entry) = entries.get_mut(model_id) {
            entry.state = ModelLoadState::Failed;
            entry.error = Some(error.to_string());
            entry.notify.notify_waiters();

            // Signal activation failed
            for tx in entry.activation_waiters.drain(..) {
                let _ = tx.send(Err(error.to_string()));
            }
        }
    }

    /// Schedule a model for loading.
    ///
    /// Returns the current state and canonical ID.
    pub async fn schedule_model(
        &self,
        requested_model_id: &str,
        force_reload: bool,
    ) -> Result<(ModelLoadState, String), String> {
        Box::pin(self.schedule_request(
            &ModelLoadRequest::automatic(requested_model_id),
            force_reload,
        ))
        .await
    }

    /// Schedule the exact session residency binding without opening a session.
    pub async fn schedule_request(
        &self,
        request: &ModelLoadRequest,
        force_reload: bool,
    ) -> Result<(ModelLoadState, String), String> {
        let options = match &request.options {
            ModelLoadOptions::Automatic => crate::model::operations::source_options(&request.model),
            #[cfg(feature = "duplex")]
            ModelLoadOptions::Duplex(options) => ModelLoadOptions::Duplex(options.clone()),
            #[cfg(feature = "diarization")]
            ModelLoadOptions::Diarization(options) => {
                ModelLoadOptions::Diarization(options.clone())
            }
        };
        match options {
            #[cfg(feature = "duplex")]
            ModelLoadOptions::Duplex(options) => {
                options.validate().map_err(|error| error.to_string())?;
                self.prepare_duplex_source(&request.model, force_reload)
                    .await
                    .map_err(|error| error.to_string())
            }
            #[cfg(feature = "diarization")]
            ModelLoadOptions::Diarization(options) => self
                .prepare_diarization_source(&request.model, &options, force_reload)
                .await
                .map_err(|error| error.to_string()),
            ModelLoadOptions::Automatic => {
                self.schedule_standard_model(&request.model, force_reload)
                    .await
            }
        }
    }

    /// Wait for native activation of the same binding selected by schedule_request.
    pub async fn ensure_prepared(&self, request: &ModelLoadRequest) -> Result<ModelInfo, Error> {
        let _work = ActiveWorkGuard::acquire()?;
        let (_, canonical_id) = Box::pin(self.schedule_request(request, false))
            .await
            .map_err(Error::ModelNotReady)?;
        // Option-specific variants are immutable; do not retarget another live
        // session by publishing a new base alias for the same model identifier.
        let requested_id = match request.options {
            #[cfg(feature = "diarization")]
            ModelLoadOptions::Diarization(_) => &canonical_id,
            _ => &request.model,
        };
        self.activate_scheduled_model(requested_id, &canonical_id)
            .await
    }

    pub async fn model_operations(
        &self,
        request: &ModelLoadRequest,
    ) -> Result<ModelOperations, Error> {
        let report = ModelOperations::for_loaded(&self.ensure_prepared(request).await?)?;
        #[cfg(feature = "diarization")]
        if let ModelLoadOptions::Diarization(options) = &request.options {
            let mut report = report;
            if let Some(audio) = &mut report.audio {
                audio.sample_rate = options.sample_rate;
                audio.frame_samples = Some(options.frame_samples());
            }
            return Ok(report);
        }
        Ok(report)
    }

    async fn schedule_standard_model(
        &self,
        requested_model_id: &str,
        force_reload: bool,
    ) -> Result<(ModelLoadState, String), String> {
        if !force_reload {
            if let Ok(canonical_id) = self.canonicalize(requested_model_id).await {
                let entries = self.entries.read().await;
                if let Some(entry) = entries.get(&canonical_id) {
                    let retryable_cancel = entry.state == ModelLoadState::Failed
                        && entry.error.as_deref() == Some("Cancelled");
                    if entry.state != ModelLoadState::Idle && !retryable_cancel {
                        return Ok((entry.state, canonical_id));
                    }
                }
            }
        }

        let mut resolved = {
            let mut resolver = self.resolver.lock().await;
            resolver
                .resolve(requested_model_id)
                .await
                .map_err(|e| e.to_string())?
        };
        if resolved.source == "local_source" {
            resolved = self
                .inspect_model_source(requested_model_id, resolved, force_reload)
                .await?;
        }

        let canonical_id = resolved.canonical_id.clone();
        let model_is_local = matches!(
            resolved.source.as_str(),
            "local" | "local_source" | "hf_cache" | "hf_hub"
        ) || resolved.model_path.join("config.json").exists();

        {
            let mut alias_cache = self.alias_cache.write().await;
            alias_cache.insert(requested_model_id.to_lowercase(), canonical_id.clone());
            alias_cache
                .entry(canonical_id.to_lowercase())
                .or_insert_with(|| canonical_id.clone());
        }

        let mut entries = self.entries.write().await;
        let entry = entries
            .entry(canonical_id.clone())
            .or_insert_with(ModelEntry::default);

        if entry.state == ModelLoadState::Ready && !force_reload {
            return Ok((ModelLoadState::Ready, canonical_id));
        }

        if matches!(
            entry.state,
            ModelLoadState::Loading | ModelLoadState::Downloading | ModelLoadState::Activating
        ) && !force_reload
        {
            return Ok((entry.state, canonical_id));
        }

        if entry.state == ModelLoadState::Failed
            && entry.error.as_deref() != Some("Cancelled")
            && !force_reload
        {
            return Ok((ModelLoadState::Failed, canonical_id));
        }

        entry.error = None;
        entry.info = None;
        entry.resolved = Some(resolved.clone());
        entry.bytes_downloaded = None;
        entry.bytes_total = None;
        entry.notify = Arc::new(Notify::new());
        entry.activation_waiters.clear();

        let notify = entry.notify.clone();

        if model_is_local {
            entry.state = ModelLoadState::Loading;
        } else {
            entry.state = ModelLoadState::Downloading;
        }

        drop(entries);

        if model_is_local {
            let formatter = match resolved.formatter_config.clone() {
                Some(config) => ChatFormatter::from_config(&resolved.model_path, config),
                None => ChatFormatter::new(&resolved.model_path),
            };

            let mut entries = self.entries.write().await;
            let entry = entries
                .get_mut(&canonical_id)
                .ok_or_else(|| format!("Model '{}' not in registry", canonical_id))?;

            match formatter {
                Ok(formatter) => {
                    entry.info = Some(ModelInfo {
                        model_id: canonical_id.clone(),
                        model_path: resolved.model_path.to_string_lossy().to_string(),
                        formatter: Some(Arc::new(formatter)),
                        capabilities: None,
                        minimum_memory_bytes: None,
                    });
                    entry.state = ModelLoadState::Loading;
                    notify.notify_waiters();
                    return Ok((ModelLoadState::Loading, canonical_id));
                }
                Err(error) => {
                    entry.error = Some(format!("Formatter failed: {}", error));
                    entry.state = ModelLoadState::Failed;
                    notify.notify_waiters();
                    return Ok((ModelLoadState::Failed, canonical_id));
                }
            }
        }

        // Spawn download task
        let hf_repo = resolved
            .hf_repo
            .clone()
            .unwrap_or_else(|| resolved.canonical_id.clone());
        let canonical_id_for_task = canonical_id.clone();
        let entries_ref = self.entries.clone();

        tokio::spawn(async move {
            let result = Self::download_model(
                Arc::clone(&entries_ref),
                canonical_id_for_task.as_str(),
                hf_repo.as_str(),
            )
            .await;

            let mut entries: tokio::sync::RwLockWriteGuard<'_, HashMap<String, ModelEntry>> =
                entries_ref.write().await;
            if let Some(entry) = entries.get_mut(&canonical_id_for_task) {
                match result {
                    Ok(download_path) => {
                        // Update resolved path
                        if let Some(ref mut resolved) = entry.resolved {
                            resolved.model_path = download_path.clone();
                            resolved.source = "hf_cache".to_string();
                        }

                        match ChatFormatter::new(&download_path) {
                            Ok(formatter) => {
                                entry.info = Some(ModelInfo {
                                    model_id: canonical_id_for_task.clone(),
                                    model_path: download_path.to_string_lossy().to_string(),
                                    formatter: Some(Arc::new(formatter)),
                                    capabilities: None,
                                    minimum_memory_bytes: None,
                                });
                                entry.state = ModelLoadState::Loading;
                            }
                            Err(error) => {
                                entry.error = Some(format!("Formatter failed: {}", error));
                                entry.state = ModelLoadState::Failed;
                            }
                        }
                    }
                    Err(e) => {
                        entry.error = Some(format!("Download failed: {}", e));
                        entry.state = ModelLoadState::Failed;
                    }
                }
                notify.notify_waiters();
            }
        });

        Ok((ModelLoadState::Downloading, canonical_id))
    }

    async fn inspect_model_source(
        &self,
        requested_model_id: &str,
        resolved: ResolvedModel,
        refresh: bool,
    ) -> Result<ResolvedModel, String> {
        let cache_key = Self::local_source_cache_key(&resolved.model_path);
        if !refresh {
            let cache = self.local_source_inspection_cache.read().await;
            if let Some(cached) = cache.get(&cache_key) {
                return Ok(cached.clone());
            }
        }

        let ipc = {
            let guard = self.ipc_client.read().await;
            guard
                .clone()
                .ok_or_else(|| "IPC client not set".to_string())?
        };

        let command = json!({
            "type": "inspect_model_source",
            "requested_id": requested_model_id,
            "model_path": resolved.model_path.to_string_lossy(),
        });
        let response = ipc
            .send_management_command_async(command, Duration::from_secs(30))
            .await
            .map_err(|e| format!("Failed to send inspect_model_source command: {}", e))?;

        let status = response
            .get("status")
            .and_then(|value| value.as_str())
            .unwrap_or("");
        if status != "ok" {
            let message = response
                .get("message")
                .and_then(|value| value.as_str())
                .unwrap_or("unknown error");
            return Err(format!("Engine rejected inspect_model_source: {}", message));
        }

        let source = response
            .get("data")
            .and_then(|data| data.get("inspect_model_source"))
            .and_then(|value| value.as_object())
            .ok_or_else(|| "Engine inspect_model_source response missing data".to_string())?;

        let mut metadata = resolved.metadata;
        for key in ["source_format", "architecture", "model_type"] {
            if let Some(value) = source.get(key).and_then(|value| value.as_str()) {
                metadata.insert(key.to_string(), value.to_string());
            }
        }

        let inspected = ResolvedModel {
            canonical_id: source
                .get("canonical_id")
                .and_then(|value| value.as_str())
                .unwrap_or(resolved.canonical_id.as_str())
                .to_string(),
            model_path: source
                .get("model_path")
                .and_then(|value| value.as_str())
                .map(std::path::PathBuf::from)
                .unwrap_or(resolved.model_path),
            source: "local_source".to_string(),
            metadata,
            hf_repo: None,
            formatter_config: source.get("formatter_config").cloned(),
        };
        let inspected_key = Self::local_source_cache_key(&inspected.model_path);
        let mut cache = self.local_source_inspection_cache.write().await;
        cache.insert(cache_key, inspected.clone());
        cache.insert(inspected_key, inspected.clone());
        Ok(inspected)
    }

    fn local_source_cache_key(model_path: &Path) -> String {
        std::fs::canonicalize(model_path)
            .unwrap_or_else(|_| model_path.to_path_buf())
            .to_string_lossy()
            .to_string()
    }

    /// Download a model from HuggingFace Hub.
    async fn download_model(
        entries_ref: Arc<RwLock<HashMap<String, ModelEntry>>>,
        canonical_id: &str,
        repo_id: &str,
    ) -> Result<std::path::PathBuf, String> {
        tracing::info!("Downloading model from HuggingFace: {}", repo_id);

        let api = ApiBuilder::from_env()
            .with_progress(false)
            .build()
            .map_err(|e| format!("Failed to create HF API: {}", e))?;
        let repo = api.model(repo_id.to_string());

        let mut repo_info: RemoteRepoInfo = repo
            .info_request()
            .query(&[("blobs", "true")])
            .send()
            .await
            .map_err(|e| format!("Failed to query repo info: {}", e))?
            .json()
            .await
            .map_err(|e| format!("Failed to decode repo info: {}", e))?;

        if repo_info.siblings.is_empty() {
            return Err("Repository has no downloadable files".to_string());
        }

        if !repo_info
            .siblings
            .iter()
            .any(|file| file.rfilename == "config.json")
        {
            return Err("Repository is missing config.json".to_string());
        }

        repo_info.siblings.sort_by(|left, right| {
            let left_priority = u8::from(left.rfilename != "config.json");
            let right_priority = u8::from(right.rfilename != "config.json");
            left_priority
                .cmp(&right_priority)
                .then_with(|| left.rfilename.cmp(&right.rfilename))
        });

        let total_bytes = repo_info
            .siblings
            .iter()
            .filter_map(|file| file.size)
            .sum::<u64>();
        let mut downloaded_bytes = 0u64;

        {
            let mut entries = entries_ref.write().await;
            if let Some(entry) = entries.get_mut(canonical_id) {
                entry.bytes_downloaded = Some(0);
                entry.bytes_total = Some(total_bytes);
            }
        }

        let mut model_dir: Option<std::path::PathBuf> = None;

        for file in repo_info.siblings {
            if Self::download_cancelled(&entries_ref, canonical_id).await {
                return Err("Cancelled".to_string());
            }

            let path = repo
                .get(file.rfilename.as_str())
                .await
                .map_err(|e| format!("Failed to download {}: {}", file.rfilename, e))?;

            if file.rfilename == "config.json" {
                model_dir = path.parent().map(|parent| parent.to_path_buf());
            }

            let file_size = tokio::fs::metadata(&path)
                .await
                .map(|metadata| metadata.len())
                .unwrap_or_else(|_| file.size.unwrap_or(0));
            downloaded_bytes = downloaded_bytes.saturating_add(file_size);

            let completed_bytes = if total_bytes == 0 {
                downloaded_bytes
            } else {
                downloaded_bytes.min(total_bytes)
            };

            let mut entries = entries_ref.write().await;
            if let Some(entry) = entries.get_mut(canonical_id) {
                entry.bytes_downloaded = Some(completed_bytes);
                entry.bytes_total = Some(total_bytes.max(completed_bytes));
            }
        }

        if Self::download_cancelled(&entries_ref, canonical_id).await {
            return Err("Cancelled".to_string());
        }

        let model_dir =
            model_dir.ok_or_else(|| "Downloaded repo is missing config.json".to_string())?;

        tracing::info!("Model downloaded to {:?}", model_dir);
        Ok(model_dir)
    }

    /// Cancel an in-progress download.
    pub async fn cancel_download(&self, model_id: &str) -> Result<(), String> {
        let canonical_id = self.canonicalize(model_id).await?;
        let mut entries = self.entries.write().await;
        let entry = entries
            .get_mut(&canonical_id)
            .ok_or_else(|| format!("Model '{}' has not been scheduled", canonical_id))?;

        if entry.state != ModelLoadState::Downloading {
            return Err(format!(
                "Model '{}' is not downloading (current state: {})",
                canonical_id, entry.state
            ));
        }

        entry.state = ModelLoadState::Failed;
        entry.error = Some("Cancelled".to_string());
        entry.notify.notify_waiters();
        Ok(())
    }

    /// Cancel an in-progress PIE model activation/load.
    pub async fn cancel_activation(&self, model_id: &str) -> Result<(), String> {
        let canonical_id = self
            .canonicalize(model_id)
            .await
            .unwrap_or_else(|_| model_id.to_string());

        let state = {
            let entries = self.entries.read().await;
            entries.get(&canonical_id).map(|entry| entry.state)
        };

        match state {
            Some(ModelLoadState::Downloading) => {
                return self.cancel_download(&canonical_id).await;
            }
            Some(ModelLoadState::Loading | ModelLoadState::Activating) => {}
            Some(_) | None => return Ok(()),
        }

        let ipc = {
            let guard = self.ipc_client.read().await;
            guard.clone()
        };

        let response = match ipc {
            Some(ipc) => {
                let command = json!({
                    "type": "cancel_model_load",
                    "requested_id": model_id,
                    "canonical_id": canonical_id,
                });
                ipc.send_management_command_async(command, Duration::from_secs(2))
                    .await
                    .map_err(|e| format!("Failed to send cancel_model_load command: {}", e))
            }
            None => Err("IPC client not set".to_string()),
        };

        self.fail_activation(&canonical_id, "Cancelled").await;

        let response = response?;
        let status = response
            .get("status")
            .and_then(|v| v.as_str())
            .unwrap_or("");

        if matches!(status, "ok" | "accepted") {
            Ok(())
        } else {
            let message = response
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown error");
            Err(format!(
                "Engine rejected cancel_model_load for '{}': {}",
                model_id, message
            ))
        }
    }

    /// Wait for a model to finish loading.
    ///
    /// Returns immediately if state is already terminal (Loading/Ready/Failed).
    /// Only blocks if state is Downloading or Activating.
    pub async fn await_model(
        &self,
        model_id: &str,
        timeout: Option<std::time::Duration>,
    ) -> Result<(ModelLoadState, Option<ModelInfo>, Option<String>), String> {
        let canonical_id = self.canonicalize(model_id).await?;

        let notify = {
            let entries = self.entries.read().await;
            let entry = entries
                .get(&canonical_id)
                .ok_or_else(|| format!("Model '{}' has not been scheduled", model_id))?;

            if !matches!(
                entry.state,
                ModelLoadState::Downloading | ModelLoadState::Activating
            ) {
                return Ok((entry.state, entry.info.clone(), entry.error.clone()));
            }

            entry.notify.clone()
        };

        // A `Notified` future is only registered with `notify_waiters` once it
        // has been polled or explicitly enabled -- creating it arms nothing.
        // Enable it first, then re-check the state: a transition whose
        // `notify_waiters` fired in the gap (e.g. engine death failing an
        // ACTIVATING entry) would otherwise be lost and park this waiter
        // forever, since no further notification ever comes.
        let notified = notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();

        {
            let entries = self.entries.read().await;
            let entry = entries
                .get(&canonical_id)
                .ok_or_else(|| format!("Model '{}' not found", canonical_id))?;
            if !matches!(
                entry.state,
                ModelLoadState::Downloading | ModelLoadState::Activating
            ) {
                return Ok((entry.state, entry.info.clone(), entry.error.clone()));
            }
        }

        // Wait for state transition
        match timeout {
            Some(d) => {
                let _ = tokio::time::timeout(d, notified).await;
            }
            None => notified.await,
        }

        // Re-read final state
        let entries = self.entries.read().await;
        let entry = entries
            .get(&canonical_id)
            .ok_or_else(|| format!("Model '{}' not found", canonical_id))?;
        Ok((entry.state, entry.info.clone(), entry.error.clone()))
    }

    /// Get model info if ready.
    pub async fn get_if_ready(&self, model_id: &str) -> Option<ModelInfo> {
        let canonical_id = self.canonicalize(model_id).await.ok()?;
        let entries = self.entries.read().await;
        let entry = entries.get(&canonical_id)?;

        if entry.state == ModelLoadState::Ready {
            entry.info.clone()
        } else {
            None
        }
    }

    /// Get model status.
    pub async fn get_status(
        &self,
        model_id: &str,
    ) -> (ModelLoadState, Option<String>, Option<(u64, u64)>) {
        let canonical_id = match self.canonicalize(model_id).await {
            Ok(id) => id,
            Err(_) => return (ModelLoadState::Idle, None, None),
        };

        let entries = self.entries.read().await;
        let entry = match entries.get(&canonical_id) {
            Some(e) => e,
            None => return (ModelLoadState::Idle, None, None),
        };

        let progress = match (entry.bytes_downloaded, entry.bytes_total) {
            (Some(d), Some(t)) => Some((d, t)),
            _ => None,
        };

        (entry.state, entry.error.clone(), progress)
    }

    /// Update capabilities for a loaded model.
    pub async fn update_capabilities(
        &self,
        model_id: &str,
        capabilities: HashMap<String, Vec<i32>>,
    ) {
        let canonical_id = match self.canonicalize(model_id).await {
            Ok(id) => id,
            Err(_) => {
                tracing::warn!("Received capabilities for unknown model '{}'", model_id);
                return;
            }
        };

        let mut entries = self.entries.write().await;
        if let Some(entry) = entries.get_mut(&canonical_id) {
            if let Some(ref mut info) = entry.info {
                info.capabilities = Some(capabilities);
            }
        }
    }

    /// Mark a model as ready (called when engine confirms activation).
    pub async fn mark_ready(&self, model_id: &str) {
        let canonical_id = match self.canonicalize(model_id).await {
            Ok(id) => id,
            Err(_) => return,
        };

        let mut entries = self.entries.write().await;
        if let Some(entry) = entries.get_mut(&canonical_id) {
            entry.state = ModelLoadState::Ready;
            entry.notify.notify_waiters();
            for tx in entry.activation_waiters.drain(..) {
                let _ = tx.send(Ok(()));
            }
        }
    }

    /// Mark a model as failed.
    pub async fn mark_failed(&self, model_id: &str, error: String) {
        let canonical_id = match self.canonicalize(model_id).await {
            Ok(id) => id,
            Err(_) => return,
        };

        let mut entries = self.entries.write().await;
        if let Some(entry) = entries.get_mut(&canonical_id) {
            entry.state = ModelLoadState::Failed;
            entry.error = Some(error.clone());
            entry.notify.notify_waiters();

            // Signal activation failed if waiting
            for tx in entry.activation_waiters.drain(..) {
                let _ = tx.send(Err(error.clone()));
            }
        }
    }

    /// Handle model_loaded event from PIE.
    ///
    /// Called by the event callback when a model_loaded event is received.
    pub async fn handle_model_loaded(&self, payload: &Value) {
        let model_id = match payload.get("model_id").and_then(|v| v.as_str()) {
            Some(id) => id,
            None => {
                tracing::warn!("Received model_loaded event without model_id");
                return;
            }
        };

        // Extract and update capabilities
        if let Some(caps) = payload.get("capabilities").and_then(|c| c.as_object()) {
            let capabilities: HashMap<String, Vec<i32>> = caps
                .iter()
                .filter_map(|(k, v)| {
                    let vals: Vec<i32> = if let Some(arr) = v.as_array() {
                        arr.iter()
                            .filter_map(|x| x.as_i64().map(|n| n as i32))
                            .collect()
                    } else {
                        vec![v.as_i64()? as i32]
                    };
                    Some((k.clone(), vals))
                })
                .collect();

            if !capabilities.is_empty() {
                self.update_capabilities(model_id, capabilities).await;
            }
        }

        // Canonicalize the model_id first (fix for issue #4)
        let canonical_id = match self.canonicalize(model_id).await {
            Ok(id) => id,
            Err(_) => {
                // Try the raw model_id as fallback
                tracing::debug!("Model '{}' not found in alias cache, using as-is", model_id);
                model_id.to_string()
            }
        };

        // Complete the activation
        let minimum_memory_bytes = payload
            .get("minimum_memory_bytes")
            .and_then(|value| value.as_u64());
        self.complete_activation(&canonical_id, None, minimum_memory_bytes)
            .await;
    }

    /// Handle engine death reported by the IPC listener.
    ///
    /// Fails every activation waiting on the engine: the model_loaded /
    /// model_load_failed event that would resolve it can never arrive.
    pub async fn handle_engine_died(&self, payload: &Value) {
        let reason = payload
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("Engine process died");

        let mut entries = self.entries.write().await;
        for (model_id, entry) in entries.iter_mut() {
            if entry.state != ModelLoadState::Activating {
                continue;
            }

            let error = format!("{} while activating '{}'", reason, model_id);
            tracing::error!(model_id = %model_id, "{}", error);
            entry.state = ModelLoadState::Failed;
            entry.error = Some(error.clone());
            entry.notify.notify_waiters();
            for tx in entry.activation_waiters.drain(..) {
                let _ = tx.send(Err(error.clone()));
            }
        }
    }

    /// Handle model_load_failed event from PIE.
    ///
    /// Called by the event callback when a model_load_failed event is received.
    pub async fn handle_model_load_failed(&self, payload: &Value) {
        let model_id = match payload.get("model_id").and_then(|v| v.as_str()) {
            Some(id) => id,
            None => {
                tracing::warn!("Received model_load_failed event without model_id");
                return;
            }
        };

        let error = match payload.get("error").and_then(|v| v.as_str()) {
            Some(message) => message,
            None => {
                tracing::warn!(
                    "Received model_load_failed event without error for '{}'",
                    model_id
                );
                "unknown error"
            }
        };

        let canonical_id = match self.canonicalize(model_id).await {
            Ok(id) => id,
            Err(_) => {
                tracing::debug!("Model '{}' not found in alias cache, using as-is", model_id);
                model_id.to_string()
            }
        };

        self.fail_activation(&canonical_id, error).await;
    }

    /// List all registered models.
    pub async fn list_models(&self) -> Vec<HashMap<String, String>> {
        let entries = self.entries.read().await;
        let mut catalog = Vec::new();

        for (canonical_id, entry) in entries.iter() {
            if let Some(ref resolved) = entry.resolved {
                let mut payload: HashMap<String, String> = resolved.metadata.clone();
                payload.insert("canonical_id".to_string(), canonical_id.clone());
                payload.insert(
                    "model_path".to_string(),
                    resolved.model_path.to_string_lossy().to_string(),
                );
                payload.insert("source".to_string(), resolved.source.clone());
                payload.insert(
                    "hf_repo".to_string(),
                    resolved.hf_repo.clone().unwrap_or_default(),
                );
                payload.insert("state".to_string(), entry.state.to_string());
                catalog.push(payload);
            }
        }

        catalog
    }

    async fn canonicalize(&self, model_id: &str) -> Result<String, String> {
        // Check if it's already a canonical ID
        {
            let entries = self.entries.read().await;
            if entries.contains_key(model_id) {
                return Ok(model_id.to_string());
            }
        }

        // Check alias cache
        {
            let alias_cache = self.alias_cache.read().await;
            if let Some(canonical) = alias_cache.get(&model_id.to_lowercase()) {
                return Ok(canonical.clone());
            }
        }

        Err(format!("Model '{}' not found in registry", model_id))
    }

    async fn download_cancelled(
        entries_ref: &Arc<RwLock<HashMap<String, ModelEntry>>>,
        canonical_id: &str,
    ) -> bool {
        let entries = entries_ref.read().await;
        matches!(
            entries.get(canonical_id),
            Some(entry)
                if entry.state == ModelLoadState::Failed
                    && entry.error.as_deref() == Some("Cancelled")
        )
    }
}
