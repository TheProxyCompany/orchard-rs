//! Model registry for tracking loaded models and their state.

#[cfg(any(feature = "duplex", feature = "diarization"))]
mod audio;
mod download;
mod preparation;

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{oneshot, Mutex, Notify, RwLock};

use crate::engine::lifecycle::ActiveWorkGuard;
use crate::error::Error;
use crate::formatter::ChatFormatter;
use crate::ipc::client::IPCClient;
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
}
