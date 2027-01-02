use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use serde_json::json;
use tokio::sync::Notify;

use super::{ModelEntry, ModelInfo, ModelLoadState, ModelRegistry};
use crate::engine::lifecycle::ActiveWorkGuard;
use crate::error::Error;
use crate::formatter::ChatFormatter;
use crate::model::operations::{ModelLoadOptions, ModelLoadRequest, ModelOperations};
use crate::model::resolver::ResolvedModel;

impl ModelRegistry {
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
}
