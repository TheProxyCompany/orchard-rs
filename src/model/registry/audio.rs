use std::sync::Arc;
use std::time::Duration;

use serde_json::json;

use super::{ModelInfo, ModelLoadState, ModelRegistry};
use crate::engine::lifecycle::ActiveWorkGuard;
use crate::error::Error;
use crate::model::operations::{ModelLoadOptions, ModelLoadRequest};

impl ModelRegistry {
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
    pub(super) async fn prepare_duplex_source(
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
    pub(super) async fn prepare_diarization_source(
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
}
