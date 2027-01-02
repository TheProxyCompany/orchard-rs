use std::collections::HashMap;
use std::sync::Arc;

use serde::Deserialize;
use tokio::sync::RwLock;

use super::{ModelEntry, ModelLoadState, ModelRegistry};
use crate::model::hf::{model_download_file, HfHubClient, HubFile};

#[derive(Deserialize)]
struct RemoteRepoInfo {
    siblings: Vec<HubFile>,
}

impl ModelRegistry {
    /// Download a model from HuggingFace Hub.
    pub(super) async fn download_model(
        entries_ref: Arc<RwLock<HashMap<String, ModelEntry>>>,
        canonical_id: &str,
        repo_id: &str,
    ) -> Result<std::path::PathBuf, String> {
        tracing::info!("Downloading model from HuggingFace: {}", repo_id);

        let client = HfHubClient::from_env().map_err(|e| e.to_string())?;
        let (mut repo, mut repo_info): (_, RemoteRepoInfo) = client
            .fetch_repo_info(repo_id)
            .await
            .map_err(|e| e.to_string())?;

        repo_info
            .siblings
            .retain(|file| model_download_file(&file.rfilename));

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

        let planned: Vec<&str> = repo_info
            .siblings
            .iter()
            .map(|file| file.rfilename.as_str())
            .collect();
        repo.plan_snapshot(&planned)?;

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
        repo.publish_snapshot()?;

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
