mod cache;
mod http;
mod snapshot;

use std::future::Future;
use std::path::PathBuf;

use hf_hub::Repo;
use serde::de::DeserializeOwned;
use serde::Deserialize;

use self::cache::PartWriter;
use self::http::{check_status, HubHttp, RequestError};
use crate::error::{Error, Result};

pub use hf_hub::{api::tokio::Progress, Cache};
pub(crate) use snapshot::cached_snapshot;
use snapshot::ListedSnapshot;
pub use snapshot::{is_model_asset, is_model_cached, model_download_file, HubFile};

const CHUNK_SIZE: usize = 10_000_000;

#[derive(Clone, Debug)]
pub struct HfHubClient {
    cache: Cache,
    http: HubHttp,
}

pub struct ResolvedHubRepo {
    client: HfHubClient,
    spec: Repo,
    token: Option<String>,
    snapshot: Option<ListedSnapshot>,
}

impl HfHubClient {
    pub fn from_env() -> Result<Self> {
        let cache = Cache::from_env();
        let http = HubHttp::from_env().map_err(Error::HfApiInit)?;
        Ok(Self { cache, http })
    }

    pub fn repo(&self, spec: Repo) -> ResolvedHubRepo {
        let token = if public_catalog_repo(&spec.url()) {
            None
        } else {
            std::env::var("HF_TOKEN")
                .ok()
                .map(|value| value.trim().to_owned())
                .filter(|value| !value.is_empty())
                .or_else(|| self.cache.token())
        };
        ResolvedHubRepo {
            client: self.clone(),
            spec,
            token,
            snapshot: None,
        }
    }

    pub async fn fetch_repo_info<T: DeserializeOwned>(
        &self,
        repo_id: &str,
    ) -> Result<(ResolvedHubRepo, T)> {
        let mut repo = self.repo(Repo::model(repo_id.to_owned()));
        let url = format!(
            "{}/api/{}?blobs=true",
            self.http.endpoint,
            repo.spec.api_url()
        );
        let (snapshot, info) = repo
            .request(|hub, token, _| {
                let url = url.clone();
                async move {
                    let response = hub
                        .http
                        .send_get(&url, token.as_deref(), None, false)
                        .await?;
                    let listing: serde_json::Value = check_status(response).await?.json().await?;
                    let sha = listing["sha"]
                        .as_str()
                        .filter(|sha| snapshot::valid_commit(sha))
                        .ok_or_else(|| {
                            RequestError::Protocol("Invalid Hub listing commit".into())
                        })?;
                    let snapshot = ListedSnapshot {
                        sha: sha.to_owned(),
                        files: Vec::<HubFile>::deserialize(&listing["siblings"])?
                            .into_iter()
                            .map(|file| (file.rfilename, file.size))
                            .collect(),
                        planned: None,
                    };
                    Ok((snapshot, serde_json::from_value(listing)?))
                }
            })
            .await
            .map_err(|error| Error::DownloadFailed(repo_id.to_owned(), error))?;
        repo.snapshot = Some(snapshot);
        Ok((repo, info))
    }

    #[cfg(any(feature = "duplex", feature = "diarization"))]
    pub(crate) async fn get_file(
        &self,
        repo: Repo,
        repo_id: &str,
        filename: &str,
    ) -> Result<PathBuf> {
        self.repo(repo).get(filename).await.map_err(|error| {
            Error::DownloadFailed(repo_id.to_owned(), format!("{filename}: {error}"))
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn download_file<P: Progress>(
        &self,
        spec: Repo,
        snapshot: Option<&str>,
        publish_ref: bool,
        filename: &str,
        expected_size: Option<u64>,
        token: Option<String>,
        mut progress: P,
    ) -> std::result::Result<PathBuf, RequestError> {
        if !snapshot::valid_filename(filename) {
            return Err(RequestError::Protocol("Invalid Hub filename".into()));
        }
        let metadata_url =
            self.http
                .file_url(&spec, snapshot.unwrap_or(spec.revision()), filename)?;
        let mut metadata = self
            .http
            .fetch_metadata(metadata_url.as_str(), token.as_deref())
            .await?;
        let revision = snapshot.unwrap_or(spec.revision());
        if snapshot::valid_commit(revision) && revision != metadata.commit_hash {
            return Err(RequestError::Protocol(
                "Hub file commit differs from pinned revision".into(),
            ));
        }
        let listed = expected_size
            .map(usize::try_from)
            .transpose()
            .map_err(|_| RequestError::Protocol("Invalid Hub listing size".into()))?;
        if metadata
            .size
            .zip(listed)
            .is_some_and(|(actual, expected)| actual != expected)
        {
            return Err(RequestError::Protocol(
                "Hub file size differs from listing".into(),
            ));
        }
        let size = metadata.size.or(listed);
        let commit_url = self.http.file_url(&spec, &metadata.commit_hash, filename)?;
        let cache = self.cache.repo(spec.clone());
        let mut writer = PartWriter::open(cache.blob_path(&metadata.etag), size)
            .await
            .map_err(RequestError::Protocol)?;
        let mut start = writer.committed();
        progress.init(size.unwrap_or_default(), filename).await;
        progress.update(start).await;
        while metadata.full_response.is_some() || size.is_some_and(|total| start < total) {
            let (mut response, mut offset, end) =
                if let Some(response) = metadata.full_response.take() {
                    (response, 0, size)
                } else {
                    let total = size.expect("Range requests require a known size");
                    let stop = start + (total - start).min(CHUNK_SIZE) - 1;
                    let range = format!("bytes={start}-{stop}");
                    let response = check_status(
                        self.http
                            .send_get(commit_url.as_str(), token.as_deref(), Some(&range), false)
                            .await?,
                    )
                    .await?;
                    let expected = format!("bytes {start}-{stop}/{total}");
                    let content_range = response.headers().get(reqwest::header::CONTENT_RANGE);
                    if response.status() == reqwest::StatusCode::OK
                        && content_range.is_none()
                        && http::full_size(&response)?.is_none_or(|length| length == total)
                    {
                        (response, 0, size)
                    } else if response.status() == reqwest::StatusCode::PARTIAL_CONTENT
                        && content_range.is_some_and(|value| value == expected.as_str())
                    {
                        (response, start, Some(stop + 1))
                    } else {
                        return Err(RequestError::Protocol(format!(
                            "Expected Hub range {expected}"
                        )));
                    }
                };
            writer.seek_to(start).await?;
            while let Some(chunk) = response.chunk().await? {
                if end.is_some_and(|limit| chunk.len() > limit - offset) {
                    return Err(RequestError::Protocol(format!(
                        "Excess chunk data at byte {start}"
                    )));
                }
                let remaining = &chunk[start.saturating_sub(offset).min(chunk.len())..];
                offset += chunk.len();
                if !remaining.is_empty() {
                    writer.write_bytes(remaining).await?;
                    progress.update(remaining.len()).await;
                }
            }
            if end.is_some_and(|limit| offset != limit) {
                return Err(RequestError::Protocol(format!(
                    "Incomplete chunk at byte {start}"
                )));
            }
            start = offset;
            writer.commit(start).await?;
        }
        progress.finish().await;
        let pointer_path = cache.pointer_path(&metadata.commit_hash).join(filename);
        writer.finalize(&pointer_path).await?;
        if publish_ref {
            snapshot::publish_ref(&self.cache, &spec, &metadata.commit_hash)?;
        }
        Ok(pointer_path)
    }
}

impl ResolvedHubRepo {
    async fn request<T, F>(
        &mut self,
        send: impl Fn(HfHubClient, Option<String>, Repo) -> F,
    ) -> std::result::Result<T, String>
    where
        F: Future<Output = std::result::Result<T, RequestError>>,
    {
        let error = match send(self.client.clone(), self.token.clone(), self.spec.clone()).await {
            Ok(value) => return Ok(value),
            Err(error) => error,
        };
        if !error.is_unauthorized() || self.token.is_none() {
            return Err(error.to_string());
        }
        tracing::warn!(repo = %self.spec.url(), "Hugging Face returned 401, retrying anonymously");
        let value = send(self.client.clone(), None, self.spec.clone())
            .await
            .map_err(|retry| {
                format!("authenticated request failed ({error}); anonymous retry failed: {retry}")
            })?;
        self.token = None;
        Ok(value)
    }

    pub fn plan_snapshot(&mut self, filenames: &[&str]) -> std::result::Result<(), String> {
        self.snapshot
            .as_mut()
            .ok_or("No Hub listing")?
            .plan(&self.client.cache, &self.spec, filenames)
            .map_err(|error| error.to_string())
    }

    pub fn publish_snapshot(&self) -> std::result::Result<(), String> {
        self.snapshot
            .as_ref()
            .ok_or("No Hub listing")?
            .publish(&self.client.cache, &self.spec)
            .map_err(|error| error.to_string())
    }

    pub async fn read_text_file(&mut self, filename: &str) -> std::result::Result<String, String> {
        if !snapshot::valid_filename(filename) {
            return Err("Invalid Hub filename".into());
        }
        let url = self
            .client
            .http
            .file_url(&self.spec, self.spec.revision(), filename)
            .map_err(|error| error.to_string())?;
        self.request(|hub, token, _| {
            let url = url.clone();
            async move {
                let response = hub
                    .http
                    .send_get(url.as_str(), token.as_deref(), None, false)
                    .await?;
                let response = check_status(response).await?;
                response.text().await.map_err(RequestError::from)
            }
        })
        .await
    }

    pub async fn get(&mut self, filename: &str) -> std::result::Result<PathBuf, String> {
        self.get_with_progress(filename, ()).await
    }

    pub async fn get_with_progress<P: Progress + Clone + Send + Sync + 'static>(
        &mut self,
        filename: &str,
        progress: P,
    ) -> std::result::Result<PathBuf, String> {
        if !snapshot::valid_filename(filename) {
            return Err("Invalid Hub filename".into());
        }
        let cache = self.client.cache.repo(self.spec.clone());
        if let Some(snapshot) = &self.snapshot {
            let cached = cache.pointer_path(&snapshot.sha).join(filename);
            if snapshot::materialized(&cached, snapshot.files.get(filename).copied().flatten()) {
                if snapshot.planned.is_none() {
                    snapshot::publish_ref(&self.client.cache, &self.spec, &snapshot.sha)
                        .map_err(|error| error.to_string())?;
                }
                return Ok(cached);
            }
        } else if let Some(sha) = snapshot::read_ref(&self.client.cache, &self.spec) {
            let cached = cache.pointer_path(&sha).join(filename);
            if snapshot::materialized(&cached, None) {
                return Ok(cached);
            }
        }
        self.download_with_progress(filename, progress).await
    }

    pub async fn download_with_progress<P: Progress + Clone + Send + Sync + 'static>(
        &mut self,
        filename: &str,
        progress: P,
    ) -> std::result::Result<PathBuf, String> {
        let (snapshot, publish_ref, expected_size) = if let Some(snapshot) = &self.snapshot {
            (
                Some(snapshot.sha.clone()),
                snapshot.planned.is_none(),
                snapshot.files.get(filename).copied().flatten(),
            )
        } else {
            (None, true, None)
        };
        self.request(|hub, token, spec| {
            let progress = progress.clone();
            let snapshot = snapshot.as_deref();
            async move {
                hub.download_file(
                    spec,
                    snapshot,
                    publish_ref,
                    filename,
                    expected_size,
                    token,
                    progress,
                )
                .await
            }
        })
        .await
    }
}

fn public_catalog_repo(repo_id: &str) -> bool {
    let lower = repo_id.to_ascii_lowercase();
    repo_id == "google/embeddinggemma-2"
        || lower.contains("embeddinggemma")
        || crate::model::catalog::catalog_models()
            .iter()
            .any(|entry| entry.id == repo_id || entry.model == repo_id)
}
