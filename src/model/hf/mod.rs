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
        let token = std::env::var("HF_TOKEN")
            .ok()
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
            .or_else(|| self.cache.token());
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
        if snapshot.is_some_and(|sha| sha != metadata.commit_hash) {
            return Err(RequestError::Protocol(
                "Hub file commit differs from listing".into(),
            ));
        }
        if expected_size.is_some_and(|size| metadata.size as u64 != size) {
            return Err(RequestError::Protocol(
                "Hub file size differs from listing".into(),
            ));
        }
        let commit_url = self.http.file_url(&spec, &metadata.commit_hash, filename)?;
        let cache = self.cache.repo(spec.clone());
        let mut writer = PartWriter::open(cache.blob_path(&metadata.etag), metadata.size)
            .await
            .map_err(RequestError::Protocol)?;
        let mut start = writer.committed();
        progress.init(metadata.size, filename).await;
        progress.update(start).await;
        while start < metadata.size {
            let length = (metadata.size - start).min(CHUNK_SIZE);
            let stop = start + length - 1;
            let range = format!("bytes={start}-{stop}");
            let mut response = match metadata.full_response.take() {
                Some(response) => response,
                None => {
                    check_status(
                        self.http
                            .send_get(commit_url.as_str(), token.as_deref(), Some(&range), false)
                            .await?,
                    )
                    .await?
                }
            };
            let expected = format!("bytes {start}-{stop}/{}", metadata.size);
            let (mut offset, end) = if response.status() == reqwest::StatusCode::OK
                && !response
                    .headers()
                    .contains_key(reqwest::header::CONTENT_RANGE)
                && response.content_length() == Some(metadata.size as u64)
            {
                (0, metadata.size)
            } else if response.status() == reqwest::StatusCode::PARTIAL_CONTENT
                && response
                    .headers()
                    .get(reqwest::header::CONTENT_RANGE)
                    .is_some_and(|value| value == expected.as_str())
            {
                (start, stop + 1)
            } else {
                return Err(RequestError::Protocol(format!(
                    "Expected Hub range {expected}"
                )));
            };
            writer.seek_to(start).await?;
            while let Some(chunk) = response.chunk().await? {
                if chunk.len() > end - offset {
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
            if offset != end {
                return Err(RequestError::Protocol(format!(
                    "Incomplete chunk at byte {start}"
                )));
            }
            start = end;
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
        } else if let Some(cached) = cache.get(filename) {
            return Ok(cached);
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
