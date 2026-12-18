mod cache;
mod http;

use std::future::Future;
use std::path::PathBuf;

use hf_hub::Repo;
use serde::de::DeserializeOwned;

use self::cache::PartWriter;
use self::http::{HubHttp, RequestError};
use crate::error::{Error, Result};

pub use hf_hub::{api::tokio::Progress, Cache};

const CHUNK_SIZE: usize = 10_000_000;

#[derive(Clone, Debug)]
pub struct HfHubClient {
    cache: Cache,
    http: HubHttp,
    token: Option<String>,
}

pub struct ResolvedHubRepo {
    client: HfHubClient,
    spec: Repo,
}

impl HfHubClient {
    pub fn from_env() -> Result<Self> {
        let cache = Cache::from_env();
        let token = std::env::var("HF_TOKEN")
            .ok()
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
            .or_else(|| cache.token());
        let http = HubHttp::from_env().map_err(Error::HfApiInit)?;
        Ok(Self { cache, http, token })
    }

    pub fn repo(&self, spec: Repo) -> ResolvedHubRepo {
        ResolvedHubRepo {
            client: self.clone(),
            spec,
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
        let info = repo
            .request(|hub, token, _| {
                let url = url.clone();
                async move {
                    let response = hub
                        .http
                        .send_get(&url, token.as_deref(), None, false)
                        .await?;
                    Ok(response.json().await?)
                }
            })
            .await
            .map_err(|error| Error::DownloadFailed(repo_id.to_owned(), error))?;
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

    async fn download_file<P: Progress>(
        &self,
        spec: Repo,
        filename: &str,
        token: Option<String>,
        mut progress: P,
    ) -> std::result::Result<PathBuf, RequestError> {
        let repo_url = spec.url();
        let metadata_url = format!(
            "{}/{repo_url}/resolve/{}/{filename}",
            self.http.endpoint,
            spec.url_revision()
        );
        let metadata = self
            .http
            .fetch_metadata(&metadata_url, token.as_deref())
            .await?;
        let commit_url = format!(
            "{}/{repo_url}/resolve/{}/{filename}",
            self.http.endpoint,
            metadata.commit_hash.replace('/', "%2F")
        );
        let cache = self.cache.repo(spec);
        let mut writer = PartWriter::open(cache.blob_path(&metadata.etag), metadata.size)
            .await
            .map_err(RequestError::Protocol)?;
        let mut start = writer.committed();
        progress.init(metadata.size, filename).await;
        progress.update(start).await;
        while start < metadata.size {
            let stop = (start + CHUNK_SIZE).min(metadata.size) - 1;
            let range = format!("bytes={start}-{stop}");
            let mut response = self
                .http
                .send_get(&commit_url, token.as_deref(), Some(&range), false)
                .await?;
            writer.seek_to(start).await?;
            let mut written = 0usize;
            while let Some(chunk) = response.chunk().await? {
                writer.write_bytes(&chunk).await?;
                written += chunk.len();
                progress.update(chunk.len()).await;
            }
            if written != stop - start + 1 {
                return Err(RequestError::Protocol(format!(
                    "Incomplete chunk at byte {start}"
                )));
            }
            start = stop + 1;
            writer.commit(start).await?;
        }
        progress.finish().await;
        let pointer_path = cache.pointer_path(&metadata.commit_hash).join(filename);
        writer.finalize(&pointer_path).await?;
        cache.create_ref(&metadata.commit_hash)?;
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
        let error = match send(
            self.client.clone(),
            self.client.token.clone(),
            self.spec.clone(),
        )
        .await
        {
            Ok(value) => return Ok(value),
            Err(error) => error,
        };
        if !error.is_unauthorized() || self.client.token.is_none() {
            return Err(error.to_string());
        }
        tracing::warn!(repo = %self.spec.url(), "Hugging Face returned 401, retrying anonymously");
        let value = send(self.client.clone(), None, self.spec.clone())
            .await
            .map_err(|retry| {
                format!("authenticated request failed ({error}); anonymous retry failed: {retry}")
            })?;
        self.client.token = None;
        Ok(value)
    }

    pub async fn get(&mut self, filename: &str) -> std::result::Result<PathBuf, String> {
        if let Some(cached) = self.client.cache.repo(self.spec.clone()).get(filename) {
            return Ok(cached);
        }
        self.download_with_progress(filename, ()).await
    }

    pub async fn download_with_progress<P: Progress + Clone + Send + Sync + 'static>(
        &mut self,
        filename: &str,
        progress: P,
    ) -> std::result::Result<PathBuf, String> {
        self.request(|hub, token, spec| {
            let progress = progress.clone();
            async move { hub.download_file(spec, filename, token, progress).await }
        })
        .await
    }
}
