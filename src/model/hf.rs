//! HuggingFace Hub helpers with status validation and anonymous fallback.

use std::path::PathBuf;

use hf_hub::api::tokio::{Api, ApiBuilder, ApiError, ApiRepo};
use hf_hub::{Cache, Repo};
use reqwest::StatusCode;
use serde::de::DeserializeOwned;

use crate::error::{Error, Result};

/// Wrapper around `hf_hub::api::tokio::Api` that falls back to unauthenticated
/// requests when a locally configured token is rejected with HTTP 401 on a
/// public repository.
#[derive(Clone, Debug)]
pub(crate) struct HfHubClient {
    primary: Api,
    anonymous: Option<Api>,
}

/// A resolved HuggingFace repository handle that can retry file downloads
/// anonymously if a configured token is rejected with HTTP 401.
pub(crate) struct ResolvedHubRepo {
    repo: ApiRepo,
    anonymous: Option<Api>,
    repo_id: String,
}

impl ResolvedHubRepo {
    pub(crate) async fn get(&mut self, filename: &str) -> std::result::Result<PathBuf, ApiError> {
        match self.repo.get(filename).await {
            Ok(path) => Ok(path),
            Err(err) if is_unauthorized(&err) => {
                let Some(anon) = self.anonymous.take() else {
                    return Err(err);
                };
                tracing::warn!(
                    repo_id = %self.repo_id,
                    filename,
                    "Configured HuggingFace token was rejected with 401; retrying download without auth"
                );
                self.repo = anon.model(self.repo_id.clone());
                self.repo.get(filename).await.map_err(|_| err)
            }
            Err(err) => Err(err),
        }
    }
}

impl HfHubClient {
    /// Build a client from the ambient HuggingFace environment/cache.
    ///
    /// If a token is present in `HF_TOKEN` or `~/.cache/huggingface/token`, a
    /// secondary unauthenticated client pointing at the same cache and endpoint
    /// is kept ready for public-repo fallback on HTTP 401.
    pub(crate) fn from_env() -> Result<Self> {
        let cache = Cache::from_env();
        let has_token = cache.token().is_some();
        let primary = ApiBuilder::from_env()
            .with_progress(false)
            .build()
            .map_err(|e| Error::HfApiInit(e.to_string()))?;
        let anonymous = if has_token {
            Some(
                ApiBuilder::from_env()
                    .with_progress(false)
                    .with_token(None)
                    .build()
                    .map_err(|e| Error::HfApiInit(e.to_string()))?,
            )
        } else {
            None
        };
        Ok(Self { primary, anonymous })
    }

    #[cfg(test)]
    pub(crate) fn with_apis(primary: Api, anonymous: Option<Api>) -> Self {
        Self { primary, anonymous }
    }

    /// Fetch repository metadata (`?blobs=true`), surfacing non-2xx HTTP status
    /// codes cleanly and retrying anonymously on HTTP 401 when a token was set.
    pub(crate) async fn fetch_repo_info<T: DeserializeOwned>(
        &self,
        repo_id: &str,
    ) -> Result<(ResolvedHubRepo, T)> {
        let primary_repo = self.primary.model(repo_id.to_string());
        let response = primary_repo
            .info_request()
            .query(&[("blobs", "true")])
            .send()
            .await
            .map_err(|e| Error::DownloadFailed(repo_id.to_string(), e.to_string()))?;

        let status = response.status();
        if status.is_success() {
            let info = response
                .json::<T>()
                .await
                .map_err(|e| Error::DownloadFailed(repo_id.to_string(), e.to_string()))?;
            return Ok((
                ResolvedHubRepo {
                    repo: primary_repo,
                    anonymous: self.anonymous.clone(),
                    repo_id: repo_id.to_string(),
                },
                info,
            ));
        }

        let body = response.text().await.unwrap_or_default();
        let detail = format_http_error(status, &body);

        if status == StatusCode::UNAUTHORIZED {
            if let Some(anon) = &self.anonymous {
                let anon_repo = anon.model(repo_id.to_string());
                if let Ok(anon_response) = anon_repo
                    .info_request()
                    .query(&[("blobs", "true")])
                    .send()
                    .await
                {
                    if anon_response.status().is_success() {
                        let info = anon_response.json::<T>().await.map_err(|e| {
                            Error::DownloadFailed(repo_id.to_string(), e.to_string())
                        })?;
                        tracing::warn!(
                            repo_id,
                            %detail,
                            "Configured HuggingFace token was rejected with 401; falling back to unauthenticated public access"
                        );
                        return Ok((
                            ResolvedHubRepo {
                                repo: anon_repo,
                                anonymous: None,
                                repo_id: repo_id.to_string(),
                            },
                            info,
                        ));
                    }
                }
            }
        }

        Err(Error::DownloadFailed(repo_id.to_string(), detail))
    }

    /// Download a single file from a pinned HuggingFace repo/revision, retrying
    /// anonymously on HTTP 401 when a token was configured.
    pub(crate) async fn get_file(
        &self,
        repo: Repo,
        repo_id: &str,
        filename: &str,
    ) -> Result<PathBuf> {
        match self.primary.repo(repo.clone()).get(filename).await {
            Ok(path) => Ok(path),
            Err(err) if is_unauthorized(&err) => {
                if let Some(anon) = &self.anonymous {
                    tracing::warn!(
                        repo_id,
                        filename,
                        "Configured HuggingFace token was rejected with 401; retrying file download without auth"
                    );
                    if let Ok(path) = anon.repo(repo).get(filename).await {
                        return Ok(path);
                    }
                }
                Err(Error::DownloadFailed(
                    repo_id.to_string(),
                    format!("{filename}: {err}"),
                ))
            }
            Err(err) => Err(Error::DownloadFailed(
                repo_id.to_string(),
                format!("{filename}: {err}"),
            )),
        }
    }
}

pub(crate) fn is_unauthorized(err: &ApiError) -> bool {
    match err {
        ApiError::RequestError(reqwest_err) => {
            reqwest_err.status() == Some(StatusCode::UNAUTHORIZED)
        }
        ApiError::TooManyRetries(inner) => is_unauthorized(inner),
        _ => false,
    }
}

pub(crate) fn format_http_error(status: StatusCode, body: &str) -> String {
    if let Ok(json) = serde_json::from_str::<serde_json::Value>(body) {
        if let Some(message) = json.get("error").and_then(|v| v.as_str()) {
            let trimmed = message.trim();
            if !trimmed.is_empty() {
                return format!("HTTP {status}: {trimmed}");
            }
        }
    }

    let collapsed = body.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        format!("HTTP {status}")
    } else {
        let mut snippet = collapsed;
        if snippet.len() > 200 {
            let mut end = 200;
            while !snippet.is_char_boundary(end) {
                end -= 1;
            }
            snippet.truncate(end);
            snippet.push_str("...");
        }
        format!("HTTP {status}: {snippet}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hf_hub::RepoType;
    use serde::Deserialize;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[derive(Debug, Deserialize)]
    struct TestRepoInfo {
        siblings: Vec<TestRepoFile>,
    }

    #[derive(Debug, Deserialize)]
    struct TestRepoFile {
        rfilename: String,
    }

    #[derive(Clone, Copy)]
    enum ServerMode {
        PublicRejectsExpiredToken,
        PrivateAlways401,
        NotFound404,
    }

    async fn spawn_mock_hf(mode: ServerMode) -> (String, Arc<AtomicUsize>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_clone = Arc::clone(&hits);

        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let hits = Arc::clone(&hits_clone);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 8192];
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    hits.fetch_add(1, Ordering::SeqCst);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let first_line = req.lines().next().unwrap_or("");
                    let path = first_line.split_whitespace().nth(1).unwrap_or("/");
                    let has_auth = req
                        .lines()
                        .any(|line| line.to_ascii_lowercase().starts_with("authorization:"));

                    let (status_line, content_type, body, extra_headers) = match mode {
                        ServerMode::PublicRejectsExpiredToken if has_auth => (
                            "HTTP/1.1 401 Unauthorized",
                            "application/json",
                            r#"{"error":"OAuth token has expired: \"exp\" claim timestamp check failed"}"#
                                .to_string(),
                            String::new(),
                        ),
                        ServerMode::PublicRejectsExpiredToken
                            if path.starts_with("/api/models/") =>
                        {
                            (
                                "HTTP/1.1 200 OK",
                                "application/json",
                                r#"{"siblings":[{"rfilename":"config.json"}]}"#.to_string(),
                                String::new(),
                            )
                        }
                        ServerMode::PublicRejectsExpiredToken if path.contains("/resolve/") => {
                            let body = r#"{"model_type":"embedding_gemma2"}"#.to_string();
                            let extra = format!(
                                "ETag: \"abc123\"\r\nX-Repo-Commit: deadbeef\r\nContent-Range: bytes 0-{}/{}\r\n",
                                body.len().saturating_sub(1),
                                body.len()
                            );
                            (
                                "HTTP/1.1 200 OK",
                                "application/json",
                                body,
                                extra,
                            )
                        }
                        ServerMode::PrivateAlways401 => (
                            "HTTP/1.1 401 Unauthorized",
                            "application/json",
                            r#"{"error":"OAuth token has expired: \"exp\" claim timestamp check failed"}"#
                                .to_string(),
                            String::new(),
                        ),
                        ServerMode::NotFound404 => (
                            "HTTP/1.1 404 Not Found",
                            "application/json",
                            r#"{"error":"Repository not found"}"#.to_string(),
                            String::new(),
                        ),
                        _ => (
                            "HTTP/1.1 404 Not Found",
                            "text/plain",
                            "not found".to_string(),
                            String::new(),
                        ),
                    };

                    let response = format!(
                        "{status_line}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{extra_headers}Connection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = socket.write_all(response.as_bytes()).await;
                    let _ = socket.shutdown().await;
                });
            }
        });

        (format!("http://{addr}"), hits)
    }

    fn build_test_client(
        endpoint: &str,
        cache_dir: &std::path::Path,
        token: Option<&str>,
    ) -> HfHubClient {
        let primary = ApiBuilder::new()
            .with_endpoint(endpoint.to_string())
            .with_cache_dir(cache_dir.to_path_buf())
            .with_progress(false)
            .with_token(token.map(str::to_string))
            .build()
            .expect("primary api");
        let anonymous = token.map(|_| {
            ApiBuilder::new()
                .with_endpoint(endpoint.to_string())
                .with_cache_dir(cache_dir.to_path_buf())
                .with_progress(false)
                .with_token(None)
                .build()
                .expect("anonymous api")
        });
        HfHubClient::with_apis(primary, anonymous)
    }

    #[tokio::test]
    async fn expired_token_falls_back_to_anonymous_for_public_repo_info_and_files() {
        let (endpoint, _hits) = spawn_mock_hf(ServerMode::PublicRejectsExpiredToken).await;
        let cache_dir = tempfile::tempdir().expect("tempdir");
        let client = build_test_client(&endpoint, cache_dir.path(), Some("expired-oauth-token"));

        let (mut hub_repo, info): (ResolvedHubRepo, TestRepoInfo) = client
            .fetch_repo_info("google/embeddinggemma-2")
            .await
            .expect("public repo should succeed anonymously after 401");
        assert_eq!(info.siblings.len(), 1);
        assert_eq!(info.siblings[0].rfilename, "config.json");

        let config_path = hub_repo
            .get("config.json")
            .await
            .expect("file download should also use anonymous repo");
        let content = std::fs::read_to_string(config_path).expect("read config");
        assert!(content.contains("embedding_gemma2"));
    }

    #[tokio::test]
    async fn private_repo_401_surfaces_http_status_and_error_message() {
        let (endpoint, _hits) = spawn_mock_hf(ServerMode::PrivateAlways401).await;
        let cache_dir = tempfile::tempdir().expect("tempdir");
        let client = build_test_client(&endpoint, cache_dir.path(), Some("expired-oauth-token"));

        let err = client
            .fetch_repo_info::<TestRepoInfo>("org/private-model")
            .await
            .err()
            .expect("private repo must still fail");
        let msg = err.to_string();
        assert!(msg.contains("HTTP 401"), "unexpected error: {msg}");
        assert!(
            msg.contains("OAuth token has expired"),
            "unexpected error: {msg}"
        );
        assert!(!msg.contains("error decoding response body"));
    }

    #[tokio::test]
    async fn not_found_404_surfaces_http_status_without_anonymous_retry() {
        let (endpoint, hits) = spawn_mock_hf(ServerMode::NotFound404).await;
        let cache_dir = tempfile::tempdir().expect("tempdir");
        let client = build_test_client(&endpoint, cache_dir.path(), Some("valid-token"));

        let err = client
            .fetch_repo_info::<TestRepoInfo>("google/does-not-exist")
            .await
            .err()
            .expect("404 must fail");
        let msg = err.to_string();
        assert!(msg.contains("HTTP 404"), "unexpected error: {msg}");
        assert!(
            msg.contains("Repository not found"),
            "unexpected error: {msg}"
        );
        assert_eq!(
            hits.load(Ordering::SeqCst),
            1,
            "should not retry 404 anonymously"
        );
    }

    #[tokio::test]
    async fn direct_get_file_falls_back_to_anonymous_on_401() {
        let (endpoint, _hits) = spawn_mock_hf(ServerMode::PublicRejectsExpiredToken).await;
        let cache_dir = tempfile::tempdir().expect("tempdir");
        let client = build_test_client(&endpoint, cache_dir.path(), Some("expired-oauth-token"));

        let repo = Repo::with_revision(
            "google/embeddinggemma-2".to_string(),
            RepoType::Model,
            "main".to_string(),
        );
        let config_path = client
            .get_file(repo, "google/embeddinggemma-2", "config.json")
            .await
            .expect("direct file download should succeed anonymously after 401");
        let content = std::fs::read_to_string(config_path).expect("read config");
        assert!(content.contains("embedding_gemma2"));
    }
}
