use reqwest::header::{
    HeaderMap, HeaderName, CONTENT_LENGTH, CONTENT_RANGE, ETAG, LOCATION, RANGE, TRANSFER_ENCODING,
};
use reqwest::{redirect::Policy, Client, Response, StatusCode, Url};
use std::time::Duration;
use tokio::time::timeout;

const DIAGNOSTIC_LIMIT: usize = 4096;
pub(super) const BODY_DEADLINE: Duration = Duration::from_secs(5);

const X_REPO_COMMIT: HeaderName = HeaderName::from_static("x-repo-commit");
const X_LINKED_ETAG: HeaderName = HeaderName::from_static("x-linked-etag");

#[derive(Debug, thiserror::Error)]
pub(super) enum RequestError {
    #[error("{detail}")]
    Http { status: StatusCode, detail: String },
    #[error("HTTP error: {0}")]
    Transport(#[from] reqwest::Error),
    #[error("I/O error {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Protocol(String),
}

impl RequestError {
    pub(super) fn is_unauthorized(&self) -> bool {
        matches!(self, Self::Http { status, .. } if *status == StatusCode::UNAUTHORIZED)
    }
}

pub(super) struct FileMetadata {
    pub(super) commit_hash: String,
    pub(super) etag: String,
    pub(super) size: Option<usize>,
    pub(super) full_response: Option<Response>,
}

#[derive(Clone, Debug)]
pub(super) struct HubHttp {
    pub(super) endpoint: String,
    origin: Url,
    client: Client,
}

impl HubHttp {
    pub(super) fn from_env() -> Result<Self, String> {
        let raw_endpoint = std::env::var("HF_ENDPOINT").ok().unwrap_or_default();
        let trimmed = raw_endpoint.trim().trim_end_matches('/');
        let endpoint = if trimmed.is_empty() {
            "https://huggingface.co".to_owned()
        } else {
            trimmed.to_owned()
        };
        let origin = Url::parse(&endpoint)
            .map_err(|error| format!("invalid HF_ENDPOINT '{endpoint}': {error}"))?;
        let client = Client::builder()
            .user_agent(concat!("orchard-rs/", env!("CARGO_PKG_VERSION")))
            .redirect(Policy::none())
            .read_timeout(Duration::from_secs(60))
            .build()
            .map_err(|error| error.to_string())?;
        Ok(Self {
            endpoint,
            origin,
            client,
        })
    }

    pub(super) fn file_url(
        &self,
        spec: &hf_hub::Repo,
        revision: &str,
        filename: &str,
    ) -> Result<Url, RequestError> {
        let mut url = self.origin.clone();
        url.path_segments_mut()
            .map_err(|_| RequestError::Protocol("Invalid Hub endpoint".into()))?
            .pop_if_empty()
            .extend(spec.url().split('/'))
            .push("resolve")
            .push(revision)
            .extend(filename.split('/'));
        Ok(url)
    }

    pub(super) async fn send_get(
        &self,
        url: &str,
        token: Option<&str>,
        range: Option<&str>,
        stop_cross_origin: bool,
    ) -> Result<Response, RequestError> {
        let mut current =
            Url::parse(url).map_err(|error| RequestError::Protocol(error.to_string()))?;
        let mut active_token = token.filter(|_| same_origin(&self.origin, &current));
        for _ in 0..10 {
            let mut request = self.client.get(current.clone());
            if let Some(secret) = active_token {
                request = request.bearer_auth(secret);
            }
            if let Some(byte_range) = range {
                request = request.header(RANGE, byte_range);
            }
            let response = request.send().await?;
            if !response.status().is_redirection() {
                return Ok(response);
            }
            let next = current
                .join(header_value(response.headers(), &LOCATION)?)
                .map_err(|error| RequestError::Protocol(error.to_string()))?;
            if !same_origin(&self.origin, &next) {
                if stop_cross_origin {
                    return Ok(response);
                }
                active_token = None;
            }
            current = next;
        }
        Err(RequestError::Protocol("Too many redirects".to_owned()))
    }

    pub(super) async fn fetch_metadata(
        &self,
        url: &str,
        token: Option<&str>,
    ) -> Result<FileMetadata, RequestError> {
        let hub_response = self.send_get(url, token, Some("bytes=0-0"), true).await?;
        let hub_headers = hub_response.headers().clone();
        let final_response = if hub_response.status().is_redirection() {
            let next = hub_response
                .url()
                .join(header_value(&hub_headers, &LOCATION)?)
                .map_err(|error| RequestError::Protocol(error.to_string()))?;
            self.send_get(next.as_str(), None, Some("bytes=0-0"), false)
                .await?
        } else {
            hub_response
        };
        let mut final_response = if final_response.status() == StatusCode::RANGE_NOT_SATISFIABLE
            && final_response
                .headers()
                .get(CONTENT_RANGE)
                .is_some_and(|value| value == "bytes */0")
        {
            final_response
        } else {
            check_status(final_response).await?
        };
        let etag = if hub_headers.contains_key(&X_LINKED_ETAG) {
            header_value(&hub_headers, &X_LINKED_ETAG)?
        } else if hub_headers.contains_key(&ETAG) {
            header_value(&hub_headers, &ETAG)?
        } else {
            header_value(final_response.headers(), &ETAG)?
        }
        .trim();
        let etag = etag.strip_prefix("W/").unwrap_or(etag).trim_matches('"');
        if etag.contains('/') || etag.contains("..") || !super::snapshot::valid_filename(etag) {
            return Err(RequestError::Protocol("Invalid Hub ETag".into()));
        }
        let commit_hash = if hub_headers.contains_key(&X_REPO_COMMIT) {
            header_value(&hub_headers, &X_REPO_COMMIT)?.to_owned()
        } else {
            header_value(final_response.headers(), &X_REPO_COMMIT)?.to_owned()
        };
        if !super::snapshot::valid_commit(&commit_hash) {
            return Err(RequestError::Protocol("Invalid Hub file commit".into()));
        }
        let etag = etag.to_owned();
        let headers = final_response.headers();
        if final_response.status() == StatusCode::OK && !headers.contains_key(CONTENT_RANGE) {
            let size = full_size(&final_response)?;
            if size != Some(0) {
                return Ok(FileMetadata {
                    commit_hash,
                    etag,
                    size,
                    full_response: Some(final_response),
                });
            }
        }
        let size = match final_response.status() {
            StatusCode::RANGE_NOT_SATISFIABLE | StatusCode::OK => {
                let range = headers.get(CONTENT_RANGE);
                let length = headers.get(CONTENT_LENGTH);
                if range.is_some_and(|value| value != "bytes */0")
                    || length.is_some_and(|value| {
                        let bytes = value.as_bytes();
                        bytes.is_empty() || !bytes.iter().all(|byte| *byte == b'0')
                    })
                    || (range.is_none() && length.is_none())
                {
                    return Err(RequestError::Protocol(
                        "Expected an empty Hub response".into(),
                    ));
                }
                timeout(BODY_DEADLINE, async {
                    while let Some(chunk) = final_response.chunk().await? {
                        if !chunk.is_empty() {
                            return Err(RequestError::Protocol(
                                "Expected an empty Hub response".into(),
                            ));
                        }
                    }
                    Ok(())
                })
                .await
                .map_err(|_| RequestError::Protocol("Empty Hub response timed out".into()))??;
                0
            }
            StatusCode::PARTIAL_CONTENT => header_value(headers, &CONTENT_RANGE)?
                .strip_prefix("bytes 0-0/")
                .filter(|total| total.bytes().all(|byte| byte.is_ascii_digit()))
                .and_then(|total| total.parse().ok())
                .filter(|total| *total > 0)
                .ok_or_else(|| RequestError::Protocol("Header content-range is invalid".into()))?,
            status => {
                return Err(RequestError::Protocol(format!(
                    "Unexpected Hub status {status}"
                )))
            }
        };
        Ok(FileMetadata {
            commit_hash,
            etag,
            size: Some(size),
            full_response: None,
        })
    }
}

pub(super) fn full_size(response: &Response) -> Result<Option<usize>, RequestError> {
    let headers = response.headers();
    if headers.contains_key(CONTENT_LENGTH) {
        if headers.contains_key(TRANSFER_ENCODING) {
            return Err(RequestError::Protocol(
                "Conflicting Hub response framing".into(),
            ));
        }
        return header_value(headers, &CONTENT_LENGTH)?
            .parse()
            .map(Some)
            .map_err(|_| RequestError::Protocol("Invalid Hub content length".into()));
    }
    // A close-delimited response cannot distinguish completion from a dropped connection.
    if response.version() >= reqwest::Version::HTTP_2
        || (response.version() == reqwest::Version::HTTP_11
            && headers
                .get_all(TRANSFER_ENCODING)
                .iter()
                .next_back()
                .and_then(|value| value.to_str().ok())
                .and_then(|value| value.rsplit(',').next())
                .is_some_and(|coding| coding.trim().eq_ignore_ascii_case("chunked")))
    {
        Ok(None)
    } else {
        Err(RequestError::Protocol(
            "Missing Hub response framing".into(),
        ))
    }
}

fn same_origin(left: &Url, right: &Url) -> bool {
    left.scheme() == right.scheme()
        && left.host_str() == right.host_str()
        && left.port_or_known_default() == right.port_or_known_default()
}

fn header_value<'a>(headers: &'a HeaderMap, name: &HeaderName) -> Result<&'a str, RequestError> {
    headers
        .get(name)
        .ok_or_else(|| RequestError::Protocol(format!("Header {name} is missing")))?
        .to_str()
        .map_err(|_| RequestError::Protocol(format!("Header {name} is invalid")))
}

pub(super) async fn check_status(mut response: Response) -> Result<Response, RequestError> {
    let status = response.status();
    if status.is_success() || status.is_redirection() {
        return Ok(response);
    }
    let mut prefix = Vec::new();
    let _ = timeout(BODY_DEADLINE, async {
        while prefix.len() < DIAGNOSTIC_LIMIT {
            let Ok(Some(chunk)) = response.chunk().await else {
                break;
            };
            prefix.extend_from_slice(&chunk[..chunk.len().min(DIAGNOSTIC_LIMIT - prefix.len())]);
        }
    })
    .await;
    let body = String::from_utf8_lossy(&prefix);
    let label = match status.canonical_reason() {
        Some(reason) => format!("HTTP {} {reason}", status.as_u16()),
        None => format!("HTTP {}", status.as_u16()),
    };
    let message = serde_json::from_str::<serde_json::Value>(&body)
        .ok()
        .and_then(|json| {
            json.get("error")?
                .as_str()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| {
            body.split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .chars()
                .take(160)
                .collect()
        });
    let detail = if message.is_empty() {
        label
    } else {
        format!("{label}: {message}")
    };
    Err(RequestError::Http { status, detail })
}
