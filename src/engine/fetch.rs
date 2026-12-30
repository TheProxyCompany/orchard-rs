//! Engine binary fetching, verification, and atomic installation.

use std::io;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, SystemTime};

use flate2::read::GzDecoder;
use reqwest::Client;
use sha2::{Digest, Sha256};
use tar::Archive;

use super::install::{promote, version_number};
use crate::error::{Error, Result};

const MANIFEST_URL: &str = "https://orchard.theproxycompany.com/manifest";
const DEFAULT_CHANNEL: &str = "stable";
const REQUEST_TIMEOUT_SECS: u64 = 30;
const UPDATE_CHECK_TIMEOUT_SECS: u64 = 5;
pub const UPDATE_CHECK_COOLDOWN: Duration = Duration::from_secs(6 * 3600);
const DOWNLOAD_TIMEOUT_SECS: u64 = 600;
const MAX_RETRIES: u32 = 3;
#[cfg(target_os = "macos")]
const EXPECTED_TEAM_ID: &str = "9HNQ5598PN";

/// Helpers may live in MacOS, Resources, or nested Helpers directories.
fn bundled_root(executable: &Path) -> Option<PathBuf> {
    executable
        .ancestors()
        .find(|path| {
            path.file_name().is_some_and(|name| name == "Contents")
                && path
                    .parent()
                    .and_then(Path::extension)
                    .is_some_and(|ext| ext == "app")
        })
        .map(|contents| contents.join("Resources/Orchard"))
}

fn validate_sha256_hex(expected: &str) -> Result<()> {
    if expected.len() != 64 || !expected.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(Error::InvalidManifest(format!(
            "Invalid or missing sha256 digest in manifest: '{expected}'"
        )));
    }
    Ok(())
}

fn verify_sha256_bytes(content: &[u8], expected: &str) -> Result<()> {
    validate_sha256_hex(expected)?;
    let mut hasher = Sha256::new();
    hasher.update(content);
    let actual: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if !actual.eq_ignore_ascii_case(expected) {
        return Err(Error::Integrity {
            expected: expected.to_lowercase(),
            actual,
        });
    }
    Ok(())
}

fn safe_relative_path(path: &Path) -> Result<PathBuf> {
    let mut clean = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::Normal(part) => clean.push(part),
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(Error::Extract(format!(
                    "Archive contains unsafe path: {}",
                    path.display()
                )));
            }
        }
    }
    Ok(clean)
}

#[cfg(target_os = "macos")]
fn verify_codesign(path: &Path) -> Result<()> {
    let requirement = format!(
        "-R=anchor apple generic and certificate leaf[subject.OU] = \"{EXPECTED_TEAM_ID}\""
    );
    let verify = std::process::Command::new("/usr/bin/codesign")
        .args(["--verify", "--deep", "--strict", &requirement])
        .arg(path)
        .output()
        .map_err(|e| Error::Extract(format!("Failed to run codesign --verify: {e}")))?;
    if !verify.status.success() {
        let stderr = String::from_utf8_lossy(&verify.stderr);
        return Err(Error::Extract(format!(
            "codesign verification failed for {}: {}",
            path.display(),
            stderr.trim()
        )));
    }

    Ok(())
}

#[cfg(target_os = "macos")]
fn verify_libraries(directory: &Path) -> Result<()> {
    for entry in directory.read_dir()? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            verify_libraries(&path)?;
        } else if path
            .extension()
            .is_some_and(|extension| extension == "dylib")
        {
            verify_codesign(&path)?;
        }
    }
    Ok(())
}

pub(crate) fn local_build_binary() -> Option<PathBuf> {
    std::env::var_os("PIE_LOCAL_BUILD")
        .map(|home| PathBuf::from(home).join("bin/proxy_inference_engine"))
        .filter(|path| path.is_file())
}

#[derive(Debug, PartialEq, Eq)]
pub enum UpgradeOutcome {
    LocalBuildOverride(PathBuf),
    UpToDate,
    Installed,
}

/// Engine binary fetcher.
///
/// Handles downloading, verifying, and atomically installing PIE binaries.
#[derive(Clone)]
pub struct EngineFetcher {
    client: Client,
    orchard_home: PathBuf,
    manifest_url: String,
}

impl EngineFetcher {
    /// Create a new fetcher with the default orchard home directory.
    pub fn new() -> Self {
        let orchard_home = std::env::home_dir()
            .unwrap_or_else(|| PathBuf::from("/tmp"))
            .join(".orchard");
        Self::with_home(orchard_home)
    }

    /// Create a fetcher with a custom orchard home directory.
    pub fn with_home(orchard_home: PathBuf) -> Self {
        let client = Client::builder()
            .timeout(Duration::from_secs(DOWNLOAD_TIMEOUT_SECS))
            .build()
            .unwrap_or_else(|_| Client::new());

        Self {
            client,
            orchard_home,
            manifest_url: MANIFEST_URL.into(),
        }
    }

    pub fn with_manifest_url(mut self, url: String) -> Self {
        self.manifest_url = url;
        self
    }

    fn active_install(&self) -> Option<(PathBuf, Option<String>)> {
        let bundled = std::env::current_exe()
            .ok()
            .and_then(|exe| bundled_root(&exe));
        [Some(self.orchard_home.clone()), bundled]
            .into_iter()
            .flatten()
            .filter_map(|root| {
                let binary = root
                    .join("bin/proxy_inference_engine")
                    .canonicalize()
                    .ok()?;
                if !binary.is_file() {
                    return None;
                }
                let version =
                    std::fs::read_to_string(binary.parent()?.parent()?.join("version.txt"))
                        .ok()
                        .or_else(|| std::fs::read_to_string(root.join("version.txt")).ok())
                        .map(|value| value.trim().to_owned());
                Some((binary, version))
            })
            .max_by_key(|(_, version)| version.as_deref().and_then(version_number))
    }

    /// Get the path to the engine binary, downloading or upgrading if needed.
    pub async fn get_engine_path(&self) -> Result<PathBuf> {
        if let Some(path) = local_build_binary() {
            return Ok(path);
        }
        if self.active_install().is_some() {
            if let Err(error) = self.check_if_due().await {
                tracing::warn!(%error, "Keeping installed PIE after update check failed");
            }
        } else {
            self.ensure_latest_stable().await?;
        }
        self.active_install()
            .map(|(binary, _)| binary)
            .ok_or_else(|| Error::StartupFailed("Installed PIE binary not found".into()))
    }

    pub async fn check_if_due(&self) -> Result<()> {
        if local_build_binary().is_some() {
            return Ok(());
        }
        if std::env::var("ORCHARD_SKIP_UPDATE_CHECK")
            .is_ok_and(|value| !value.is_empty() && value != "0")
        {
            return Ok(());
        }
        std::fs::create_dir_all(&self.orchard_home)?;
        let stamp = std::fs::File::options()
            .write(true)
            .create(true)
            .truncate(false)
            .open(self.orchard_home.join(".last_update_check"))?;
        match stamp.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => return Ok(()),
            Err(std::fs::TryLockError::Error(error)) => return Err(error.into()),
        }
        let metadata = stamp.metadata()?;
        let force = std::env::var("ORCHARD_FORCE_UPDATE_CHECK")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        if !force
            && metadata.len() != 0
            && metadata
                .modified()?
                .elapsed()
                .is_ok_and(|age| age < UPDATE_CHECK_COOLDOWN)
        {
            return Ok(());
        }
        stamp.set_len(1)?;
        stamp.set_modified(SystemTime::now())?;
        self.ensure_latest_stable().await.map(|_| ())
    }

    pub async fn ensure_latest_stable(&self) -> Result<UpgradeOutcome> {
        if let Some(path) = local_build_binary() {
            return Ok(UpgradeOutcome::LocalBuildOverride(path));
        }
        let manifest = self
            .fetch_manifest_with_timeout(
                DEFAULT_CHANNEL,
                Duration::from_secs(UPDATE_CHECK_TIMEOUT_SECS),
            )
            .await?;
        let latest = manifest["latest"]
            .as_str()
            .ok_or_else(|| Error::InvalidManifest("Missing stable version".into()))?;
        let number = version_number(latest)
            .ok_or_else(|| Error::InvalidManifest(format!("Invalid stable version: {latest}")))?;
        if self
            .get_installed_version()
            .as_deref()
            .and_then(version_number)
            .is_some_and(|active| active >= number)
        {
            return Ok(UpgradeOutcome::UpToDate);
        }
        self.download_from_manifest(&manifest, DEFAULT_CHANNEL, Some(latest), Some(number))
            .await
    }

    /// Download and install the engine binary.
    pub async fn download_engine(&self, channel: &str, version: Option<&str>) -> Result<()> {
        let manifest = self.fetch_manifest(channel).await?;
        self.download_from_manifest(&manifest, channel, version, None)
            .await
            .map(|_| ())
    }

    async fn download_from_manifest(
        &self,
        manifest: &serde_json::Value,
        channel: &str,
        version: Option<&str>,
        stable: Option<[u32; 4]>,
    ) -> Result<UpgradeOutcome> {
        let version = match version {
            Some(v) => v.to_string(),
            None => manifest
                .get("latest")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    Error::InvalidManifest(format!(
                        "No latest version defined for {} channel",
                        channel
                    ))
                })?
                .to_string(),
        };

        let versions = manifest
            .get("versions")
            .and_then(|v| v.as_object())
            .ok_or_else(|| Error::InvalidManifest("Missing versions in manifest".into()))?;

        let info = versions.get(&version).ok_or_else(|| {
            let available: Vec<_> = versions.keys().map(|k| k.as_str()).collect();
            Error::InvalidManifest(format!(
                "Version {} not found in {} channel. Available: {}",
                version,
                channel,
                available.join(", ")
            ))
        })?;

        let url = info.get("url").and_then(|v| v.as_str()).ok_or_else(|| {
            Error::InvalidManifest(format!("No download URL for version {}", version))
        })?;

        let expected_sha256 = info.get("sha256").and_then(|v| v.as_str()).ok_or_else(|| {
            Error::InvalidManifest(format!("Missing sha256 digest for version {}", version))
        })?;
        validate_sha256_hex(expected_sha256)?;

        tracing::info!("Downloading PIE version {}", version);
        let content = self.download_with_retry(url).await?;
        let digest = expected_sha256.to_owned();
        let fetcher = self.clone();
        tokio::task::spawn_blocking(move || fetcher.install(&content, &digest, &version, stable))
            .await
            .map_err(|error| Error::Extract(error.to_string()))?
    }

    /// Get the currently installed version.
    pub fn get_installed_version(&self) -> Option<String> {
        self.active_install()?.1
    }

    pub(super) fn installed_binary(&self) -> Option<PathBuf> {
        local_build_binary().or_else(|| self.active_install().map(|(binary, _)| binary))
    }

    async fn fetch_manifest(&self, channel: &str) -> Result<serde_json::Value> {
        self.fetch_manifest_with_timeout(channel, Duration::from_secs(REQUEST_TIMEOUT_SECS))
            .await
    }

    async fn fetch_manifest_with_timeout(
        &self,
        channel: &str,
        timeout: Duration,
    ) -> Result<serde_json::Value> {
        let installed = self
            .get_installed_version()
            .unwrap_or_else(|| "unknown".into());
        let response = self
            .client
            .get(&self.manifest_url)
            .query(&[
                ("channel", channel),
                ("os", std::env::consts::OS),
                ("arch", std::env::consts::ARCH),
                ("v", &installed),
            ])
            .timeout(timeout)
            .send()
            .await?;

        if !response.status().is_success() {
            return Err(Error::Network(format!(
                "Manifest fetch failed: HTTP {}",
                response.status()
            )));
        }

        let manifest: serde_json::Value = response.json().await?;
        Ok(manifest)
    }

    async fn download_with_retry(&self, url: &str) -> Result<Vec<u8>> {
        let mut last_error = None;

        for attempt in 0..MAX_RETRIES {
            if attempt > 0 {
                let delay = Duration::from_secs(1 << attempt);
                tracing::warn!("Download retry {} after {:?}", attempt + 1, delay);
                tokio::time::sleep(delay).await;
            }

            match self.download_once(url).await {
                Ok(content) => return Ok(content),
                Err(e) => {
                    tracing::warn!("Download attempt {} failed: {}", attempt + 1, e);
                    last_error = Some(e);
                }
            }
        }

        Err(last_error.unwrap_or_else(|| Error::Network("Download failed".into())))
    }

    async fn download_once(&self, url: &str) -> Result<Vec<u8>> {
        let response = self.client.get(url).send().await?;

        if !response.status().is_success() {
            return Err(Error::Network(format!(
                "Download failed: HTTP {}",
                response.status()
            )));
        }

        Ok(response.bytes().await?.to_vec())
    }

    /// Verify archive SHA-256, unpack into a sibling staging directory, verify macOS
    /// Developer ID codesign signatures on every executable/dylib, and atomically swap
    /// into `orchard_home` with full rollback on error.
    pub fn install_verified_archive(
        &self,
        content: &[u8],
        expected_sha256: &str,
        version: &str,
    ) -> Result<()> {
        self.install(content, expected_sha256, version, None)
            .map(|_| ())
    }

    fn install(
        &self,
        content: &[u8],
        expected_sha256: &str,
        version: &str,
        stable: Option<[u32; 4]>,
    ) -> Result<UpgradeOutcome> {
        verify_sha256_bytes(content, expected_sha256)?;
        if version_number(version).is_none()
            && !version.strip_prefix("vdev-").is_some_and(|id| {
                !id.is_empty()
                    && id
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
            })
        {
            return Err(Error::InvalidManifest(format!(
                "Invalid PIE version: {version}"
            )));
        }
        let staging_root = self.orchard_home.join("staging");
        std::fs::create_dir_all(&staging_root)?;
        let stage = tempfile::Builder::new()
            .prefix(&format!("pie-{version}-"))
            .tempdir_in(staging_root)?;
        let staging = stage.path();

        let decoder = GzDecoder::new(io::Cursor::new(content));
        let mut archive = Archive::new(decoder);

        for entry in archive
            .entries()
            .map_err(|e| Error::Extract(format!("Failed to read archive: {e}")))?
        {
            let mut entry =
                entry.map_err(|e| Error::Extract(format!("Failed to read archive entry: {e}")))?;
            let raw_path = entry
                .path()
                .map_err(|e| Error::Extract(format!("Invalid entry path: {e}")))?
                .into_owned();
            let rel_path = safe_relative_path(&raw_path)?;
            if rel_path.as_os_str().is_empty() {
                continue;
            }
            let dest = staging.join(&rel_path);
            if entry.header().entry_type().is_file() || entry.header().entry_type().is_dir() {
                if let Some(parent) = dest.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                entry.unpack(&dest).map_err(|e| {
                    Error::Extract(format!("Failed to unpack {}: {e}", rel_path.display()))
                })?;
            } else {
                return Err(Error::Extract(format!(
                    "Unsupported archive entry: {}",
                    rel_path.display()
                )));
            }
        }

        let staged_binary = staging.join("bin").join("proxy_inference_engine");
        if !staged_binary.is_file() {
            return Err(Error::Extract(
                "Archive does not contain bin/proxy_inference_engine".into(),
            ));
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&staged_binary)?.permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&staged_binary, perms)?;
        }

        #[cfg(target_os = "macos")]
        {
            verify_codesign(&staged_binary)?;
            verify_libraries(staging)?;
        }

        std::fs::write(staging.join("version.txt"), version)?;
        promote(&self.orchard_home, staging, version, stable)
    }
}

impl Default for EngineFetcher {
    fn default() -> Self {
        Self::new()
    }
}
