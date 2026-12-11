//! Inference engine process lifecycle management.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, UNIX_EPOCH};

use serde_json::json;

use crate::engine::fetch::{local_build_binary, EngineFetcher};
use crate::engine::multiprocess::{
    pid_executable_path, pid_is_alive, pid_is_engine, read_pid_file, reap_engine_process,
    stop_engine_process, write_pid_file,
};
use crate::error::{Error, Result};
use crate::ipc::endpoints::{ipc_root, management_url, response_url, EVENT_TOPIC_PREFIX};
use crate::ipc::socket::{Protocol, Socket, SocketError};

const DEFAULT_STARTUP_TIMEOUT_SECS: u64 = 60;
const LOCK_ACQUIRE_TIMEOUT: Duration = Duration::from_secs(5);
const LOCK_BACKOFF_INITIAL: Duration = Duration::from_millis(10);
const LOCK_BACKOFF_MAX: Duration = Duration::from_millis(250);

/// Remove a file, logging non-NotFound errors.
fn remove_if_exists(path: &std::path::Path) {
    if let Err(e) = std::fs::remove_file(path) {
        if e.kind() != std::io::ErrorKind::NotFound {
            tracing::warn!("Failed to remove {}: {}", path.display(), e);
        }
    }
}

fn lock_exclusive_with_timeout(lock_file: &std::fs::File) -> Result<()> {
    let deadline = Instant::now() + LOCK_ACQUIRE_TIMEOUT;
    let mut sleep = LOCK_BACKOFF_INITIAL;

    loop {
        match lock_file.try_lock() {
            Ok(()) => return Ok(()),
            Err(std::fs::TryLockError::WouldBlock) => {
                if Instant::now() >= deadline {
                    return Err(Error::LockFailed(format!(
                        "Timed out acquiring engine lock after {:?}",
                        LOCK_ACQUIRE_TIMEOUT
                    )));
                }
                std::thread::sleep(sleep);
                sleep = std::cmp::min(sleep * 2, LOCK_BACKOFF_MAX);
            }
            Err(std::fs::TryLockError::Error(e)) => return Err(Error::LockFailed(e.to_string())),
        }
    }
}

/// File paths used by the engine lifecycle manager.
#[derive(Debug, Clone)]
pub struct EnginePaths {
    pub cache_dir: PathBuf,
    pub pid_file: PathBuf,
    pub binary_file: PathBuf,
    pub lock_file: PathBuf,
    pub ready_file: PathBuf,
    pub engine_log_file: PathBuf,
    pub client_log_file: PathBuf,
}

impl EnginePaths {
    fn cleanup(&self) {
        remove_if_exists(&self.pid_file);
        remove_if_exists(&self.binary_file);
        remove_if_exists(&self.ready_file);
        remove_if_exists(&self.cache_dir.join("engine.refs"));
        let root = ipc_root();
        for name in [
            "pie_requests.ipc",
            "pie_responses.ipc",
            "pie_management.ipc",
        ] {
            remove_if_exists(&root.join(name));
        }
    }

    pub fn new() -> Result<Self> {
        let cache_dir = if let Ok(cache_root) = std::env::var("ORCHARD_CACHE_ROOT") {
            PathBuf::from(cache_root)
        } else {
            let home = std::env::home_dir()
                .ok_or_else(|| Error::Internal("Cannot determine cache directory".into()))?;
            crate::ipc::endpoints::platform_cache_dir(&home).join("com.theproxycompany")
        };

        Ok(Self {
            pid_file: cache_dir.join("engine.pid"),
            binary_file: cache_dir.join("engine.binary"),
            lock_file: cache_dir.join("engine.lock"),
            ready_file: cache_dir.join("engine.ready"),
            engine_log_file: cache_dir.join("engine.log"),
            client_log_file: cache_dir.join("client.log"),
            cache_dir,
        })
    }
}

fn binary_fingerprint(path: &Path) -> Result<String> {
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let meta = std::fs::metadata(&canonical)?;
    let modified_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Ok(format!(
        "{}\t{}\t{}",
        canonical.display(),
        meta.len(),
        modified_nanos
    ))
}

fn running_engine_is_stale(
    pid: u32,
    desired_path: &Path,
    desired_fp: &str,
    binary_file: &Path,
) -> bool {
    let desired_canonical =
        std::fs::canonicalize(desired_path).unwrap_or_else(|_| desired_path.to_path_buf());
    let running_exe = pid_executable_path(pid);
    let path_known = running_exe.is_some();
    if let Some(running_exe) = running_exe {
        let running_canonical = std::fs::canonicalize(&running_exe).unwrap_or(running_exe);
        if running_canonical != desired_canonical {
            return true;
        }
    }
    match std::fs::read_to_string(binary_file) {
        Ok(recorded) => recorded.trim() != desired_fp,
        Err(_) => !path_known,
    }
}

/// Global context shared across all InferenceEngine instances in a process.
struct GlobalContext {
    ref_count: AtomicU32,
    active_work: AtomicUsize,
    idle: tokio::sync::Notify,
    pid_file: Mutex<Option<PathBuf>>,
}

static GLOBAL_CONTEXT: GlobalContext = GlobalContext {
    ref_count: AtomicU32::new(0),
    active_work: AtomicUsize::new(0),
    idle: tokio::sync::Notify::const_new(),
    pid_file: Mutex::new(None),
};

pub(crate) struct ActiveWorkGuard;

impl ActiveWorkGuard {
    pub(crate) fn acquire() -> Result<Self> {
        let work = &GLOBAL_CONTEXT.active_work;
        let mut count = work.load(Ordering::Acquire);
        loop {
            let next = count.checked_add(1).ok_or(Error::EngineDead)?;
            match work.compare_exchange_weak(count, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Ok(Self),
                Err(current) => count = current,
            }
        }
    }
}

impl Drop for ActiveWorkGuard {
    fn drop(&mut self) {
        if GLOBAL_CONTEXT.active_work.fetch_sub(1, Ordering::AcqRel) == 1 {
            GLOBAL_CONTEXT.idle.notify_waiters();
        }
    }
}

struct IdleDaemon;

impl IdleDaemon {
    fn claim() -> Option<Self> {
        GLOBAL_CONTEXT
            .active_work
            .compare_exchange(0, usize::MAX, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| Self)
    }

    async fn wait() {
        let _ = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                let idle = GLOBAL_CONTEXT.idle.notified();
                tokio::pin!(idle);
                idle.as_mut().enable();
                if GLOBAL_CONTEXT.active_work.load(Ordering::Acquire) == 0 {
                    return;
                }
                idle.await;
            }
        })
        .await;
    }
}

impl Drop for IdleDaemon {
    fn drop(&mut self) {
        GLOBAL_CONTEXT.active_work.store(0, Ordering::Release);
        GLOBAL_CONTEXT.idle.notify_waiters();
    }
}

pub(crate) fn current_engine_pid_file() -> Option<PathBuf> {
    GLOBAL_CONTEXT
        .pid_file
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

fn admission_during_shutdown(error: &Error, pid: Option<u32>) -> bool {
    matches!(error, Error::Other(message) if message.contains("Engine is shutting down; cannot register new clients."))
        || pid.is_some_and(|pid| !pid_is_alive(pid) || !pid_is_engine(pid))
}

fn set_current_engine_pid_file(pid_file: Option<PathBuf>) {
    *GLOBAL_CONTEXT
        .pid_file
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = pid_file;
}

/// Manages the PIE (Proxy Inference Engine) process lifecycle.
///
/// Handles:
/// - Binary fetching if not installed
/// - Process spawning with proper daemonization
/// - Per-process lease tracking for orchard-rs clients
/// - Registration with PIE's management plane
pub struct InferenceEngine {
    paths: EnginePaths,
    fetcher: EngineFetcher,
    startup_timeout: Duration,
    lease_active: bool,
    closed: bool,
}

impl InferenceEngine {
    /// Create a new InferenceEngine and connect to (or spawn) the engine process.
    pub async fn new() -> Result<Self> {
        Self::with_options(EnginePaths::new()?, None).await
    }

    pub fn daemon_needs_refresh() -> Result<bool> {
        Self::stale(&EnginePaths::new()?)
    }

    fn stale(paths: &EnginePaths) -> Result<bool> {
        if local_build_binary().is_some() {
            return Ok(false);
        }
        let Some(pid) = read_pid_file(&paths.pid_file).filter(|pid| pid_is_engine(*pid)) else {
            return Ok(false);
        };
        let Some(binary) = EngineFetcher::new().installed_binary() else {
            return Ok(false);
        };
        Ok(running_engine_is_stale(
            pid,
            &binary,
            &binary_fingerprint(&binary)?,
            &paths.binary_file,
        ))
    }

    pub async fn ensure_current_daemon() -> Result<Option<Self>> {
        let paths = EnginePaths::new()?;
        if !Self::stale(&paths)? {
            return Ok(None);
        }
        let mut engine = Self::unconnected(paths, None);
        Ok(engine.acquire_lease(true).await?.then_some(engine))
    }

    /// Create with custom options.
    pub async fn with_options(
        paths: EnginePaths,
        startup_timeout: Option<Duration>,
    ) -> Result<Self> {
        let mut engine = Self::unconnected(paths, startup_timeout);
        engine.acquire_lease(false).await?;
        Ok(engine)
    }

    fn unconnected(paths: EnginePaths, startup_timeout: Option<Duration>) -> Self {
        let fetcher = EngineFetcher::new();
        let startup_timeout =
            startup_timeout.unwrap_or(Duration::from_secs(DEFAULT_STARTUP_TIMEOUT_SECS));

        Self {
            paths,
            fetcher,
            startup_timeout,
            lease_active: false,
            closed: false,
        }
    }

    /// Close this engine instance.
    ///
    /// Releases this process's orchard-rs lease and best-effort deregisters
    /// the client with PIE. Normal disconnect never sends signals to PIE.
    pub fn close(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }

        // Reference changes and PID registration share the startup lock.
        let lock_file = std::fs::File::create(&self.paths.lock_file)?;
        lock_exclusive_with_timeout(&lock_file)?;

        let should_release = if self.lease_active {
            let prev = GLOBAL_CONTEXT.ref_count.fetch_sub(1, Ordering::SeqCst);
            prev == 1 // Was the last reference
        } else {
            false
        };

        if !self.lease_active || !should_release {
            self.closed = true;
            self.lease_active = false;
            return Ok(());
        }

        let engine_pid = read_pid_file(&self.paths.pid_file);
        let engine_running = engine_pid.map(pid_is_alive).unwrap_or(false);

        if engine_running {
            if let Err(e) =
                self.send_client_lifecycle_command("client_deregister", Duration::from_secs(5))
            {
                tracing::warn!(
                    "Failed to deregister orchard-rs client PID {} from PIE: {}",
                    std::process::id(),
                    e
                );
            }
        } else {
            remove_if_exists(&self.paths.pid_file);
            remove_if_exists(&self.paths.ready_file);
            remove_if_exists(&self.paths.cache_dir.join("engine.refs"));
        }

        self.lease_active = false;
        self.closed = true;
        set_current_engine_pid_file(None);
        drop(lock_file);

        Ok(())
    }

    /// Force shutdown the engine regardless of reference count.
    pub fn shutdown(timeout: Duration) -> Result<()> {
        let paths = EnginePaths::new()?;

        let lock_file = std::fs::File::create(&paths.lock_file)?;
        lock_exclusive_with_timeout(&lock_file)?;

        let pid = match read_pid_file(&paths.pid_file) {
            Some(p) if pid_is_alive(p) => p,
            _ => {
                tracing::info!("Engine is not running. Cleaning up stale files.");
                paths.cleanup();
                set_current_engine_pid_file(None);
                return Ok(());
            }
        };

        if !pid_is_engine(pid) {
            tracing::warn!(
                "PID {} does not belong to proxy_inference_engine; cleaning stale files.",
                pid
            );
            paths.cleanup();
            set_current_engine_pid_file(None);
            return Ok(());
        }
        tracing::info!("Sending shutdown signal to engine process {}", pid);

        if stop_engine_process(pid, timeout) {
            paths.cleanup();
            reap_engine_process(pid);
            set_current_engine_pid_file(None);
            tracing::info!("Engine process {} terminated gracefully", pid);
            Ok(())
        } else {
            Err(Error::ShutdownFailed(format!(
                "Failed to stop engine process {}",
                pid
            )))
        }
    }

    async fn acquire_lease(&mut self, refresh_only: bool) -> Result<bool> {
        // Ensure cache directory exists
        std::fs::create_dir_all(&self.paths.cache_dir)?;
        self.fetcher.get_engine_path().await?;
        if Self::stale(&self.paths)? {
            IdleDaemon::wait().await;
            if refresh_only && GLOBAL_CONTEXT.active_work.load(Ordering::Acquire) != 0 {
                return Ok(false);
            }
        }

        // Acquire file lock
        let lock_file = std::fs::File::create(&self.paths.lock_file)?;
        lock_exclusive_with_timeout(&lock_file)?;

        let desired_path = self
            .fetcher
            .installed_binary()
            .ok_or_else(|| Error::StartupFailed("PIE binary disappeared".into()))?
            .canonicalize()?;
        let desired_fp = binary_fingerprint(&desired_path)?;

        let deadline = Instant::now() + self.startup_timeout;
        let mut rollover = None;
        loop {
            let mut engine_pid = read_pid_file(&self.paths.pid_file);
            let mut engine_running = engine_pid
                .map(|pid| pid_is_alive(pid) && pid_is_engine(pid))
                .unwrap_or(false);
            let mut launched_engine = false;

            if engine_running && local_build_binary().is_none() {
                if let Some(pid) = engine_pid {
                    if running_engine_is_stale(
                        pid,
                        &desired_path,
                        &desired_fp,
                        &self.paths.binary_file,
                    ) {
                        if GLOBAL_CONTEXT.ref_count.load(Ordering::Acquire) <= 1 {
                            if let Some(idle) = IdleDaemon::claim() {
                                if self.retire_if_last_client(pid)? {
                                    rollover = Some(idle);
                                    engine_pid = None;
                                    engine_running = false;
                                }
                            }
                        }
                    }
                }
            }

            if refresh_only && rollover.is_none() {
                return Ok(false);
            }
            if !engine_running {
                tracing::debug!("Inference engine not running. Launching new instance.");
                self.paths.cleanup();
                let pid = self.launch_engine(&desired_path, &desired_fp)?;
                if let Err(error) = self.wait_for_engine_ready(pid).await {
                    self.stop_engine_locked(pid)?;
                    return Err(error);
                }
                launched_engine = true;
            }

            match self.send_client_lifecycle_command("client_register", Duration::from_secs(5)) {
                Ok(_) => break,
                Err(error) if !launched_engine && admission_during_shutdown(&error, engine_pid) => {
                    // The previous last client can commit PIE's idle shutdown
                    // before this process acquires the lifecycle lock. Never
                    // signal that engine: wait for its own exit, then restart.
                    tracing::debug!("Waiting for retiring PIE before client admission: {error}");
                    while engine_pid.is_some_and(|pid| pid_is_alive(pid) && pid_is_engine(pid)) {
                        if Instant::now() >= deadline {
                            return Err(Error::StartupFailed(format!(
                                "PIE did not finish shutdown before the startup deadline: {error}"
                            )));
                        }
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                    if Instant::now() >= deadline {
                        return Err(error);
                    }
                }
                Err(error) => {
                    if launched_engine {
                        if let Some(pid) = read_pid_file(&self.paths.pid_file) {
                            if let Err(stop_error) = self.stop_engine_locked(pid) {
                                tracing::warn!("Failed to clean up newly launched engine {pid} after register failure: {stop_error}");
                            }
                        }
                    }
                    return Err(error);
                }
            }
        }

        // Update global context
        GLOBAL_CONTEXT.ref_count.fetch_add(1, Ordering::SeqCst);
        set_current_engine_pid_file(Some(self.paths.pid_file.clone()));

        drop(lock_file);

        self.lease_active = true;
        Ok(true)
    }

    fn retire_if_last_client(&mut self, pid: u32) -> Result<bool> {
        let timeout = Duration::from_secs(5);
        let response = self.send_client_lifecycle_command("client_deregister", timeout);
        if let Ok(reply) = &response {
            if reply["message"]
                .as_str()
                .is_some_and(|message| message.ends_with("(0 active clients remain)."))
            {
                if crate::engine::multiprocess::wait_for_exit(pid, Duration::from_secs(15)) {
                    reap_engine_process(pid);
                } else {
                    self.stop_engine_locked(pid)?;
                }
                return Ok(true);
            }
        }
        if GLOBAL_CONTEXT.ref_count.load(Ordering::Acquire) > 0 {
            self.send_client_lifecycle_command("client_register", timeout)?;
        }
        response.map(|_| false)
    }

    fn send_client_lifecycle_command(
        &self,
        command_type: &str,
        timeout: Duration,
    ) -> Result<serde_json::Value> {
        let socket = Socket::new(Protocol::Req0)?;
        socket.set_receive_timeout(timeout)?;
        socket.set_send_timeout(timeout)?;
        socket.dial(&management_url())?;

        let payload = json!({
            "type": command_type,
            "client_pid": std::process::id(),
        });
        let data = serde_json::to_vec(&payload)?;
        socket.send(&data)?;

        let response = socket.receive()?;
        let json: serde_json::Value = serde_json::from_slice(&response)?;
        let status = json.get("status").and_then(|value| value.as_str());
        if matches!(status, Some("ok") | Some("accepted")) {
            return Ok(json);
        }

        let message = json
            .get("message")
            .and_then(|value| value.as_str())
            .unwrap_or("unknown error");
        Err(Error::Other(format!(
            "Engine rejected {} for PID {}: {}",
            command_type,
            std::process::id(),
            message
        )))
    }

    fn launch_engine(&self, engine_path: &Path, fingerprint: &str) -> Result<u32> {
        tracing::info!("Launching PIE from {:?}", engine_path);

        // Open log file for engine output
        let log_file = std::fs::File::create(&self.paths.engine_log_file)?;

        let mut child = Command::new(engine_path)
            .stdout(Stdio::from(log_file.try_clone()?))
            .stderr(Stdio::from(log_file))
            .spawn()
            .map_err(|e| Error::StartupFailed(format!("Failed to spawn engine: {}", e)))?;

        let pid = child.id();
        let track = || -> std::io::Result<()> {
            std::fs::write(&self.paths.binary_file, format!("{fingerprint}\n"))?;
            std::thread::Builder::new()
                .name("pie-reaper".into())
                .spawn(move || reap_engine_process(pid))?;
            Ok(())
        };
        if let Err(error) = track() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(error.into());
        }
        Ok(pid)
    }

    async fn wait_for_engine_ready(&self, launched_pid: u32) -> Result<()> {
        tracing::info!("Waiting for telemetry heartbeat from engine...");

        // Subscribe to telemetry topic via NNG
        let telemetry_topic = [EVENT_TOPIC_PREFIX, b"telemetry"].concat();
        let response_url = response_url();

        let socket = Socket::new(Protocol::Sub0)
            .map_err(|e| Error::StartupFailed(format!("Failed to create Sub0 socket: {}", e)))?;

        socket
            .subscribe(&telemetry_topic)
            .map_err(|e| Error::StartupFailed(format!("Failed to subscribe: {}", e)))?;

        socket
            .set_receive_timeout(Duration::from_millis(250))
            .map_err(|e| Error::StartupFailed(format!("Failed to set timeout: {}", e)))?;

        // Non-blocking dial - nng will reconnect automatically in background
        socket
            .dial_async(&response_url)
            .map_err(|e| Error::StartupFailed(format!("Failed to dial {}: {}", response_url, e)))?;

        let deadline = Instant::now() + self.startup_timeout;

        while Instant::now() < deadline {
            // Check if launched process died
            if !pid_is_alive(launched_pid) {
                return Err(Error::StartupFailed(
                    "Engine process exited before signaling readiness; check the engine log".into(),
                ));
            }

            // Try to receive a message
            let msg = match socket.receive() {
                Ok(msg) => msg,
                Err(SocketError::TIMED_OUT) => continue,
                Err(e) => {
                    tracing::debug!("Error receiving telemetry: {}", e);
                    continue;
                }
            };

            // Parse message: topic\x00json_body
            let bytes = msg.as_slice();
            let parts: Vec<&[u8]> = bytes.splitn(2, |&b| b == 0).collect();
            if parts.len() < 2 {
                tracing::warn!("Discarding malformed event message while waiting for telemetry");
                continue;
            }

            let (topic_part, json_body) = (parts[0], parts[1]);
            if topic_part != telemetry_topic.as_slice() {
                tracing::debug!(
                    "Ignoring unexpected startup topic '{}'",
                    String::from_utf8_lossy(topic_part)
                );
                continue;
            }

            // Parse JSON payload
            let payload: serde_json::Value = match serde_json::from_slice(json_body) {
                Ok(v) => v,
                Err(e) => {
                    tracing::warn!("Discarding malformed telemetry payload: {}", e);
                    continue;
                }
            };

            // Extract health.pid
            let engine_pid = payload
                .get("health")
                .and_then(|h| h.get("pid"))
                .and_then(|p| p.as_u64())
                .map(|p| p as u32);

            match engine_pid {
                Some(pid) if pid == launched_pid => {
                    write_pid_file(&self.paths.pid_file, pid)?;
                    tracing::info!("Received telemetry heartbeat. Engine PID {} recorded.", pid);
                    return Ok(());
                }
                _ => {
                    tracing::warn!(
                        "Telemetry payload missing valid PID; waiting for next heartbeat"
                    );
                    continue;
                }
            }
        }

        Err(Error::StartupFailed(format!(
            "Timed out after {:?}s waiting for telemetry heartbeat from engine",
            self.startup_timeout.as_secs()
        )))
    }

    fn stop_engine_locked(&mut self, pid: u32) -> Result<()> {
        if !pid_is_alive(pid) {
            reap_engine_process(pid);
            tracing::debug!("Engine PID {} already exited", pid);
            self.paths.cleanup();
            return Ok(());
        }

        if !pid_is_engine(pid) {
            tracing::warn!(
                "PID {} does not belong to proxy_inference_engine; cleaning stale files.",
                pid
            );
            self.paths.cleanup();
            return Ok(());
        }

        if !stop_engine_process(pid, Duration::from_secs(15)) {
            return Err(Error::ShutdownFailed(format!(
                "Failed to stop engine PID {}",
                pid
            )));
        }

        reap_engine_process(pid);
        self.paths.cleanup();

        tracing::info!("Engine PID {} stopped", pid);
        Ok(())
    }
}

impl Drop for InferenceEngine {
    fn drop(&mut self) {
        if self.lease_active && !self.closed {
            if let Err(e) = self.close() {
                tracing::error!("Failed to close InferenceEngine: {}", e);
            }
        }
    }
}
