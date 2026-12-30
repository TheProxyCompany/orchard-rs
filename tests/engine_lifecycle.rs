//! Real PIE lease handoff while a close waits for the lifecycle lock.

use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use orchard::engine::lifecycle::EnginePaths;
use orchard::engine::multiprocess::{pid_is_alive, read_pid_file, wait_for_exit};
use orchard::{Client, InferenceEngine, ModelRegistry};

#[test]
fn concurrent_close_preserves_the_new_instance_lease() {
    let namespace = tempfile::Builder::new().prefix("orl-").tempdir().unwrap();
    std::env::set_var("ORCHARD_CACHE_ROOT", namespace.path());
    std::env::set_var("ORCHARD_IPC_ROOT", namespace.path().join("ipc"));
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let mut engine = runtime.block_on(InferenceEngine::new()).unwrap();
    let paths = EnginePaths::new().unwrap();
    let pid = read_pid_file(&paths.pid_file).unwrap();

    let lock = std::fs::File::create(&paths.lock_file).unwrap();
    lock.lock().unwrap();
    let (started, entered) = mpsc::channel();
    let (finished, done) = mpsc::channel();
    let closing = std::thread::spawn(move || {
        started.send(()).unwrap();
        let result = engine.close();
        finished.send(()).unwrap();
        result
    });
    entered.recv_timeout(Duration::from_secs(2)).unwrap();
    // Release during the blocked close's backoff so the new constructor can
    // acquire the real lock first. Neither registration nor IPC is mocked.
    std::thread::sleep(Duration::from_millis(200));
    assert!(done.try_recv().is_err());
    drop(lock);
    let mut replacement = runtime.block_on(InferenceEngine::new()).unwrap();
    let constructed_before_close = done.try_recv().is_err();
    closing.join().unwrap().unwrap();

    let result = runtime.block_on(async {
        assert!(
            constructed_before_close,
            "The constructor did not overtake the waiting close"
        );
        let registry = Arc::new(ModelRegistry::new().unwrap());
        let client = Client::connect(Arc::clone(&registry)).await?;
        let concurrent_clients =
            futures::future::try_join_all((0..4).map(|_| Client::connect(Arc::clone(&registry))))
                .await?;
        if let Some(model) = std::env::var_os("HOME")
            .map(std::path::PathBuf::from)
            .and_then(|home| {
                std::fs::read_dir(
                    home.join(".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots"),
                )
                .ok()
            })
            .and_then(|mut entries| entries.find_map(|entry| entry.ok().map(|e| e.path())))
            .filter(|path| path.join("config.json").is_file())
            .map(|path| path.to_string_lossy().into_owned())
        {
            futures::future::try_join_all(
                std::iter::once(&client)
                    .chain(concurrent_clients.iter())
                    .map(|_| registry.ensure_loaded(&model)),
            )
            .await?;
            assert!(registry.get_if_ready(&model).await.is_some());
            let late_client = Client::connect(Arc::clone(&registry)).await?;
            assert!(registry.get_if_ready(&model).await.is_some());
            drop(late_client);
        }
        drop(concurrent_clients);
        let deadline = Instant::now() + Duration::from_secs(1);
        let mut replies = 0;
        while Instant::now() < deadline {
            client.cancel_request(999999).await?;
            assert_eq!(read_pid_file(&paths.pid_file), Some(pid));
            assert!(pid_is_alive(pid));
            replies += 1;
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        Ok::<_, orchard::Error>(replies)
    });
    replacement.close().unwrap();
    let exited = wait_for_exit(pid, Duration::from_secs(10));
    if !exited {
        InferenceEngine::shutdown(Duration::from_secs(10)).unwrap();
    }
    assert!(exited, "The final lease did not release the engine");
    let replies = result.expect("The new instance lost its live PIE lease");
    println!(
        "{}",
        serde_json::json!({"passed": true, "pid": pid, "live_replies_after_close": replies, "graceful_final_exit": true})
    );
}

fn build_tar_gz(entries: &[(&str, &[u8])]) -> (Vec<u8>, String) {
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use sha2::{Digest, Sha256};

    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    {
        let mut tar = tar::Builder::new(&mut encoder);
        for (path, bytes) in entries {
            let mut header = tar::Header::new_gnu();
            header.set_size(bytes.len() as u64);
            header.set_mode(0o755);
            header.set_cksum();
            tar.append_data(&mut header, *path, *bytes)
                .expect("append tar entry");
        }
        tar.finish().expect("finish tar");
    }
    let gz = encoder.finish().expect("finish gzip");
    let digest: String = Sha256::digest(&gz)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    (gz, digest)
}

#[test]
fn atomic_install_rejects_bad_hash_and_unsigned_binary_without_clobbering_live_install() {
    let dir = tempfile::Builder::new().prefix("orf-").tempdir().unwrap();
    let home = dir.path().to_path_buf();
    std::fs::create_dir_all(home.join("bin")).unwrap();
    let live_bin = home.join("bin/proxy_inference_engine");
    std::fs::write(&live_bin, b"existing-working-pie").unwrap();
    std::fs::write(home.join("version.txt"), "v2026.11.0").unwrap();

    let fetcher = orchard::engine::EngineFetcher::with_home(home);
    let (archive, valid_sha) =
        build_tar_gz(&[("bin/proxy_inference_engine", b"#!/bin/sh\necho bad\n")]);

    let bad_sha = "0".repeat(64);
    let err = fetcher
        .install_verified_archive(&archive, &bad_sha, "v2026.12.9")
        .expect_err("bad sha256 must fail");
    assert!(
        matches!(err, orchard::Error::Integrity { .. }),
        "got {err:?}"
    );

    let err = fetcher
        .install_verified_archive(&archive, "", "v2026.12.9")
        .expect_err("empty sha256 must fail");
    assert!(
        matches!(err, orchard::Error::InvalidManifest(_)),
        "got {err:?}"
    );

    #[cfg(target_os = "macos")]
    {
        let err = fetcher
            .install_verified_archive(&archive, &valid_sha, "v2026.12.9")
            .expect_err("unsigned binary must fail codesign verification");
        assert!(matches!(err, orchard::Error::Extract(_)), "got {err:?}");
    }

    assert_eq!(std::fs::read(&live_bin).unwrap(), b"existing-working-pie");
    assert_eq!(
        fetcher.get_installed_version().as_deref(),
        Some("v2026.11.0")
    );
}
