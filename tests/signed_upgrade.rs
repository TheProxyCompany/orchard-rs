#![cfg(target_os = "macos")]

use std::{
    fs,
    io::{Read, Write},
    net::TcpListener,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use orchard::{
    engine::{EngineFetcher, UpgradeOutcome},
    multiprocess::{pid_executable_path, read_pid_file},
    ChatResult, Client, EnginePaths, InferenceEngine, ModelRegistry, SamplingParams,
};
use serde_json::json;
use sha2::{Digest, Sha256};

#[cfg(all(feature = "diarization", feature = "duplex"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires signed ORCHARD_TEST_{OLD,NEW}_ARCHIVE and local ORCHARD_TEST_{DIARIZATION,DUPLEX}_MODEL"]
async fn retained_audio_handles_allow_rollover_only_after_terminal_close() {
    use orchard::{
        diarization::{DiarizationEvent, DiarizationOptions},
        duplex::{DuplexEvent, DuplexOptions},
    };

    let Ok(kind) = std::env::var("ORCHARD_TEST_AUDIO_CHILD") else {
        for kind in ["diarization", "duplex"] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "retained_audio_handles_allow_rollover_only_after_terminal_close",
                    "--ignored",
                    "--nocapture",
                ])
                .env("ORCHARD_TEST_AUDIO_CHILD", kind)
                .status()
                .unwrap();
            assert!(status.success(), "{kind}: {status}");
        }
        return;
    };
    let directory = tempfile::Builder::new()
        .prefix("pie-audio-")
        .tempdir()
        .unwrap();
    let root = directory.path();
    std::env::set_var("HOME", root);
    std::env::set_var("ORCHARD_CACHE_ROOT", root.join("cache"));
    std::env::set_var("ORCHARD_IPC_ROOT", root.join("ipc"));
    std::env::set_var("ORCHARD_SKIP_UPDATE_CHECK", "1");
    std::env::remove_var("PIE_LOCAL_BUILD");
    let fetcher = EngineFetcher::new();
    let install = |var, version| {
        let bytes = fs::read(std::env::var_os(var).unwrap()).unwrap();
        fetcher
            .install_verified_archive(&bytes, &format!("{:x}", Sha256::digest(&bytes)), version)
            .unwrap();
    };
    install("ORCHARD_TEST_OLD_ARCHIVE", "v2026.11.1");
    let _original = InferenceEngine::new().await.unwrap();
    let paths = EnginePaths::new().unwrap();
    let old_pid = read_pid_file(&paths.pid_file).unwrap();
    let client = Client::connect(Arc::new(ModelRegistry::new().unwrap()))
        .await
        .unwrap();
    let while_open = async {
        install("ORCHARD_TEST_NEW_ARCHIVE", "v2026.12.1");
        assert!(InferenceEngine::daemon_needs_refresh().unwrap());
        assert!(InferenceEngine::ensure_current_daemon()
            .await
            .unwrap()
            .is_none());
        assert_eq!(read_pid_file(&paths.pid_file), Some(old_pid));
        assert!(orchard::multiprocess::pid_is_alive(old_pid));
        eprintln!("{kind} open: replacement deferred, PID {old_pid} alive");
    };
    let while_retained = async {
        let _replacement = InferenceEngine::ensure_current_daemon()
            .await
            .unwrap()
            .expect("closed handle still blocks rollover");
        let new_pid = read_pid_file(&paths.pid_file).unwrap();
        assert_ne!(old_pid, new_pid);
        assert_eq!(unsafe { libc::kill(old_pid as i32, 0) }, -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ESRCH)
        );
        assert_eq!(
            pid_executable_path(new_pid),
            Some(
                fetcher
                    .get_engine_path()
                    .await
                    .unwrap()
                    .canonicalize()
                    .unwrap()
            )
        );
        eprintln!(
            "{kind} closed, handle retained: PID {old_pid} reaped, replacement PID {new_pid}"
        );
    };
    let deadline = Duration::from_secs(15);
    match kind.as_str() {
        "diarization" => {
            let model = std::env::var("ORCHARD_TEST_DIARIZATION_MODEL").unwrap();
            let options = DiarizationOptions::default();
            let silence = vec![0.0; options.frame_samples()];
            let mut session = client.diarization(&model, options).await.unwrap();
            let control = session.control();
            control.push_audio(0, silence.clone()).unwrap();
            while_open.await;
            for sequence in 1..8 {
                control.push_audio(sequence, silence.clone()).unwrap();
            }
            control.finish().await.unwrap();
            let mut frames = 0;
            loop {
                match tokio::time::timeout(deadline, session.next_event())
                    .await
                    .unwrap()
                    .unwrap()
                {
                    DiarizationEvent::Update { probabilities, .. } => frames += probabilities.len(),
                    DiarizationEvent::Closed { .. } => break,
                    DiarizationEvent::Error { message } => panic!("{message}"),
                    _ => {}
                }
            }
            assert!(frames > 0);
            session.shutdown().await.unwrap();
            eprintln!("diarization: {frames} output frames, shutdown acknowledged");
            while_retained.await;
            drop(session);
        }
        "duplex" => {
            let model = std::env::var("ORCHARD_TEST_DUPLEX_MODEL").unwrap();
            let mut session = client
                .duplex(&model, DuplexOptions::default())
                .await
                .unwrap();
            while_open.await;
            session.control().close().unwrap();
            loop {
                match tokio::time::timeout(deadline, session.next_event())
                    .await
                    .unwrap()
                    .unwrap()
                {
                    DuplexEvent::Closed => break,
                    DuplexEvent::Error { message } => panic!("{message}"),
                    _ => {}
                }
            }
            while_retained.await;
            drop(session);
        }
        _ => unreachable!(),
    }
}

async fn generate(client: &Client, model: &str, refresh: bool) -> Option<InferenceEngine> {
    let prompt = [
        ("role".into(), json!("user")),
        (
            "content".into(),
            json!("Count upwards from 1 through 200, in order, without skipping numbers."),
        ),
    ]
    .into();
    let params = SamplingParams {
        max_tokens: 128,
        temperature: 0.0,
        reasoning: Some(false),
        ..Default::default()
    };
    let ChatResult::Stream(mut stream) = tokio::time::timeout(
        Duration::from_secs(60),
        client.achat(model, vec![prompt], params, true),
    )
    .await
    .unwrap()
    .unwrap() else {
        panic!("expected streaming reply")
    };
    let mut tokens = 0;
    let mut replacement = None;
    loop {
        let delta = tokio::time::timeout(Duration::from_secs(10), stream.recv())
            .await
            .unwrap()
            .expect("stream closed before final event");
        assert_eq!(delta.error, None);
        tokens += delta.tokens.len();
        if delta.is_final_delta {
            assert_eq!(tokens, 128);
            assert_eq!(delta.finish_reason.as_deref(), Some("length"));
            eprintln!(
                "refresh={refresh} tokens={tokens} final=true finish_reason={:?}",
                delta.finish_reason
            );
            break;
        }
        if refresh && tokens != 0 && replacement.is_none() {
            assert_eq!(tokens, 1);
            replacement = InferenceEngine::ensure_current_daemon().await.unwrap();
            assert!(replacement.is_some());
        }
    }
    replacement
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires ORCHARD_TEST_OLD_ARCHIVE, ORCHARD_TEST_NEW_ARCHIVE and ORCHARD_TEST_MODEL (a local chat checkpoint)"]
async fn signed_release_replaces_a_running_legacy_install() {
    if std::env::var_os("ORCHARD_TEST_PEER").is_some() {
        let _engine = InferenceEngine::new().await.unwrap();
        fs::write("registered", "").unwrap();
        let mut release = [0; 1];
        std::io::stdin().read_exact(&mut release).unwrap();
        return;
    }
    let directory = tempfile::Builder::new().prefix("pie-").tempdir().unwrap();
    let root = directory.path();
    let home = root.join(".orchard");
    let old = fs::read(std::env::var_os("ORCHARD_TEST_OLD_ARCHIVE").unwrap()).unwrap();
    let new = fs::read(std::env::var_os("ORCHARD_TEST_NEW_ARCHIVE").unwrap()).unwrap();
    let old_version = "v2026.11.1";
    let new_version = "v2026.12.1";
    let seed = EngineFetcher::with_home(root.join("seed"));
    seed.install_verified_archive(&old, &format!("{:x}", Sha256::digest(&old)), old_version)
        .unwrap();
    fs::rename(root.join("seed/versions").join(old_version), &home).unwrap();
    std::env::set_var("HOME", root);
    std::env::set_var("ORCHARD_CACHE_ROOT", root.join("cache"));
    std::env::set_var("ORCHARD_IPC_ROOT", root.join("ipc"));
    std::env::set_var("ORCHARD_SKIP_UPDATE_CHECK", "1");

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let manifest = root.join("manifest.json");
    let archive = root.join("release.tar.gz");
    let requests = Arc::new(AtomicUsize::new(0));
    let counter = requests.clone();
    let manifest_path = manifest.clone();
    let archive_path = archive.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut request = [0; 2048];
            let count = stream.read(&mut request).unwrap();
            let request = std::str::from_utf8(&request[..count]).unwrap();
            let mut file =
                fs::File::open(if request.starts_with("GET /manifest?channel=stable&") {
                    &manifest_path
                } else {
                    assert!(request.starts_with("GET /release HTTP/"), "{request}");
                    &archive_path
                })
                .unwrap();
            counter.fetch_add(1, Ordering::SeqCst);
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                file.metadata().unwrap().len()
            )
            .unwrap();
            std::io::copy(&mut file, &mut stream).unwrap();
        }
    });
    let publish = |version: &str, hash: &str| {
        fs::write(&manifest, json!({"latest":version,"versions":{version:{"url":format!("{base}/release"), "sha256":hash}}}).to_string()).unwrap();
    };
    let fetcher =
        EngineFetcher::with_home(home.clone()).with_manifest_url(format!("{base}/manifest"));
    let binary = home.join("bin/proxy_inference_engine");
    std::env::set_var("PIE_LOCAL_BUILD", &home);
    assert_eq!(
        fetcher.ensure_latest_stable().await.unwrap(),
        UpgradeOutcome::LocalBuildOverride(binary.clone())
    );
    assert_eq!(fetcher.get_engine_path().await.unwrap(), binary);
    assert_eq!(requests.load(Ordering::SeqCst), 0);
    std::env::remove_var("PIE_LOCAL_BUILD");
    let first = InferenceEngine::new().await.unwrap();
    let paths = EnginePaths::new().unwrap();
    let first_pid = read_pid_file(&paths.pid_file).unwrap();
    let model = std::env::var("ORCHARD_TEST_MODEL").unwrap();
    let registry = Arc::new(ModelRegistry::new().unwrap());
    let client = Client::connect(registry.clone()).await.unwrap();
    let concurrent_clients =
        futures::future::try_join_all((0..4).map(|_| Client::connect(Arc::clone(&registry))))
            .await
            .unwrap();
    futures::future::try_join_all(
        std::iter::once(&client)
            .chain(concurrent_clients.iter())
            .map(|_| registry.ensure_loaded(&model)),
    )
    .await
    .unwrap();
    assert!(registry.get_if_ready(&model).await.is_some());
    let late_client = Client::connect(Arc::clone(&registry)).await.unwrap();
    assert!(registry.get_if_ready(&model).await.is_some());
    drop(late_client);
    drop(concurrent_clients);
    generate(&client, &model, false).await;
    let mut peer = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "signed_release_replaces_a_running_legacy_install",
            "--ignored",
        ])
        .env("ORCHARD_TEST_PEER", "1")
        .current_dir(root)
        .stdin(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(15);
    while !root.join("registered").exists() {
        assert!(peer.try_wait().unwrap().is_none() && Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(
        pid_executable_path(first_pid),
        Some(binary.canonicalize().unwrap())
    );

    let signed_hash = format!("{:x}", Sha256::digest(&new));
    fs::write(&archive, &new).unwrap();
    for hash in ["", &"0".repeat(64)] {
        publish(new_version, hash);
        assert!(matches!(
            fetcher.ensure_latest_stable().await,
            Err(orchard::Error::InvalidManifest(_) | orchard::Error::Integrity { .. })
        ));
        assert_eq!(
            fetcher.get_installed_version().as_deref(),
            Some(old_version)
        );
    }
    let untrusted = root.join("untrusted/bin");
    fs::create_dir_all(&untrusted).unwrap();
    let executable = untrusted.join("proxy_inference_engine");
    fs::copy(&binary, &executable).unwrap();
    for signature in ["adhoc", "unsigned"] {
        let flags: &[&str] = if signature == "adhoc" {
            &["--force", "--sign", "-"]
        } else {
            &["--remove-signature"]
        };
        assert!(std::process::Command::new("/usr/bin/codesign")
            .args(flags)
            .arg(&executable)
            .status()
            .unwrap()
            .success());
        assert!(std::process::Command::new("/usr/bin/tar")
            .arg("-czf")
            .arg(&archive)
            .arg("-C")
            .arg(untrusted.parent().unwrap())
            .arg("bin")
            .status()
            .unwrap()
            .success());
        publish(
            new_version,
            &format!("{:x}", Sha256::digest(fs::read(&archive).unwrap())),
        );
        assert!(
            matches!(fetcher.ensure_latest_stable().await, Err(orchard::Error::Extract(message)) if message.contains("codesign"))
        );
        assert_eq!(
            fetcher.get_installed_version().as_deref(),
            Some(old_version)
        );
        assert_eq!(read_pid_file(&paths.pid_file), Some(first_pid));
    }
    fs::write(&archive, new).unwrap();
    publish(new_version, &signed_hash);
    fs::remove_file(&paths.binary_file).unwrap();
    assert_eq!(
        fetcher.ensure_latest_stable().await.unwrap(),
        UpgradeOutcome::Installed
    );
    let installed = home
        .join("versions")
        .join(new_version)
        .join("bin/proxy_inference_engine")
        .canonicalize()
        .unwrap();
    assert_eq!(binary.canonicalize().unwrap(), installed);
    assert_eq!(
        fs::read_to_string(home.join("version.txt")).unwrap(),
        new_version
    );
    assert!(InferenceEngine::ensure_current_daemon()
        .await
        .unwrap()
        .is_none());
    assert_eq!(read_pid_file(&paths.pid_file), Some(first_pid));
    peer.stdin.take().unwrap().write_all(&[1]).unwrap();
    assert!(peer.wait().unwrap().success());
    let second = generate(&client, &model, true).await.unwrap();
    let second_pid = read_pid_file(&paths.pid_file).unwrap();
    assert_ne!(first_pid, second_pid);
    assert_eq!(unsafe { libc::kill(first_pid as i32, 0) }, -1);
    assert_eq!(
        std::io::Error::last_os_error().raw_os_error(),
        Some(libc::ESRCH)
    );
    assert_eq!(pid_executable_path(second_pid), Some(installed));
    let rebound = Client::connect(registry.clone()).await.unwrap();
    drop(client);
    assert!(registry.get_if_ready(&model).await.is_none());
    generate(&rebound, &model, false).await;
    assert!(registry.get_if_ready(&model).await.is_some());
    for version in [old_version, new_version] {
        publish(version, &signed_hash);
        let before = requests.load(Ordering::SeqCst);
        assert_eq!(
            fetcher.ensure_latest_stable().await.unwrap(),
            UpgradeOutcome::UpToDate
        );
        assert_eq!(requests.load(Ordering::SeqCst), before + 1);
    }
    eprintln!("{old_version} PID {first_pid} reaped; {new_version} PID {second_pid} serves the verified binary");
    drop(first);
    drop(second);
    let deadline = Instant::now() + Duration::from_secs(15);
    while unsafe { libc::kill(second_pid as i32, 0) } == 0 {
        assert!(Instant::now() < deadline, "PIE {second_pid} still exists");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(
        std::io::Error::last_os_error().raw_os_error(),
        Some(libc::ESRCH)
    );
}
