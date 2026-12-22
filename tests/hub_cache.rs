use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
#[cfg(unix)]
use std::os::unix::fs::symlink;

use hf_hub::Repo;
use orchard::model::hf::{is_model_cached, Cache, HfHubClient};
use orchard::model::ModelResolver;

static ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tokio::test]
async fn cached_model_registration_uses_the_exact_snapshot_path() {
    let _guard = ENV_LOCK.lock().await;
    let directory = tempfile::tempdir().unwrap();
    std::env::set_var("HF_HOME", directory.path());
    std::env::set_var("HF_ENDPOINT", "http://127.0.0.1:0");
    let name = "example/registration";
    let sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let cache = Cache::from_env();
    let repo = cache.model(name.into());
    let root = repo.pointer_path(sha);
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("config.json"), b"{}").unwrap();
    fs::write(root.join("model.safetensors"), b"weights").unwrap();
    repo.create_ref(sha).unwrap();

    let resolved = ModelResolver::new().unwrap().resolve(name).await.unwrap();
    assert_eq!(resolved.source, "hf_cache");
    assert_eq!(resolved.model_path.as_os_str(), root.as_os_str());

    let reference = cache
        .path()
        .join(Repo::model(name.into()).folder_name())
        .join("refs/main");
    fs::write(&reference, format!("{sha}\n")).unwrap();
    let resolved = ModelResolver::new().unwrap().resolve(name).await.unwrap();
    assert_eq!(resolved.model_path.as_os_str(), root.as_os_str());
    fs::write(reference, format!("{sha}/")).unwrap();
    assert!(!is_model_cached(&cache, name));
}

#[test]
fn external_snapshots_require_materialized_weights_and_every_indexed_shard() {
    let directory = tempfile::tempdir().unwrap();
    let cache = Cache::new(directory.path().into());
    let name = "example/model";
    let repo = cache.model(name.into());
    let sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let root = repo.pointer_path(sha);
    fs::create_dir_all(&root).unwrap();
    repo.create_ref(sha).unwrap();
    fs::write(root.join("config.json"), b"{}").unwrap();
    assert!(!is_model_cached(&cache, name));

    let index = root.join("model.safetensors.index.json");
    let first = root.join("model-1-of-2.safetensors");
    let second = root.join("model-2-of-2.safetensors");
    fs::write(
        &index,
        br#"{"weight_map":{"first":"model-1-of-2.safetensors","last":"model-2-of-2.safetensors"}}"#,
    )
    .unwrap();
    fs::write(&first, b"first").unwrap();
    assert!(!is_model_cached(&cache, name));
    fs::write(&second, []).unwrap();
    assert!(!is_model_cached(&cache, name));
    fs::write(&second, b"last").unwrap();
    assert!(is_model_cached(&cache, name));
    fs::remove_file(&index).unwrap();
    assert!(!is_model_cached(&cache, name));

    for file in [first, second, root.join("config.json")] {
        fs::remove_file(file).unwrap();
    }
    let weight = root.join("checkpoint.gguf");
    fs::write(&weight, []).unwrap();
    assert!(!is_model_cached(&cache, name));
    fs::write(&weight, b"gguf").unwrap();
    assert!(is_model_cached(&cache, name));
    fs::rename(weight, root.join("model.safetensors")).unwrap();
    assert!(is_model_cached(&cache, name));

    // A corrupt orchard manifest or dangling config.json symlink returns false cleanly.
    let manifest_dir = directory
        .path()
        .join(Repo::model(name.into()).folder_name())
        .join("orchard");
    fs::create_dir_all(&manifest_dir).unwrap();
    let manifest_path = manifest_dir.join(sha);
    fs::write(&manifest_path, b"{not valid json").unwrap();
    assert!(!is_model_cached(&cache, name));
    let plan = manifest_path.with_extension("plan");
    fs::write(&plan, b"{not valid json").unwrap();
    assert!(!is_model_cached(&cache, name));
    fs::remove_file(&manifest_path).unwrap();
    assert!(!is_model_cached(&cache, name));
    fs::remove_file(plan).unwrap();
    assert!(is_model_cached(&cache, name));

    #[cfg(unix)]
    {
        symlink(root.join("missing-target"), root.join("config.json")).unwrap();
        assert!(!is_model_cached(&cache, name));
        fs::remove_file(root.join("config.json")).unwrap();
        assert!(is_model_cached(&cache, name));
    }

    repo.create_ref("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
        .unwrap();
    assert!(!is_model_cached(&cache, name));
}

#[tokio::test]
async fn a_chunk_401_resumes_anonymously_at_the_last_committed_byte() {
    let _guard = ENV_LOCK.lock().await;
    let home = tempfile::tempdir().unwrap();
    std::env::set_var("HF_HOME", home.path());
    std::env::set_var("HF_TOKEN", "expired");
    for denied in [false, true] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        std::env::set_var(
            "HF_ENDPOINT",
            format!("http://{}", listener.local_addr().unwrap()),
        );
        let fixture = std::thread::spawn(move || {
            let sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
            for (range, auth, status, body) in [
                ("0-0", true, 206, vec![1]),
                ("0-9999999", true, 206, vec![1; 10_000_000]),
                ("10000000-10000002", true, 401, vec![]),
                ("0-0", false, 206, vec![1]),
                (
                    "10000000-10000002",
                    false,
                    if denied { 403 } else { 206 },
                    vec![2; 3],
                ),
            ] {
                let (mut stream, _) = listener.accept().unwrap();
                let request = BufReader::new(&stream)
                    .lines()
                    .map(Result::unwrap)
                    .take_while(|line| !line.is_empty())
                    .collect::<Vec<_>>();
                assert!(request
                    .iter()
                    .any(|line| line.eq_ignore_ascii_case(&format!("range: bytes={range}"))));
                assert_eq!(
                    request
                        .iter()
                        .any(|line| line.eq_ignore_ascii_case("authorization: Bearer expired")),
                    auth
                );
                write!(stream, "HTTP/1.1 {status} Reply\r\nConnection: close\r\nContent-Length: {}\r\nContent-Range: bytes {range}/10000003\r\nX-Repo-Commit: {sha}\r\nETag: weights\r\n\r\n", body.len()).unwrap();
                stream.write_all(&body).unwrap();
            }
        });
        let name = format!("example/chunk-{denied}");
        let result = HfHubClient::from_env()
            .unwrap()
            .repo(Repo::model(name.clone()))
            .get("weights.bin")
            .await;
        if denied {
            let error = result.unwrap_err();
            assert!(error.contains("401") && error.contains("403"), "{error}");
            assert!(Cache::from_env().model(name).get("weights.bin").is_none());
        } else {
            let bytes = fs::read(result.unwrap()).unwrap();
            assert_eq!(bytes.len(), 10_000_003);
            assert!(bytes[..10_000_000].iter().all(|byte| *byte == 1));
            assert_eq!(bytes[10_000_000..], [2; 3]);
        }
        fixture.join().unwrap();
    }
}

#[tokio::test]
async fn resolver_filtered_download_is_cached_and_failed_upgrade_keeps_prior_ref() {
    let _guard = ENV_LOCK.lock().await;
    let home = tempfile::tempdir().unwrap();
    std::env::set_var("HF_HOME", home.path());
    std::env::remove_var("HF_TOKEN");

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    std::env::set_var(
        "HF_ENDPOINT",
        format!("http://{}", listener.local_addr().unwrap()),
    );

    let sha_v1 = "1111111111111111111111111111111111111111";
    let sha_v2 = "2222222222222222222222222222222222222222";
    let config_body = br#"{"model_type":"llama"}"#;
    let weight_body = b"weights";

    let server = std::thread::spawn(move || {
        // Phase 1: ModelResolver downloads config.json + model.safetensors (skips README.md, .gitattributes)
        // Phase 2: Planned upgrade to sha_v2 succeeds on config.json and fails 500 on model.safetensors
        for step in 0..8 {
            let (mut stream, _) = listener.accept().unwrap();
            let request = BufReader::new(&stream)
                .lines()
                .map(Result::unwrap)
                .take_while(|line| !line.is_empty())
                .collect::<Vec<_>>();
            let path = request[0].split_whitespace().nth(1).unwrap();
            if path.starts_with("/api/models/example/readme-repo") {
                let sha = if step == 0 { sha_v1 } else { sha_v2 };
                let body = format!(
                    r#"{{"sha":"{sha}","siblings":[{{"rfilename":"README.md","size":10}},{{"rfilename":".gitattributes","size":5}},{{"rfilename":"config.json","size":{}}},{{"rfilename":"model.safetensors","size":{}}}]}}"#,
                    config_body.len(),
                    weight_body.len()
                );
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    body.len(),
                    body
                )
                .unwrap();
                continue;
            }
            let (sha, file, etag, payload) = if path.contains(sha_v1) {
                if path.ends_with("/config.json") {
                    (sha_v1, "config", "etag-c1", &config_body[..])
                } else {
                    (sha_v1, "weight", "etag-w1", &weight_body[..])
                }
            } else if path.ends_with("/config.json") {
                (sha_v2, "config", "etag-c2", &config_body[..])
            } else {
                write!(
                    stream,
                    "HTTP/1.1 500 Internal Server Error\r\nConnection: close\r\nContent-Length: 4\r\n\r\nboom"
                )
                .unwrap();
                continue;
            };
            let is_probe = request
                .iter()
                .any(|line| line.eq_ignore_ascii_case("range: bytes=0-0"));
            let (slice, range) = if is_probe {
                (&payload[..1], format!("bytes 0-0/{}", payload.len()))
            } else {
                (
                    payload,
                    format!("bytes 0-{}/{}", payload.len() - 1, payload.len()),
                )
            };
            let _ = file;
            write!(
                stream,
                "HTTP/1.1 206 Partial Content\r\nConnection: close\r\nContent-Length: {}\r\nContent-Range: {range}\r\nX-Repo-Commit: {sha}\r\nETag: \"{etag}\"\r\n\r\n",
                slice.len()
            )
            .unwrap();
            stream.write_all(slice).unwrap();
        }
    });

    let repo_id = "example/readme-repo";
    let snapshot = Cache::from_env().model(repo_id.into()).pointer_path(sha_v1);
    fs::create_dir_all(&snapshot).unwrap();
    fs::write(snapshot.join("model.safetensors"), b"stale").unwrap();
    let mut resolver = ModelResolver::new().unwrap();
    let resolved = resolver.resolve(repo_id).await.unwrap();
    assert!(resolved.model_path.ends_with(sha_v1));
    assert_eq!(
        fs::read(snapshot.join("model.safetensors")).unwrap(),
        weight_body
    );
    assert!(!resolved.model_path.join("README.md").exists());
    // Cross-surface contract: Glue's is_model_cached must agree with ModelResolver even when README.md was skipped.
    assert!(is_model_cached(&Cache::from_env(), repo_id));

    // Now simulate a failed upgrade to sha_v2: config.json lands in snapshots/sha_v2, weights fail 500.
    let client = HfHubClient::from_env().unwrap();
    let (mut repo, _): (_, serde_json::Value) = client.fetch_repo_info(repo_id).await.unwrap();
    repo.plan_snapshot(&["config.json", "model.safetensors"])
        .unwrap();
    repo.get("config.json").await.unwrap();
    assert!(repo.get("model.safetensors").await.is_err());

    // Prior valid sha_v1 ref MUST remain intact and cached!
    assert!(is_model_cached(&Cache::from_env(), repo_id));
    let active_config = Cache::from_env()
        .model(repo_id.into())
        .get("config.json")
        .unwrap();
    assert!(active_config.to_string_lossy().contains(sha_v1));

    server.join().unwrap();
}

#[tokio::test]
async fn failed_same_revision_refresh_preserves_published_model_offline() {
    let _guard = ENV_LOCK.lock().await;
    let home = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    std::env::set_var("HF_HOME", home.path());
    std::env::set_var(
        "HF_ENDPOINT",
        format!("http://{}", listener.local_addr().unwrap()),
    );
    std::env::remove_var("HF_TOKEN");
    let name = "example/refresh";
    let sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let server = std::thread::spawn(move || {
        for expected in ["/api/", "/api/", "/example/refresh/resolve/"] {
            let (mut stream, _) = listener.accept().unwrap();
            let headers: Vec<_> = BufReader::new(&stream)
                .lines()
                .map(Result::unwrap)
                .take_while(|line| !line.is_empty())
                .collect();
            let path = headers[0].split_whitespace().nth(1).unwrap();
            assert!(path.starts_with(expected), "{path}");
            let (status, body) = if path.starts_with("/api/") {
                (
                    "200 OK",
                    format!(
                        r#"{{"sha":"{sha}","siblings":[{{"rfilename":"config.json","size":2}},{{"rfilename":"model.safetensors","size":7}},{{"rfilename":"README.md"}}]}}"#
                    ),
                )
            } else {
                assert!(path.ends_with("/README.md"));
                ("503 Service Unavailable", "unavailable".into())
            };
            write!(
                stream,
                "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        }
    });
    let client = HfHubClient::from_env().unwrap();
    std::env::set_var("HF_ENDPOINT", "http://127.0.0.1:0");
    let cache = Cache::from_env();
    let root = cache.model(name.into()).pointer_path(sha);
    let repo_dir = cache.path().join(Repo::model(name.into()).folder_name());
    let manifest = repo_dir.join("orchard").join(sha);
    let plan = manifest.with_extension("plan");
    let active_ref = repo_dir.join("refs/main");
    let (mut initial, _): (_, serde_json::Value) = client.fetch_repo_info(name).await.unwrap();
    initial
        .plan_snapshot(&["config.json", "model.safetensors"])
        .unwrap();
    let selected = fs::read(&plan).unwrap();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&selected).unwrap(),
        serde_json::json!({"config.json": 2, "model.safetensors": 7})
    );
    assert!(!manifest.exists());
    assert!(!active_ref.exists());
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("config.json"), b"{}").unwrap();
    initial.get("config.json").await.unwrap();
    assert!(initial.publish_snapshot().is_err());
    assert_eq!(fs::read(&plan).unwrap(), selected);
    assert!(!manifest.exists());
    assert!(!active_ref.exists());
    assert!(!is_model_cached(&cache, name));
    fs::write(root.join("model.safetensors"), b"weights").unwrap();
    initial.get("model.safetensors").await.unwrap();
    initial.publish_snapshot().unwrap();
    assert!(!plan.exists());
    let published = fs::read(&manifest).unwrap();
    assert_eq!(published, selected);
    let verify_offline = || async {
        assert!(is_model_cached(&cache, name));
        assert_eq!(
            ModelResolver::new()
                .unwrap()
                .resolve(name)
                .await
                .unwrap()
                .model_path
                .as_os_str(),
            root.as_os_str()
        );
        assert_eq!(fs::read(&manifest).unwrap(), published);
        assert_eq!(fs::read_to_string(&active_ref).unwrap(), sha);
        assert_eq!(
            fs::read(root.join("model.safetensors")).unwrap(),
            b"weights"
        );
    };
    verify_offline().await;
    let (mut refresh, _): (_, serde_json::Value) = client.fetch_repo_info(name).await.unwrap();
    refresh
        .plan_snapshot(&["config.json", "model.safetensors", "README.md"])
        .unwrap();
    let staged_refresh = fs::read(&plan).unwrap();
    assert_ne!(staged_refresh, published);
    verify_offline().await;
    assert!(refresh.get("README.md").await.unwrap_err().contains("503"));
    assert!(refresh.publish_snapshot().is_err());
    assert_eq!(fs::read(plan).unwrap(), staged_refresh);
    verify_offline().await;
    server.join().unwrap();
}
