//! Model resolution utilities.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use hf_hub::{Cache, Repo, RepoType};
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::model::hf::HfHubClient;

/// Result of resolving a model identifier.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResolvedModel {
    pub canonical_id: String,
    pub model_path: PathBuf,
    pub source: String,
    pub metadata: HashMap<String, String>,
    pub hf_repo: Option<String>,
    #[serde(default)]
    pub formatter_config: Option<serde_json::Value>,
}

/// Resolves model identifiers to local filesystem paths.
pub struct ModelResolver {
    resolved_cache: HashMap<String, ResolvedModel>,
    hf_client: HfHubClient,
    hf_cache: Cache,
}

#[derive(Debug, Deserialize)]
struct HubRepoFile {
    rfilename: String,
}

#[derive(Debug, Deserialize)]
struct HubRepoInfo {
    siblings: Vec<HubRepoFile>,
}

impl ModelResolver {
    /// Create a new model resolver.
    pub fn new() -> Result<Self> {
        let hf_cache = Cache::from_env();
        Ok(Self {
            resolved_cache: HashMap::new(),
            hf_client: HfHubClient::from_env()?,
            hf_cache,
        })
    }

    /// Resolve a model identifier to a local filesystem path.
    ///
    /// # Arguments
    /// * `requested_id` - Model identifier, which can be:
    ///   - Local path: `/path/to/model` or `./relative/path`
    ///   - HF repo ID: `meta-llama/Llama-3.1-8B-Instruct`
    pub async fn resolve(&mut self, requested_id: &str) -> Result<ResolvedModel> {
        let identifier = requested_id.trim();
        if identifier.is_empty() {
            return Err(Error::EmptyModelId);
        }

        // Check cache first
        let cache_key = identifier.to_lowercase();
        if let Some(cached) = self.resolved_cache.get(&cache_key) {
            return Ok(cached.clone());
        }

        // 1. Try as local path
        if let Some(resolved) = self.try_local_path(identifier).await? {
            self.resolved_cache.insert(cache_key, resolved.clone());
            return Ok(resolved);
        }

        // 2. Resolve via HuggingFace
        let repo_id = super::catalog::catalog_models()
            .iter()
            .find(|entry| entry.id == identifier)
            .map_or(identifier, |entry| entry.model.as_str());
        let resolved = self.resolve_huggingface(repo_id).await?;

        self.resolved_cache.insert(cache_key, resolved.clone());
        Ok(resolved)
    }

    /// Clear the resolution cache.
    pub fn clear_cache(&mut self) {
        self.resolved_cache.clear();
    }

    async fn try_local_path(&self, identifier: &str) -> Result<Option<ResolvedModel>> {
        let path = PathBuf::from(identifier);

        if path.is_absolute() && path.exists() {
            if path.is_dir()
                && (path.join("config.json").exists() || path.join("model_index.json").exists())
            {
                return Ok(Some(
                    self.build_resolved_model(path, "local", None, None).await?,
                ));
            }
            if path.is_dir() || path.is_file() {
                return Ok(Some(Self::build_local_source_model(path)));
            }
        }

        if path.exists() {
            let resolved = std::fs::canonicalize(&path)?;
            if resolved.is_dir()
                && (resolved.join("config.json").exists()
                    || resolved.join("model_index.json").exists())
            {
                return Ok(Some(
                    self.build_resolved_model(resolved, "local", None, None)
                        .await?,
                ));
            }
            if resolved.is_dir() || resolved.is_file() {
                return Ok(Some(Self::build_local_source_model(resolved)));
            }
        }

        Ok(None)
    }

    async fn resolve_huggingface(&self, repo_id: &str) -> Result<ResolvedModel> {
        if let Some(path) = self.resolve_cached_hf_snapshot_root(repo_id)? {
            return self
                .build_resolved_model(path, "hf_cache", Some(repo_id), Some(repo_id))
                .await;
        }

        let path = self.resolve_remote_hf_snapshot_root(repo_id).await?;

        let source = if path.to_string_lossy().contains("cache") {
            "hf_cache"
        } else {
            "hf_hub"
        };

        self.build_resolved_model(path, source, Some(repo_id), Some(repo_id))
            .await
    }

    fn resolve_cached_hf_snapshot_root(&self, repo_id: &str) -> Result<Option<PathBuf>> {
        Ok(
            super::hf::cached_snapshot(&self.hf_cache, repo_id)?.filter(|root| {
                root.join("config.json").is_file() || root.join("model_index.json").is_file()
            }),
        )
    }

    async fn resolve_remote_hf_snapshot_root(&self, repo_id: &str) -> Result<PathBuf> {
        let (mut repo, mut repo_info): (_, HubRepoInfo) =
            self.hf_client.fetch_repo_info(repo_id).await?;

        repo_info
            .siblings
            .retain(|file| Self::should_download_hf_file(&file.rfilename));
        repo_info.siblings.sort_by(|left, right| {
            Self::hf_file_priority(left.rfilename.as_str())
                .cmp(&Self::hf_file_priority(right.rfilename.as_str()))
                .then_with(|| left.rfilename.cmp(&right.rfilename))
        });

        if let Some(shards) =
            Self::indexed_weight_shards(&mut repo, repo_id, &repo_info.siblings).await
        {
            repo_info.siblings.retain(|file| {
                !file.rfilename.ends_with(".safetensors") || shards.contains(&file.rfilename)
            });
        }

        let planned: Vec<&str> = repo_info
            .siblings
            .iter()
            .map(|file| file.rfilename.as_str())
            .collect();
        repo.plan_snapshot(&planned)
            .map_err(|e| Error::DownloadFailed(repo_id.to_string(), e))?;

        let mut config_path = None;
        let mut model_index_path = None;
        for file in repo_info.siblings {
            let path = repo
                .get(file.rfilename.as_str())
                .await
                .map_err(|e| Error::DownloadFailed(repo_id.to_string(), e.to_string()))?;
            match file.rfilename.as_str() {
                "config.json" => config_path = Some(path),
                "model_index.json" => model_index_path = Some(path),
                _ => {}
            }
        }

        let root_file = config_path.or(model_index_path).ok_or_else(|| {
            Error::DownloadFailed(
                repo_id.to_string(),
                "repository is missing config.json or model_index.json".to_string(),
            )
        })?;
        repo.publish_snapshot()
            .map_err(|e| Error::DownloadFailed(repo_id.to_string(), e))?;
        root_file
            .parent()
            .map(|path| path.to_path_buf())
            .ok_or_else(|| {
                Error::DownloadFailed(
                    repo_id.to_string(),
                    "resolved root has no parent".to_string(),
                )
            })
    }

    pub(super) fn is_hf_snapshot_complete(model_dir: &Path) -> Result<bool> {
        let config = model_dir.join("config.json");
        if config.try_exists()? || config.is_symlink() {
            let Ok(bytes) = std::fs::read(&config) else {
                return Ok(false);
            };
            let Ok(descriptor) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
                return Ok(false);
            };
            if !descriptor.is_object() {
                return Ok(false);
            }
            if Self::normalize_config(descriptor)["model_type"] == "caramel2" {
                return Ok([
                    "model.safetensors",
                    "vocoder.safetensors",
                    "voices.safetensors",
                    "tokenizer.json",
                ]
                .iter()
                .all(|name| Self::is_materialized_weight_file(&model_dir.join(name))));
            }
        }
        let model_index_path = model_dir.join("model_index.json");
        if model_index_path.is_file() {
            let content = std::fs::read_to_string(&model_index_path)?;
            let Ok(payload) = serde_json::from_str::<serde_json::Value>(&content) else {
                return Ok(false);
            };
            let Some(obj) = payload.as_object() else {
                return Ok(false);
            };
            for (key, value) in obj {
                if key.starts_with('_') {
                    continue;
                }
                let Some(arr) = value.as_array() else {
                    continue;
                };
                if arr.len() < 2 || arr.iter().any(|item| item.is_null()) {
                    continue;
                }
                let comp_dir = model_dir.join(key);
                if !comp_dir.is_dir() {
                    return Ok(false);
                }
                let is_non_weight = key == "scheduler"
                    || key.starts_with("tokenizer")
                    || key.contains("processor")
                    || key.contains("feature_extractor");
                let cfg_candidates: Vec<PathBuf> = if key == "scheduler" {
                    vec![
                        comp_dir.join("scheduler_config.json"),
                        comp_dir.join("config.json"),
                    ]
                } else if key.starts_with("tokenizer") {
                    vec![
                        comp_dir.join("tokenizer_config.json"),
                        comp_dir.join("config.json"),
                    ]
                } else if key.contains("processor") || key.contains("feature_extractor") {
                    vec![
                        comp_dir.join("preprocessor_config.json"),
                        comp_dir.join("tokenizer_config.json"),
                        comp_dir.join("config.json"),
                    ]
                } else {
                    vec![comp_dir.join("config.json")]
                };
                let Some(config_file) = cfg_candidates
                    .into_iter()
                    .find(|p| Self::is_materialized_weight_file(p))
                else {
                    return Ok(false);
                };
                if std::fs::read_to_string(&config_file)
                    .ok()
                    .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                    .is_none()
                {
                    return Ok(false);
                }
                if !is_non_weight {
                    let comp_safetensors = Self::find_files_with_suffix(&comp_dir, ".safetensors")?;
                    if comp_safetensors.is_empty() {
                        return Ok(false);
                    }
                }
            }
        }

        let index_files = Self::find_files_with_suffix(model_dir, ".safetensors.index.json")?;
        for index_file in &index_files {
            let content = std::fs::read_to_string(index_file)?;
            let Ok(payload) = serde_json::from_str::<serde_json::Value>(&content) else {
                return Ok(false);
            };
            let Some(weight_map) = payload
                .get("weight_map")
                .and_then(|value| value.as_object())
            else {
                return Ok(false);
            };
            let Some(shard_names) = weight_map
                .values()
                .map(|value| value.as_str())
                .collect::<Option<BTreeSet<_>>>()
            else {
                return Ok(false);
            };
            if shard_names.is_empty() {
                return Ok(false);
            }
            let Some(index_dir) = index_file.parent() else {
                return Ok(false);
            };
            for shard_name in shard_names {
                if !Self::is_materialized_weight_file(&index_dir.join(shard_name)) {
                    return Ok(false);
                }
            }
        }

        let single_file = model_dir.join("model.safetensors");
        if (single_file.exists() || single_file.is_symlink())
            && !Self::is_materialized_weight_file(&single_file)
        {
            return Ok(false);
        }

        let safetensors = Self::find_files_with_suffix(model_dir, ".safetensors")?;
        let gguf = Self::find_files_with_suffix(model_dir, ".gguf")?;
        if (safetensors.is_empty() && gguf.is_empty())
            || !gguf
                .iter()
                .all(|path| Self::is_materialized_weight_file(path))
        {
            return Ok(false);
        }
        for path in &safetensors {
            if !Self::is_materialized_weight_file(path) {
                return Ok(false);
            }
            let is_sharded = path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.contains("-of-") && name.ends_with(".safetensors"));
            if is_sharded {
                let Some(parent) = path.parent() else {
                    return Ok(false);
                };
                if Self::find_files_with_suffix(parent, ".safetensors.index.json")?.is_empty() {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    fn find_files_with_suffix(root: &Path, suffix: &str) -> Result<Vec<PathBuf>> {
        let mut files = Vec::new();
        Self::collect_files_with_suffix(root, suffix, &mut files)?;
        files.sort();
        Ok(files)
    }

    fn collect_files_with_suffix(
        root: &Path,
        suffix: &str,
        files: &mut Vec<PathBuf>,
    ) -> Result<()> {
        if !root.is_dir() {
            return Ok(());
        }
        for entry in std::fs::read_dir(root)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                Self::collect_files_with_suffix(&path, suffix, files)?;
            } else if path.to_string_lossy().ends_with(suffix) {
                files.push(path);
            }
        }
        Ok(())
    }

    fn is_materialized_weight_file(path: &Path) -> bool {
        let candidate = if path.is_symlink() {
            match std::fs::canonicalize(path) {
                Ok(path) => path,
                Err(_) => return false,
            }
        } else {
            path.to_path_buf()
        };

        candidate.is_file()
            && !candidate
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with(".incomplete"))
            && candidate
                .metadata()
                .is_ok_and(|metadata| metadata.len() > 0)
    }

    async fn indexed_weight_shards(
        repo: &mut crate::model::hf::ResolvedHubRepo,
        repo_id: &str,
        siblings: &[HubRepoFile],
    ) -> Option<BTreeSet<String>> {
        let indexes: Vec<String> = siblings
            .iter()
            .filter(|file| file.rfilename.ends_with(".safetensors.index.json"))
            .map(|file| file.rfilename.clone())
            .collect();
        if indexes.is_empty() {
            return None;
        }
        let mut shards = BTreeSet::new();
        for index_name in indexes {
            match repo.read_text_file(&index_name).await {
                Ok(text) => {
                    if let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) {
                        if let Some(map) =
                            value.get("weight_map").and_then(|value| value.as_object())
                        {
                            for name in map.values().filter_map(|value| value.as_str()) {
                                shards.insert(name.to_string());
                            }
                        }
                    }
                }
                Err(error) => {
                    tracing::warn!(
                        repo = repo_id,
                        index = index_name.as_str(),
                        %error,
                        "Could not read the shard index; keeping every weight file"
                    );
                }
            }
        }
        (!shards.is_empty()).then_some(shards)
    }

    fn should_download_hf_file(path: &str) -> bool {
        [
            ".json",
            ".safetensors",
            ".py",
            ".tiktoken",
            ".txt",
            ".jsonl",
            ".jinja",
        ]
        .iter()
        .any(|suffix| path.ends_with(suffix))
            || matches!(
                path.rsplit('/').next(),
                Some("tokenizer.model" | "tiktoken.model")
            )
    }

    fn hf_file_priority(path: &str) -> u8 {
        match path {
            "config.json" => 0,
            "model_index.json" => 1,
            _ => 2,
        }
    }

    async fn build_resolved_model(
        &self,
        model_path: PathBuf,
        source: &str,
        canonical_id: Option<&str>,
        hf_repo: Option<&str>,
    ) -> Result<ResolvedModel> {
        let model_path = if model_path.is_absolute() {
            model_path
        } else {
            std::fs::canonicalize(&model_path)?
        };

        // Load and parse config
        let config = Self::normalize_config(self.load_config(&model_path)?);
        self.ensure_external_tokenizer(&model_path, &config).await?;
        let metadata = Self::collect_metadata(&config);

        // Determine canonical ID
        let canonical_id = canonical_id
            .map(String::from)
            .or_else(|| Self::determine_canonical_id(&config, &model_path))
            .unwrap_or_else(|| {
                model_path
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| "unknown".to_string())
            });

        // Infer HF repo
        let hf_repo = hf_repo
            .map(String::from)
            .or_else(|| Self::infer_hf_repo(&config));
        let formatter_config = hf_repo.as_ref().map(|repo| {
            let mut config = config.clone();
            if config
                .get("_name_or_path")
                .and_then(|v| v.as_str())
                .is_none()
            {
                config["_name_or_path"] = serde_json::Value::String(repo.clone());
            }
            config
        });
        Ok(ResolvedModel {
            canonical_id,
            model_path,
            source: source.to_string(),
            metadata,
            hf_repo,
            formatter_config,
        })
    }

    // The official Moondream code obtains its tokenizer from starmie-v1.
    // Pin the dependency explicitly; never execute downloaded Python or rewrite
    // config.json to make a pristine snapshot usable by the native client.
    async fn ensure_external_tokenizer(
        &self,
        model_dir: &Path,
        config: &serde_json::Value,
    ) -> Result<()> {
        if config.get("model_type").and_then(|v| v.as_str()) != Some("moondream3")
            || model_dir.join("tokenizer.json").is_file()
            || model_dir.join("tokenizer.model").is_file()
            || (model_dir.join("vocab.json").is_file() && model_dir.join("merges.txt").is_file())
        {
            return Ok(());
        }
        const REPO: &str = "moondream/starmie-v1";
        const REVISION: &str = "35192e10a54e36eabe0a7cc57a2c1aab371cafc5";
        let repo = Repo::with_revision(REPO.to_string(), RepoType::Model, REVISION.to_string());
        let cached = self.hf_cache.repo(repo.clone());
        let mut hub_repo = self.hf_client.repo(repo);
        // Publish tokenizer.json last, so its existence means companion files
        // were fully installed. Each link is atomic and never replaces a file.
        for filename in [
            "tokenizer_config.json",
            "special_tokens_map.json",
            "tokenizer.json",
        ] {
            let direct = cached.pointer_path(REVISION).join(filename);
            let source = if direct.is_file() {
                direct
            } else {
                hub_repo.get(filename).await.map_err(|error| {
                    Error::DownloadFailed(REPO.to_string(), format!("{filename}: {error}"))
                })?
            };
            let target = model_dir.join(filename);
            #[cfg(unix)]
            let installed = std::os::unix::fs::symlink(&source, &target);
            #[cfg(not(unix))]
            let installed = std::fs::hard_link(&source, &target);
            if let Err(error) = installed {
                if error.kind() != std::io::ErrorKind::AlreadyExists || !target.is_file() {
                    return Err(error.into());
                }
            }
        }
        Ok(())
    }

    fn build_local_source_model(model_path: PathBuf) -> ResolvedModel {
        let canonical_id = if model_path.is_file() {
            model_path
                .file_stem()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_else(|| "unknown".to_string())
        } else {
            model_path
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_else(|| "unknown".to_string())
        };

        let mut metadata = HashMap::new();
        metadata.insert("source".to_string(), "local_source".to_string());
        ResolvedModel {
            canonical_id,
            model_path,
            source: "local_source".to_string(),
            metadata,
            hf_repo: None,
            formatter_config: None,
        }
    }

    fn load_config(&self, model_dir: &Path) -> Result<serde_json::Value> {
        let config_file = model_dir.join("config.json");
        if !config_file.exists() {
            let model_index_file = model_dir.join("model_index.json");
            if model_index_file.exists() {
                let content = std::fs::read_to_string(&model_index_file)?;
                let mut model_index: serde_json::Value =
                    serde_json::from_str(&content).map_err(Error::from)?;
                let pipeline_class = model_index
                    .get("_class_name")
                    .and_then(|value| value.as_str())
                    .unwrap_or_default();
                let model_type = match pipeline_class {
                    "Ideogram4Pipeline" => Some("ideogram4"),
                    "QwenImageEditPipeline" => Some("qwen_image_edit"),
                    "FluxPipeline" | "Flux2KleinPipeline" => Some("flux"),
                    _ => None,
                };
                if let Some(model_type) = model_type {
                    if model_index.get("model_type").is_none() {
                        model_index["model_type"] =
                            serde_json::Value::String(model_type.to_string());
                    }
                    if model_index.get("source_format").is_none() {
                        model_index["source_format"] =
                            serde_json::Value::String("diffusers_directory".to_string());
                    }
                    return Ok(model_index);
                }
            }
            return Err(Error::MissingConfig(model_dir.to_path_buf()));
        }

        let content = std::fs::read_to_string(&config_file)?;
        serde_json::from_str(&content).map_err(Error::from)
    }

    pub(super) fn normalize_config(mut config: serde_json::Value) -> serde_json::Value {
        if config.get("model_type").is_none() && config["model"] == "caramel-2" {
            config["model_type"] = "caramel2".into();
        }
        if Self::is_parakeet_tdt_config(&config) {
            config["model_type"] = serde_json::Value::String("parakeet_tdt".to_string());
        }
        config
    }

    fn is_parakeet_tdt_config(config: &serde_json::Value) -> bool {
        let target_matches = config
            .get("target")
            .and_then(|value| value.as_str())
            .is_some_and(|target| target.ends_with("EncDecRNNTBPEModel"));
        let has_tdt_durations = config
            .get("model_defaults")
            .and_then(|defaults| defaults.get("tdt_durations"))
            .and_then(|durations| durations.as_array())
            .is_some();
        target_matches && has_tdt_durations
    }

    fn determine_canonical_id(config: &serde_json::Value, model_dir: &Path) -> Option<String> {
        config
            .get("_name_or_path")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(String::from)
            .or_else(|| {
                config
                    .get("model_id")
                    .and_then(|v| v.as_str())
                    .map(String::from)
            })
            .or_else(|| {
                model_dir
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
            })
    }

    fn infer_hf_repo(config: &serde_json::Value) -> Option<String> {
        let candidate = config
            .get("_name_or_path")
            .or_else(|| config.get("original_repo"))
            .and_then(|v| v.as_str());

        candidate
            .filter(|s| s.contains('/') && !s.starts_with('/'))
            .map(String::from)
    }

    fn collect_metadata(config: &serde_json::Value) -> HashMap<String, String> {
        let mut metadata = HashMap::new();

        let keys = [
            "model_type",
            "hidden_size",
            "num_hidden_layers",
            "architecture",
        ];

        for key in keys {
            if let Some(value) = config.get(key) {
                let str_value = match value {
                    serde_json::Value::String(s) => s.clone(),
                    serde_json::Value::Number(n) => n.to_string(),
                    serde_json::Value::Bool(b) => b.to_string(),
                    serde_json::Value::Object(_) | serde_json::Value::Array(_) => {
                        serde_json::to_string(value).unwrap_or_default()
                    }
                    serde_json::Value::Null => continue,
                };
                metadata.insert(key.to_string(), str_value);
            }
        }

        // Handle quantization config
        if let Some(quant_cfg) = config
            .get("quantization_config")
            .or_else(|| config.get("quantization"))
        {
            if let Some(bits) = quant_cfg
                .get("bits")
                .or_else(|| quant_cfg.get("num_bits"))
                .and_then(|v| v.as_u64())
            {
                metadata.insert("quantization_bits".to_string(), bits.to_string());
            }
        }

        metadata
    }
}
