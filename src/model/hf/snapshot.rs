use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

use hf_hub::{Cache, Repo};
use serde::Deserialize;

use crate::error::{Error, Result};
use crate::model::ModelResolver;

#[derive(Deserialize)]
pub struct HubFile {
    pub rfilename: String,
    pub size: Option<u64>,
}

pub fn is_model_asset(name: &str) -> bool {
    matches!(name, "config.json" | "model_index.json")
        || name.ends_with(".safetensors")
        || name.ends_with(".gguf")
}

pub fn model_download_file(name: &str) -> bool {
    let basename = name.rsplit('/').next().unwrap_or(name);
    !name.ends_with(".ipynb") && !matches!(basename, "README.md" | "LICENSE" | ".gitattributes")
}

pub(super) struct ListedSnapshot {
    pub sha: String,
    pub files: BTreeMap<String, Option<u64>>,
    pub planned: Option<BTreeMap<String, Option<u64>>>,
}

impl ListedSnapshot {
    pub fn plan(&mut self, cache: &Cache, spec: &Repo, filenames: &[&str]) -> Result<()> {
        let mut selected = BTreeMap::new();
        for &name in filenames {
            let size = self
                .files
                .get(name)
                .filter(|_| valid_filename(name))
                .ok_or_else(|| {
                    Error::InvalidManifest(format!("Invalid planned Hub file: {name}"))
                })?;
            selected.insert(name.to_owned(), *size);
        }
        if selected.is_empty() {
            return Err(Error::InvalidManifest("Empty Hub snapshot plan".into()));
        }
        write_manifest(
            &manifest_dir(cache, spec),
            &format!("{}.plan", self.sha),
            &selected,
        )?;
        self.planned = Some(selected);
        Ok(())
    }

    pub fn publish(&self, cache: &Cache, spec: &Repo) -> Result<()> {
        let selected = self
            .planned
            .as_ref()
            .ok_or_else(|| Error::InvalidManifest("No planned Hub snapshot".into()))?;
        let repo = cache.repo(spec.clone());
        let root = repo.pointer_path(&self.sha);
        if !files_materialized(&root, selected) {
            return Err(Error::InvalidManifest("Incomplete Hub snapshot".into()));
        }
        let dir = manifest_dir(cache, spec);
        write_manifest(&dir, &self.sha, selected)?;
        repo.create_ref(&self.sha)?;
        match fs::remove_file(dir.join(&self.sha).with_extension("plan")) {
            Err(error) if error.kind() != ErrorKind::NotFound => return Err(error.into()),
            _ => {}
        }
        Ok(())
    }
}

fn manifest_dir(cache: &Cache, spec: &Repo) -> PathBuf {
    cache.path().join(spec.folder_name()).join("orchard")
}

fn write_manifest(dir: &Path, name: &str, files: &BTreeMap<String, Option<u64>>) -> Result<()> {
    fs::create_dir_all(dir)?;
    let mut temporary = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer(&mut temporary, files)?;
    temporary
        .persist(dir.join(name))
        .map_err(|error| error.error)?;
    Ok(())
}

fn valid_filename(name: &str) -> bool {
    !name.is_empty()
        && Path::new(name)
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
}

pub(super) fn valid_commit(sha: &str) -> bool {
    sha.len() == 40 && sha.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn files_materialized(root: &Path, files: &BTreeMap<String, Option<u64>>) -> bool {
    files
        .iter()
        .all(|(name, size)| valid_filename(name) && materialized(&root.join(name), *size))
}

pub(super) fn materialized(path: &Path, expected: Option<u64>) -> bool {
    path.metadata().is_ok_and(|metadata| {
        metadata.is_file() && expected.is_none_or(|size| metadata.len() == size)
    })
}

pub fn is_model_cached(cache: &Cache, repo_id: &str) -> bool {
    cached_snapshot(cache, repo_id).is_ok_and(|root| root.is_some())
}

pub(crate) fn cached_snapshot(cache: &Cache, repo_id: &str) -> Result<Option<PathBuf>> {
    let spec = Repo::model(repo_id.to_owned());
    let refs = cache.path().join(spec.folder_name()).join("refs");
    let Ok(revision) = fs::read_to_string(refs.join(spec.revision())) else {
        return Ok(None);
    };
    let sha = revision.trim();
    if !valid_commit(sha) {
        return Ok(None);
    }
    let root = cache.repo(spec.clone()).pointer_path(sha);
    if !root.is_dir() {
        return Ok(None);
    }
    let manifest = manifest_dir(cache, &spec).join(sha);
    let complete = match fs::read(&manifest) {
        Ok(bytes) => {
            let Ok(files) = serde_json::from_slice::<BTreeMap<String, Option<u64>>>(&bytes) else {
                return Ok(None);
            };
            let has_weights_or_index = files.keys().any(|name| {
                (is_model_asset(name) && name != "config.json")
                    || name.ends_with(".safetensors.index.json")
            });
            if !files.keys().any(|name| is_model_asset(name)) || !files_materialized(&root, &files)
            {
                return Ok(None);
            }
            !has_weights_or_index || ModelResolver::is_hf_snapshot_complete(&root)?
        }
        Err(error) if error.kind() == ErrorKind::NotFound => {
            let plan = manifest.with_extension("plan");
            !plan.try_exists()?
                && ModelResolver::is_hf_snapshot_complete(&root)?
                && !plan.try_exists()?
        }
        Err(error) => return Err(error.into()),
    };
    Ok(complete.then_some(root))
}
