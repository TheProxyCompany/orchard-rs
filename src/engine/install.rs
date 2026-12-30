use std::{fs, io, path::Path};

use super::UpgradeOutcome;
use crate::error::Result;

pub(super) fn version_number(version: &str) -> Option<[u32; 4]> {
    let mut parts = version.strip_prefix('v').unwrap_or(version).split('.');
    let mut number = [0; 4];
    for (index, field) in number.iter_mut().enumerate() {
        match parts.next() {
            Some(text) if !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit()) => {
                *field = text.parse().ok()?;
            }
            None if index == 3 => break,
            _ => return None,
        }
    }
    parts.next().is_none().then_some(number)
}

#[cfg(target_os = "macos")]
fn swap(left: &Path, right: &Path) -> io::Result<()> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    let left = CString::new(left.as_os_str().as_bytes())?;
    let right = CString::new(right.as_os_str().as_bytes())?;
    if unsafe { libc::renamex_np(left.as_ptr(), right.as_ptr(), libc::RENAME_SWAP) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(not(target_os = "macos"))]
fn swap(_: &Path, _: &Path) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "Atomic legacy PIE migration requires macOS",
    ))
}

pub(super) fn promote(
    home: &Path,
    stage: &Path,
    version: &str,
    stable: Option<[u32; 4]>,
) -> Result<UpgradeOutcome> {
    use std::os::unix::fs::symlink;

    let lock = fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(home.join("install.lock"))?;
    lock.lock()?;
    if home.join("bin/proxy_inference_engine").is_file()
        && fs::read_to_string(home.join("version.txt"))
            .ok()
            .is_some_and(|text| {
                text.trim() == version
                    || stable
                        .zip(version_number(text.trim()))
                        .is_some_and(|(latest, active)| active >= latest)
            })
    {
        return Ok(UpgradeOutcome::UpToDate);
    }
    let versions = home.join("versions");
    let legacy = versions.join("legacy");
    fs::create_dir_all(&legacy)?;
    let current = home.join("current");
    if current.read_link().is_err() {
        symlink("versions/legacy", &current)?;
    }
    for name in ["bin", "lib", "share", "version.txt"] {
        let target = Path::new("current").join(name);
        let path = home.join(name);
        if path.read_link().ok().as_deref() == Some(&target) {
            continue;
        }
        match symlink(&target, &path) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                let previous = legacy.join(name);
                if previous.read_link().ok().as_deref() != Some(&target) {
                    symlink(&target, &previous)?;
                }
                swap(&previous, &path)?;
            }
            Err(error) => return Err(error.into()),
        }
    }
    let release = versions.join(version);
    if release.exists() {
        swap(stage, &release)?;
    } else {
        fs::rename(stage, &release)?;
    }
    let pending = tempfile::tempdir_in(home)?;
    let pointer = pending.path().join("current");
    symlink(Path::new("versions").join(version), &pointer)?;
    fs::rename(pointer, current)?;
    Ok(UpgradeOutcome::Installed)
}
