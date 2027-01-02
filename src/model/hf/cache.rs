use std::io::SeekFrom;
use std::path::{Component, Path, PathBuf};

use tokio::fs::{File, OpenOptions};
use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt};

const RESUME_TRAILER: usize = std::mem::size_of::<u64>();

struct BlobLock(#[cfg(unix)] File);

#[cfg(unix)]
impl Drop for BlobLock {
    fn drop(&mut self) {
        use std::os::fd::AsRawFd;
        unsafe { libc::flock(self.0.as_raw_fd(), libc::LOCK_UN) };
    }
}

struct StreamPartGuard(Option<PathBuf>);

impl Drop for StreamPartGuard {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

pub(super) struct PartWriter {
    file: File,
    cleanup: StreamPartGuard,
    _lock: BlobLock,
    part_path: PathBuf,
    blob_path: PathBuf,
    size: Option<usize>,
    committed: usize,
}

impl PartWriter {
    pub(super) async fn open(blob_path: PathBuf, size: Option<usize>) -> Result<Self, String> {
        if let Some(parent) = blob_path.parent() {
            std::fs::create_dir_all(parent).map_err(|error| format!("I/O error {error}"))?;
        }
        let lock = acquire_lock(&blob_path).await?;
        let Some(size) = size else {
            let part_path = PathBuf::from(format!("{}.stream.part", blob_path.display()));
            let file = File::create(&part_path)
                .await
                .map_err(|error| format!("I/O error {error}"))?;
            return Ok(Self {
                file,
                cleanup: StreamPartGuard(Some(part_path.clone())),
                _lock: lock,
                part_path,
                blob_path,
                size: None,
                committed: 0,
            });
        };
        let part_path = PathBuf::from(format!("{}.sync.part", blob_path.display()));
        let expected_len = size
            .checked_add(RESUME_TRAILER)
            .ok_or("Invalid Hub file size")? as u64;
        let (file, committed) = match OpenOptions::new()
            .read(true)
            .write(true)
            .open(&part_path)
            .await
        {
            Ok(mut existing)
                if existing
                    .metadata()
                    .await
                    .map(|meta| meta.len())
                    .unwrap_or(0)
                    == expected_len =>
            {
                existing
                    .seek(SeekFrom::Start(size as u64))
                    .await
                    .map_err(|error| format!("I/O error {error}"))?;
                let mut trailer = [0u8; RESUME_TRAILER];
                let progress = if existing.read_exact(&mut trailer).await.is_ok() {
                    (u64::from_le_bytes(trailer) as usize).min(size)
                } else {
                    0
                };
                (existing, progress)
            }
            _ => {
                let created = OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(&part_path)
                    .await
                    .map_err(|error| format!("I/O error {error}"))?;
                created
                    .set_len(expected_len)
                    .await
                    .map_err(|error| format!("I/O error {error}"))?;
                (created, 0)
            }
        };
        Ok(Self {
            file,
            cleanup: StreamPartGuard(None),
            _lock: lock,
            part_path,
            blob_path,
            size: Some(size),
            committed,
        })
    }

    pub(super) fn committed(&self) -> usize {
        self.committed
    }

    pub(super) async fn seek_to(&mut self, offset: usize) -> std::io::Result<()> {
        self.file.seek(SeekFrom::Start(offset as u64)).await?;
        Ok(())
    }

    pub(super) async fn write_bytes(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        self.file.write_all(bytes).await
    }

    pub(super) async fn commit(&mut self, offset: usize) -> std::io::Result<()> {
        let Some(size) = self.size else {
            return self.file.flush().await;
        };
        self.committed = offset;
        self.file.seek(SeekFrom::Start(size as u64)).await?;
        self.file.write_all(&(offset as u64).to_le_bytes()).await?;
        self.file.flush().await
    }

    pub(super) async fn finalize(mut self, pointer_path: &Path) -> std::io::Result<()> {
        if let Some(size) = self.size {
            self.file.set_len(size as u64).await?;
        }
        self.file.flush().await?;
        drop(self.file);
        tokio::fs::rename(&self.part_path, &self.blob_path).await?;
        self.cleanup.0 = None;
        drop(self._lock);
        link_blob(&self.blob_path, pointer_path)
    }
}

async fn acquire_lock(blob_path: &Path) -> Result<BlobLock, String> {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let lock_path = PathBuf::from(format!("{}.lock", blob_path.display()));
        let file = File::create(&lock_path)
            .await
            .map_err(|error| format!("I/O error {error}"))?;
        for attempt in 0..6 {
            if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
                return Ok(BlobLock(file));
            }
            if attempt < 5 {
                tokio::time::sleep(std::time::Duration::from_secs(1)).await;
            }
        }
        Err(format!("Lock acquisition failed: {}", lock_path.display()))
    }
    #[cfg(not(unix))]
    {
        let _ = blob_path;
        Ok(BlobLock())
    }
}

fn link_blob(source: &Path, destination: &Path) -> std::io::Result<()> {
    let mut source_parts = source.components();
    let mut destination_parts = destination.components();
    let relative = loop {
        match (source_parts.next(), destination_parts.next()) {
            (Some(left), Some(right)) if left == right => {}
            (remaining_source, _) => {
                let mut path = PathBuf::new();
                for _ in destination_parts {
                    path.push(Component::ParentDir);
                }
                if let Some(first) = remaining_source {
                    path.push(first);
                    path.extend(source_parts);
                }
                break path;
            }
        }
    };
    if std::fs::read_link(destination).is_ok_and(|target| target == relative) {
        return Ok(());
    }
    let parent = destination
        .parent()
        .ok_or(std::io::ErrorKind::InvalidInput)?;
    std::fs::create_dir_all(parent)?;
    let staging = tempfile::tempdir_in(parent)?;
    let pointer = staging.path().join("pointer");
    #[cfg(unix)]
    std::os::unix::fs::symlink(relative, &pointer)?;
    #[cfg(windows)]
    if std::os::windows::fs::symlink_file(&relative, &pointer).is_err() {
        std::fs::copy(source, &pointer)?;
    }
    std::fs::rename(pointer, destination)
}
