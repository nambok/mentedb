//! Crash-safe snapshot writes.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use mentedb_core::error::MenteResult;

/// Write `data` to `path` so a reader sees either the old file or the complete
/// new one, never a truncated mix: write a sibling temp file, fsync it, then
/// rename it over `path`. A plain `fs::write` interrupted by a process kill
/// (a deploy stopping the task mid-flush) left an empty or partial index
/// snapshot that then failed every later open of the database.
pub(crate) fn write_atomic(path: &Path, data: &[u8]) -> MenteResult<()> {
    Written::beside(path, |file| Ok(file.write_all(data)?))?.put()
}

/// A complete new file waiting beside the one it will replace, so that what it
/// was written from need not stay in memory until then.
pub(crate) struct Written {
    tmp: PathBuf,
    path: PathBuf,
}

impl Written {
    /// Let `write` fill a file beside `path`.
    pub(crate) fn beside(
        path: &Path,
        write: impl FnOnce(&mut dyn Write) -> MenteResult<()>,
    ) -> MenteResult<Self> {
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".tmp");
        let tmp = PathBuf::from(tmp);
        // Large pieces: on a network file system each one waits for an answer.
        let mut file = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&tmp)?);
        write(&mut file)?;
        file.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        Ok(Self {
            tmp,
            path: path.to_path_buf(),
        })
    }

    /// Put it in the place of the old one.
    pub(crate) fn put(self) -> MenteResult<()> {
        std::fs::rename(&self.tmp, &self.path)?;
        Ok(())
    }
}

/// Read one value, a piece at a time. A damaged file cannot ask for more
/// memory than the `left` bytes it still has.
pub(crate) fn read_bincode<T: serde::de::DeserializeOwned>(
    file: &mut impl Read,
    left: u64,
) -> MenteResult<T> {
    use bincode::Options;
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_limit(left)
        .deserialize_from(file)
        .map_err(|e| mentedb_core::MenteError::Serialization(e.to_string()))
}

/// Passes on what is read or written, and hashes it.
pub(crate) struct Hashing<T> {
    inner: T,
    hash: sha2::Sha256,
}

impl<T> Hashing<T> {
    pub(crate) fn new(inner: T) -> Self {
        Self {
            inner,
            hash: sha2::Sha256::default(),
        }
    }

    pub(crate) fn finish(self) -> [u8; 32] {
        use sha2::Digest;
        self.hash.finalize().into()
    }
}

impl<T: Write> Write for Hashing<T> {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(data)?;
        sha2::Digest::update(&mut self.hash, &data[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

impl<T: Read> Read for Hashing<T> {
    fn read(&mut self, into: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(into)?;
        sha2::Digest::update(&mut self.hash, &into[..n]);
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replaces_contents_and_leaves_no_temp_file() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("snap.bin");
        write_atomic(&p, b"first").unwrap();
        write_atomic(&p, b"second").unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), b"second");
        assert!(!dir.path().join("snap.bin.tmp").exists());
    }
}
