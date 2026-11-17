//! Atomic file publication with a bounded retry for transient Windows readers.
use std::{io, path::Path};

/// Replace the destination with a complete, already closed temporary file.
/// Every attempt uses the OS rename operation. In particular, we never remove
/// or move aside the old destination to work around a sharing violation.
/// An error leaves both paths under the same ownership as before this call.
pub(crate) fn atomic_replace(source: &Path, destination: &Path) -> io::Result<()> {
    #[cfg(windows)]
    {
        // OneDrive, antivirus scanners and other readers can briefly deny
        // DELETE sharing after serialization has closed its own file handle.
        // Bound scheduled waiting to 1275 ms; persistent permission/lock errors
        // remain errors, and unrelated I/O failures are returned immediately.
        let mut delays = [5, 10, 20, 40, 80, 160, 320, 640].into_iter();
        loop {
            match std::fs::rename(source, destination) {
                Ok(()) => return Ok(()),
                Err(error) if matches!(error.raw_os_error(), Some(5 | 32 | 33)) => {
                    let Some(delay) = delays.next() else {
                        return Err(error);
                    };
                    std::thread::sleep(std::time::Duration::from_millis(delay));
                }
                Err(error) => return Err(error),
            }
        }
    }
    #[cfg(not(windows))]
    std::fs::rename(source, destination)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        path::PathBuf,
        sync::atomic::{AtomicU64, Ordering},
    };

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct Fixture {
        directory: PathBuf,
        source: PathBuf,
        destination: PathBuf,
    }

    impl Fixture {
        fn new() -> Self {
            let directory = std::env::temp_dir().join(format!(
                "neura-atomic-replace-{}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir(&directory).unwrap();
            let source = directory.join("temporary");
            let destination = directory.join("checkpoint");
            fs::write(&source, b"complete next generation").unwrap();
            fs::write(&destination, b"previous valid generation").unwrap();
            Self {
                directory,
                source,
                destination,
            }
        }

        #[cfg(windows)]
        fn reader_without_delete_sharing(&self) -> fs::File {
            use std::os::windows::fs::OpenOptionsExt;
            fs::OpenOptions::new()
                .read(true)
                .share_mode(3) // FILE_SHARE_READ | FILE_SHARE_WRITE, without DELETE.
                .open(&self.destination)
                .unwrap()
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            // Only remove the two exact files owned by this fixture. An
            // unexpected directory or remaining open handle must not broaden
            // cleanup to other paths.
            let _ = fs::remove_file(&self.source);
            let _ = fs::remove_file(&self.destination);
            let _ = fs::remove_dir(&self.directory);
        }
    }

    #[test]
    fn complete_file_replaces_previous_file_without_a_backup_path() {
        let fixture = Fixture::new();
        atomic_replace(&fixture.source, &fixture.destination).unwrap();
        assert!(!fixture.source.exists());
        assert_eq!(
            fs::read(&fixture.destination).unwrap(),
            b"complete next generation"
        );
        assert_eq!(fs::read_dir(&fixture.directory).unwrap().count(), 1);
    }

    #[test]
    fn missing_source_is_an_error_and_preserves_previous_destination() {
        let fixture = Fixture::new();
        fs::remove_file(&fixture.source).unwrap();
        let started = std::time::Instant::now();
        let error = atomic_replace(&fixture.source, &fixture.destination).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::NotFound);
        // Missing files are unrelated to Windows sharing errors and must not
        // consume the 1275 ms retry schedule.
        assert!(started.elapsed() < std::time::Duration::from_secs(1));
        assert_eq!(
            fs::read(&fixture.destination).unwrap(),
            b"previous valid generation"
        );
    }

    #[test]
    #[cfg(windows)]
    fn replacement_waits_for_a_short_lived_windows_reader() {
        let fixture = Fixture::new();
        let reader = fixture.reader_without_delete_sharing();
        let released = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(100));
            drop(reader);
        });
        let result = atomic_replace(&fixture.source, &fixture.destination);
        released.join().unwrap();
        result.unwrap();
        assert!(!fixture.source.exists());
        assert_eq!(
            fs::read(&fixture.destination).unwrap(),
            b"complete next generation"
        );
    }

    #[test]
    #[cfg(windows)]
    fn persistent_windows_lock_is_bounded_and_preserves_both_files() {
        let fixture = Fixture::new();
        let reader = fixture.reader_without_delete_sharing();
        let started = std::time::Instant::now();
        let error = atomic_replace(&fixture.source, &fixture.destination).unwrap_err();
        assert!(matches!(error.raw_os_error(), Some(5 | 32 | 33)));
        assert!(started.elapsed() >= std::time::Duration::from_millis(1275));
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        assert_eq!(
            fs::read(&fixture.source).unwrap(),
            b"complete next generation"
        );
        assert_eq!(
            fs::read(&fixture.destination).unwrap(),
            b"previous valid generation"
        );
        drop(reader);
        atomic_replace(&fixture.source, &fixture.destination).unwrap();
        assert_eq!(
            fs::read(&fixture.destination).unwrap(),
            b"complete next generation"
        );
    }
}
