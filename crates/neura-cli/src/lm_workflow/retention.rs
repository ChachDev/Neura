//! Prune only generations created/copied by this training invocation, after a
//! replacement has been published. Never traverse links or arbitrary run data.
use super::{Generation, Result, gen_dir, json_read};
use std::{
    fs,
    path::{Path, PathBuf},
};

fn metadata(path: &Path) -> Result<fs::Metadata> {
    let metadata = fs::symlink_metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    #[cfg(windows)]
    let link = {
        use std::os::windows::fs::MetadataExt;
        metadata.file_attributes() & 0x400 != 0 // includes junctions/reparse points
    };
    #[cfg(not(windows))]
    let link = metadata.file_type().is_symlink();
    if link {
        return Err("Retention refuses symlinks and reparse points".into());
    }
    Ok(metadata)
}

fn inspect(
    directory: &Path,
    root: &Path,
    blobs: bool,
    files: &mut Vec<PathBuf>,
    dirs: &mut Vec<PathBuf>,
    file_limit: usize,
) -> Result<()> {
    if !metadata(directory)?.is_dir() {
        return Err("Retention requires a regular directory".into());
    }
    let resolved = directory.canonicalize().map_err(|e| e.to_string())?;
    if !resolved.starts_with(root) || resolved == root {
        return Err("Retention path escapes its new run".into());
    }
    for entry in fs::read_dir(directory).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        let info = metadata(&path)?;
        let name = entry.file_name();
        let name = name.to_str().ok_or("Invalid checkpoint filename")?;
        if info.is_dir()
            && !blobs
            && matches!(name, ".checkpoint.nckpt.blobs" | ".weights.nckpt.blobs")
        {
            inspect(&path, root, true, files, dirs, file_limit)?;
        } else if info.is_file()
            && if blobs {
                name.len() == 68
                    && name.ends_with(".bin")
                    && name.as_bytes()[..64].iter().all(|b| b.is_ascii_hexdigit())
            } else {
                matches!(
                    name,
                    "checkpoint.nckpt" | "weights.nckpt" | "generation.json"
                )
            }
        {
            files.push(path);
        } else {
            return Err("Retention refuses unexpected checkpoint entries".into());
        }
        if files.len() > file_limit {
            return Err("Retention file count exceeds its bound".into());
        }
    }
    dirs.push(directory.to_path_buf());
    Ok(())
}

pub(super) fn remove_owned_generation(
    run: &Path,
    identity: &str,
    step: u64,
    file_limit: usize,
) -> Result<()> {
    if !metadata(run)?.is_dir() || !metadata(&run.join("generations"))?.is_dir() {
        return Err("Retention requires a regular new-run directory".into());
    }
    let root = run.canonicalize().map_err(|e| e.to_string())?;
    let directory = gen_dir(&root, step);
    // Inspect the entire tree before deleting any entries; the workflow's run
    // must not be concurrently edited (same contract as checkpoint publication).
    let mut files = Vec::new();
    let mut dirs = Vec::new();
    inspect(&directory, &root, false, &mut files, &mut dirs, file_limit)?;
    let generation: Generation = json_read(&directory.join("generation.json"))?;
    if generation.step != step || generation.identity != identity {
        return Err("Retention refuses a generation with different provenance".into());
    }
    // Unpublish first. A process interruption during pruning cannot expose a
    // partially deleted generation as complete; the two newer ones remain.
    fs::remove_file(directory.join("generation.json")).map_err(|e| e.to_string())?;
    for path in files {
        if path.file_name().is_some_and(|n| n == "generation.json") {
            continue;
        }
        metadata(&path)?;
        fs::remove_file(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    for path in dirs {
        metadata(&path)?;
        fs::remove_dir(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    const IDENTITY: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    struct Fixture {
        root: PathBuf,
        run: PathBuf,
        generation: PathBuf,
    }
    impl Fixture {
        fn new() -> Self {
            let root = std::env::temp_dir().join(format!(
                "neura-retention-unit-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir(&root).unwrap();
            let run = root.join("run");
            let generation = gen_dir(&run, 3);
            fs::create_dir_all(generation.join(".checkpoint.nckpt.blobs")).unwrap();
            let metadata = Generation {
                format: "neura-lm-v1.byte256.pad256.window-v1.splitmix64-v1".into(),
                identity: IDENTITY.into(),
                step: 3,
                epoch: 0,
                cursor: 0,
                seed: 42,
                checkpoint_sha256: "b".repeat(64),
                weights_sha256: Some("c".repeat(64)),
            };
            fs::write(
                generation.join("generation.json"),
                serde_json::to_vec(&metadata).unwrap(),
            )
            .unwrap();
            fs::write(
                generation.join("checkpoint.nckpt"),
                b"original training manifest",
            )
            .unwrap();
            fs::write(
                generation.join("weights.nckpt"),
                b"original inference manifest",
            )
            .unwrap();
            fs::write(
                generation
                    .join(".checkpoint.nckpt.blobs")
                    .join(format!("{}.bin", "d".repeat(64))),
                b"original payload",
            )
            .unwrap();
            Self {
                root,
                run,
                generation,
            }
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            // Delete only the uniquely created fixture inside the actual temp
            // directory, never a computed parent or an external link target.
            if let (Ok(root), Ok(temp)) = (
                self.root.canonicalize(),
                std::env::temp_dir().canonicalize(),
            ) && root.starts_with(&temp)
                && root != temp
                && root.file_name() == self.root.file_name()
            {
                let _ = fs::remove_dir_all(root);
            }
        }
    }

    fn tree(path: &Path) -> Vec<(PathBuf, Option<Vec<u8>>)> {
        fn visit(path: &Path, relative: &Path, entries: &mut Vec<(PathBuf, Option<Vec<u8>>)>) {
            for entry in fs::read_dir(path).unwrap() {
                let entry = entry.unwrap();
                let child = relative.join(entry.file_name());
                if entry.file_type().unwrap().is_dir() {
                    entries.push((child.clone(), None));
                    visit(&entry.path(), &child, entries);
                } else {
                    assert!(entry.file_type().unwrap().is_file());
                    entries.push((child, Some(fs::read(entry.path()).unwrap())));
                }
            }
        }
        let mut entries = Vec::new();
        visit(path, Path::new(""), &mut entries);
        entries.sort();
        entries
    }

    #[test]
    fn unexpected_files_or_directories_refuse_pruning_without_partial_deletion() {
        for (name, directory) in [
            ("user-notes.txt", false),
            ("user-data", true),
            (".checkpoint.nckpt.blobs/not-a-payload.txt", false),
            (".checkpoint.nckpt.blobs/nested", true),
        ] {
            let fixture = Fixture::new();
            let extra = fixture.generation.join(name);
            if directory {
                fs::create_dir(&extra).unwrap();
                fs::write(extra.join("keep.txt"), b"user content").unwrap();
            } else {
                fs::write(&extra, b"user content").unwrap();
            }
            let before = tree(&fixture.run);
            let error = remove_owned_generation(&fixture.run, IDENTITY, 3, 100_000).unwrap_err();
            assert!(error.contains("unexpected checkpoint entries"), "{error}");
            assert_eq!(tree(&fixture.run), before, "modified files for {name}");
        }
    }

    #[test]
    fn wrong_generation_identity_or_step_refuses_pruning_without_unpublishing() {
        for wrong_step in [false, true] {
            let fixture = Fixture::new();
            let path = fixture.generation.join("generation.json");
            let mut generation: Generation = json_read(&path).unwrap();
            if wrong_step {
                generation.step = 4;
            } else {
                generation.identity = "e".repeat(64);
            }
            fs::write(&path, serde_json::to_vec(&generation).unwrap()).unwrap();
            let before = tree(&fixture.run);
            let error = remove_owned_generation(&fixture.run, IDENTITY, 3, 100_000).unwrap_err();
            assert!(error.contains("different provenance"), "{error}");
            assert_eq!(tree(&fixture.run), before);
        }
    }

    #[test]
    fn owned_generation_is_removed_without_touching_other_run_content() {
        let fixture = Fixture::new();
        let newer = gen_dir(&fixture.run, 4);
        fs::create_dir(&newer).unwrap();
        fs::write(newer.join("keep.txt"), b"newer state").unwrap();
        fs::write(fixture.run.join("run.json"), b"run metadata").unwrap();
        remove_owned_generation(&fixture.run, IDENTITY, 3, 100_000).unwrap();
        assert!(!fixture.generation.exists());
        assert_eq!(fs::read(newer.join("keep.txt")).unwrap(), b"newer state");
        assert_eq!(
            fs::read(fixture.run.join("run.json")).unwrap(),
            b"run metadata"
        );
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn linked_blob_directory_refuses_pruning_without_touching_its_target() {
        let fixture = Fixture::new();
        let outside = fixture.root.join("outside-generation");
        fs::create_dir(&outside).unwrap();
        fs::write(outside.join("canary.txt"), b"external content").unwrap();
        let before = tree(&fixture.run);
        let link = fixture.generation.join(".weights.nckpt.blobs");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, &link).unwrap();
        #[cfg(windows)]
        if let Err(error) = std::os::windows::fs::symlink_dir(&outside, &link) {
            // Windows may require Developer Mode or symlink privilege. Do not
            // elevate merely to run a conditional filesystem protection test.
            if error.raw_os_error() == Some(1314)
                || error.kind() == std::io::ErrorKind::PermissionDenied
            {
                eprintln!("Symlink fixture unavailable without privilege: {error}");
                return;
            }
            panic!("Cannot create symlink fixture: {error}");
        }
        let result = remove_owned_generation(&fixture.run, IDENTITY, 3, 100_000);
        // Remove only the link before walking/cleaning the ordinary fixture.
        #[cfg(unix)]
        fs::remove_file(&link).unwrap();
        #[cfg(windows)]
        fs::remove_dir(&link).unwrap();
        assert!(result.unwrap_err().contains("symlinks and reparse points"));
        assert_eq!(tree(&fixture.run), before);
        assert_eq!(
            fs::read(outside.join("canary.txt")).unwrap(),
            b"external content"
        );
    }
}
