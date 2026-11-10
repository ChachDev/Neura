use neura_data::annotations::{self, Annotation, Origin, Project, ReviewStatus, Target};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_owned()
}

struct Temporary {
    path: PathBuf,
    parent: PathBuf,
}
impl Temporary {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let parent = root().join("target").canonicalize().unwrap();
        let path = parent.join(format!(
            "text-boundaries-{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self { path, parent }
    }
    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}
impl Drop for Temporary {
    fn drop(&mut self) {
        if self.path.parent() == Some(self.parent.as_path())
            && self
                .path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("text-boundaries-"))
            && self.path.canonicalize().ok().as_deref() == Some(self.path.as_path())
        {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

fn path_arg(path: &Path) -> &str {
    path.to_str().unwrap()
}
fn invoke(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_neura"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}
fn success(args: &[&str]) -> Value {
    let output = invoke(args);
    assert!(
        output.status.success(),
        "{args:?}: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}
fn failure(args: &[&str], code: &str) -> Value {
    let output = invoke(args);
    assert_eq!(
        output.status.code(),
        Some(1),
        "{args:?}: {} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
    let diagnostic: Value = serde_json::from_slice(&output.stderr).unwrap();
    assert_eq!(diagnostic["message_type"], "diagnostic");
    assert_eq!(diagnostic["code"], code);
    diagnostic
}
fn fixture(name: &str) -> PathBuf {
    root().join("examples/text_classification").join(name)
}
fn read_project(name: &str) -> Project {
    serde_json::from_slice(&fs::read(fixture(name)).unwrap()).unwrap()
}
fn write_project(path: &Path, project: &Project) {
    fs::write(path, serde_json::to_vec_pretty(project).unwrap()).unwrap();
}
fn prepare(project: &Path, destination: &Path) -> Value {
    success(&[
        "text",
        "prepare",
        path_arg(project),
        path_arg(destination),
        "--epochs",
        "2",
        "--batch",
        "16",
        "--json",
    ])
}
fn train(prepared: &Path, run: &Path) -> Value {
    success(&["text", "train", path_arg(prepared), path_arg(run), "--json"])
}
fn snapshot(directory: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn visit(base: &Path, current: &Path, files: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for entry in fs::read_dir(current).unwrap() {
            let entry = entry.unwrap();
            let metadata = fs::symlink_metadata(entry.path()).unwrap();
            assert!(!metadata.file_type().is_symlink());
            if metadata.is_dir() {
                visit(base, &entry.path(), files);
            } else {
                files.insert(
                    entry.path().strip_prefix(base).unwrap().to_owned(),
                    fs::read(entry.path()).unwrap(),
                );
            }
        }
    }
    let mut files = BTreeMap::new();
    visit(directory, directory, &mut files);
    files
}
fn assert_no_private_stage(directory: &Path) {
    assert!(fs::read_dir(directory).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".neura-text-")
    }));
}

#[test]
fn unused_training_class_and_reordered_target_superset_preserve_confirmed_sources() {
    let temp = Temporary::new();
    let labels = temp.join("labels.json");
    let prepared = temp.join("prepared");
    let run = temp.join("run");
    let target_path = temp.join("review.json");
    let proposals_path = temp.join("proposals.jsonl");
    let mut labels_project = read_project("labeled.json");
    let original_classes = labels_project.classes.clone();
    labels_project.classes.insert(1, "unused-extra".into());
    write_project(&labels, &labels_project);
    let prepared_result = prepare(&labels, &prepared);
    assert_eq!(
        prepared_result["classes"],
        serde_json::to_value(&original_classes).unwrap()
    );
    train(&prepared, &run);

    let mut target = read_project("unlabeled.json");
    target.classes = labels_project.classes.clone();
    target.classes.reverse();
    target.samples[0].annotations.push(Annotation {
        id: "already-confirmed".into(),
        label: original_classes[0].clone(),
        status: ReviewStatus::Accepted,
        origin: Origin::Human,
        confidence: None,
        producer: None,
        color: Some("#1234AB".into()),
        target: Target::Class,
    });
    let punctuation = " … !? 🙂 \n ";
    target.samples[1].text = Some(punctuation.into());
    target.samples[1].sha256 = annotations::digest(punctuation.as_bytes());
    write_project(&target_path, &target);
    let original_target = fs::read(&target_path).unwrap();
    let original_run = snapshot(&run);
    let result = success(&[
        "text",
        "suggest",
        path_arg(&run),
        path_arg(&target_path),
        path_arg(&proposals_path),
        "--json",
    ]);
    assert_eq!(result["proposed"], target.samples.len() - 2);
    assert_eq!(result["skipped"], 2);
    assert_eq!(result["imported"], false);
    let proposals = fs::read_to_string(&proposals_path).unwrap();
    let mut count = 0;
    for line in proposals.lines() {
        let proposal: annotations::Proposal = serde_json::from_str(line).unwrap();
        assert_ne!(proposal.sample_id, target.samples[0].id);
        assert_ne!(proposal.sample_id, target.samples[1].id);
        let source = target
            .samples
            .iter()
            .find(|sample| sample.id == proposal.sample_id)
            .unwrap();
        assert_eq!(proposal.source_sha256, source.sha256);
        assert!(original_classes.contains(&proposal.annotation.label));
        assert_eq!(proposal.annotation.status, ReviewStatus::Proposed);
        assert_eq!(proposal.annotation.origin, Origin::Model);
        assert_eq!(proposal.annotation.confidence, None);
        assert_eq!(
            proposal.annotation.producer.as_deref(),
            Some(format!("neura-text@{}", result["run_id"].as_str().unwrap()).as_str())
        );
        count += 1;
    }
    assert_eq!(count, target.samples.len() - 2);
    let (_, merge_count) = annotations::merge_proposals(&target, &proposals).unwrap();
    assert_eq!(merge_count, count);
    assert_eq!(fs::read(&target_path).unwrap(), original_target);
    assert_eq!(snapshot(&run), original_run);
    assert_no_private_stage(&temp.path);
}

#[test]
fn failed_training_cleans_its_stage_without_publishing_or_modifying_prepared_data() {
    let temp = Temporary::new();
    let prepared = temp.join("prepared");
    let run = temp.join("never-published");
    prepare(&fixture("labeled.json"), &prepared);
    let before = snapshot(&prepared);
    let diagnostic = failure(
        &[
            "text",
            "train",
            path_arg(&prepared),
            path_arg(&run),
            "--max-steps",
            "1",
            "--json",
        ],
        "NR-RUNTIME-003",
    );
    assert!(
        diagnostic["message"]
            .as_str()
            .unwrap()
            .contains("step budget")
    );
    let span = &diagnostic["primary_span"];
    let source = Path::new(span["path"].as_str().unwrap());
    assert_eq!(
        source.canonicalize().unwrap(),
        prepared.join("main.nr").canonicalize().unwrap()
    );
    assert_eq!(
        span["source_sha256"],
        neura_data::annotations::digest(&fs::read(source).unwrap())
    );
    assert!(!run.exists());
    assert_eq!(snapshot(&prepared), before);
    assert_no_private_stage(&temp.path);
}

#[test]
fn imported_forward_is_snapshotted_and_module_drift_is_rejected_before_evaluation() {
    let temp = Temporary::new();
    let prepared = temp.join("prepared");
    let run = temp.join("run");
    prepare(&fixture("labeled.json"), &prepared);
    let program_path = prepared.join("main.nr");
    let original = fs::read_to_string(&program_path).unwrap();
    let start = original.find("fn forward[").unwrap();
    let end = original.find("fn loss[").unwrap();
    let module = original[start..end].to_owned();
    fs::write(prepared.join("model.nr"), &module).unwrap();
    fs::write(
        &program_path,
        format!(
            "{}from model import forward\n\n{}",
            &original[..start],
            &original[end..]
        ),
    )
    .unwrap();
    let prepared_before = snapshot(&prepared);
    let trained = train(&prepared, &run);
    assert_eq!(trained["program_edited"], true);
    assert_eq!(fs::read_to_string(run.join("model.nr")).unwrap(), module);
    let receipt: Value = serde_json::from_slice(&fs::read(run.join("run.json")).unwrap()).unwrap();
    assert_eq!(
        receipt["files"]["model.nr"],
        annotations::digest(module.as_bytes())
    );
    assert_eq!(snapshot(&prepared), prepared_before);
    // Editing the preparation after training cannot affect the saved run.
    fs::write(
        prepared.join("model.nr"),
        "this is no longer a valid module\n",
    )
    .unwrap();
    let run_before = snapshot(&run);
    let evaluated = success(&[
        "text",
        "evaluate",
        path_arg(&run),
        "--split",
        "test",
        "--json",
    ]);
    assert_eq!(evaluated["run_id"], trained["run_id"]);
    assert!(evaluated["metrics"]["rows"].as_u64().unwrap() > 0);
    assert_eq!(snapshot(&run), run_before);
    fs::write(
        run.join("model.nr"),
        format!("{module}\n# modified after training\n"),
    )
    .unwrap();
    let modified_run = snapshot(&run);
    let diagnostic = failure(
        &[
            "text",
            "evaluate",
            path_arg(&run),
            "--split",
            "test",
            "--json",
        ],
        "NR-TEXT-107",
    );
    assert!(diagnostic["message"].as_str().unwrap().contains("model.nr"));
    assert_eq!(snapshot(&run), modified_run);
}

#[test]
fn stale_csv_blocks_a_new_run_and_never_replaces_an_existing_destination() {
    let temp = Temporary::new();
    let prepared = temp.join("prepared");
    let new_run = temp.join("new-run");
    let existing = temp.join("existing-run");
    prepare(&fixture("labeled.json"), &prepared);
    let csv = prepared.join("train.csv");
    let mut changed = fs::read(&csv).unwrap();
    changed.extend_from_slice(b"\n");
    fs::write(&csv, changed).unwrap();
    let prepared_before = snapshot(&prepared);
    failure(
        &[
            "text",
            "train",
            path_arg(&prepared),
            path_arg(&new_run),
            "--json",
        ],
        "NR-TEXT-107",
    );
    assert!(!new_run.exists());
    fs::create_dir(&existing).unwrap();
    fs::write(
        existing.join("keep.bin"),
        b"existing results must remain byte-exact\0\xff",
    )
    .unwrap();
    let existing_before = snapshot(&existing);
    failure(
        &[
            "text",
            "train",
            path_arg(&prepared),
            path_arg(&existing),
            "--json",
        ],
        "NR-TEXT-107",
    );
    assert_eq!(snapshot(&existing), existing_before);
    assert_eq!(snapshot(&prepared), prepared_before);
    assert_no_private_stage(&temp.path);
}
