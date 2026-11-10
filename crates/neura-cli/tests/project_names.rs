use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let target = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("target");
        let path = target.join(format!(
            "project-name-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&path).unwrap();
        Self(path.canonicalize().unwrap())
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let target = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("target")
            .canonicalize()
            .unwrap();
        if self.0.parent() == Some(target.as_path())
            && self
                .0
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("project-name-"))
        {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
}

#[test]
fn created_and_csv_imported_project_titles_fit_utf8_budget_for_valid_unicode_filenames() {
    let fixture = Fixture::new();
    let text = fixture.0.join("source.txt");
    let csv = fixture.0.join("source.csv");
    fs::write(&text, "source text").unwrap();
    fs::write(&csv, "text\nsource text\n").unwrap();
    // Both filename components fit Windows' UTF-16 limit, while their stems
    // exceed the annotation schema's distinct 256-byte UTF-8 name budget.
    for (command, filename) in [
        ("create", format!("{}.json", "🧠".repeat(70))),
        ("import-csv", format!("{}x.json", "🧠".repeat(69))),
    ] {
        let output = fixture.0.join(filename);
        let mut invocation = Command::new(env!("CARGO_BIN_EXE_neura"));
        invocation.args(["label", command]);
        if command == "create" {
            invocation.arg(&output).arg("--text").arg(&text);
        } else {
            invocation.arg(&csv).arg("text").arg(&output);
        }
        let result = invocation
            .args(["--classes", "good,bad", "--json"])
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let project: serde_json::Value =
            serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
        let name = project["name"].as_str().unwrap();
        assert_eq!(name, "🧠".repeat(64));
        assert_eq!(name.len(), 256);
        assert!(name.chars().count() <= 128);
        let validation = Command::new(env!("CARGO_BIN_EXE_neura"))
            .args(["label", "validate"])
            .arg(output)
            .arg("--json")
            .output()
            .unwrap();
        assert!(
            validation.status.success(),
            "{}",
            String::from_utf8_lossy(&validation.stderr)
        );
    }
}
