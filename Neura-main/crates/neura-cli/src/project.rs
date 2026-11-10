use neura_core::Diagnostic;
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};

// Preserve v1 receipts: main.nr is both the reusable trainer and default entry.
// model.nr supplies its statically checked initialization/loss contract.
pub const FILES: &[(&str, &str)] = &[
    ("main.nr", include_str!("../templates/main.nr")),
    ("model.nr", include_str!("../templates/model.nr")),
    ("train.csv", include_str!("../templates/train.csv")),
    (
        "validation.csv",
        include_str!("../templates/validation.csv"),
    ),
    ("predict.nr", include_str!("../templates/predict.nr")),
    ("README.md", include_str!("../templates/README.md")),
];

pub fn create(path: &Path) -> Result<PathBuf, Diagnostic> {
    // create_dir is exclusive: existing directories, files and symlinks are
    // rejected before any project file is opened.
    fs::create_dir(path).map_err(|error| {
        Diagnostic::external(
            "NR-IO-003",
            "load",
            format!("cannot create project '{}': {error}; use a new directory inside an existing parent", path.display()),
        )
    })?;
    for (name, content) in FILES {
        let result = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path.join(name))
            .and_then(|mut file| file.write_all(content.as_bytes()));
        if let Err(error) = result {
            return Err(Diagnostic::external(
                "NR-IO-004",
                "load",
                format!(
                    "project '{}' is incomplete: cannot write '{name}': {error}; created files were retained",
                    path.display()
                ),
            ));
        }
    }
    fs::canonicalize(path).map_err(|error| {
        Diagnostic::external(
            "NR-IO-005",
            "load",
            format!(
                "project files created, but cannot resolve '{}': {error}",
                path.display()
            ),
        )
    })
}
