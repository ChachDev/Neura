use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use neura_core::{CheckStatus, Source, check, modules};

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Fixture {
    root: PathBuf,
    temporary: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let temporary = std::env::temp_dir().canonicalize().unwrap();
        let time = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = temporary.join(format!(
            "neura-runtime-csv-{}-{}-{time}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        let root = root.canonicalize().unwrap();
        assert_eq!(root.parent(), Some(temporary.as_path()));
        Self { root, temporary }
    }
    fn write(&self, path: &str, text: &str) -> PathBuf {
        let path = self.root.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, text).unwrap();
        path.canonicalize().unwrap()
    }
    fn load(&self) -> modules::LoadedProgram {
        let loaded = modules::load(self.root.join("main.nr")).unwrap();
        let checked = check(&loaded.source, &loaded.program);
        assert!(
            matches!(checked.status, CheckStatus::Verified | CheckStatus::Guarded),
            "{:?}",
            checked.diagnostics
        );
        loaded
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        if self.root.parent() == Some(self.temporary.as_path())
            && self
                .root
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("neura-runtime-csv-"))
        {
            let _ = fs::remove_dir_all(&self.root);
        }
    }
}

#[test]
fn learns_external_csv_over_one_hundred_epochs_including_partial_batches() {
    let fixture = Fixture::new();
    fixture.write(
        "train.csv",
        "x1,x2,target\n0,0,1\n1,0,3\n0,1,-2\n1,1,0\n2,1,2\n",
    );
    fixture.write("main.nr", "fn loss[B](p: (Tensor[f32, 2, 1], Tensor[f32, 1]), x: Tensor[f32, B, 2], y: Tensor[f32, B, 1]) -> Tensor[f32]:\n    return mse(x @ p[0] + p[1], y)\nfn main() -> unit:\n    let data: Dataset = csv_batches(\"train.csv\", \"x1,x2\", \"target\", 2)\n    var params = (zeros(2, 1), zeros(1))\n    var batches = 0\n    for epoch in range(100):\n        for batch in data:\n            let (x, y) = batch\n            let (value, gradients) = value_and_grad(loss, params, x, y)\n            params = sgd(params, gradients, 0.05)\n            batches = batches + 1\n    assert(batches == 300)\n    for batch in data:\n        let (x, y) = batch\n        assert(item(loss(params, x, y)) < 0.005)\n    print(\"CSV training passed\")\n");
    let loaded = fixture.load();
    assert_eq!(
        neura_runtime::run(&loaded.source, &loaded.program).unwrap(),
        "CSV training passed\n"
    );
}

#[test]
fn dataset_values_are_reiterable_through_function_arguments() {
    let fixture = Fixture::new();
    fixture.write("values.csv", "x,y\n1,2\n2,4\n3,6\n4,8\n5,10\n");
    fixture.write("main.nr", "fn total(data: Dataset) -> f32:\n    var value = 0.0\n    for batch in data:\n        let (x, y) = batch\n        value = value + item(sum(x))\n    return value\nfn main() -> unit:\n    let data = csv_batches(\"values.csv\", \"x\", \"y\", 2)\n    assert(total(data) == 15.0)\n    assert(total(data) == 15.0)\n    var count = 0\n    for epoch in range(3):\n        for batch in data:\n            count = count + 1\n    assert(count == 9)\n");
    let loaded = fixture.load();
    neura_runtime::run(&loaded.source, &loaded.program).unwrap();
}

#[test]
fn imported_dataset_paths_are_relative_to_the_declaring_source() {
    let fixture = Fixture::new();
    fixture.write("train.csv", "wrong,header\nnot,a-number\n");
    fixture.write("model/train.csv", "x,y\n1,2\n2,4\n3,6\n");
    fixture.write(
        "model/data.nr",
        "fn batches() -> Dataset:\n    return csv_batches(\"train.csv\", \"x\", \"y\", 2)\n",
    );
    fixture.write("main.nr", "from model.data import batches\nfn main() -> unit:\n    var total = 0.0\n    for batch in batches():\n        let (x, y) = batch\n        total = total + item(sum(y))\n    assert(total == 12.0)\n");
    let loaded = fixture.load();
    neura_runtime::run(&loaded.source, &loaded.program).unwrap();
}

#[test]
fn csv_parse_errors_include_data_coordinates_and_the_nr_creation_span() {
    let fixture = Fixture::new();
    let data_path = fixture.write("broken.csv", "x,y\n1,2\nbad,4\n");
    let text = "fn main() -> unit:\n    let data = csv_batches(\"broken.csv\", \"x\", \"y\", 2)\n    for batch in data:\n        print(\"not reached\")\n";
    let source_path = fixture.write("main.nr", text);
    let loaded = fixture.load();
    let error = neura_runtime::run(&loaded.source, &loaded.program).unwrap_err();
    assert!(error.code.starts_with("NR-DATA-"));
    assert_eq!(error.phase, "runtime");
    let span = error.primary_span.as_ref().unwrap();
    assert_eq!(Path::new(&span.path), source_path);
    assert_eq!(
        span.source_sha256,
        Source::new(source_path.to_string_lossy(), text).sha256
    );
    assert_eq!(span.byte_start, text.find("csv_batches").unwrap());
    let actual = error.actual.as_ref().unwrap();
    assert_eq!(actual["row"], 3);
    assert_eq!(actual["column"], 1);
    assert_eq!(actual["column_name"], "x");
    assert_eq!(Path::new(actual["path"].as_str().unwrap()), data_path);
}

#[test]
fn streaming_selected_values_are_charged_to_the_step_budget() {
    let fixture = Fixture::new();
    let mut data = "x,y\n".to_owned();
    for _ in 0..1000 {
        data.push_str("1,2\n");
    }
    fixture.write("large.csv", &data);
    fixture.write("main.nr", "fn main() -> unit:\n    let data = csv_batches(\"large.csv\", \"x\", \"y\", 1000)\n    for batch in data:\n        print(\"not reached\")\n");
    let loaded = fixture.load();
    let error = neura_runtime::run_with_limit(&loaded.source, &loaded.program, 100).unwrap_err();
    assert_eq!(error.code, "NR-RUNTIME-003");
}

#[test]
fn csv_header_validation_is_runtime_io() {
    let fixture = Fixture::new();
    fixture.write("train.csv", "x,y\n1,2\n");
    fixture.write(
        "main.nr",
        "fn main() -> unit:\n    let data = csv_batches(\"train.csv\", \"missing\", \"y\", 2)\n",
    );
    let loaded = fixture.load();
    let error = neura_runtime::run(&loaded.source, &loaded.program).unwrap_err();
    assert_eq!(error.code, "NR-DATA-005");
    assert_eq!(error.actual.as_ref().unwrap()["row"], 1);
    assert_eq!(error.actual.as_ref().unwrap()["column_name"], "missing");
}
