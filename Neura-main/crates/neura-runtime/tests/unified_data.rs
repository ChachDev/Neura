use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use neura_core::{CheckStatus, Source, check, modules, parser};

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
            "neura-runtime-unified-{}-{}-{time}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        let root = root.canonicalize().unwrap();
        assert_eq!(root.parent(), Some(temporary.as_path()));
        Self { root, temporary }
    }

    fn write(&self, name: &str, text: &str) -> PathBuf {
        let path = self.root.join(name);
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
                .is_some_and(|name| name.to_string_lossy().starts_with("neura-runtime-unified-"))
        {
            let _ = fs::remove_dir_all(&self.root);
        }
    }
}

fn training_data(extension: &str) -> String {
    match extension {
        "csv" => "\u{feff}x1,x2,target\r\n0,0,1\r\n1,0,3\r\n0,1,-2\r\n1,1,0\r\n2,1,2\r\n".into(),
        "tsv" => {
            "\u{feff}x1\tx2\ttarget\r\n0\t0\t1\r\n1\t0\t3\r\n0\t1\t-2\r\n1\t1\t0\r\n2\t1\t2\r\n"
                .into()
        }
        "jsonl" => concat!(
            "\u{feff}{\"target\":1,\"x2\":0,\"x1\":0}\r\n",
            "{\"x1\":1,\"target\":3,\"x2\":0}\r\n",
            "{\"x2\":1,\"x1\":0,\"target\":-2}\r\n",
            "{\"target\":0,\"x1\":1,\"x2\":1}\r\n",
            "{\"x1\":2,\"x2\":1,\"target\":2}\r\n"
        )
        .into(),
        _ => unreachable!("test fixture format"),
    }
}

#[test]
fn one_native_training_program_learns_all_formats_with_tail_batches_and_fresh_epochs() {
    for extension in ["csv", "tsv", "jsonl"] {
        let fixture = Fixture::new();
        fixture.write(&format!("train.{extension}"), &training_data(extension));
        fixture.write("main.nr", &format!(
            "fn loss[B](p: (Tensor[f32, 2, 1], Tensor[f32, 1]), x: Tensor[f32, B, 2], y: Tensor[f32, B, 1]) -> Tensor[f32]:\n    return mse(x @ p[0] + p[1], y)\nfn main() -> unit:\n    let data: Dataset = data_batches(\"train.{extension}\", \"x1,x2\", \"target\", 2)\n    var params = (zeros(2, 1), zeros(1))\n    var batches = 0\n    for epoch in range(100):\n        for batch in data:\n            let (x, y) = batch\n            let (value, gradients) = value_and_grad(loss, params, x, y)\n            params = sgd(params, gradients, 0.05)\n            batches = batches + 1\n    assert(batches == 300)\n    for batch in data:\n        let (x, y) = batch\n        assert(item(loss(params, x, y)) < 0.005)\n    print(\"unified training passed\")\n"
        ));
        let loaded = fixture.load();
        assert_eq!(
            neura_runtime::run(&loaded.source, &loaded.program).unwrap(),
            "unified training passed\n",
            "format {extension}"
        );
    }
}

#[test]
fn projected_column_order_and_shared_tail_dimension_match_across_formats() {
    for (extension, text) in [
        ("csv", "a,b,y,z\n1,10,2,20\n3,30,4,40\n5,50,6,60\n"),
        (
            "tsv",
            "a\tb\ty\tz\n1\t10\t2\t20\n3\t30\t4\t40\n5\t50\t6\t60\n",
        ),
        (
            "jsonl",
            "{\"a\":1,\"b\":10,\"y\":2,\"z\":20}\n{\"z\":40,\"y\":4,\"b\":30,\"a\":3}\n{\"b\":50,\"a\":5,\"z\":60,\"y\":6}\n",
        ),
    ] {
        let fixture = Fixture::new();
        fixture.write(&format!("values.{extension}"), text);
        fixture.write("main.nr", &format!(
            "fn total(data: Dataset) -> f32:\n    var result = 0.0\n    for batch in data:\n        let (x, y) = batch\n        let projection = x @ tensor([[1.0], [100.0]])\n        let targets = y @ tensor([[1.0], [100.0]])\n        assert(item(sum(targets - projection)) > 0.0)\n        result = result + item(sum(projection))\n    return result\nfn main() -> unit:\n    let data = data_batches(\"values.{extension}\", \"b,a\", \"z,y\", 2)\n    assert(total(data) == 990.0)\n    assert(total(data) == 990.0)\n"
        ));
        let loaded = fixture.load();
        neura_runtime::run(&loaded.source, &loaded.program).unwrap();
    }
}

#[test]
fn unified_reader_uses_the_imported_callsite_directory_and_reports_its_exact_span() {
    let fixture = Fixture::new();
    fixture.write("values.jsonl", "invalid root decoy\n");
    let data_path = fixture.write(
        "model/values.jsonl",
        "{\"x\":1,\"y\":2}\n{\"x\":\"bad\",\"y\":4}\n",
    );
    let text = "\u{feff}fn batches() -> Dataset:\r\n    let note = \"данные 🌍\"\r\n    return data_batches(\"values.jsonl\", \"x\", \"y\", 1)\r\n";
    let source_path = fixture.write("model/data.nr", text);
    fixture.write("main.nr", "from model.data import batches\nfn main() -> unit:\n    var seen = 0\n    for batch in batches():\n        seen = seen + 1\n");
    let loaded = fixture.load();
    let error = neura_runtime::run(&loaded.source, &loaded.program).unwrap_err();
    assert_eq!(error.phase, "runtime");
    assert!(error.code.starts_with("NR-DATA-"));
    let span = error.primary_span.as_ref().unwrap();
    assert_eq!(Path::new(&span.path), source_path);
    assert_eq!(span.byte_start, text.find("data_batches").unwrap());
    assert_eq!(span.source_sha256, Source::new("irrelevant", text).sha256);
    let actual = error.actual.as_ref().unwrap();
    assert_eq!(Path::new(actual["path"].as_str().unwrap()), data_path);
    assert_eq!(actual["row"], 2);
    assert_eq!(actual["column_name"], "x");
}

#[test]
fn every_format_charges_projected_numeric_cells_to_the_step_budget() {
    for extension in ["csv", "tsv", "jsonl"] {
        let fixture = Fixture::new();
        let data = match extension {
            "csv" => format!("x,y\n{}", "1,2\n".repeat(1000)),
            "tsv" => format!("x\ty\n{}", "1\t2\n".repeat(1000)),
            _ => "{\"x\":1,\"y\":2}\n".repeat(1000),
        };
        fixture.write(&format!("large.{extension}"), &data);
        fixture.write("main.nr", &format!("fn main() -> unit:\n    let data = data_batches(\"large.{extension}\", \"x\", \"y\", 1000)\n    for batch in data:\n        print(\"not reached\")\n"));
        let loaded = fixture.load();
        let error =
            neura_runtime::run_with_limit(&loaded.source, &loaded.program, 100).unwrap_err();
        assert_eq!(error.code, "NR-RUNTIME-003", "{extension}: {error:?}");
    }
}

#[test]
fn data_io_is_rejected_before_opening_files_even_when_the_checker_is_bypassed() {
    let source = Source::new(
        "effects.nr",
        "fn helper(p: Tensor[f32, 1]) -> Tensor[f32]:\n    let data = data_batches(\"must-not-open.jsonl\", \"x\", \"y\", 2)\n    return sum(p)\nfn loss(p: Tensor[f32, 1]) -> Tensor[f32]:\n    return helper(p)\nfn main() -> unit:\n    let result = value_and_grad(loss, zeros(1))\n",
    );
    let program = parser::parse(&source).unwrap();
    let error = neura_runtime::run(&source, &program).unwrap_err();
    assert_eq!(error.code, "NR-GRAD-109");
    assert!(error.message.contains("data_batches"));
}

#[test]
fn csv_batches_remains_a_comma_reader_instead_of_silently_switching_formats() {
    let fixture = Fixture::new();
    fixture.write("comma.jsonl", "x,y\n1,2\n");
    fixture.write("actual.jsonl", "{\"x\":1,\"y\":2}\n");
    fixture.write("main.nr", "fn main() -> unit:\n    let legacy = csv_batches(\"comma.jsonl\", \"x\", \"y\", 2)\n    for batch in legacy:\n        let (x, y) = batch\n        assert(item(sum(x)) == 1.0)\n    let rejected = csv_batches(\"actual.jsonl\", \"x\", \"y\", 2)\n");
    let loaded = fixture.load();
    let error = neura_runtime::run(&loaded.source, &loaded.program).unwrap_err();
    assert!(error.code.starts_with("NR-DATA-"));
    assert!(
        error.actual.as_ref().unwrap()["path"]
            .as_str()
            .unwrap()
            .ends_with("actual.jsonl")
    );
}

#[test]
fn unified_batch_allocation_limit_is_enforced_before_reading_the_source() {
    let fixture = Fixture::new();
    fixture.write("main.nr", "fn main() -> unit:\n    let data = data_batches(\"does-not-exist.jsonl\", \"x\", \"y\", 65537)\n");
    let loaded = fixture.load();
    let error = neura_runtime::run(&loaded.source, &loaded.program).unwrap_err();
    // NR-DATA-001 would be a file error: the bounded batch contract must fail first.
    assert_eq!(error.code, "NR-DATA-007");
}
