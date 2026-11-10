use neura_data::{
    DataConfig, DataReader, MAX_FIELD_BYTES, MAX_RECORD_BYTES, SourceFormat, detect_format,
    detect_format_for_columns,
};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

struct Fixture {
    root: PathBuf,
}
impl Fixture {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let parent = std::env::temp_dir().canonicalize().unwrap();
        let root = parent.join(format!(
            "neura-source-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        assert_eq!(root.parent(), Some(parent.as_path()));
        Self { root }
    }
    fn write(&self, name: &str, contents: impl AsRef<[u8]>) -> PathBuf {
        let path = self.root.join(name);
        fs::write(&path, contents).unwrap();
        path
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if self.root.parent() == std::env::temp_dir().canonicalize().ok().as_deref()
            && self
                .root
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("neura-source-"))
        {
            let _ = fs::remove_dir_all(&self.root);
        }
    }
}
fn names(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).into()).collect()
}
fn reader(
    path: &Path,
    format: SourceFormat,
    batch: usize,
) -> Result<DataReader, neura_data::DataError> {
    DataReader::open(
        path,
        &names(&["z", "x"]),
        &names(&["x", "y"]),
        batch,
        format,
    )
}

#[test]
fn csv_tsv_jsonl_have_equal_projection_partial_batches_and_reiteration() {
    let fixture = Fixture::new();
    let paths = [fixture.write("a.CSV", "x,z,y\n1,10,100\n2,20,200\n3,30,300\n"), fixture.write("b.TSV", "x\tz\ty\n1\t10\t100\n2\t20\t200\n3\t30\t300\n"), fixture.write("c.JSONL", "{\"x\":1,\"z\":10,\"y\":100}\n{\"y\":200,\"x\":2,\"z\":20}\n{\"z\":30,\"y\":300,\"x\":3}\n")];
    let mut reference = None;
    for (path, expected_format) in
        paths
            .iter()
            .zip([SourceFormat::Csv, SourceFormat::Tsv, SourceFormat::Jsonl])
    {
        let mut stream = reader(path, SourceFormat::Auto, 2).unwrap();
        assert_eq!(stream.format(), expected_format);
        assert_eq!(stream.config().format, expected_format);
        let a = stream.next_batch().unwrap().unwrap();
        let b = stream.next_batch().unwrap().unwrap();
        assert_eq!(a.features, [10.0, 1.0, 20.0, 2.0]);
        assert_eq!(a.targets, [1.0, 100.0, 2.0, 200.0]);
        assert_eq!(b.rows, 1);
        assert_eq!(b.features, [30.0, 3.0]);
        assert_eq!(b.targets, [3.0, 300.0]);
        assert!(stream.next_batch().unwrap().is_none());
        assert_eq!(
            (
                stream.rows_read(),
                stream.batches_read(),
                stream.numeric_values_copied()
            ),
            (3, 2, 12)
        );
        assert_eq!(stream.bytes_consumed(), fs::metadata(path).unwrap().len());
        assert_eq!(stream.stats().batch_capacity_elements, 8);
        assert_eq!(stream.stats().peak_batch_rows, 2);
        if let Some(expected) = &reference {
            assert_eq!(&(a.clone(), b.clone()), expected);
        } else {
            reference = Some((a.clone(), b));
        }
        stream.rewind().unwrap();
        assert_eq!(stream.rows_read(), 0);
        assert_eq!(stream.next_batch().unwrap().unwrap(), a);
        let mut independent = stream.config().open_reader().unwrap();
        assert_eq!(independent.next_batch().unwrap().unwrap(), a);
    }
}

#[test]
fn content_detection_is_bounded_unambiguous_and_extensions_are_authoritative() {
    let fixture = Fixture::new();
    for (body, format) in [
        ("x,y\n1,2\n", SourceFormat::Csv),
        ("x\ty\n1\t2\n", SourceFormat::Tsv),
        ("\u{feff}  {\"x\":1,\"y\":2}\n", SourceFormat::Jsonl),
    ] {
        let path = fixture.write("source.unknown", body);
        assert_eq!(detect_format(&path).unwrap(), format);
    }
    let ambiguous = fixture.write("mixed.data", "x,y\tz\n1,2\t3\n");
    assert_eq!(detect_format(&ambiguous).unwrap_err().code, "NR-DATA-009");
    assert_eq!(
        detect_format_for_columns(&ambiguous, &names(&["x"]), &names(&["y\tz"])).unwrap(),
        SourceFormat::Csv
    );
    let one_column = fixture.write("single.data", "x\n1\n");
    assert_eq!(detect_format(&one_column).unwrap_err().code, "NR-DATA-009");
    let renamed_json = fixture.write("wrong.csv", "{\"x\":1,\"y\":2}\n");
    assert_eq!(detect_format(&renamed_json).unwrap(), SourceFormat::Csv);
    assert!(
        DataReader::open(
            &renamed_json,
            &names(&["x"]),
            &names(&["y"]),
            2,
            SourceFormat::Auto
        )
        .is_err()
    );
    let explicit = fixture.write("numeric.bin", "x,y\n1,2\n");
    assert_eq!(
        DataReader::open(
            &explicit,
            &names(&["x"]),
            &names(&["y"]),
            2,
            SourceFormat::Csv
        )
        .unwrap()
        .format(),
        SourceFormat::Csv
    );
}

#[test]
fn tsv_preserves_quotes_bom_unicode_and_crlf_under_existing_limits() {
    let fixture = Fixture::new();
    let path = fixture.write("quoted.tsv", "\u{feff}\"x\tvalue\"\tother\ty\r\n1.5\t\"line one\r\nline two\"\t2.5\r\n3\t\"quote \"\"inside\"\"\"\t4");
    let mut stream = DataReader::open(
        &path,
        &names(&["x\tvalue"]),
        &names(&["y"]),
        10,
        SourceFormat::Tsv,
    )
    .unwrap();
    let batch = stream.next_batch().unwrap().unwrap();
    assert_eq!(batch.features, [1.5, 3.0]);
    assert_eq!(batch.targets, [2.5, 4.0]);
    assert_eq!(stream.bytes_consumed(), fs::metadata(&path).unwrap().len());
    let malformed = fixture.write("bad.tsv", "x\ty\n\"1\"junk\t2\n");
    let error = DataReader::open(
        &malformed,
        &names(&["x"]),
        &names(&["y"]),
        2,
        SourceFormat::Tsv,
    )
    .unwrap()
    .next_batch()
    .unwrap_err();
    assert_eq!(error.code, "NR-DATA-002");
    assert_eq!(error.row, Some(2));
}

#[test]
fn jsonl_bom_unicode_crlf_and_direct_f32_rounding_match_delimited_values() {
    let fixture = Fixture::new();
    let json = fixture.write(
        "данные.jsonl",
        "\u{feff}{\"цена\":1.0000000596046448,\"y\":2}\r\n{\"y\":4,\"цена\":3}",
    );
    let csv = fixture.write("данные.csv", "цена,y\r\n1.0000000596046448,2\r\n3,4");
    let mut a = DataReader::open(
        &json,
        &names(&["цена"]),
        &names(&["y"]),
        10,
        SourceFormat::Jsonl,
    )
    .unwrap();
    let mut b = DataReader::open(
        &csv,
        &names(&["цена"]),
        &names(&["y"]),
        10,
        SourceFormat::Csv,
    )
    .unwrap();
    assert_eq!(a.next_batch().unwrap(), b.next_batch().unwrap());
    assert_eq!(a.bytes_consumed(), fs::metadata(&json).unwrap().len());
}

#[test]
fn jsonl_rejects_duplicate_keys_types_blank_lines_and_schema_drift_locally() {
    let fixture = Fixture::new();
    for (bad, code, name) in [
        ("{\"x\":1,\"x\":2,\"y\":3}", "NR-DATA-004", Some("x")),
        ("{\"x\":1,\"\\u0078\":2,\"y\":3}", "NR-DATA-004", Some("x")),
        ("{\"x\":\"3\",\"y\":2}", "NR-DATA-006", Some("x")),
        ("{\"x\":null,\"y\":2}", "NR-DATA-006", Some("x")),
        ("{\"x\":true,\"y\":2}", "NR-DATA-006", Some("x")),
        ("{\"x\":[1],\"y\":2}", "NR-DATA-006", Some("x")),
        ("{\"x\":{},\"y\":2}", "NR-DATA-006", Some("x")),
        ("{\"x\":1e39,\"y\":2}", "NR-DATA-006", Some("x")),
        ("{\"x\":1,\"other\":2}", "NR-DATA-010", None),
        ("{\"x\":1,\"y\":2,\"extra\":3}", "NR-DATA-010", None),
        ("[1,2]", "NR-DATA-008", None),
        ("", "NR-DATA-008", None),
        ("{\"x\":1,\"y\":2,}", "NR-DATA-008", None),
        ("{\"x\":1,\"y\":2} false", "NR-DATA-008", None),
        ("{\"x\":\u{a0}1,\"y\":2}", "NR-DATA-006", Some("x")),
    ] {
        let path = fixture.write("bad.jsonl", format!("{{\"x\":1,\"y\":2}}\n{bad}\n"));
        let mut stream = DataReader::open(
            &path,
            &names(&["x"]),
            &names(&["y"]),
            1,
            SourceFormat::Jsonl,
        )
        .unwrap();
        assert!(stream.next_batch().unwrap().is_some());
        let error = stream.next_batch().unwrap_err();
        assert_eq!(error.code, code, "{bad}: {error}");
        assert_eq!(error.row, Some(2));
        assert_eq!(error.column_name.as_deref(), name);
        assert_eq!(error.path, path);
        assert_eq!(stream.next_batch().unwrap_err().code, error.code);
    }
}

#[test]
fn jsonl_rejects_utf8_oversized_lines_fields_and_invalid_config_before_io() {
    let fixture = Fixture::new();
    let invalid = fixture.write(
        "invalid.jsonl",
        b"{\"x\":1,\"y\":2}\n{\"x\":\xff,\"y\":3}\n",
    );
    let mut stream = DataReader::open(
        &invalid,
        &names(&["x"]),
        &names(&["y"]),
        1,
        SourceFormat::Jsonl,
    )
    .unwrap();
    stream.next_batch().unwrap();
    let error = stream.next_batch().unwrap_err();
    assert_eq!(error.code, "NR-DATA-003");
    assert_eq!(error.row, Some(2));
    for bytes in [
        vec![b' '; MAX_RECORD_BYTES + 1],
        format!("{{\"{}\":1,\"y\":2}}", "x".repeat(MAX_FIELD_BYTES)).into_bytes(),
        format!("{{\"x\":{},\"y\":2}}", "1".repeat(MAX_FIELD_BYTES + 1)).into_bytes(),
    ] {
        let path = fixture.write("large.jsonl", bytes);
        assert_eq!(
            DataReader::open(
                &path,
                &names(&["x"]),
                &names(&["y"]),
                1,
                SourceFormat::Jsonl
            )
            .err()
            .unwrap()
            .code,
            "NR-DATA-007"
        );
    }
    let missing = fixture.root.join("does-not-exist.unknown");
    assert_eq!(
        DataReader::open(
            &missing,
            &names(&["x"]),
            &names(&["y"]),
            0,
            SourceFormat::Auto
        )
        .err()
        .unwrap()
        .code,
        "NR-DATA-007"
    );
    let config = DataConfig {
        path: missing,
        feature_columns: names(&["x", "x"]),
        target_columns: names(&["y"]),
        batch_size: 1,
        format: SourceFormat::Auto,
    };
    assert_eq!(config.open_reader().err().unwrap().code, "NR-DATA-005");
}

#[test]
fn failed_jsonl_rewind_reopens_and_revalidates_without_retaining_file() {
    let fixture = Fixture::new();
    let path = fixture.write("a.jsonl", "{\"x\":1,\"y\":2}\n{\"x\":null,\"y\":3}\n");
    let mut stream = DataReader::open(
        &path,
        &names(&["x"]),
        &names(&["y"]),
        1,
        SourceFormat::Jsonl,
    )
    .unwrap();
    assert!(stream.bytes_read() <= 16384);
    assert_eq!(stream.rows_read(), 0);
    stream.next_batch().unwrap();
    assert!(stream.next_batch().is_err());
    fs::write(&path, "{\"y\":8,\"x\":4}\n").unwrap();
    stream.rewind().unwrap();
    assert_eq!(stream.rows_read(), 0);
    let batch = stream.next_batch().unwrap().unwrap();
    assert_eq!(batch.features, [4.0]);
    assert_eq!(batch.targets, [8.0]);
}

#[test]
fn large_jsonl_stream_keeps_fixed_batch_payload_and_reports_exact_copies() {
    use std::io::Write;
    let fixture = Fixture::new();
    let path = fixture.root.join("large.jsonl");
    let mut file = std::io::BufWriter::new(fs::File::create(&path).unwrap());
    for _ in 0..50_003 {
        writeln!(file, "{{\"x\":1,\"y\":2,\"unselected\":3}}").unwrap();
    }
    file.flush().unwrap();
    drop(file);
    assert!(fs::metadata(&path).unwrap().len() > MAX_RECORD_BYTES as u64);
    let mut stream = DataReader::open(
        &path,
        &names(&["x"]),
        &names(&["y"]),
        128,
        SourceFormat::Jsonl,
    )
    .unwrap();
    assert!(stream.bytes_read() <= 16_384);
    let mut rows = 0;
    while let Some(batch) = stream.next_batch().unwrap() {
        assert!(batch.rows <= 128);
        assert_eq!(batch.features.len() + batch.targets.len(), batch.rows * 2);
        rows += batch.rows;
    }
    assert_eq!(rows, 50_003);
    assert_eq!(stream.rows_read(), 50_003);
    assert_eq!(stream.batches_read(), 391);
    assert_eq!(stream.numeric_values_copied(), 100_006);
    assert_eq!(stream.stats().batch_capacity_elements, 256);
    assert_eq!(stream.stats().peak_batch_rows, 128);
    assert_eq!(stream.bytes_consumed(), fs::metadata(&path).unwrap().len());
}

#[test]
fn unselected_string_null_boolean_and_nested_metadata_match_csv_projection() {
    use std::io::Write;
    let fixture = Fixture::new();
    let csv_path = fixture.root.join("metadata.csv");
    let jsonl_path = fixture.root.join("metadata.jsonl");
    let mut csv = csv::Writer::from_path(&csv_path).unwrap();
    csv.write_record(["x", "y", "note", "optional", "enabled", "metadata"])
        .unwrap();
    let mut jsonl = fs::File::create(&jsonl_path).unwrap();
    for (x, y, enabled) in [(1.5, 2.0, true), (3.0, 4.5, false)] {
        let nested = serde_json::json!({"tags":["comma, quote \"",null,false,{"данные":"value } ]"}],"shape":{"width":20}});
        csv.write_record([
            x.to_string(),
            y.to_string(),
            "Текст, \"metadata\"".into(),
            "".into(),
            enabled.to_string(),
            nested.to_string(),
        ])
        .unwrap();
        writeln!(jsonl, "{}", serde_json::json!({"x":x,"y":y,"note":"Текст, \"metadata\"","optional":null,"enabled":enabled,"metadata":nested})).unwrap();
    }
    csv.flush().unwrap();
    drop(csv);
    drop(jsonl);
    let mut csv = DataReader::open(
        &csv_path,
        &names(&["x"]),
        &names(&["y"]),
        1,
        SourceFormat::Auto,
    )
    .unwrap();
    let mut jsonl = DataReader::open(
        &jsonl_path,
        &names(&["x"]),
        &names(&["y"]),
        1,
        SourceFormat::Auto,
    )
    .unwrap();
    while let Some(expected) = csv.next_batch().unwrap() {
        assert_eq!(jsonl.next_batch().unwrap(), Some(expected));
    }
    assert!(jsonl.next_batch().unwrap().is_none());
    assert_eq!(jsonl.numeric_values_copied(), 4);
    assert_eq!(jsonl.rows_read(), 2);
    assert_eq!(jsonl.headers().len(), 6);
    jsonl.rewind().unwrap();
    assert_eq!(jsonl.next_batch().unwrap().unwrap().features, [1.5]);
    for field in ["note", "optional", "enabled", "metadata"] {
        let error = DataReader::open(
            &jsonl_path,
            &names(&[field]),
            &names(&["y"]),
            1,
            SourceFormat::Jsonl,
        )
        .err()
        .unwrap();
        assert_eq!(error.code, "NR-DATA-006");
        assert_eq!(error.column_name.as_deref(), Some(field));
    }
}

#[test]
fn ignored_jsonl_metadata_still_enforces_depth_bytes_syntax_and_top_level_duplicates() {
    let fixture = Fixture::new();
    let nested = |depth| format!("{}0{}", "[".repeat(depth), "]".repeat(depth));
    let valid = fixture.write(
        "depth.jsonl",
        format!("{{\"x\":1,\"y\":2,\"meta\":{}}}\n", nested(64)),
    );
    let mut valid = DataReader::open(
        &valid,
        &names(&["x"]),
        &names(&["y"]),
        1,
        SourceFormat::Jsonl,
    )
    .unwrap();
    assert_eq!(valid.next_batch().unwrap().unwrap().features, [1.0]);
    for (body, code) in [
        (
            format!("{{\"x\":1,\"y\":2,\"meta\":{}}}", nested(65)),
            "NR-DATA-007",
        ),
        (
            format!(
                "{{\"x\":1,\"y\":2,\"meta\":\"{}\"}}",
                "a".repeat(MAX_FIELD_BYTES)
            ),
            "NR-DATA-007",
        ),
        ("{\"x\":1,\"y\":2,\"meta\":{\"a\":]}}".into(), "NR-DATA-008"),
        (
            "{\"x\":1,\"y\":2,\"meta\":null,\"m\\u0065ta\":false}".into(),
            "NR-DATA-004",
        ),
    ] {
        let path = fixture.write("bad-meta.jsonl", body);
        let error = DataReader::open(
            &path,
            &names(&["x"]),
            &names(&["y"]),
            1,
            SourceFormat::Jsonl,
        )
        .err()
        .unwrap();
        assert_eq!(error.code, code);
        assert_eq!(error.row, Some(1));
        assert_eq!(error.column_name.as_deref(), Some("meta"));
    }
}
