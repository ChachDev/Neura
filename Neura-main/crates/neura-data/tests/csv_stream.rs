use neura_data::{
    CsvDataset, MAX_BATCH_ELEMENTS, MAX_BATCH_SIZE, MAX_COLUMNS, MAX_FIELD_BYTES, csv_headers,
    inspect_csv, read_text_column,
};
use std::{
    fs,
    io::{BufWriter, Write},
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

struct FileFixture {
    directory: PathBuf,
    path: PathBuf,
}
impl FileFixture {
    fn new(bytes: impl AsRef<[u8]>) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "neura-csv-{}-{timestamp}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory).unwrap();
        let path = directory.join("данные with spaces.csv");
        fs::write(&path, bytes).unwrap();
        Self { directory, path }
    }
    fn dataset(&self, batch: usize) -> CsvDataset {
        CsvDataset::open(&self.path, &names(&["x"]), &names(&["y"]), batch).unwrap()
    }
}
impl Drop for FileFixture {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
        let _ = fs::remove_dir(&self.directory);
    }
}
fn names(values: &[&str]) -> Vec<String> {
    values.iter().map(|name| (*name).into()).collect()
}

#[test]
fn quoted_unicode_bom_crlf_and_embedded_newlines_are_decoded() {
    let file = FileFixture::new(
        "\u{feff}\"цена,руб\",note,target\r\n\"1.25\",\"line 1\r\nline 2 \"\"quoted\"\"\",2.5\r\n3.5,text,4.5",
    );
    let mut reader =
        CsvDataset::open(&file.path, &names(&["цена,руб"]), &names(&["target"]), 3).unwrap();
    assert_eq!(reader.headers(), ["цена,руб", "note", "target"]);
    let batch = reader.next_batch().unwrap().unwrap();
    assert_eq!(batch.rows, 2);
    assert_eq!(batch.features, [1.25, 3.5]);
    assert_eq!(batch.targets, [2.5, 4.5]);
    assert!(reader.next_batch().unwrap().is_none());
    assert_eq!(
        reader.bytes_consumed(),
        fs::metadata(&file.path).unwrap().len()
    );
    let preview = inspect_csv(&file.path, 1).unwrap();
    assert_eq!(preview.rows[0][1], "line 1\r\nline 2 \"quoted\"");
    assert_eq!(preview.has_more, Some(true));
}

#[test]
fn requested_order_overlap_and_partial_batches_are_preserved() {
    let file = FileFixture::new("x,z,y\n1,10,100\n2,20,200\n3,30,300\n");
    let mut reader =
        CsvDataset::open(&file.path, &names(&["z", "x"]), &names(&["x", "y"]), 2).unwrap();
    let a = reader.next_batch().unwrap().unwrap();
    assert_eq!(a.features, [10.0, 1.0, 20.0, 2.0]);
    assert_eq!(a.targets, [1.0, 100.0, 2.0, 200.0]);
    let b = reader.next_batch().unwrap().unwrap();
    assert_eq!((b.rows, b.feature_count, b.target_count), (1, 2, 2));
    assert_eq!(b.features, [30.0, 3.0]);
    assert!(reader.next_batch().unwrap().is_none());
    assert_eq!(
        (
            reader.rows_read(),
            reader.batches_read(),
            reader.numeric_values_copied()
        ),
        (3, 2, 12)
    );
    reader.rewind().unwrap();
    assert_eq!(reader.rows_read(), 0);
    assert_eq!(reader.next_batch().unwrap().unwrap(), a);
    let mut independent = reader.config().open_reader().unwrap();
    assert_eq!(independent.next_batch().unwrap().unwrap(), a);
}

#[test]
fn open_decodes_only_header_and_defers_bad_data() {
    let file = FileFixture::new("x,y\n1\"invalid,2\n");
    let mut reader = file.dataset(1);
    assert_eq!(reader.bytes_consumed(), 4);
    assert_eq!(reader.rows_read(), 0);
    let error = reader.next_batch().unwrap_err();
    assert_eq!(error.code, "NR-DATA-002");
    assert_eq!((error.row, error.column), (Some(2), Some(1)));
    assert_eq!(error.path, file.path);
    assert_eq!(reader.next_batch().unwrap_err().code, error.code);
}

#[test]
fn malformed_quotes_and_record_width_are_rejected_with_context() {
    for body in ["\"1,2\n", "1\"0,2\n", "\"1\"junk,2\n", "1,2,3\n", "1\n"] {
        let file = FileFixture::new(format!("x,y\n{body}"));
        let error = file.dataset(2).next_batch().unwrap_err();
        assert_eq!(error.code, "NR-DATA-002", "{body}: {error}");
        assert_eq!(error.row, Some(2));
    }
}

#[test]
fn numeric_failures_are_finite_f32_only_and_never_silently_skip_rows() {
    for bad in [
        "",
        "NaN",
        "inf",
        "-inf",
        "Infinity",
        "1e999",
        "hello",
        "\"1,000\"",
    ] {
        let file = FileFixture::new(format!("x,y\n1,2\n{bad},3\n"));
        let mut reader = file.dataset(2);
        let error = reader.next_batch().unwrap_err();
        assert_eq!(error.code, "NR-DATA-006", "{bad}: {error}");
        assert_eq!(
            (error.row, error.column, error.column_name.as_deref()),
            (Some(3), Some(1), Some("x"))
        );
        assert!(reader.next_batch().is_err());
        assert_eq!(reader.rows_read(), 1);
    }
    let file = FileFixture::new("x,y\n 1.25 , 2e-2 \n");
    let batch = file.dataset(1).next_batch().unwrap().unwrap();
    assert_eq!(batch.features, [1.25]);
    assert_eq!(batch.targets, [0.02]);
}

#[test]
fn headers_selections_and_configuration_are_validated() {
    for bytes in ["", "\n\r\n", "x,x\n1,2\n", ",y\n1,2\n", "\"  \",y\n1,2\n"] {
        let file = FileFixture::new(bytes);
        assert_eq!(
            CsvDataset::open(&file.path, &names(&["x"]), &names(&["y"]), 1)
                .err()
                .unwrap()
                .code,
            "NR-DATA-004"
        );
    }
    let file = FileFixture::new("x,y\n1,2\n");
    for (features, targets) in [
        (names(&[]), names(&["y"])),
        (names(&["x", "x"]), names(&["y"])),
        (names(&["missing"]), names(&["y"])),
    ] {
        assert_eq!(
            CsvDataset::open(&file.path, &features, &targets, 1)
                .err()
                .unwrap()
                .code,
            "NR-DATA-005"
        );
    }
    for batch in [0, MAX_BATCH_SIZE + 1, usize::MAX] {
        assert_eq!(
            CsvDataset::open(&file.path, &names(&["x"]), &names(&["y"]), batch)
                .err()
                .unwrap()
                .code,
            "NR-DATA-007"
        );
    }
    let wide = (0..MAX_BATCH_ELEMENTS / MAX_BATCH_SIZE + 1)
        .map(|i| format!("f{i}"))
        .collect::<Vec<_>>();
    assert_eq!(
        CsvDataset::open(&file.path, &wide, &names(&["y"]), MAX_BATCH_SIZE)
            .err()
            .unwrap()
            .code,
        "NR-DATA-007"
    );
}

#[test]
fn invalid_utf8_in_unselected_columns_is_rejected() {
    let file = FileFixture::new(b"x,y,note\r\n1,2,\xff\r\n");
    let error = file.dataset(1).next_batch().unwrap_err();
    assert_eq!(error.code, "NR-DATA-003");
    assert_eq!((error.row, error.column), (Some(2), Some(3)));
}

#[test]
fn bounded_fields_records_and_column_counts_apply_before_decoding() {
    let file = FileFixture::new(format!(
        "x,y,note\n1,2,{}\n",
        "a".repeat(MAX_FIELD_BYTES + 1)
    ));
    let error = file.dataset(1).next_batch().unwrap_err();
    assert_eq!(error.code, "NR-DATA-007");
    assert_eq!(error.column, Some(3));
    let header = (0..MAX_COLUMNS + 1)
        .map(|i| format!("h{i}"))
        .collect::<Vec<_>>()
        .join(",");
    let file = FileFixture::new(header);
    assert_eq!(csv_headers(&file.path).unwrap_err().code, "NR-DATA-007");
    let mut header = String::from("x,y");
    let mut row = String::from("1,2");
    for i in 0..17 {
        header.push_str(&format!(",note{i}"));
        row.push(',');
        row.push_str(&"a".repeat(MAX_FIELD_BYTES));
    }
    let file = FileFixture::new(format!("{header}\n{row}\n"));
    assert_eq!(
        file.dataset(1).next_batch().unwrap_err().code,
        "NR-DATA-007"
    );
}

#[test]
fn boundaries_blank_lines_and_header_only_files_are_handled() {
    let file = FileFixture::new("\n\r\nx,y\r\n\r\n1,2\r\n\r\n3,4\r\n");
    let batch = file.dataset(5).next_batch().unwrap().unwrap();
    assert_eq!(batch.features, [1.0, 3.0]);
    let file = FileFixture::new("x,y\r\n");
    assert!(file.dataset(5).next_batch().unwrap().is_none());
    let note = format!(
        "{}\r\n\"\"quoted\"\"{}",
        "a".repeat(8_190),
        "z".repeat(9_000)
    );
    let file = FileFixture::new(format!("x,note,y\r\n1,\"{note}\",2\r\n"));
    let batch = file.dataset(1).next_batch().unwrap().unwrap();
    assert_eq!(batch.targets, [2.0]);
}

#[test]
fn failed_reader_requires_rewind_and_revalidates_changed_files() {
    let file = FileFixture::new("x,y\nnot_numeric,2\n");
    let mut reader = file.dataset(1);
    assert!(reader.next_batch().is_err());
    fs::write(&file.path, "x,y\n3,4\n").unwrap();
    assert!(reader.next_batch().is_err());
    reader.rewind().unwrap();
    assert_eq!(reader.next_batch().unwrap().unwrap().features, [3.0]);
}

#[test]
fn text_import_and_preview_are_bounded_without_numeric_conversion() {
    let file = FileFixture::new("text,label\r\n\"привет, мир\",a\r\n\"multi\r\nline\",b\r\n");
    assert_eq!(
        read_text_column(&file.path, "text", 2).unwrap(),
        [(1, "привет, мир".into()), (2, "multi\r\nline".into())]
    );
    let headers = inspect_csv(&file.path, 0).unwrap();
    assert!(headers.rows.is_empty());
    assert_eq!(headers.has_more, None);
    assert_eq!(inspect_csv(&file.path, 2).unwrap().has_more, Some(false));
    assert!(inspect_csv(&file.path, 101).is_err());
    assert!(read_text_column(&file.path, "text", 5_001).is_err());
}

#[test]
fn streaming_scan_keeps_fixed_batch_payload_and_exact_row_copy_counts() {
    let file = FileFixture::new("");
    let mut output = BufWriter::new(fs::File::create(&file.path).unwrap());
    writeln!(output, "x,z,y").unwrap();
    for _ in 0..100_000 {
        writeln!(output, "1,2,3").unwrap();
    }
    output.flush().unwrap();
    drop(output);
    let file_bytes = fs::metadata(&file.path).unwrap().len();
    let mut reader =
        CsvDataset::open(&file.path, &names(&["x", "z"]), &names(&["y"]), 127).unwrap();
    assert_eq!(reader.bytes_consumed(), 6);
    assert!(reader.bytes_read() < file_bytes);
    let started = Instant::now();
    let mut total = 0;
    while let Some(batch) = reader.next_batch().unwrap() {
        assert!(batch.rows <= 127);
        assert_eq!(batch.features.len(), batch.rows * 2);
        assert_eq!(batch.targets.len(), batch.rows);
        total += batch.rows;
    }
    assert_eq!(total, 100_000);
    let stats = reader.stats();
    assert_eq!(
        (
            stats.rows_read,
            stats.batches_read,
            stats.numeric_values_copied
        ),
        (100_000, 788, 300_000)
    );
    assert_eq!(stats.batch_capacity_elements, 381);
    assert_eq!(stats.peak_batch_rows, 127);
    assert_eq!(
        (stats.bytes_read, stats.bytes_consumed),
        (file_bytes, file_bytes)
    );
    eprintln!(
        "streamed {} rows / {} batches / {} numeric copies in {:?}; payload cap {} bytes",
        stats.rows_read,
        stats.batches_read,
        stats.numeric_values_copied,
        started.elapsed(),
        stats.batch_capacity_elements * 4
    );
}

#[test]
fn csv_writer_roundtrip_preserves_quoted_text_and_unicode() {
    let file = FileFixture::new("");
    let mut writer = ::csv::Writer::from_path(&file.path).unwrap();
    writer.write_record(["x", "note", "y"]).unwrap();
    let alphabet = ['a', ',', '"', '\r', '\n', 'я', '🌍', ' '];
    let mut seed: u64 = 0xc5_51;
    let mut expected = Vec::new();
    for i in 1..=2_000 {
        let mut text = String::new();
        for _ in 0..i % 33 {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            text.push(alphabet[seed as usize % alphabet.len()]);
        }
        writer.write_record(["1", text.as_str(), "2"]).unwrap();
        expected.push((i, text));
    }
    writer.flush().unwrap();
    drop(writer);
    assert_eq!(
        read_text_column(&file.path, "note", 2_000).unwrap(),
        expected
    );
    let mut dataset = file.dataset(113);
    let mut rows = 0;
    while let Some(batch) = dataset.next_batch().unwrap() {
        rows += batch.rows;
    }
    assert_eq!(rows, 2_000);
}

#[test]
fn text_and_preview_cumulative_byte_limits_are_enforced() {
    let file = FileFixture::new("");
    let mut writer = BufWriter::new(fs::File::create(&file.path).unwrap());
    writeln!(writer, "text").unwrap();
    let text = "a".repeat(MAX_FIELD_BYTES - 2);
    for _ in 0..130 {
        writeln!(writer, "{text}").unwrap();
    }
    writer.flush().unwrap();
    drop(writer);
    assert_eq!(
        read_text_column(&file.path, "text", 130).unwrap_err().code,
        "NR-DATA-007"
    );
    assert_eq!(
        inspect_csv(&file.path, 100).unwrap_err().code,
        "NR-DATA-007"
    );
}

#[test]
fn error_serialization_preserves_the_public_flat_context() {
    let file = FileFixture::new("x,y\nNaN,2\n");
    let error = file.dataset(1).next_batch().unwrap_err();
    let value = serde_json::to_value(&error).unwrap();
    assert_eq!(value["code"], "NR-DATA-006");
    assert_eq!(value["row"], 2);
    assert_eq!(value["column"], 1);
    assert_eq!(value["column_name"], "x");
    let restored: neura_data::DataError = serde_json::from_value(value).unwrap();
    assert_eq!(restored.code, error.code);
    assert_eq!(restored.path, file.path);
}
