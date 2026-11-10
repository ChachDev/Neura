use neura_core::Diagnostic;
use neura_data::{
    DataReader, SourceFormat,
    annotations::{self, Annotation, Origin, Project, ReviewStatus, Sample, SampleKind, Target},
};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    fs::OpenOptions,
    io::{self, Write},
    path::{Path, PathBuf},
    time::Instant,
};

const HELP: &str = "Neura data and annotation tools\n\n  neura data inspect <file-or-folder> [--limit 10] [--json]\n  neura data scan <table> --features x1,x2 --targets y [--batch 256] [--format auto|csv|tsv|jsonl] [--mode stream|eager] [--json]\n  neura label create <project.json> (--classes cat,dog | --profile profile.json) [--input file-or-folder] [--text file.txt] [--image photo.jpg] [--video clip.mp4] [--audio sound.wav]\n  neura label import-csv <file.csv> <text-column> <project.json> (--classes positive,negative | --profile profile.json) [--limit 500]\n  neura label validate <project.json> [--json]\n  neura label suggest <project.json> <keyword-rules.json> [--json]\n  neura label import-proposals <project.json> <proposals.jsonl> [--json]\n  neura label export <project.json> <accepted.jsonl> [--json]\n  neura label export-profile <project.json> <new-profile.json> [--json]\n  neura label serve <project.json> [--port 0]\n\nTables: CSV, TSV, JSONL/NDJSON. Folder inspection is bounded and does not follow links.\n--input detects text/image/video/audio; repeat for mixed sources. Documents/unknown codecs require adapters.\nAll tools are local. Model/rule suggestions require review before accepted-only export.\n";

struct Failure {
    diagnostic: Diagnostic,
    exit: u8,
}
type Result<T> = std::result::Result<T, Failure>;

fn cli(message: impl Into<String>) -> Failure {
    Failure {
        diagnostic: Diagnostic::external("NR-CLI-001", "cli", message),
        exit: 2,
    }
}
fn label(error: annotations::ValidationError) -> Failure {
    Failure {
        diagnostic: Diagnostic::external(&error.code, "load", error.message.clone()).with_values(
            json!({"kind":"valid_annotation_project"}),
            serde_json::to_value(&error).expect("validation error serializes"),
        ),
        exit: 1,
    }
}
fn data(error: neura_data::DataError) -> Failure {
    Failure {
        diagnostic: Diagnostic::external(&error.code, "load", error.to_string()).with_values(
            json!({"kind":"valid_data_source"}),
            serde_json::to_value(&error).expect("data error serializes"),
        ),
        exit: 1,
    }
}
fn io_failure(error: io::Error) -> Failure {
    Failure {
        diagnostic: Diagnostic::external("NR-IO-007", "load", error.to_string()),
        exit: 2,
    }
}

struct Options {
    positional: Vec<String>,
    values: HashMap<String, Vec<String>>,
}
impl Options {
    fn parse(args: &[String], allowed: &[&str]) -> Result<Self> {
        let mut options = Self {
            positional: Vec::new(),
            values: HashMap::new(),
        };
        let mut args = args.iter();
        while let Some(argument) = args.next() {
            if argument == "--json" {
                continue;
            }
            if argument.starts_with('-') {
                if !allowed.contains(&argument.as_str()) {
                    return Err(cli(format!("Unknown option '{argument}'")));
                }
                let value = args
                    .next()
                    .ok_or_else(|| cli(format!("Expected value after {argument}")))?;
                if options.values.contains_key(argument)
                    && !["--input", "--text", "--image", "--video", "--audio"]
                        .contains(&argument.as_str())
                {
                    return Err(cli(format!("Repeated option {argument}")));
                }
                options
                    .values
                    .entry(argument.clone())
                    .or_default()
                    .push(value.clone());
            } else {
                options.positional.push(argument.clone());
            }
        }
        Ok(options)
    }
    fn count(&self, expected: usize) -> Result<()> {
        if self.positional.len() == expected {
            Ok(())
        } else {
            Err(cli(format!(
                "Expected {expected} paths/arguments; see 'neura label --help' or 'neura data --help'"
            )))
        }
    }
    fn value(&self, name: &str) -> Option<&str> {
        self.values
            .get(name)
            .and_then(|values| values.first())
            .map(String::as_str)
    }
    fn required(&self, name: &str) -> Result<&str> {
        self.value(name)
            .ok_or_else(|| cli(format!("Required option {name}")))
    }
    fn number(&self, name: &str, default: usize) -> Result<usize> {
        self.value(name).map_or(Ok(default), |value| {
            value
                .parse()
                .map_err(|_| cli(format!("{name} requires a nonnegative integer")))
        })
    }
}

fn names(value: &str) -> Result<Vec<String>> {
    let names: Vec<_> = value.split(',').map(str::trim).map(str::to_owned).collect();
    if names.iter().any(String::is_empty) {
        return Err(cli("Comma-separated names cannot be empty"));
    }
    Ok(names)
}

fn initial_labeling(
    options: &Options,
) -> Result<(Vec<String>, Option<annotations::LabelingConfig>)> {
    if let Some(path) = options.value("--profile") {
        if options.value("--classes").is_some() {
            return Err(cli("Use --profile or --classes, not both"));
        }
        let bytes = annotations::read_bounded(Path::new(path), 2 * 1024 * 1024).map_err(label)?;
        let profile: annotations::LabelingProfile = serde_json::from_slice(&bytes)
            .map_err(|error| cli(format!("Invalid labeling profile JSON: {error}")))?;
        annotations::validate_profile(&profile).map_err(label)?;
        Ok((profile.classes, profile.labeling))
    } else {
        Ok((names(options.required("--classes")?)?, None))
    }
}

fn new_project_path(value: &str) -> Result<PathBuf> {
    let path = Path::new(value);
    let parent = path
        .parent()
        .filter(|value| !value.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let parent = parent.canonicalize().map_err(io_failure)?;
    let name = path
        .file_name()
        .ok_or_else(|| cli("Project path must name a new JSON file"))?;
    Ok(parent.join(name))
}

fn project_name(path: &Path) -> String {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let mut name = String::new();
    for character in stem.chars().take(128) {
        if name.len() + character.len_utf8() > 256 {
            break;
        }
        name.push(character);
    }
    name
}

fn builder_limit(message: &str) -> Failure {
    label(annotations::ValidationError::new("NR-LABEL-004", message))
}

fn push_sample(samples: &mut Vec<Sample>, bytes: &mut usize, sample: Sample) -> Result<()> {
    // Each source is bounded before it reaches this function. Count its escaped
    // JSON too, so many small sources cannot accumulate an unbounded project.
    let size = serde_json::to_vec(&sample)
        .expect("a source sample serializes")
        .len();
    if samples.len() >= annotations::MAX_SAMPLES
        || size > annotations::MAX_PROJECT_BYTES.saturating_sub(*bytes)
    {
        return Err(builder_limit(
            "Project sources exceed the 8 MiB or 5000 sample limit; create a smaller project",
        ));
    }
    *bytes += size;
    samples.push(sample);
    Ok(())
}

fn push_proposal(output: &mut String, line: &str) -> Result<()> {
    if line.len().saturating_add(1) > annotations::MAX_PROJECT_BYTES.saturating_sub(output.len()) {
        return Err(builder_limit(
            "Generated proposals exceed 8 MiB; use fewer rules or a smaller project",
        ));
    }
    output.push_str(line);
    output.push('\n');
    Ok(())
}

fn create(options: &Options) -> Result<Value> {
    options.count(1)?;
    let output = new_project_path(&options.positional[0])?;
    let (classes, labeling) = initial_labeling(options)?;
    let mut samples = Vec::new();
    let mut sample_bytes = 0;
    let mut requested_sources = Vec::new();
    for (flag, kind) in [
        ("--text", SampleKind::Text),
        ("--image", SampleKind::Image),
        ("--video", SampleKind::Video),
        ("--audio", SampleKind::Audio),
    ] {
        for requested in options.values.get(flag).into_iter().flatten() {
            if requested_sources.len() >= annotations::MAX_SAMPLES {
                return Err(builder_limit("Project exceeds 5000 sources"));
            }
            requested_sources.push((requested.clone(), kind));
        }
    }
    let mut seen = std::collections::HashSet::new();
    for input in options.values.get("--input").into_iter().flatten() {
        let paths = crate::source_input::collect_files(Path::new(input)).map_err(io_failure)?;
        for path in paths {
            if !seen.insert(path.clone()) {
                continue;
            }
            if requested_sources.len() >= annotations::MAX_SAMPLES {
                return Err(builder_limit("Project exceeds 5000 sources"));
            }
            let source = crate::source_input::inspect_file(&path).map_err(io_failure)?;
            let kind = match source.kind {
                "text" => SampleKind::Text,
                "image" => SampleKind::Image,
                "video" => SampleKind::Video,
                "audio" => SampleKind::Audio,
                _ => {
                    return Err(cli(format!(
                        "Cannot annotate '{}' automatically ({}): {}. Use data_batches for numeric tables, import-csv for a text column, or an explicit --text/--image/--video/--audio adapter",
                        path.display(),
                        source.format,
                        source.adapter_note
                    )));
                }
            };
            requested_sources.push((path.to_string_lossy().into_owned(), kind));
        }
    }
    for (requested, kind) in requested_sources {
        if samples.len() >= annotations::MAX_SAMPLES {
            return Err(builder_limit("Project exceeds 5000 samples"));
        }
        let path = Path::new(&requested).canonicalize().map_err(io_failure)?;
        let id = format!("sample-{:04}", samples.len() + 1);
        let (text, asset, sha256) = if kind == SampleKind::Text {
            let bytes = annotations::read_bounded(&path, 256 * 1024).map_err(label)?;
            let sha256 = annotations::digest(&bytes);
            let text = String::from_utf8(bytes)
                .map_err(|error| cli(format!("Text source must be UTF-8: {error}")))?;
            (Some(text), None, sha256)
        } else {
            if crate::label_server::mime(&path, kind).is_none() {
                return Err(cli(format!(
                    "Unsupported {kind:?} extension: {}",
                    path.display()
                )));
            }
            let sha256 = annotations::hash_file(&path).map_err(label)?;
            let relative = path
                .strip_prefix(output.parent().unwrap_or(Path::new(".")))
                .unwrap_or(&path);
            (None, Some(relative.to_string_lossy().into_owned()), sha256)
        };
        let sample = Sample {
            id,
            kind,
            text,
            asset,
            sha256,
            source: Some(requested.clone()),
            annotations: Vec::new(),
        };
        push_sample(&mut samples, &mut sample_bytes, sample)?;
    }
    let project = Project {
        schema_version: 1,
        name: project_name(&output),
        classes,
        labeling,
        samples,
    };
    let hash = annotations::save(&output, &project, None).map_err(label)?;
    Ok(
        json!({"message_type":"label_project_created","schema_version":1,"path":output,"sha256":hash,"samples":project.samples.len()}),
    )
}

fn import_csv(options: &Options) -> Result<Value> {
    options.count(3)?;
    let (classes, labeling) = initial_labeling(options)?;
    let input = Path::new(&options.positional[0])
        .canonicalize()
        .map_err(io_failure)?;
    let output = new_project_path(&options.positional[2])?;
    let limit = options.number("--limit", 500)?;
    if limit == 0 || limit > annotations::MAX_SAMPLES {
        return Err(cli("--limit must be between 1 and 5000"));
    }
    let rows = neura_data::read_text_column(&input, &options.positional[1], limit).map_err(data)?;
    let mut samples = Vec::new();
    let mut sample_bytes = 0;
    for (row, text) in rows {
        let sample = Sample {
            id: format!("row-{row}"),
            kind: SampleKind::Text,
            sha256: annotations::digest(text.as_bytes()),
            text: Some(text),
            asset: None,
            source: Some(format!("{}#record={}", input.display(), row + 1)),
            annotations: Vec::new(),
        };
        push_sample(&mut samples, &mut sample_bytes, sample)?;
    }
    let project = Project {
        schema_version: 1,
        name: project_name(&output),
        classes,
        labeling,
        samples,
    };
    annotations::save(&output, &project, None).map_err(label)?;
    Ok(
        json!({"message_type":"label_project_created","schema_version":1,"path":output,"samples":project.samples.len(),"row_limit":limit}),
    )
}

fn suggest(options: &Options) -> Result<Value> {
    options.count(2)?;
    let path = Path::new(&options.positional[0]);
    let (project, hash) = annotations::load(path).map_err(label)?;
    let bytes =
        annotations::read_bounded(Path::new(&options.positional[1]), 256 * 1024).map_err(label)?;
    let rules: std::collections::BTreeMap<String, Vec<String>> = serde_json::from_slice(&bytes)
        .map_err(|error| {
            cli(format!(
                "Rules must map label names to lists of text keywords: {error}"
            ))
        })?;
    if rules.is_empty()
        || rules.len() > 128
        || rules.iter().any(|(name, words)| {
            !project.classes.contains(name)
                || words.is_empty()
                || words.len() > 256
                || words.iter().any(|word| word.is_empty() || word.len() > 256)
        })
    {
        return Err(cli(
            "Rules require declared label names and 1..256 nonempty keywords per class (at most 256 UTF-8 bytes each)",
        ));
    }
    let rules_hash = annotations::digest(&bytes);
    let rules: Vec<_> = rules
        .into_iter()
        .map(|(label, words)| {
            (
                label,
                words
                    .into_iter()
                    .map(|word| word.to_lowercase())
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let mut proposals = String::new();
    for sample in &project.samples {
        let Some(text) = &sample.text else {
            continue;
        };
        if sample
            .annotations
            .iter()
            .any(|value| value.status == ReviewStatus::Accepted && value.target == Target::Class)
        {
            continue;
        }
        let text = text.to_lowercase();
        for (label, words) in &rules {
            if !words.iter().any(|word| text.contains(word)) {
                continue;
            }
            let id = format!(
                "rule-{}",
                &annotations::digest(
                    format!("{}:{}:{label}:{rules_hash}", sample.id, sample.sha256).as_bytes()
                )[..24]
            );
            if sample.annotations.iter().any(|value| value.id == id) {
                continue;
            }
            let annotation = Annotation {
                id,
                label: label.clone(),
                status: ReviewStatus::Proposed,
                origin: Origin::Rule,
                confidence: None,
                producer: Some(format!("keywords@{}", &rules_hash[..16])),
                color: None,
                target: Target::Class,
            };
            push_proposal(&mut proposals, &json!({"sample_id":sample.id,"source_sha256":sample.sha256,"annotation":annotation}).to_string())?;
        }
    }
    let (edited, count) = annotations::merge_proposals(&project, &proposals).map_err(label)?;
    if count > 0 {
        annotations::save(path, &edited, Some(&hash)).map_err(label)?;
    }
    Ok(
        json!({"message_type":"label_proposals_imported","schema_version":1,"added":count,"origin":"rule","accepted_automatically":0}),
    )
}

fn scan(options: &Options) -> Result<Value> {
    options.count(1)?;
    let features = names(options.required("--features")?)?;
    let targets = names(options.required("--targets")?)?;
    let batch_size = options.number("--batch", 256)?;
    let format = match options.value("--format").unwrap_or("auto") {
        "auto" => SourceFormat::Auto,
        "csv" => SourceFormat::Csv,
        "tsv" => SourceFormat::Tsv,
        "jsonl" | "ndjson" => SourceFormat::Jsonl,
        _ => return Err(cli("--format must be auto, csv, tsv or jsonl")),
    };
    let mode = options.value("--mode").unwrap_or("stream");
    if !["stream", "eager"].contains(&mode) {
        return Err(cli("--mode must be stream or eager"));
    }
    let start = Instant::now();
    let mut reader = DataReader::open(
        Path::new(&options.positional[0]),
        &features,
        &targets,
        batch_size,
        format,
    )
    .map_err(data)?;
    let mut retained = Vec::new();
    let mut retained_values = 0usize;
    let mut checksum = 0.0f64;
    while let Some(batch) = reader.next_batch().map_err(data)? {
        checksum += batch
            .features
            .iter()
            .chain(&batch.targets)
            .map(|value| f64::from(*value))
            .sum::<f64>();
        if mode == "eager" {
            retained_values += batch.features.len() + batch.targets.len();
            if retained_values > 32_000_000 {
                return Err(cli(
                    "Eager benchmark reference is limited to 32000000 numeric values; use stream mode for larger data",
                ));
            }
            retained.push(batch);
        }
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let peak = process_peak_memory();
    std::hint::black_box(&retained);
    Ok(
        json!({"message_type":"data_scan","schema_version":1,"mode":mode,"format":reader.format(),
        "rows":reader.rows_read(),"batches":reader.batches_read(),"checksum":checksum,"elapsed_ms":elapsed_ms,
        "peak_working_set_bytes":peak,"stats":reader.stats()}),
    )
}

#[cfg(windows)]
fn process_peak_memory() -> Option<u64> {
    #[repr(C)]
    struct Counters {
        cb: u32,
        faults: u32,
        peak_working_set: usize,
        working_set: usize,
        peak_paged: usize,
        paged: usize,
        peak_nonpaged: usize,
        nonpaged: usize,
        pagefile: usize,
        peak_pagefile: usize,
    }
    #[link(name = "psapi")]
    unsafe extern "system" {
        fn GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            counters: *mut Counters,
            size: u32,
        ) -> i32;
    }
    let mut counters = Counters {
        cb: std::mem::size_of::<Counters>() as u32,
        faults: 0,
        peak_working_set: 0,
        working_set: 0,
        peak_paged: 0,
        paged: 0,
        peak_nonpaged: 0,
        nonpaged: 0,
        pagefile: 0,
        peak_pagefile: 0,
    };
    // GetCurrentProcess's documented pseudo-handle requires no ownership or close.
    // The initialized repr(C) structure stays live for the synchronous OS call.
    let result = unsafe {
        GetProcessMemoryInfo(
            (-1isize) as *mut _,
            &mut counters,
            std::mem::size_of::<Counters>() as u32,
        )
    };
    (result != 0).then_some(counters.peak_working_set as u64)
}
#[cfg(target_os = "linux")]
fn process_peak_memory() -> Option<u64> {
    std::fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| {
            line.strip_prefix("VmHWM:")
                .and_then(|value| value.split_whitespace().next()?.parse::<u64>().ok())
                .map(|kb| kb * 1024)
        })
}
#[cfg(not(any(windows, target_os = "linux")))]
fn process_peak_memory() -> Option<u64> {
    None
}

fn dispatch(args: &[String]) -> Result<Option<Value>> {
    let family = args.first().map(String::as_str).unwrap_or("");
    let command = args.get(1).map(String::as_str).unwrap_or("");
    let tail = args.get(2..).unwrap_or_default();
    let value = match (family, command) {
        ("data", "inspect") => {
            let options = Options::parse(tail, &["--limit"])?;
            options.count(1)?;
            let path = Path::new(&options.positional[0]);
            let limit = options.number("--limit", 10)?;
            if path.is_file()
                && path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("csv"))
            {
                let preview = neura_data::inspect_csv(path, limit).map_err(data)?;
                json!({"message_type":"data_preview","schema_version":1,"format":"csv","preview":preview})
            } else {
                crate::source_input::inspect(path, limit).map_err(io_failure)?
            }
        }
        ("data", "scan") => scan(&Options::parse(
            tail,
            &["--features", "--targets", "--batch", "--mode", "--format"],
        )?)?,
        ("label", "create") => create(&Options::parse(
            tail,
            &[
                "--classes",
                "--profile",
                "--input",
                "--text",
                "--image",
                "--video",
                "--audio",
            ],
        )?)?,
        ("label", "import-csv") => import_csv(&Options::parse(
            tail,
            &["--classes", "--profile", "--limit"],
        )?)?,
        ("label", "suggest") => suggest(&Options::parse(tail, &[])?)?,
        ("label", "validate") => {
            let options = Options::parse(tail, &[])?;
            options.count(1)?;
            let path = Path::new(&options.positional[0]);
            let (project, hash) = annotations::load(path).map_err(label)?;
            annotations::verify_assets(path, &project).map_err(label)?;
            json!({"message_type":"label_validation","schema_version":1,"sha256":hash,"report":annotations::validate(&project).map_err(label)?})
        }
        ("label", "import-proposals") => {
            let options = Options::parse(tail, &[])?;
            options.count(2)?;
            let path = Path::new(&options.positional[0]);
            let (original, hash) = annotations::load(path).map_err(label)?;
            let bytes = annotations::read_bounded(
                Path::new(&options.positional[1]),
                annotations::MAX_PROJECT_BYTES,
            )
            .map_err(label)?;
            let proposals = std::str::from_utf8(&bytes)
                .map_err(|error| cli(format!("Proposals must be UTF-8 JSONL: {error}")))?;
            let (edited, count) =
                annotations::merge_proposals(&original, proposals).map_err(label)?;
            if count > 0 {
                annotations::save(path, &edited, Some(&hash)).map_err(label)?;
            }
            json!({"message_type":"label_proposals_imported","schema_version":1,"added":count,"accepted_automatically":0})
        }
        ("label", "export-profile") => {
            let options = Options::parse(tail, &[])?;
            options.count(2)?;
            let (project, _) =
                annotations::load(Path::new(&options.positional[0])).map_err(label)?;
            let profile = annotations::profile_from_project(&project);
            annotations::validate_profile(&profile).map_err(label)?;
            let mut bytes = serde_json::to_vec_pretty(&profile)
                .map_err(|error| cli(format!("Cannot serialize labeling profile: {error}")))?;
            bytes.push(b'\n');
            if bytes.len() > 2 * 1024 * 1024 {
                return Err(builder_limit("Labeling profile exceeds 2 MiB"));
            }
            let mut output = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&options.positional[1])
                .map_err(io_failure)?;
            output.write_all(&bytes).map_err(io_failure)?;
            output.sync_all().map_err(io_failure)?;
            json!({"message_type":"label_profile_exported","schema_version":1,
                "classes":profile.classes.len(),"path":options.positional[1],
                "sha256":annotations::digest(&bytes)})
        }
        ("label", "export") => {
            let options = Options::parse(tail, &[])?;
            options.count(2)?;
            let (project, _) =
                annotations::load(Path::new(&options.positional[0])).map_err(label)?;
            annotations::verify_assets(Path::new(&options.positional[0]), &project)
                .map_err(label)?;
            let mut output = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&options.positional[1])
                .map_err(io_failure)?;
            let mut count = 0;
            for mut sample in project.samples {
                sample
                    .annotations
                    .retain(|annotation| annotation.status == ReviewStatus::Accepted);
                if sample.annotations.is_empty() {
                    continue;
                }
                if sample.kind != SampleKind::Text {
                    sample.asset = Some(
                        annotations::asset_path(Path::new(&options.positional[0]), &sample)
                            .map_err(label)?
                            .to_string_lossy()
                            .into_owned(),
                    );
                }
                let mut row = serde_json::to_value(sample).expect("sample serializes");
                row["schema_version"] = json!(1);
                writeln!(output, "{row}").map_err(io_failure)?;
                count += 1;
            }
            output.sync_all().map_err(io_failure)?;
            json!({"message_type":"label_exported","schema_version":1,"samples":count,"path":options.positional[1],"accepted_only":true})
        }
        ("label", "serve") => {
            let options = Options::parse(tail, &["--port"])?;
            options.count(1)?;
            if args.iter().any(|value| value == "--json") {
                return Err(cli(
                    "label serve prints a browser URL; --json is not supported",
                ));
            }
            let port = u16::try_from(options.number("--port", 0)?)
                .map_err(|_| cli("--port must be between 0 and 65535"))?;
            crate::label_server::serve(Path::new(&options.positional[0]), port).map_err(
                |error| Failure {
                    diagnostic: Diagnostic::external("NR-LABEL-050", "load", error.to_string()),
                    exit: 2,
                },
            )?;
            return Ok(None);
        }
        _ => return Err(cli("Unknown data/label command; use --help")),
    };
    Ok(Some(value))
}

pub fn execute(args: &[String]) -> io::Result<u8> {
    if args.len() == 1
        || args
            .get(1)
            .is_some_and(|value| value == "--help" || value == "-h")
    {
        io::stdout().lock().write_all(HELP.as_bytes())?;
        return Ok(0);
    }
    let json_mode = args.iter().any(|value| value == "--json");
    match dispatch(args) {
        Ok(Some(value)) => {
            let text = if json_mode {
                value.to_string()
            } else {
                render_human(&value)
            };
            writeln!(io::stdout().lock(), "{text}")?;
            Ok(0)
        }
        Ok(None) => Ok(0),
        Err(error) => {
            crate::write_diagnostic(&error.diagnostic, json_mode, false)?;
            Ok(error.exit)
        }
    }
}

fn render_human(value: &Value) -> String {
    let number = |key: &str| value[key].as_u64().unwrap_or(0);
    let path = value["path"].as_str().unwrap_or("");
    match value["message_type"].as_str().unwrap_or("") {
        "data_sources" => {
            let mut text = format!(
                "Источников: {}. Показано: {}\n",
                number("files"),
                number("shown")
            );
            for source in value["sources"].as_array().into_iter().flatten() {
                text.push_str(&format!(
                    "{} · {} · {} байт\n  {}\n",
                    source["path"].as_str().unwrap_or(""),
                    source["format"].as_str().unwrap_or(""),
                    source["bytes"],
                    source["adapter_note"].as_str().unwrap_or("")
                ));
            }
            if value["truncated"].as_bool().unwrap_or(false) {
                text.push_str("Показана часть источников; --limit до 100.\n");
            }
            text
        }
        "label_project_created" => format!(
            "Создан проект разметки: {path}\nОбразцов: {}\nОткрыть: neura label serve \"{path}\"",
            number("samples")
        ),
        "label_proposals_imported" => format!(
            "Добавлено предложений: {}. Проверьте их в студии разметки; они ещё не подтверждены.",
            number("added")
        ),
        "label_exported" => format!(
            "Экспортировано образцов с подтверждёнными метками: {}\nФайл: {path}",
            number("samples")
        ),
        "label_profile_exported" => format!(
            "Сохранён профиль разметки: {path}\nКлассов: {}. Источники и метки в профиль не входят.",
            number("classes")
        ),
        "label_validation" => {
            let report = &value["report"];
            format!(
                "Проект проверен. Образцов: {}\nТекст: {}, фото: {}, видео: {}, аудио: {}\nПодтверждено: {}, предложено: {}, отклонено: {}\nГрупп с одинаковым содержимым: {}",
                report["samples"],
                report["text_samples"],
                report["image_samples"],
                report["video_samples"],
                report["audio_samples"],
                report["accepted"],
                report["proposed"],
                report["rejected"],
                report["duplicate_content_groups"]
                    .as_array()
                    .map_or(0, Vec::len)
            )
        }
        "data_preview" => {
            let preview = &value["preview"];
            let clean = |text: &str| {
                text.chars()
                    .map(|ch| if ch.is_control() { ' ' } else { ch })
                    .take(160)
                    .collect::<String>()
            };
            let mut text = format!("CSV: {}\n", preview["path"].as_str().unwrap_or(""));
            if let Some(headers) = preview["headers"].as_array() {
                text.push_str(
                    &headers
                        .iter()
                        .map(|header| clean(header.as_str().unwrap_or("")))
                        .collect::<Vec<_>>()
                        .join(" | "),
                );
            }
            for row in preview["rows"].as_array().into_iter().flatten() {
                text.push('\n');
                if let Some(cells) = row.as_array() {
                    text.push_str(
                        &cells
                            .iter()
                            .map(|cell| clean(cell.as_str().unwrap_or("")))
                            .collect::<Vec<_>>()
                            .join(" | "),
                    );
                }
            }
            text
        }
        "data_scan" => format!(
            "Прочитано строк: {}, батчей: {}\nВремя: {:.2} мс\nПиковая память процесса: {}\nРежим: {}",
            number("rows"),
            number("batches"),
            value["elapsed_ms"].as_f64().unwrap_or(0.0),
            value["peak_working_set_bytes"]
                .as_u64()
                .map(|bytes| format!("{:.2} MiB", bytes as f64 / 1048576.0))
                .unwrap_or_else(|| "недоступна на этой платформе".into()),
            value["mode"].as_str().unwrap_or("")
        ),
        _ => value.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proposal_buffer_refuses_the_first_over_budget_line_without_mutation() {
        let line = "x".repeat(4095);
        let mut output = String::new();
        let capacity = annotations::MAX_PROJECT_BYTES / (line.len() + 1);
        for _ in 0..capacity {
            assert!(push_proposal(&mut output, &line).is_ok());
        }
        assert_eq!(output.len(), annotations::MAX_PROJECT_BYTES);
        let before = annotations::digest(output.as_bytes());
        let error = push_proposal(&mut output, &line).err().unwrap();
        assert_eq!(error.diagnostic.code, "NR-LABEL-004");
        assert_eq!(annotations::digest(output.as_bytes()), before);
        assert_eq!(output.len(), annotations::MAX_PROJECT_BYTES);
    }
}
