use neura_data::annotations::{self, Project, SampleKind};
use serde_json::json;
use std::{
    collections::HashMap,
    fs::File,
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::Mutex,
    time::SystemTime,
};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

struct Asset {
    path: PathBuf,
    length: u64,
    modified: Option<SystemTime>,
    mime: &'static str,
}

pub fn mime(path: &Path, kind: SampleKind) -> Option<&'static str> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    match (kind, extension.as_str()) {
        (SampleKind::Image, "png") => Some("image/png"),
        (SampleKind::Image, "jpg" | "jpeg") => Some("image/jpeg"),
        (SampleKind::Image, "webp") => Some("image/webp"),
        (SampleKind::Image, "gif") => Some("image/gif"),
        (SampleKind::Image, "avif") => Some("image/avif"),
        (SampleKind::Image, "svg") => Some("image/svg+xml"),
        (SampleKind::Video, "mp4" | "m4v") => Some("video/mp4"),
        (SampleKind::Video, "webm") => Some("video/webm"),
        (SampleKind::Video, "ogv" | "ogg") => Some("video/ogg"),
        (SampleKind::Audio, "wav" | "wave") => Some("audio/wav"),
        (SampleKind::Audio, "mp3") => Some("audio/mpeg"),
        (SampleKind::Audio, "m4a" | "mp4") => Some("audio/mp4"),
        (SampleKind::Audio, "aac") => Some("audio/aac"),
        (SampleKind::Audio, "ogg" | "oga" | "opus") => Some("audio/ogg"),
        (SampleKind::Audio, "flac") => Some("audio/flac"),
        (SampleKind::Audio, "webm") => Some("audio/webm"),
        _ => None,
    }
}

fn header(name: &str, value: &str) -> Header {
    Header::from_bytes(name, value).expect("fixed HTTP header or validated ASCII value")
}

fn headers(content_type: &str, html: bool) -> Vec<Header> {
    vec![
        header("Content-Type", content_type),
        header("Cache-Control", "no-store"),
        header("X-Content-Type-Options", "nosniff"),
        header("Referrer-Policy", "no-referrer"),
        header(
            "Content-Security-Policy",
            if html {
                "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' blob:; media-src 'self' blob:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
            } else {
                "default-src 'none'; frame-ancestors 'none'; sandbox"
            },
        ),
    ]
}

fn json_response(
    request: Request,
    status: u16,
    value: serde_json::Value,
    etag: Option<&str>,
) -> io::Result<()> {
    let mut response =
        Response::from_data(serde_json::to_vec(&value)?).with_status_code(StatusCode(status));
    for value in headers("application/json; charset=utf-8", false) {
        response.add_header(value);
    }
    if let Some(etag) = etag {
        response.add_header(header("ETag", &format!("\"{etag}\"")));
    }
    request.respond(response)
}

fn reject(request: Request, status: u16, message: impl Into<String>) -> io::Result<()> {
    json_response(request, status, json!({"error":message.into()}), None)
}

fn get_header<'a>(request: &'a Request, name: &'static str) -> Option<&'a str> {
    request
        .headers()
        .iter()
        .find(|header| header.field.equiv(name))
        .map(|header| header.value.as_str())
}

fn authorized(request: &Request, token: &str) -> bool {
    let bearer =
        get_header(request, "Authorization").and_then(|value| value.strip_prefix("Bearer "));
    let query = request.url().split_once('?').and_then(|(_, query)| {
        query
            .split('&')
            .find_map(|part| part.strip_prefix("token="))
    });
    bearer.or(query).is_some_and(|candidate| {
        candidate.len() == token.len()
            && candidate
                .bytes()
                .zip(token.bytes())
                .fold(0, |diff, (left, right)| diff | (left ^ right))
                == 0
    })
}

fn current(path: &Path, baseline: &Project) -> Result<(Project, String), String> {
    let (project, etag) = annotations::load(path).map_err(|error| error.to_string())?;
    // Taxonomy and authoring settings can change during the session; the
    // allowlisted source identities and ordering remain fixed.
    annotations::validate_source_edit(baseline, &project).map_err(|error| error.to_string())?;
    Ok((project, etag))
}

fn parse_range(value: &str, length: u64) -> Option<(u64, u64)> {
    if length == 0 {
        return None;
    }
    let (start, end) = value.strip_prefix("bytes=")?.split_once('-')?;
    if start.is_empty() {
        let suffix: u64 = end.parse().ok()?;
        return (suffix > 0).then(|| (length.saturating_sub(suffix), length - 1));
    }
    let start: u64 = start.parse().ok()?;
    let end = if end.is_empty() {
        length - 1
    } else {
        end.parse::<u64>().ok()?.min(length - 1)
    };
    (start < length && start <= end).then_some((start, end))
}

fn serve_asset(request: Request, asset: &Asset) -> io::Result<()> {
    let mut file = match File::open(&asset.path) {
        Ok(file) => file,
        Err(error) => return reject(request, 409, error.to_string()),
    };
    let metadata = file.metadata()?;
    if metadata.len() != asset.length || metadata.modified().ok() != asset.modified {
        return reject(
            request,
            409,
            "Source media changed; reimport it and restart the annotation session",
        );
    }
    let range = get_header(&request, "Range").map(str::to_owned);
    let (start, end, status) = match range {
        Some(value) => match parse_range(&value, asset.length) {
            Some((start, end)) => (start, end, 206),
            None => {
                let mut response = Response::from_string("Range not satisfiable")
                    .with_status_code(StatusCode(416));
                response.add_header(header(
                    "Content-Range",
                    &format!("bytes */{}", asset.length),
                ));
                return request.respond(response);
            }
        },
        None if asset.length > 0 => (0, asset.length - 1, 200),
        None => (0, 0, 200),
    };
    let count = if asset.length == 0 {
        0
    } else {
        end - start + 1
    };
    file.seek(SeekFrom::Start(start))?;
    let mut response_headers = headers(asset.mime, false);
    response_headers.push(header("Accept-Ranges", "bytes"));
    if status == 206 {
        response_headers.push(header(
            "Content-Range",
            &format!("bytes {start}-{end}/{}", asset.length),
        ));
    }
    // Response owns the limited file reader. Video bytes are copied in bounded
    // transport chunks; the asset is never materialized as one Vec or base64.
    let response = Response::new(
        StatusCode(status),
        response_headers,
        file.take(count),
        Some(count as usize),
        None,
    )
    // All allowlisted files/ranges have a known length. Keep Content-Length on
    // HEAD too: waveform clients check it before a bounded GET/decode. This
    // changes transfer framing only; the file is still read in transport chunks.
    .with_chunked_threshold(usize::MAX);
    request.respond(response)
}

fn handle(
    mut request: Request,
    path: &Path,
    baseline: &Project,
    assets: &HashMap<String, Asset>,
    token: &str,
    host: &str,
    project_lock: &Mutex<()>,
) -> io::Result<()> {
    if get_header(&request, "Host") != Some(host) {
        return reject(request, 403, "Invalid Host header");
    }
    let expected_origin = format!("http://{host}");
    if get_header(&request, "Origin").is_some_and(|origin| origin != expected_origin) {
        return reject(request, 403, "Cross-origin requests are disabled");
    }
    let route = request.url().split('?').next().unwrap_or("").to_owned();
    if request.method() == &Method::Get && route == "/" {
        let mut response =
            Response::from_data(include_bytes!("../assets/label-studio.html").as_slice());
        for value in headers("text/html; charset=utf-8", true) {
            response.add_header(value);
        }
        return request.respond(response);
    }
    if !authorized(&request, token) {
        return reject(
            request,
            401,
            "Session token is required; open the complete URL printed by Neura",
        );
    }
    // Serialize project reads/saves across workers, while media delivery proceeds
    // independently. Two edits with the same ETag cannot both replace a project.
    let configuration_edit = route == "/api/project/configuration";
    let _project_guard = if route == "/api/project" || configuration_edit {
        Some(
            project_lock
                .lock()
                .map_err(|_| io::Error::other("Project lock poisoned"))?,
        )
    } else {
        None
    };
    if request.method() == &Method::Get && route == "/api/project" {
        return match current(path, baseline) {
            Ok((project, etag)) => {
                json_response(request, 200, serde_json::to_value(project)?, Some(&etag))
            }
            Err(error) => reject(request, 409, error),
        };
    }
    if request.method() == &Method::Post && (route == "/api/project" || configuration_edit) {
        if get_header(&request, "Content-Type")
            .is_none_or(|value| value.split(';').next() != Some("application/json"))
        {
            return reject(request, 415, "Expected application/json");
        }
        let expected = match get_header(&request, "If-Match") {
            Some(value) => value.to_owned(),
            None => {
                return reject(
                    request,
                    428,
                    "If-Match is required; refresh the project before saving",
                );
            }
        };
        let (original, etag) = match current(path, baseline) {
            Ok(value) => value,
            Err(error) => return reject(request, 409, error),
        };
        if expected != format!("\"{etag}\"") {
            return reject(
                request,
                409,
                "Project changed on disk; refresh before saving",
            );
        }
        let mut bytes = Vec::new();
        request
            .as_reader()
            .take(annotations::MAX_PROJECT_BYTES as u64 + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() > annotations::MAX_PROJECT_BYTES {
            return reject(request, 413, "Project exceeds 8 MiB");
        }
        let project: Project = match serde_json::from_slice(&bytes) {
            Ok(value) => value,
            Err(error) => return reject(request, 422, error.to_string()),
        };
        let validation = if configuration_edit {
            annotations::validate_configuration_edit(&original, &project)
        } else {
            annotations::validate_edit(&original, &project)
        };
        if let Err(error) = validation {
            return reject(request, 422, error.to_string());
        }
        return match annotations::save(path, &project, Some(&etag)) {
            Ok(etag) => json_response(request, 200, serde_json::to_value(project)?, Some(&etag)),
            Err(error) => reject(request, 409, error.to_string()),
        };
    }
    if matches!(request.method(), Method::Get | Method::Head) && route.starts_with("/asset/") {
        return match assets.get(&route[7..]) {
            Some(asset) => serve_asset(request, asset),
            None => reject(request, 404, "Unknown media sample"),
        };
    }
    reject(request, 404, "Unknown route")
}

pub fn serve(path: &Path, port: u16) -> Result<(), Box<dyn std::error::Error>> {
    let path = path.canonicalize()?;
    let (baseline, _) = annotations::load(&path)?;
    let mut assets = HashMap::new();
    for sample in &baseline.samples {
        if sample.kind == SampleKind::Text {
            continue;
        }
        let asset = annotations::asset_path(&path, sample)?;
        let metadata = asset.metadata()?;
        let mime = mime(&asset, sample.kind).ok_or("Unsupported image/video extension")?;
        assets.insert(
            sample.id.clone(),
            Asset {
                path: asset,
                length: metadata.len(),
                modified: metadata.modified().ok(),
                mime,
            },
        );
    }
    // Capture metadata before hashing all sources. If an earlier asset changes
    // while a later large file is hashed, delivery must reject that change.
    annotations::verify_assets(&path, &baseline)?;
    let mut secret = [0u8; 32];
    getrandom::fill(&mut secret).map_err(|error| io::Error::other(error.to_string()))?;
    let token: String = secret.iter().map(|byte| format!("{byte:02x}")).collect();
    let server =
        Server::http(("127.0.0.1", port)).map_err(|error| io::Error::other(error.to_string()))?;
    let address = server
        .server_addr()
        .to_ip()
        .ok_or("Expected local IP listener")?;
    let host = address.to_string();
    writeln!(io::stdout().lock(), "http://{host}/#token={token}")?;
    io::stdout().flush()?;
    writeln!(
        io::stderr().lock(),
        "Neura Label Studio: local session; Ctrl+C to stop. {} samples.",
        baseline.samples.len()
    )?;
    let project_lock = Mutex::new(());
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for request in server.incoming_requests() {
                    // A disconnected media consumer is normal during navigation.
                    // Tokens and private media paths are not logged.
                    let _ = handle(
                        request,
                        &path,
                        &baseline,
                        &assets,
                        &token,
                        &host,
                        &project_lock,
                    );
                }
            });
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn byte_ranges_support_seek_suffix_and_reject_invalid_or_multiple_ranges() {
        assert_eq!(parse_range("bytes=10-19", 100), Some((10, 19)));
        assert_eq!(parse_range("bytes=10-", 100), Some((10, 99)));
        assert_eq!(parse_range("bytes=-10", 100), Some((90, 99)));
        assert_eq!(parse_range("bytes=-200", 100), Some((0, 99)));
        for value in [
            "bytes=100-",
            "bytes=20-10",
            "bytes=-0",
            "bytes=0-2,4-6",
            "items=0-1",
        ] {
            assert_eq!(parse_range(value, 100), None);
        }
        assert_eq!(parse_range("bytes=0-0", 0), None);
    }
}
