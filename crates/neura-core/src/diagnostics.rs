use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    pub fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }
    pub fn join(self, other: Self) -> Self {
        Self {
            start: self.start.min(other.start),
            end: self.end.max(other.end),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Source {
    pub path: String,
    text: String,
    pub sha256: String,
    origins: Vec<SourceOrigin>,
    positions: Vec<PositionCheckpoint>,
}

// Sparse Unicode checkpoints bound each lookup to at most 63 scalar values,
// including very long lines. Display coordinates preserve CRLF and BOM rules.
#[derive(Clone, Debug)]
struct PositionCheckpoint {
    byte: usize,
    line: usize,
    column: usize,
    previous_cr: bool,
}

impl PositionCheckpoint {
    fn advance(&mut self, ch: char) {
        match ch {
            '\r' => {
                self.line += 1;
                self.column = 1;
            }
            '\n' => {
                if !self.previous_cr {
                    self.line += 1;
                }
                self.column = 1;
            }
            _ => self.column += 1,
        }
        self.previous_cr = ch == '\r';
    }
}

#[derive(Clone, Debug)]
struct SourceOrigin {
    start: usize,
    source: Box<Source>,
}

impl Source {
    /// Return the immutable UTF-8 source text. Construct a new `Source` to
    /// change its contents and rebuild the source hash and position index.
    ///
    /// ```
    /// use neura_core::Source;
    /// let source = Source::new("example.nr", "fn main() -> unit:\n    return\n");
    /// assert!(source.text().starts_with("fn main"));
    /// ```
    ///
    /// Direct mutation would invalidate cached UTF-8 positions and is forbidden:
    ///
    /// ```compile_fail,E0616
    /// use neura_core::Source;
    /// let mut source = Source::new("example.nr", "original");
    /// source.text.push_str(" changed");
    /// ```
    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn new(path: impl Into<String>, text: impl Into<String>) -> Self {
        let text = text.into();
        let sha256 = format!("{:x}", Sha256::digest(text.as_bytes()));
        let mut position = PositionCheckpoint {
            byte: 0,
            line: 1,
            column: 1,
            previous_cr: false,
        };
        let mut positions = vec![position.clone()];
        let start = if text.starts_with('\u{feff}') { 3 } else { 0 };
        if start != 0 {
            position.byte = start;
            positions.push(position.clone());
        }
        for (index, (offset, ch)) in text[start..].char_indices().enumerate() {
            position.advance(ch);
            position.byte = start + offset + ch.len_utf8();
            if (index + 1) % 64 == 0 {
                positions.push(position.clone());
            }
        }
        Self {
            path: path.into(),
            text,
            sha256,
            origins: Vec::new(),
            positions,
        }
    }

    /// Give each source a disjoint byte range while retaining its original
    /// identity. Spans in a checked program use these virtual byte positions.
    pub fn bundle(files: Vec<Source>) -> (Self, Vec<usize>) {
        let path = files
            .first()
            .map(|file| file.path.clone())
            .unwrap_or_default();
        let mut text = String::new();
        let mut offsets = Vec::with_capacity(files.len());
        let mut origins = Vec::with_capacity(files.len());
        for file in files {
            if !origins.is_empty() {
                text.push('\n');
            }
            let start = text.len();
            offsets.push(start);
            text.push_str(&file.text);
            origins.push(SourceOrigin {
                start,
                source: Box::new(file),
            });
        }
        let mut source = Self::new(path, text);
        source.origins = origins;
        (source, offsets)
    }

    fn origin(&self, byte: usize) -> Option<&SourceOrigin> {
        let index = self.origins.partition_point(|origin| origin.start <= byte);
        index.checked_sub(1).map(|index| &self.origins[index])
    }

    pub fn position(&self, byte: usize) -> (usize, usize) {
        if let Some(origin) = self.origin(byte) {
            return origin.source.position(byte - origin.start);
        }
        let mut boundary = byte.min(self.text.len());
        while !self.text.is_char_boundary(boundary) {
            boundary -= 1;
        }
        let index = self
            .positions
            .partition_point(|point| point.byte <= boundary)
            - 1;
        let mut position = self.positions[index].clone();
        for ch in self.text[position.byte..boundary].chars() {
            position.advance(ch);
        }
        (position.line, position.column)
    }
    pub fn source_span(&self, span: Span) -> SourceSpan {
        if let Some(origin) = self.origin(span.start) {
            let length = origin.source.text.len();
            return origin.source.source_span(Span::new(
                (span.start - origin.start).min(length),
                span.end.saturating_sub(origin.start).min(length),
            ));
        }
        let (line_start, column_start) = self.position(span.start);
        let (line_end, column_end) = self.position(span.end);
        SourceSpan {
            path: self.path.clone(),
            source_sha256: self.sha256.clone(),
            byte_start: span.start,
            byte_end: span.end,
            line_start,
            column_start,
            line_end,
            column_end,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_index_matches_reference_at_every_byte_and_bounds_scan_distance() {
        let text = format!(
            "\u{feff}{}\r\n{}",
            "а🧠x\r\ny\rz\n".repeat(20),
            "я".repeat(1000)
        );
        let source = Source::new("large.nr", &text);
        for byte in 0..=text.len() {
            let mut boundary = byte;
            while !text.is_char_boundary(boundary) {
                boundary -= 1;
            }
            let prefix = text[..boundary]
                .strip_prefix('\u{feff}')
                .unwrap_or(&text[..boundary]);
            let mut expected = PositionCheckpoint {
                byte: 0,
                line: 1,
                column: 1,
                previous_cr: false,
            };
            for ch in prefix.chars() {
                expected.advance(ch);
            }
            assert_eq!(source.position(byte), (expected.line, expected.column));
            let index = source
                .positions
                .partition_point(|point| point.byte <= boundary)
                - 1;
            assert!(text[source.positions[index].byte..boundary].chars().count() < 64);
        }
    }

    #[test]
    fn source_spans_use_utf8_bytes_and_unicode_scalar_columns() {
        let text = "let имя = \"🧠\"\r\nx\r\n";
        let source = Source::new("unicode.nr", text);
        let emoji = text.find('🧠').unwrap();
        assert_eq!(source.position(emoji), (1, 12));
        assert_eq!(source.position(emoji + '🧠'.len_utf8()), (1, 13));
        assert_eq!(source.position(text.find('x').unwrap()), (2, 1));
        assert_eq!(source.position(text.len()), (3, 1));
        let span = source.source_span(Span::new(emoji, emoji + 4));
        assert_eq!(span.byte_end - span.byte_start, 4);
        assert_eq!(span.column_end - span.column_start, 1);
        assert_eq!(span.source_sha256.len(), 64);
    }

    #[test]
    fn bom_is_in_byte_offsets_and_hash_but_not_display_columns() {
        let source = Source::new("bom.nr", "\u{feff}fn main() -> unit:\r\n    return\r\n");
        assert_eq!(source.position(3), (1, 1));
        assert_eq!(source.source_span(Span::new(3, 5)).byte_start, 3);
        assert_ne!(
            source.sha256,
            Source::new("plain.nr", source.text.trim_start_matches('\u{feff}')).sha256
        );
    }

    #[test]
    fn positions_match_lexer_newlines_for_cr_lf_crlf_unicode_and_bom() {
        let text = "\u{feff}имя\r🧠\r\nx\ny\rz";
        let source = Source::new("mixed.nr", text);
        for (needle, expected) in [
            ("имя", (1, 1)),
            ("🧠", (2, 1)),
            ("x", (3, 1)),
            ("y", (4, 1)),
            ("z", (5, 1)),
        ] {
            assert_eq!(source.position(text.find(needle).unwrap()), expected);
        }
        let emoji = text.find('🧠').unwrap();
        assert_eq!(source.position(emoji + 4), (2, 2));
        assert_eq!(source.source_span(Span::new(3, 9)).byte_end, 9);
        assert_eq!(source.sha256, Source::new("same.nr", text).sha256);
    }

    #[test]
    fn bundled_spans_keep_original_utf8_offsets_hashes_and_lines() {
        let first = Source::new("main.nr", "fn main() -> unit:\n    return\n");
        let second = Source::new("модель.nr", "\u{feff}first\r\nимя 🧠\r\n");
        let original_hash = second.sha256.clone();
        let local = second.text.find('🧠').unwrap();
        let (bundle, offsets) = Source::bundle(vec![first, second]);
        let span = bundle.source_span(Span::new(offsets[1] + local, offsets[1] + local + 4));
        assert_eq!(span.path, "модель.nr");
        assert_eq!(span.source_sha256, original_hash);
        assert_eq!((span.byte_start, span.byte_end), (local, local + 4));
        assert_eq!(
            (span.line_start, span.column_start, span.column_end),
            (2, 5, 6)
        );
        assert_eq!(bundle.position(offsets[1] + 3), (1, 1));
    }

    #[test]
    fn bundle_boundaries_empty_files_and_nested_bundles_are_unambiguous() {
        let (nested, inner_offsets) = Source::bundle(vec![
            Source::new("empty.nr", ""),
            Source::new("last.nr", "end"),
        ]);
        let (bundle, offsets) = Source::bundle(vec![Source::new("first.nr", "a"), nested]);
        assert_eq!(bundle.source_span(Span::new(1, 1)).path, "first.nr");
        assert_eq!(
            bundle.source_span(Span::new(offsets[1], offsets[1])).path,
            "empty.nr"
        );
        let end = offsets[1] + inner_offsets[1] + 3;
        let span = bundle.source_span(Span::new(end, end));
        assert_eq!(
            (span.path.as_str(), span.byte_start, span.column_start),
            ("last.nr", 3, 4)
        );
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct SourceSpan {
    pub path: String,
    pub source_sha256: String,
    pub byte_start: usize,
    pub byte_end: usize,
    pub line_start: usize,
    pub column_start: usize,
    pub line_end: usize,
    pub column_end: usize,
}

#[derive(Clone, Debug, Serialize)]
#[serde(transparent)]
pub struct Diagnostic(Box<DiagnosticData>);

#[derive(Clone, Debug, Serialize)]
pub struct DiagnosticData {
    pub message_type: &'static str,
    pub schema_version: u32,
    pub code: String,
    pub phase: String,
    pub severity: &'static str,
    pub message: String,
    pub primary_span: Option<SourceSpan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actual: Option<Value>,
}

impl std::ops::Deref for Diagnostic {
    type Target = DiagnosticData;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for Diagnostic {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Diagnostic {
    pub fn error(
        source: &Source,
        span: Span,
        code: &str,
        phase: &str,
        message: impl Into<String>,
    ) -> Self {
        Self(Box::new(DiagnosticData {
            message_type: "diagnostic",
            schema_version: 1,
            code: code.into(),
            phase: phase.into(),
            severity: "error",
            message: message.into(),
            primary_span: Some(source.source_span(span)),
            expected: None,
            actual: None,
        }))
    }
    pub fn external(code: &str, phase: &str, message: impl Into<String>) -> Self {
        Self(Box::new(DiagnosticData {
            message_type: "diagnostic",
            schema_version: 1,
            code: code.into(),
            phase: phase.into(),
            severity: "error",
            message: message.into(),
            primary_span: None,
            expected: None,
            actual: None,
        }))
    }
    pub fn with_values(mut self, expected: Value, actual: Value) -> Self {
        self.expected = Some(expected);
        self.actual = Some(actual);
        self
    }
    pub fn render(&self) -> String {
        match &self.primary_span {
            Some(span) => format!(
                "{}:{}:{}: {}: {}",
                span.path, span.line_start, span.column_start, self.code, self.message
            ),
            None => format!("{}: {}", self.code, self.message),
        }
    }
}
