use crate::diagnostics::{Diagnostic, Source, Span};

const MAX_NESTING: usize = 128;
const MAX_DIAGNOSTICS: usize = 64;
const MAX_IDENTIFIER_BYTES: usize = 256;

#[derive(Clone, Debug, PartialEq)]
pub enum TokenKind {
    Ident(String),
    Int(String),
    Float(f32),
    Str(String),
    Fn,
    Type,
    From,
    Import,
    As,
    Let,
    Var,
    Return,
    If,
    Else,
    For,
    In,
    True,
    False,
    And,
    Or,
    Not,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Colon,
    Comma,
    Dot,
    Arrow,
    Equal,
    Plus,
    Minus,
    Star,
    Slash,
    At,
    EqEq,
    NotEq,
    Less,
    LessEq,
    Greater,
    GreaterEq,
    Newline,
    Indent,
    Dedent,
    Eof,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

/// Tokenize without executing code. Offsets always refer to the original UTF-8 source.
pub fn lex(source: &Source) -> Result<Vec<Token>, Vec<Diagnostic>> {
    Lexer::new(source).run()
}

struct Lexer<'a> {
    source: &'a Source,
    pos: usize,
    tokens: Vec<Token>,
    errors: Vec<Diagnostic>,
    indents: Vec<usize>,
    brackets: Vec<(char, Span)>,
    line_start: bool,
    logical_line_has_tokens: bool,
}

impl<'a> Lexer<'a> {
    fn new(source: &'a Source) -> Self {
        Self {
            source,
            pos: if source.text().starts_with('\u{feff}') {
                3
            } else {
                0
            },
            tokens: Vec::new(),
            errors: Vec::new(),
            indents: vec![0],
            brackets: Vec::new(),
            line_start: true,
            logical_line_has_tokens: false,
        }
    }

    fn run(mut self) -> Result<Vec<Token>, Vec<Diagnostic>> {
        while self.pos < self.source.text().len() && self.errors.len() < MAX_DIAGNOSTICS {
            if self.line_start {
                self.indentation();
                if self.pos >= self.source.text().len() {
                    break;
                }
            }
            let start = self.pos;
            let Some(ch) = self.peek() else {
                break;
            };
            match ch {
                ' ' => {
                    self.bump();
                }
                '\t' => {
                    self.bump();
                    self.error(
                        Span::new(start, self.pos),
                        "NR-LEX-002",
                        "Tabs are not allowed; use spaces for indentation and spacing.",
                    );
                }
                '\n' | '\r' => self.newline(),
                '#' => {
                    while !matches!(self.peek(), None | Some('\n' | '\r')) {
                        self.bump();
                    }
                }
                'a'..='z' | 'A'..='Z' | '_' => self.identifier(),
                '0'..='9' => self.number(),
                '.' if self.peek_next().is_some_and(|c| c.is_ascii_digit()) => self.number(),
                '.' => {
                    self.bump();
                    self.push(TokenKind::Dot, start);
                }
                '\'' | '"' => self.string(ch),
                '(' | '[' => {
                    self.bump();
                    if self.brackets.len() >= MAX_NESTING {
                        self.error(
                            Span::new(start, self.pos),
                            "NR-LEX-004",
                            "Delimiter nesting exceeds the supported limit.",
                        );
                    }
                    self.brackets.push((ch, Span::new(start, self.pos)));
                    self.push(
                        if ch == '(' {
                            TokenKind::LParen
                        } else {
                            TokenKind::LBracket
                        },
                        start,
                    );
                }
                ')' | ']' => {
                    self.bump();
                    let expected = if ch == ')' { '(' } else { '[' };
                    match self.brackets.pop() {
                        Some((open, _)) if open == expected => {}
                        Some(_) => self.error(
                            Span::new(start, self.pos),
                            "NR-LEX-004",
                            "Closing delimiter does not match its opening delimiter.",
                        ),
                        None => self.error(
                            Span::new(start, self.pos),
                            "NR-LEX-004",
                            "Closing delimiter has no matching opening delimiter.",
                        ),
                    }
                    self.push(
                        if ch == ')' {
                            TokenKind::RParen
                        } else {
                            TokenKind::RBracket
                        },
                        start,
                    );
                }
                ':' => {
                    self.bump();
                    self.push(TokenKind::Colon, start);
                }
                ',' => {
                    self.bump();
                    self.push(TokenKind::Comma, start);
                }
                '+' => {
                    self.bump();
                    self.push(TokenKind::Plus, start);
                }
                '-' => {
                    self.bump();
                    let kind = if self.take('>') {
                        TokenKind::Arrow
                    } else {
                        TokenKind::Minus
                    };
                    self.push(kind, start);
                }
                '*' => {
                    self.bump();
                    self.push(TokenKind::Star, start);
                }
                '/' => {
                    self.bump();
                    self.push(TokenKind::Slash, start);
                }
                '@' => {
                    self.bump();
                    self.push(TokenKind::At, start);
                }
                '=' => {
                    self.bump();
                    let kind = if self.take('=') {
                        TokenKind::EqEq
                    } else {
                        TokenKind::Equal
                    };
                    self.push(kind, start);
                }
                '!' => {
                    self.bump();
                    if self.take('=') {
                        self.push(TokenKind::NotEq, start);
                    } else {
                        self.error(
                            Span::new(start, self.pos),
                            "NR-LEX-001",
                            "Unexpected '!'; use 'not' for boolean negation.",
                        );
                    }
                }
                '<' | '>' => {
                    self.bump();
                    let equal = self.take('=');
                    let kind = match (ch, equal) {
                        ('<', false) => TokenKind::Less,
                        ('<', true) => TokenKind::LessEq,
                        (_, false) => TokenKind::Greater,
                        (_, true) => TokenKind::GreaterEq,
                    };
                    self.push(kind, start);
                }
                c if c.is_alphabetic() => self.identifier(),
                _ => {
                    self.bump();
                    self.error(
                        Span::new(start, self.pos),
                        "NR-LEX-001",
                        format!("Unexpected character {ch:?}."),
                    );
                }
            }
        }
        for (_, span) in std::mem::take(&mut self.brackets) {
            self.error(
                span,
                "NR-LEX-004",
                "Opening delimiter is not closed before end of file.",
            );
        }
        let end = self.source.text().len();
        if self.logical_line_has_tokens {
            self.tokens.push(Token {
                kind: TokenKind::Newline,
                span: Span::new(end, end),
            });
        }
        while self.indents.len() > 1 {
            self.indents.pop();
            self.tokens.push(Token {
                kind: TokenKind::Dedent,
                span: Span::new(end, end),
            });
        }
        self.tokens.push(Token {
            kind: TokenKind::Eof,
            span: Span::new(end, end),
        });
        if self.errors.is_empty() {
            Ok(self.tokens)
        } else {
            Err(self.errors)
        }
    }

    fn indentation(&mut self) {
        let start = self.pos;
        let mut width = 0;
        while let Some(c) = self.peek() {
            if c == ' ' {
                width += 1;
                self.bump();
            } else if c == '\t' {
                let tab = self.pos;
                self.bump();
                self.error(
                    Span::new(tab, self.pos),
                    "NR-LEX-002",
                    "Tabs are not allowed; indent with spaces.",
                );
            } else {
                break;
            }
        }
        self.line_start = false;
        if !self.brackets.is_empty() || matches!(self.peek(), None | Some('#' | '\r' | '\n')) {
            return;
        }
        let previous = self.indents.last().copied().unwrap_or(0);
        if width > previous {
            if self.indents.len() >= MAX_NESTING {
                self.error(
                    Span::new(start, self.pos),
                    "NR-LEX-003",
                    "Indentation nesting exceeds the supported limit.",
                );
            }
            self.indents.push(width);
            self.tokens.push(Token {
                kind: TokenKind::Indent,
                span: Span::new(start, self.pos),
            });
        } else if width < previous {
            while self.indents.last().copied().unwrap_or(0) > width {
                self.indents.pop();
                self.tokens.push(Token {
                    kind: TokenKind::Dedent,
                    span: Span::new(start, self.pos),
                });
            }
            if self.indents.last().copied().unwrap_or(0) != width {
                self.error(
                    Span::new(start, self.pos),
                    "NR-LEX-003",
                    "Dedent must match an earlier indentation level.",
                );
            }
        }
    }

    fn newline(&mut self) {
        let start = self.pos;
        if self.take('\r') {
            self.take('\n');
        } else {
            self.bump();
        }
        if self.brackets.is_empty() && self.logical_line_has_tokens {
            self.tokens.push(Token {
                kind: TokenKind::Newline,
                span: Span::new(start, self.pos),
            });
            self.logical_line_has_tokens = false;
        }
        self.line_start = true;
    }

    fn identifier(&mut self) {
        let start = self.pos;
        self.bump();
        while self.peek().is_some_and(|c| c == '_' || c.is_alphanumeric()) {
            self.bump();
        }
        let text = &self.source.text()[start..self.pos];
        // Scan the complete identifier, but do not allocate its String or echo
        // its spelling when it exceeds the source-token resource contract.
        if text.len() > MAX_IDENTIFIER_BYTES {
            self.error(
                Span::new(start, self.pos),
                "NR-UNSUPPORTED-016",
                "Identifier exceeds the 256 UTF-8 byte limit.",
            );
            return;
        }
        let kind = match text {
            "fn" => TokenKind::Fn,
            "type" => TokenKind::Type,
            "from" => TokenKind::From,
            "import" => TokenKind::Import,
            "as" => TokenKind::As,
            "let" => TokenKind::Let,
            "var" => TokenKind::Var,
            "return" => TokenKind::Return,
            "if" => TokenKind::If,
            "else" => TokenKind::Else,
            "for" => TokenKind::For,
            "in" => TokenKind::In,
            "true" => TokenKind::True,
            "false" => TokenKind::False,
            "and" => TokenKind::And,
            "or" => TokenKind::Or,
            "not" => TokenKind::Not,
            _ => TokenKind::Ident(text.into()),
        };
        self.push(kind, start);
    }

    fn number(&mut self) {
        let start = self.pos;
        while self.peek().is_some_and(|c| c.is_ascii_digit() || c == '_') {
            self.bump();
        }
        let mut floating = false;
        if self.take('.') {
            floating = true;
            while self.peek().is_some_and(|c| c.is_ascii_digit() || c == '_') {
                self.bump();
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            floating = true;
            self.bump();
            if matches!(self.peek(), Some('+' | '-')) {
                self.bump();
            }
            while self.peek().is_some_and(|c| c.is_ascii_digit() || c == '_') {
                self.bump();
            }
        }
        let raw = &self.source.text()[start..self.pos];
        let valid_underscores = raw.as_bytes().iter().enumerate().all(|(i, b)| {
            *b != b'_'
                || (i > 0
                    && i + 1 < raw.len()
                    && raw.as_bytes()[i - 1].is_ascii_digit()
                    && raw.as_bytes()[i + 1].is_ascii_digit())
        });
        let normalized = raw.replace('_', "");
        if !valid_underscores {
            self.error(
                Span::new(start, self.pos),
                "NR-LEX-006",
                "Numeric underscores must occur between digits.",
            );
        } else if floating {
            match normalized.parse::<f32>() {
                Ok(value) if value.is_finite() => self.push(TokenKind::Float(value), start),
                _ => self.error(
                    Span::new(start, self.pos),
                    "NR-LEX-006",
                    "Invalid or out-of-range f32 literal.",
                ),
            }
        } else {
            // Keep the magnitude until parsing so the signed i64 minimum is representable.
            self.push(TokenKind::Int(normalized), start);
        }
    }

    fn string(&mut self, quote: char) {
        let start = self.pos;
        self.bump();
        let mut value = String::new();
        let mut closed = false;
        while let Some(c) = self.peek() {
            if c == quote {
                self.bump();
                closed = true;
                break;
            }
            if matches!(c, '\n' | '\r') {
                break;
            }
            self.bump();
            if c != '\\' {
                value.push(c);
                continue;
            }
            let escaped_start = self.pos;
            let Some(escaped) = self.peek() else {
                break;
            };
            if matches!(escaped, '\n' | '\r') {
                break;
            }
            self.bump();
            match escaped {
                'n' => value.push('\n'),
                'r' => value.push('\r'),
                't' => value.push('\t'),
                '0' => value.push('\0'),
                '\\' => value.push('\\'),
                '\'' => value.push('\''),
                '"' => value.push('"'),
                _ => self.error(
                    Span::new(escaped_start.saturating_sub(1), self.pos),
                    "NR-LEX-005",
                    format!("Unsupported string escape \\{escaped}."),
                ),
            }
        }
        if closed {
            self.push(TokenKind::Str(value), start);
        } else {
            self.error(
                Span::new(start, self.pos),
                "NR-LEX-005",
                "String literal is not closed on this line.",
            );
        }
    }

    fn peek(&self) -> Option<char> {
        self.source.text().get(self.pos..)?.chars().next()
    }
    fn peek_next(&self) -> Option<char> {
        let mut chars = self.source.text().get(self.pos..)?.chars();
        chars.next()?;
        chars.next()
    }
    fn bump(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += c.len_utf8();
        Some(c)
    }
    fn take(&mut self, c: char) -> bool {
        if self.peek() == Some(c) {
            self.bump();
            true
        } else {
            false
        }
    }
    fn push(&mut self, kind: TokenKind, start: usize) {
        self.tokens.push(Token {
            kind,
            span: Span::new(start, self.pos),
        });
        self.logical_line_has_tokens = true;
    }
    fn error(&mut self, span: Span, code: &str, message: impl Into<String>) {
        if self.errors.len() < MAX_DIAGNOSTICS {
            self.errors
                .push(Diagnostic::error(self.source, span, code, "lex", message));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(text: &str) -> Vec<TokenKind> {
        lex(&Source::new("test.nr", text))
            .unwrap()
            .into_iter()
            .map(|t| t.kind)
            .collect()
    }

    #[test]
    fn identifiers_accept_exact_ascii_and_unicode_byte_boundaries() {
        for name in ["a".repeat(256), format!("{}a", "界".repeat(85))] {
            assert_eq!(name.len(), MAX_IDENTIFIER_BYTES);
            let tokens = kinds(&name);
            assert_eq!(tokens[0], TokenKind::Ident(name));
        }
    }

    #[test]
    fn overlong_identifiers_are_not_copied_into_tokens_or_diagnostics() {
        for name in ["a".repeat(257), format!("{}ab", "界".repeat(85))] {
            let errors = lex(&Source::new("identifier.nr", &name)).unwrap_err();
            assert_eq!(errors.len(), 1);
            let error = &errors[0];
            assert_eq!(error.code, "NR-UNSUPPORTED-016");
            assert_eq!(error.phase, "lex");
            assert!(!error.message.contains(&name));
            let span = error.primary_span.as_ref().unwrap();
            assert_eq!((span.byte_start, span.byte_end), (0, name.len()));
        }
    }

    #[test]
    fn identifier_byte_limit_applies_to_function_shape_type_local_and_import_roles() {
        let name = "B".repeat(MAX_IDENTIFIER_BYTES + 1);
        for text in [
            format!("fn {name}() -> unit:\n    return\n"),
            format!("fn grow[{name}](x: Tensor[f32, {name}]) -> unit:\n    return\n"),
            format!("fn grow(x: {name}) -> unit:\n    return\n"),
            format!("fn main() -> unit:\n    let {name} = 1\n"),
            format!("from {name} import value\n"),
            format!("from tools import {name}\n"),
            format!("from tools import value as {name}\n"),
        ] {
            let errors = lex(&Source::new("roles.nr", text)).unwrap_err();
            assert!(!errors.is_empty());
            assert!(
                errors
                    .iter()
                    .all(|error| error.code == "NR-UNSUPPORTED-016")
            );
        }
    }

    #[test]
    fn long_shape_identifier_alias_program_fails_before_static_type_cloning() {
        let name = "B".repeat(65_536);
        let mut text = format!("fn grow[{name}](x: Tensor[f32, {name}]) -> unit:\n");
        for index in 0..2_000 {
            text.push_str(&format!("    let y{index} = x\n"));
        }
        let errors = lex(&Source::new("large-shape.nr", text)).unwrap_err();
        assert_eq!(errors.len(), 2);
        assert!(
            errors
                .iter()
                .all(|error| { error.code == "NR-UNSUPPORTED-016" && error.message.len() < 128 })
        );
        assert!(serde_json::to_string(&errors).unwrap().len() < 2_048);
    }

    #[test]
    fn blank_comments_and_continuations_do_not_change_indentation() {
        let tokens = kinds(
            "fn f(\n x: i64, # comment\n y: i64\n) -> i64:\n    # comment\n    return (x +\n            y)\n\n",
        );
        assert_eq!(
            tokens
                .iter()
                .filter(|t| matches!(t, TokenKind::Indent))
                .count(),
            1
        );
        assert_eq!(
            tokens
                .iter()
                .filter(|t| matches!(t, TokenKind::Dedent))
                .count(),
            1
        );
        assert_eq!(
            tokens
                .iter()
                .filter(|t| matches!(t, TokenKind::Newline))
                .count(),
            2
        );
    }

    #[test]
    fn crlf_bom_unicode_and_no_final_newline_preserve_bytes() {
        let text = "\u{feff}fn пример() -> str:\r\n    return \"мир🌍\"";
        let source = Source::new("unicode.nr", text);
        let tokens = lex(&source).unwrap();
        assert_eq!(tokens[0].span, Span::new(3, 5));
        let token = tokens
            .iter()
            .find(|t| matches!(t.kind, TokenKind::Str(_)))
            .unwrap();
        assert_eq!(&text[token.span.start..token.span.end], "\"мир🌍\"");
        assert!(matches!(tokens[tokens.len() - 2].kind, TokenKind::Dedent));
        for token in tokens {
            assert!(text.is_char_boundary(token.span.start));
            assert!(text.is_char_boundary(token.span.end));
        }
    }

    #[test]
    fn malformed_indentation_tabs_and_delimiters_are_diagnostics() {
        for text in [
            "fn f():\n\treturn\n",
            "fn f():\n    return\n  return\n",
            "fn f(]:\n",
            "fn f(\n",
        ] {
            assert!(!lex(&Source::new("bad.nr", text)).unwrap_err().is_empty());
        }
    }

    #[test]
    fn scientific_numbers_and_escapes_are_lexed() {
        let tokens = kinds("1e-5 .25 2. 1_024 \"a\\n\\\"b\"\n");
        assert!(matches!(tokens[0], TokenKind::Float(v) if v == 1e-5));
        assert!(matches!(tokens[1], TokenKind::Float(v) if v == 0.25));
        assert!(matches!(&tokens[3], TokenKind::Int(v) if v == "1024"));
        assert!(matches!(&tokens[4], TokenKind::Str(v) if v == "a\n\"b"));
        for text in ["1e+", "1__2", "1e99", "\"bad\\q\"", "\"unfinished"] {
            assert!(lex(&Source::new("bad.nr", text)).is_err());
        }
    }

    #[test]
    fn module_dots_do_not_change_float_literal_tokenization() {
        let tokens = kinds("from models.mlp import loss as objective\n.25 2. 1e-5\n");
        assert!(matches!(tokens[0], TokenKind::From));
        assert!(matches!(tokens[2], TokenKind::Dot));
        assert!(matches!(tokens[4], TokenKind::Import));
        assert!(matches!(tokens[6], TokenKind::As));
        let floats: Vec<_> = tokens
            .iter()
            .filter_map(|token| match token {
                TokenKind::Float(value) => Some(*value),
                _ => None,
            })
            .collect();
        assert_eq!(floats, [0.25, 2.0, 1e-5]);
    }
}
