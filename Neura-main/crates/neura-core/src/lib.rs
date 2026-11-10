pub mod ast;
pub mod builtins;
pub mod check;
pub mod diagnostics;
pub mod lexer;
pub mod modules;
pub mod parser;

pub use check::{CheckResult, CheckStatus, check};
pub use diagnostics::{Diagnostic, Source, Span};
pub use modules::{LoadedProgram, load};
pub use parser::parse;
