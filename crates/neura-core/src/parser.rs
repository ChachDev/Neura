use crate::ast::*;
use crate::diagnostics::{Diagnostic, Source, Span};
use crate::lexer::{Token, TokenKind, lex};

const MAX_NESTING: usize = 64;
const MAX_DIAGNOSTICS: usize = 64;
type ParseResult<T> = Result<T, Diagnostic>;

/// Parse function declarations and explicit imports without loading or executing modules.
pub fn parse(source: &Source) -> Result<Program, Vec<Diagnostic>> {
    let tokens = lex(source)?;
    Parser::new(source, tokens).program()
}

struct Parser<'a> {
    source: &'a Source,
    tokens: Vec<Token>,
    token_depths: Vec<usize>,
    pos: usize,
    nesting: usize,
}

impl<'a> Parser<'a> {
    fn new(source: &'a Source, tokens: Vec<Token>) -> Self {
        let mut depth: usize = 0;
        let token_depths = tokens
            .iter()
            .map(|token| {
                if matches!(token.kind, TokenKind::Dedent) {
                    depth = depth.saturating_sub(1);
                }
                let current = depth;
                if matches!(token.kind, TokenKind::Indent) {
                    depth += 1;
                }
                current
            })
            .collect();
        Self {
            source,
            tokens,
            token_depths,
            pos: 0,
            nesting: 0,
        }
    }

    fn program(mut self) -> Result<Program, Vec<Diagnostic>> {
        let mut imports = Vec::new();
        let mut functions = Vec::new();
        let mut type_aliases = Vec::new();
        let mut errors = Vec::new();
        while !self.at(&TokenKind::Eof) && errors.len() < MAX_DIAGNOSTICS {
            if self.take(&TokenKind::Newline).is_some() {
                continue;
            }
            let start = self.pos;
            let result = if self.at(&TokenKind::Fn) {
                self.function().map(|function| functions.push(function))
            } else if self.at(&TokenKind::Type) {
                self.type_alias().map(|alias| type_aliases.push(alias))
            } else if self.at(&TokenKind::From) {
                self.import().map(|import| imports.push(import))
            } else if self.at(&TokenKind::Import) {
                Err(self.unsupported(
                    "Module namespace imports are not supported; use 'from module import name'.",
                ))
            } else {
                Err(self.unsupported("Only top-level 'fn', 'type', and 'from module import name' declarations are supported; put executable statements inside a function."))
            };
            match result {
                Ok(()) => {}
                Err(error) => {
                    errors.push(error);
                    // Recover at a top-level declaration, never inside an indented block.
                    if self.pos <= start {
                        self.advance();
                    }
                    while !self.at(&TokenKind::Eof) {
                        if (self.at(&TokenKind::Fn)
                            || self.at(&TokenKind::Type)
                            || self.at(&TokenKind::From)
                            || self.at(&TokenKind::Import))
                            && self.token_depths.get(self.pos) == Some(&0)
                        {
                            break;
                        }
                        self.advance();
                    }
                    self.nesting = 0;
                }
            }
        }
        if errors.is_empty() {
            Ok(Program {
                imports,
                type_aliases,
                functions,
            })
        } else {
            Err(errors)
        }
    }

    fn type_alias(&mut self) -> ParseResult<TypeAlias> {
        let start = self.expect(&TokenKind::Type, "'type'")?.span;
        let (name, _) = self.name("a type alias name")?;
        self.expect(&TokenKind::Equal, "'=' after the type alias name")?;
        let ty = self.ty()?;
        let span = start.join(ty.span);
        self.line_end()?;
        Ok(TypeAlias { name, ty, span })
    }

    fn import(&mut self) -> ParseResult<Import> {
        let start = self.expect(&TokenKind::From, "'from'")?.span;
        if self.at(&TokenKind::Dot) {
            return Err(self.unsupported(
                "Relative imports are not supported; use an explicit local module name.",
            ));
        }
        let mut module = vec![self.name("a module name after 'from'")?.0];
        while self.take(&TokenKind::Dot).is_some() {
            module.push(self.name("a module name after '.'")?.0);
        }
        self.expect(&TokenKind::Import, "'import' after the module name")?;
        let parenthesized = self.take(&TokenKind::LParen).is_some();
        let mut names = Vec::new();
        loop {
            if self.at(&TokenKind::Star) {
                return Err(self.unsupported(
                    "Wildcard imports are not supported; list imported names explicitly.",
                ));
            }
            let (name, name_span) = self.name("an imported function name")?;
            let (alias, span) = if self.take(&TokenKind::As).is_some() {
                let (alias, alias_span) = self.name("an alias name after 'as'")?;
                (Some(alias), name_span.join(alias_span))
            } else {
                (None, name_span)
            };
            names.push(ImportName { name, alias, span });
            if self.take(&TokenKind::Comma).is_none() {
                break;
            }
            if parenthesized && self.at(&TokenKind::RParen) {
                break;
            }
            if !parenthesized && (self.at(&TokenKind::Newline) || self.at(&TokenKind::Eof)) {
                return Err(
                    self.error("A trailing import comma requires a parenthesized name list.")
                );
            }
        }
        let end = if parenthesized {
            self.expect(&TokenKind::RParen, "')' after imported names")?
                .span
        } else {
            names.last().map(|name| name.span).unwrap_or(start)
        };
        self.line_end()?;
        Ok(Import {
            module,
            names,
            span: start.join(end),
        })
    }

    fn function(&mut self) -> ParseResult<Function> {
        let start = self.expect(&TokenKind::Fn, "'fn'")?.span;
        let (name, _) = self.name("a function name")?;
        let mut shape_params = Vec::new();
        if self.take(&TokenKind::LBracket).is_some() {
            if !self.at(&TokenKind::RBracket) {
                loop {
                    shape_params.push(self.name("a shape parameter name")?.0);
                    if self.take(&TokenKind::Comma).is_none() {
                        break;
                    }
                    if self.at(&TokenKind::RBracket) {
                        break;
                    }
                }
            }
            self.expect(&TokenKind::RBracket, "']' after shape parameters")?;
        }
        self.expect(&TokenKind::LParen, "'(' before parameters")?;
        let mut params = Vec::new();
        if !self.at(&TokenKind::RParen) {
            loop {
                let (name, span) = self.name("a parameter name")?;
                self.expect(&TokenKind::Colon, "':' and a type for every parameter")?;
                let ty = self.ty()?;
                let span = span.join(ty.span);
                params.push(Parameter { name, ty, span });
                if self.take(&TokenKind::Equal).is_some() {
                    return Err(self.unsupported("Default parameter values are not supported."));
                }
                if self.take(&TokenKind::Comma).is_none() {
                    break;
                }
                if self.at(&TokenKind::RParen) {
                    break;
                }
            }
        }
        self.expect(&TokenKind::RParen, "')' after parameters")?;
        self.expect(&TokenKind::Arrow, "'->' and an explicit return type")?;
        let return_type = self.ty()?;
        let body = self.suite()?;
        let end = body.last().map(|s| s.span).unwrap_or(return_type.span);
        Ok(Function {
            name,
            shape_params,
            params,
            return_type,
            body,
            span: start.join(end),
        })
    }

    fn ty(&mut self) -> ParseResult<TypeAst> {
        self.enter()?;
        let result = self.ty_inner();
        self.leave();
        result
    }

    fn ty_inner(&mut self) -> ParseResult<TypeAst> {
        if let TokenKind::Str(value) = &self.current().kind {
            let value = value.clone();
            let span = self.advance().span;
            return Ok(TypeAst {
                kind: TypeKind::StringLiteral(value),
                span,
            });
        }
        if let Some(open) = self.take(&TokenKind::LParen) {
            let mut types = Vec::new();
            if !self.at(&TokenKind::RParen) {
                let first = self.ty()?;
                if self.take(&TokenKind::Comma).is_none() {
                    let close = self.expect(&TokenKind::RParen, "')' after type")?;
                    return Ok(TypeAst {
                        span: open.span.join(close.span),
                        ..first
                    });
                }
                types.push(first);
                while !self.at(&TokenKind::RParen) {
                    types.push(self.ty()?);
                    if self.take(&TokenKind::Comma).is_none() {
                        break;
                    }
                }
            }
            let close = self.expect(&TokenKind::RParen, "')' after tuple type")?;
            return Ok(TypeAst {
                kind: TypeKind::Tuple(types),
                span: open.span.join(close.span),
            });
        }
        let (name, start) = self.name("a type name")?;
        if name != "Tensor" {
            if self.at(&TokenKind::LBracket) {
                return Err(self.unsupported(
                    "Only Tensor supports bracketed type arguments in this prototype.",
                ));
            }
            return Ok(TypeAst {
                kind: TypeKind::Named(name),
                span: start,
            });
        }
        self.expect(&TokenKind::LBracket, "'[' and a dtype after Tensor")?;
        let (dtype, _) = self.name("a Tensor dtype")?;
        let mut dims = Vec::new();
        while self.take(&TokenKind::Comma).is_some() {
            if self.at(&TokenKind::RBracket) {
                break;
            }
            let token = self.advance();
            let dim = match token.kind {
                TokenKind::Int(value) => DimAst::Known(value.parse::<usize>().map_err(|_| {
                    self.error_at(
                        token.span,
                        "Tensor dimension is outside the supported nonnegative integer range.",
                    )
                })?),
                TokenKind::Ident(value) => DimAst::Symbol(value),
                TokenKind::Star => DimAst::Dynamic,
                _ => {
                    return Err(self.error_at(
                        token.span,
                        "Expected a nonnegative dimension, shape parameter, or '*'.",
                    ));
                }
            };
            dims.push(dim);
        }
        let close = self.expect(&TokenKind::RBracket, "']' after Tensor dimensions")?;
        Ok(TypeAst {
            kind: TypeKind::Tensor { dtype, dims },
            span: start.join(close.span),
        })
    }

    fn suite(&mut self) -> ParseResult<Vec<Stmt>> {
        self.expect(&TokenKind::Colon, "':' before an indented block")?;
        self.expect(&TokenKind::Newline, "a newline before the indented block")?;
        self.expect(&TokenKind::Indent, "an indented, nonempty block")?;
        self.enter()?;
        let result = (|| {
            let mut body = Vec::new();
            while !self.at(&TokenKind::Dedent) && !self.at(&TokenKind::Eof) {
                if self.take(&TokenKind::Newline).is_some() {
                    continue;
                }
                body.push(self.statement()?);
            }
            self.expect(&TokenKind::Dedent, "the end of the indented block")?;
            if body.is_empty() {
                return Err(self.error("An indented block must contain a statement."));
            }
            Ok(body)
        })();
        self.leave();
        result
    }

    fn statement(&mut self) -> ParseResult<Stmt> {
        let start = self.current().span;
        match &self.current().kind {
            TokenKind::Let | TokenKind::Var => {
                let mutable = self.at(&TokenKind::Var);
                self.advance();
                let pattern = self.pattern()?;
                let ty = if self.take(&TokenKind::Colon).is_some() {
                    Some(self.ty()?)
                } else {
                    None
                };
                self.expect(&TokenKind::Equal, "'=' and an initializer")?;
                let value = self.expression()?;
                let span = start.join(value.span);
                self.line_end()?;
                Ok(Stmt {
                    kind: StmtKind::Let {
                        pattern,
                        ty,
                        value,
                        mutable,
                    },
                    span,
                })
            }
            TokenKind::Return => {
                self.advance();
                let value = if self.at(&TokenKind::Newline)
                    || self.at(&TokenKind::Dedent)
                    || self.at(&TokenKind::Eof)
                {
                    None
                } else {
                    Some(self.expression()?)
                };
                let span = value.as_ref().map(|v| start.join(v.span)).unwrap_or(start);
                self.line_end()?;
                Ok(Stmt {
                    kind: StmtKind::Return(value),
                    span,
                })
            }
            TokenKind::If => {
                self.advance();
                let condition = self.expression()?;
                let then_body = self.suite()?;
                let else_body = if self.take(&TokenKind::Else).is_some() {
                    self.suite()?
                } else {
                    Vec::new()
                };
                let end = else_body
                    .last()
                    .or(then_body.last())
                    .map(|s| s.span)
                    .unwrap_or(condition.span);
                Ok(Stmt {
                    kind: StmtKind::If {
                        condition,
                        then_body,
                        else_body,
                    },
                    span: start.join(end),
                })
            }
            TokenKind::For => {
                self.advance();
                let (name, _) = self.name("a loop variable")?;
                self.expect(&TokenKind::In, "'in' and a range expression")?;
                let iter = self.expression()?;
                let body = self.suite()?;
                let end = body.last().map(|s| s.span).unwrap_or(iter.span);
                Ok(Stmt {
                    kind: StmtKind::For { name, iter, body },
                    span: start.join(end),
                })
            }
            TokenKind::Fn => {
                Err(self.unsupported("Nested function declarations are not supported."))
            }
            TokenKind::From | TokenKind::Import => Err(self.unsupported(
                "Imports are only supported at module top level, outside function bodies.",
            )),
            TokenKind::Ident(name)
                if unsupported_statement(name)
                    && !self
                        .tokens
                        .get(self.pos + 1)
                        .is_some_and(|token| token.kind == TokenKind::LParen) =>
            {
                Err(self.unsupported(format!(
                    "The '{name}' statement is outside the implemented language subset."
                )))
            }
            _ => {
                let value = self.expression()?;
                if self.take(&TokenKind::Equal).is_some() {
                    let ExprKind::Name(name) = value.kind else {
                        return Err(self.unsupported("Only assignment to a single variable name is supported; tensor mutation and tuple assignment are not supported."));
                    };
                    let value = self.expression()?;
                    let span = start.join(value.span);
                    self.line_end()?;
                    Ok(Stmt {
                        kind: StmtKind::Assign { name, value },
                        span,
                    })
                } else {
                    let span = value.span;
                    self.line_end()?;
                    Ok(Stmt {
                        kind: StmtKind::Expr(value),
                        span,
                    })
                }
            }
        }
    }

    fn pattern(&mut self) -> ParseResult<Pattern> {
        self.enter()?;
        let result = self.pattern_inner();
        self.leave();
        result
    }

    fn pattern_inner(&mut self) -> ParseResult<Pattern> {
        if self.take(&TokenKind::LParen).is_some() {
            let mut items = Vec::new();
            if !self.at(&TokenKind::RParen) {
                let first = self.pattern()?;
                if self.take(&TokenKind::Comma).is_none() {
                    self.expect(&TokenKind::RParen, "')' after pattern")?;
                    return Ok(first);
                }
                items.push(first);
                while !self.at(&TokenKind::RParen) {
                    items.push(self.pattern()?);
                    if self.take(&TokenKind::Comma).is_none() {
                        break;
                    }
                }
            }
            self.expect(&TokenKind::RParen, "')' after tuple pattern")?;
            Ok(Pattern::Tuple(items))
        } else {
            Ok(Pattern::Name(
                self.name("a binding name or tuple pattern")?.0,
            ))
        }
    }

    fn expression(&mut self) -> ParseResult<Expr> {
        self.expression_bp(0)
    }

    fn expression_bp(&mut self, minimum: u8) -> ParseResult<Expr> {
        self.enter()?;
        let result = self.expression_bp_inner(minimum);
        self.leave();
        result
    }

    fn expression_bp_inner(&mut self, minimum: u8) -> ParseResult<Expr> {
        let token = self.advance();
        let mut left = match token.kind {
            TokenKind::Int(raw) => {
                let value = raw.parse::<i64>().map_err(|_| {
                    self.error_at(token.span, "Integer literal is outside the i64 range.")
                })?;
                Expr {
                    kind: ExprKind::Int(value),
                    span: token.span,
                }
            }
            TokenKind::Float(value) => Expr {
                kind: ExprKind::Float(value),
                span: token.span,
            },
            TokenKind::True => Expr {
                kind: ExprKind::Bool(true),
                span: token.span,
            },
            TokenKind::False => Expr {
                kind: ExprKind::Bool(false),
                span: token.span,
            },
            TokenKind::Str(value) => Expr {
                kind: ExprKind::Str(value),
                span: token.span,
            },
            TokenKind::Ident(name) => {
                if matches!(name.as_str(), "lambda" | "await" | "yield") {
                    return Err(self.unsupported_at(
                        token.span,
                        format!("'{name}' expressions are not supported."),
                    ));
                }
                Expr {
                    kind: ExprKind::Name(name),
                    span: token.span,
                }
            }
            TokenKind::Minus => {
                if matches!(&self.current().kind, TokenKind::Int(raw) if raw == "9223372036854775808")
                {
                    let end = self.advance().span;
                    Expr {
                        kind: ExprKind::Int(i64::MIN),
                        span: token.span.join(end),
                    }
                } else {
                    let operand = self.expression_bp(11)?;
                    let span = token.span.join(operand.span);
                    Expr {
                        kind: ExprKind::Unary {
                            op: UnaryOp::Neg,
                            operand: Box::new(operand),
                        },
                        span,
                    }
                }
            }
            TokenKind::Not => {
                // Python precedence: `not a == b` means `not (a == b)`.
                let operand = self.expression_bp(5)?;
                let span = token.span.join(operand.span);
                Expr {
                    kind: ExprKind::Unary {
                        op: UnaryOp::Not,
                        operand: Box::new(operand),
                    },
                    span,
                }
            }
            TokenKind::LParen => self.parenthesized(token.span)?,
            TokenKind::LBracket => self.list(token.span)?,
            _ => return Err(self.error_at(token.span, "Expected an expression.")),
        };
        let mut compared = false;
        let mut chain_length = 0;
        loop {
            self.validate_expression_depth(&left)?;
            // Bound left-associated trees too: the Pratt call depth alone does not
            // bound their later recursive traversal/destruction.
            chain_length += 1;
            if chain_length > MAX_NESTING {
                return Err(self.error("Expression chain exceeds the supported nesting limit."));
            }
            if minimum <= 13 && self.take(&TokenKind::Dot).is_some() {
                let (field, span) = self.name("a named tuple field after '.'")?;
                let joined = left.span.join(span);
                left = Expr {
                    kind: ExprKind::Index {
                        value: Box::new(left),
                        index: Box::new(Expr {
                            kind: ExprKind::Str(field),
                            span,
                        }),
                    },
                    span: joined,
                };
                continue;
            }
            if minimum <= 13 && self.at(&TokenKind::LParen) {
                let ExprKind::Name(name) = &left.kind else {
                    return Err(self.unsupported("Only calls to named functions are supported."));
                };
                self.advance();
                let args = self.call_arguments(name)?;
                let close = self.expect(&TokenKind::RParen, "')' after call arguments")?;
                let span = left.span.join(close.span);
                left = Expr {
                    kind: ExprKind::Call {
                        callee: Box::new(left),
                        args,
                    },
                    span,
                };
                continue;
            }
            if minimum <= 13 && self.take(&TokenKind::LBracket).is_some() {
                let index = self.expression()?;
                if self.at(&TokenKind::Colon) || self.at(&TokenKind::Comma) {
                    return Err(self
                        .unsupported("Slicing and multidimensional indexing are not supported."));
                }
                let close = self.expect(&TokenKind::RBracket, "']' after index")?;
                let span = left.span.join(close.span);
                left = Expr {
                    kind: ExprKind::Index {
                        value: Box::new(left),
                        index: Box::new(index),
                    },
                    span,
                };
                continue;
            }
            let Some((op, left_bp, right_bp)) = infix(&self.current().kind) else {
                break;
            };
            if left_bp < minimum {
                break;
            }
            if left_bp == 5 {
                if compared {
                    return Err(self.unsupported(
                        "Chained comparisons are not supported; combine comparisons with 'and'.",
                    ));
                }
                compared = true;
            }
            self.advance();
            let right = self.expression_bp(right_bp)?;
            let span = left.span.join(right.span);
            left = Expr {
                kind: ExprKind::Binary {
                    op,
                    left: Box::new(left),
                    right: Box::new(right),
                },
                span,
            };
        }
        Ok(left)
    }

    fn call_arguments(&mut self, callee: &str) -> ParseResult<Vec<Expr>> {
        let mut args: Vec<Option<Expr>> = Vec::new();
        let mut saw_keyword = false;
        while !self.at(&TokenKind::RParen) {
            let keyword = matches!(self.current().kind, TokenKind::Ident(_))
                && self
                    .tokens
                    .get(self.pos + 1)
                    .is_some_and(|token| token.kind == TokenKind::Equal);
            if keyword {
                let (name, span) = self.name("an argument name")?;
                self.expect(&TokenKind::Equal, "'=' after an argument name")?;
                let slot = match (callee, name.as_str()) {
                    ("sum" | "mean" | "softmax" | "log_softmax", "axis") => 1,
                    ("sum" | "mean", "keepdims") => 2,
                    ("sum" | "mean" | "softmax" | "log_softmax", _) => {
                        return Err(self.error_at(span, format!("Unknown keyword argument {name} for {callee}.")));
                    }
                    _ => return Err(self.unsupported_at(span, "Keyword arguments are supported only for tensor reductions and normalization.")),
                };
                saw_keyword = true;
                if args.get(slot).is_some_and(Option::is_some) {
                    return Err(self.error_at(
                        span,
                        format!("Argument {name} was supplied more than once."),
                    ));
                }
                let value = self.expression()?;
                args.resize_with(args.len().max(slot + 1), || None);
                args[slot] = Some(value);
            } else {
                if saw_keyword {
                    return Err(self.error("Positional arguments cannot follow keyword arguments."));
                }
                args.push(Some(self.expression()?));
                if self.at(&TokenKind::Equal) {
                    return Err(self.error("A keyword argument requires a simple argument name."));
                }
            }
            if self.take(&TokenKind::Comma).is_none() {
                break;
            }
        }
        if args.iter().any(Option::is_none) {
            return Err(self.error(
                "Supply the Tensor positionally and an explicit axis before using keepdims.",
            ));
        }
        Ok(args.into_iter().flatten().collect())
    }

    fn validate_expression_depth(&self, expr: &Expr) -> ParseResult<()> {
        // Parentheses can concatenate individually short Pratt chains into a
        // deeply nested AST. Check the resulting tree, not just parser frames.
        let mut pending = vec![(expr, 1)];
        while let Some((expr, depth)) = pending.pop() {
            if depth > MAX_NESTING {
                return Err(self.error_at(
                    expr.span,
                    "Expression tree exceeds the supported nesting limit.",
                ));
            }
            match &expr.kind {
                ExprKind::Unary { operand, .. } => pending.push((operand, depth + 1)),
                ExprKind::Binary { left, right, .. } => {
                    pending.push((left, depth + 1));
                    pending.push((right, depth + 1));
                }
                ExprKind::Call { callee, args } => {
                    pending.push((callee, depth + 1));
                    pending.extend(args.iter().map(|arg| (arg, depth + 1)));
                }
                ExprKind::Index { value, index } => {
                    pending.push((value, depth + 1));
                    pending.push((index, depth + 1));
                }
                ExprKind::Tuple(items) | ExprKind::List(items) => {
                    pending.extend(items.iter().map(|item| (item, depth + 1)))
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn parenthesized(&mut self, start: Span) -> ParseResult<Expr> {
        if let Some(close) = self.take(&TokenKind::RParen) {
            return Ok(Expr {
                kind: ExprKind::Tuple(Vec::new()),
                span: start.join(close.span),
            });
        }
        let mut first = self.expression()?;
        if self.take(&TokenKind::Comma).is_none() {
            let close = self.expect(&TokenKind::RParen, "')' after expression")?;
            first.span = start.join(close.span);
            return Ok(first);
        }
        let mut items = vec![first];
        while !self.at(&TokenKind::RParen) {
            items.push(self.expression()?);
            if self.take(&TokenKind::Comma).is_none() {
                break;
            }
        }
        let close = self.expect(&TokenKind::RParen, "')' after tuple")?;
        Ok(Expr {
            kind: ExprKind::Tuple(items),
            span: start.join(close.span),
        })
    }

    fn list(&mut self, start: Span) -> ParseResult<Expr> {
        let mut items = Vec::new();
        if !self.at(&TokenKind::RBracket) {
            loop {
                items.push(self.expression()?);
                if self.at(&TokenKind::For) {
                    return Err(self.unsupported("List comprehensions are not supported."));
                }
                if self.take(&TokenKind::Comma).is_none() {
                    break;
                }
                if self.at(&TokenKind::RBracket) {
                    break;
                }
            }
        }
        let close = self.expect(&TokenKind::RBracket, "']' after list")?;
        Ok(Expr {
            kind: ExprKind::List(items),
            span: start.join(close.span),
        })
    }

    fn line_end(&mut self) -> ParseResult<()> {
        if self.take(&TokenKind::Newline).is_some()
            || self.at(&TokenKind::Dedent)
            || self.at(&TokenKind::Eof)
        {
            Ok(())
        } else {
            Err(self.error("Expected the end of this statement."))
        }
    }

    fn name(&mut self, expected: &str) -> ParseResult<(String, Span)> {
        let token = self.advance();
        if let TokenKind::Ident(name) = token.kind {
            Ok((name, token.span))
        } else {
            Err(self.error_at(token.span, format!("Expected {expected}.")))
        }
    }

    fn current(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }
    fn at(&self, kind: &TokenKind) -> bool {
        std::mem::discriminant(&self.current().kind) == std::mem::discriminant(kind)
    }
    fn advance(&mut self) -> Token {
        let token = self.current().clone();
        if !matches!(token.kind, TokenKind::Eof) {
            self.pos += 1;
        }
        token
    }
    fn take(&mut self, kind: &TokenKind) -> Option<Token> {
        if self.at(kind) {
            Some(self.advance())
        } else {
            None
        }
    }
    fn expect(&mut self, kind: &TokenKind, expected: &str) -> ParseResult<Token> {
        if self.at(kind) {
            Ok(self.advance())
        } else {
            Err(self.error(format!("Expected {expected}.")))
        }
    }
    fn enter(&mut self) -> ParseResult<()> {
        if self.nesting >= MAX_NESTING {
            Err(self.error("Parser nesting exceeds the supported limit."))
        } else {
            self.nesting += 1;
            Ok(())
        }
    }
    fn leave(&mut self) {
        self.nesting = self.nesting.saturating_sub(1);
    }
    fn error(&self, message: impl Into<String>) -> Diagnostic {
        self.error_at(self.current().span, message)
    }
    fn error_at(&self, span: Span, message: impl Into<String>) -> Diagnostic {
        Diagnostic::error(self.source, span, "NR-PARSE-001", "parse", message)
    }
    fn unsupported(&self, message: impl Into<String>) -> Diagnostic {
        self.unsupported_at(self.current().span, message)
    }
    fn unsupported_at(&self, span: Span, message: impl Into<String>) -> Diagnostic {
        Diagnostic::error(self.source, span, "NR-UNSUPPORTED-001", "parse", message)
    }
}

fn unsupported_statement(name: &str) -> bool {
    matches!(
        name,
        "while"
            | "break"
            | "continue"
            | "pass"
            | "import"
            | "from"
            | "const"
            | "class"
            | "def"
            | "model"
            | "train"
            | "llm"
            | "agent"
            | "experiment"
            | "match"
            | "try"
            | "raise"
            | "with"
            | "async"
            | "elif"
            | "yield"
    )
}

fn infix(kind: &TokenKind) -> Option<(BinaryOp, u8, u8)> {
    Some(match kind {
        TokenKind::Or => (BinaryOp::Or, 1, 2),
        TokenKind::And => (BinaryOp::And, 3, 4),
        TokenKind::EqEq => (BinaryOp::Eq, 5, 6),
        TokenKind::NotEq => (BinaryOp::Ne, 5, 6),
        TokenKind::Less => (BinaryOp::Lt, 5, 6),
        TokenKind::LessEq => (BinaryOp::Le, 5, 6),
        TokenKind::Greater => (BinaryOp::Gt, 5, 6),
        TokenKind::GreaterEq => (BinaryOp::Ge, 5, 6),
        TokenKind::Plus => (BinaryOp::Add, 7, 8),
        TokenKind::Minus => (BinaryOp::Sub, 7, 8),
        TokenKind::Star => (BinaryOp::Mul, 9, 10),
        TokenKind::Slash => (BinaryOp::Div, 9, 10),
        TokenKind::At => (BinaryOp::MatMul, 9, 10),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(text: &str) -> Program {
        parse(&Source::new("test.nr", text)).unwrap()
    }
    fn returned(text: &str) -> Expr {
        let program = parsed(&format!("fn f() -> i64:\n    return {text}\n"));
        let StmtKind::Return(Some(expr)) = &program.functions[0].body[0].kind else {
            panic!("return expected");
        };
        expr.clone()
    }

    #[test]
    fn typed_function_shape_parameters_and_tensor_types() {
        let p = parsed(
            "fn project[B](x: Tensor[f32, B, 2], w: Tensor[f32, 2, *]) -> Tensor[f32, B, 8]:\n    return x @ w\n",
        );
        let f = &p.functions[0];
        assert_eq!(f.shape_params, ["B"]);
        assert!(
            matches!(&f.params[0].ty.kind, TypeKind::Tensor { dims, .. } if matches!(&dims[0], DimAst::Symbol(n) if n == "B"))
        );
        assert!(
            matches!(&f.params[1].ty.kind, TypeKind::Tensor { dims, .. } if matches!(dims[1], DimAst::Dynamic))
        );
    }

    #[test]
    fn precedence_associativity_calls_and_indexing() {
        let expr = returned("-f(x)[0] + 2 * 3 @ w - 4 / 2");
        let ExprKind::Binary {
            op: BinaryOp::Sub,
            left,
            right,
        } = expr.kind
        else {
            panic!("subtract expected");
        };
        assert!(matches!(
            right.kind,
            ExprKind::Binary {
                op: BinaryOp::Div,
                ..
            }
        ));
        let ExprKind::Binary {
            op: BinaryOp::Add,
            left,
            right,
        } = left.kind
        else {
            panic!("add expected");
        };
        assert!(matches!(
            left.kind,
            ExprKind::Unary {
                op: UnaryOp::Neg,
                ..
            }
        ));
        let ExprKind::Binary {
            op: BinaryOp::MatMul,
            left,
            ..
        } = right.kind
        else {
            panic!("matmul expected");
        };
        assert!(matches!(
            left.kind,
            ExprKind::Binary {
                op: BinaryOp::Mul,
                ..
            }
        ));
        let boolean = returned("not a == b and true or false");
        let ExprKind::Binary {
            op: BinaryOp::Or,
            left,
            ..
        } = boolean.kind
        else {
            panic!("or expected");
        };
        let ExprKind::Binary {
            op: BinaryOp::And,
            left,
            ..
        } = left.kind
        else {
            panic!("and expected");
        };
        let ExprKind::Unary {
            op: UnaryOp::Not,
            operand,
        } = left.kind
        else {
            panic!("not expected");
        };
        assert!(matches!(
            operand.kind,
            ExprKind::Binary {
                op: BinaryOp::Eq,
                ..
            }
        ));
    }

    #[test]
    fn tuple_patterns_training_loop_and_nested_blocks() {
        let p = parsed(
            "fn main() -> unit:\n    var p: (Tensor[f32, 1], Tensor[f32]) = (tensor([1.0]), tensor(0.0))\n    for step in range(10):\n        let (value, (dw, db)) = value_and_grad(loss, p)\n        if step < 2:\n            p = (p[0] - dw, p[1] - db)\n        else:\n            print(value)\n    return\n",
        );
        let body = &p.functions[0].body;
        assert_eq!(body.len(), 3);
        let StmtKind::For { body, .. } = &body[1].kind else {
            panic!("for expected");
        };
        assert!(
            matches!(&body[0].kind, StmtKind::Let { pattern: Pattern::Tuple(v), .. } if v.len() == 2)
        );
        assert!(
            matches!(&body[1].kind, StmtKind::If { then_body, else_body, .. } if then_body.len() == 1 && else_body.len() == 1)
        );
    }

    #[test]
    fn tuple_and_list_shapes_remain_distinct() {
        assert!(matches!(returned("()").kind, ExprKind::Tuple(v) if v.is_empty()));
        assert!(matches!(returned("(1)").kind, ExprKind::Int(1)));
        assert!(matches!(returned("(1,)").kind, ExprKind::Tuple(v) if v.len() == 1));
        assert!(
            matches!(returned("[[1.0, 2.0], [3.0, 4.0],]").kind, ExprKind::List(v) if v.len() == 2)
        );
    }

    #[test]
    fn signed_i64_boundaries_are_not_rounded() {
        assert!(matches!(
            returned("9223372036854775807").kind,
            ExprKind::Int(i64::MAX)
        ));
        assert!(matches!(
            returned("-9223372036854775808").kind,
            ExprKind::Int(i64::MIN)
        ));
        for literal in ["9223372036854775808", "-9223372036854775809"] {
            assert!(
                parse(&Source::new(
                    "bad.nr",
                    format!("fn f() -> i64:\n    return {literal}\n")
                ))
                .is_err()
            );
        }
    }

    #[test]
    fn errors_recover_at_independent_top_level_functions() {
        let text = "fn first() -> unit:\n    let x =\nfn second() -> unit:\n    return +\nfn third() -> unit:\n    return\n";
        let errors = parse(&Source::new("bad.nr", text)).unwrap_err();
        assert_eq!(errors.len(), 2);
        assert_eq!(errors[0].primary_span.as_ref().unwrap().line_start, 2);
        assert_eq!(errors[1].primary_span.as_ref().unwrap().line_start, 4);
    }

    #[test]
    fn unsupported_constructs_have_an_explicit_status_code() {
        for statement in [
            "while true:\n        return",
            "import os",
            "let x = f(x=1)",
            "let x = [a for a in range(2)]",
            "let x = p[0:2]",
            "let x = 1 < 2 < 3",
            "p[0] = 1",
        ] {
            let errors = parse(&Source::new(
                "unsupported.nr",
                format!("fn main() -> unit:\n    {statement}\n"),
            ))
            .unwrap_err();
            assert!(
                errors.iter().any(|e| e.code == "NR-UNSUPPORTED-001"),
                "{statement}: {errors:?}"
            );
        }
        assert_eq!(
            parse(&Source::new("bad.nr", "const x = 1\n")).unwrap_err()[0].code,
            "NR-UNSUPPORTED-001"
        );
    }

    #[test]
    fn deep_input_is_rejected_without_stack_overflow() {
        let text = format!("fn f() -> i64:\n    return {}1\n", "-".repeat(1000));
        let errors = parse(&Source::new("deep.nr", text)).unwrap_err();
        assert!(errors[0].message.contains("nesting"));
        let text = format!("fn f() -> i64:\n    return {}1\n", "1 + ".repeat(1000));
        assert!(parse(&Source::new("deep.nr", text)).is_err());
        let mut expr = "1".to_string();
        for _ in 0..20 {
            expr = format!("({expr}{})", " + 1".repeat(40));
        }
        let text = format!("fn f() -> i64:\n    return {expr}\n");
        assert!(parse(&Source::new("deep.nr", text)).is_err());
    }

    #[test]
    fn unicode_spans_cover_the_original_expression() {
        let text = "\u{feff}fn пример() -> str:\r\n    let привет = \"🌍\"\r\n    return привет";
        let p = parsed(text);
        let StmtKind::Return(Some(expr)) = &p.functions[0].body[1].kind else {
            panic!("return expected");
        };
        assert_eq!(&text[expr.span.start..expr.span.end], "привет");
        let source = Source::new("test.nr", text);
        assert_eq!(source.position(expr.span.start), (3, 12));
    }

    #[test]
    fn malformed_token_sequences_never_panic_and_report_valid_spans() {
        let alphabet: Vec<char> = "fn()[]:,=+-*/@<>!012ab\"' #\n\r\tя🌍".chars().collect();
        let mut seed: u64 = 0x5a17;
        for _ in 0..512 {
            let mut text = String::from("fn f() -> i64:\n    ");
            for _ in 0..48 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                text.push(alphabet[(seed as usize) % alphabet.len()]);
            }
            let source = Source::new("generated.nr", text);
            if let Err(errors) = parse(&source) {
                assert!(!errors.is_empty());
                for error in errors {
                    let span = error.primary_span.as_ref().unwrap();
                    assert!(
                        span.byte_start <= span.byte_end && span.byte_end <= source.text().len()
                    );
                    assert!(source.text().is_char_boundary(span.byte_start));
                    assert!(source.text().is_char_boundary(span.byte_end));
                }
            }
        }
    }

    #[test]
    fn shipped_programs_are_valid_syntax_even_when_their_shapes_are_invalid() {
        for (name, text) in [
            ("hello", include_str!("../../../examples/hello.nr")),
            ("functions", include_str!("../../../examples/functions.nr")),
            ("tensors", include_str!("../../../examples/tensors.nr")),
            (
                "regression",
                include_str!("../../../examples/linear_regression.nr"),
            ),
            ("mlp", include_str!("../../../examples/train_mlp.nr")),
            (
                "static error",
                include_str!("../../../examples/shape_error.nr"),
            ),
            (
                "runtime guard",
                include_str!("../../../examples/dynamic_guard.nr"),
            ),
        ] {
            assert!(parse(&Source::new(name, text)).is_ok(), "{name}");
        }
    }

    #[test]
    fn explicit_imports_can_surround_function_declarations() {
        let text = "from model import loss, forward\nfn first() -> unit:\n    return\nfrom models.mlp import loss as objective\nfn second() -> unit:\n    return\nfrom utils import helper\n";
        let program = parsed(text);
        assert_eq!(program.functions.len(), 2);
        assert_eq!(program.imports.len(), 3);
        assert_eq!(program.imports[0].module, ["model"]);
        assert_eq!(
            program.imports[0]
                .names
                .iter()
                .map(|n| n.name.as_str())
                .collect::<Vec<_>>(),
            ["loss", "forward"]
        );
        assert_eq!(program.imports[1].module, ["models", "mlp"]);
        assert_eq!(
            program.imports[1].names[0].alias.as_deref(),
            Some("objective")
        );
        let import = &program.imports[1];
        assert_eq!(
            &text[import.span.start..import.span.end],
            "from models.mlp import loss as objective"
        );
        let name = &import.names[0];
        assert_eq!(&text[name.span.start..name.span.end], "loss as objective");
    }

    #[test]
    fn parenthesized_imports_allow_comments_multiline_and_trailing_comma() {
        let text = "\u{feff}from модели.сеть import (\r\n    loss as цель, # explicit alias\r\n    forward,\r\n)";
        let program = parsed(text);
        assert!(program.functions.is_empty());
        let import = &program.imports[0];
        assert_eq!(import.module, ["модели", "сеть"]);
        assert_eq!(import.names[0].alias.as_deref(), Some("цель"));
        assert_eq!(import.names[1].name, "forward");
        assert_eq!(import.span.start, 3);
        assert_eq!(import.span.end, text.len());
        assert_eq!(
            &text[import.names[0].span.start..import.names[0].span.end],
            "loss as цель"
        );
    }

    #[test]
    fn duplicate_import_aliases_remain_available_to_semantic_validation() {
        let program = parsed("from model import loss as objective, forward as objective\n");
        assert_eq!(program.imports[0].names.len(), 2);
        assert!(
            program.imports[0]
                .names
                .iter()
                .all(|name| name.alias.as_deref() == Some("objective"))
        );
    }

    #[test]
    fn malformed_import_module_names_and_aliases_are_syntax_errors() {
        for text in [
            "from import loss\n",
            "from models..mlp import loss\n",
            "from models. import loss\n",
            "from 12 import loss\n",
            "from model import\n",
            "from model import ()\n",
            "from model import loss as\n",
            "from model import loss as 12\n",
            "from model import loss,,forward\n",
            "from model import loss,\n",
            "from model import (loss forward)\n",
            "from model import loss forward\n",
        ] {
            let errors = parse(&Source::new("bad-import.nr", text)).unwrap_err();
            assert!(
                errors.iter().any(|error| error.code == "NR-PARSE-001"),
                "{text}: {errors:?}"
            );
        }
    }

    #[test]
    fn imports_inside_functions_and_implicit_namespaces_are_unsupported() {
        for text in [
            "fn f() -> unit:\n    from model import loss\n",
            "fn f() -> unit:\n    import model\n",
            "import model\n",
            "from .model import loss\n",
            "from model import *\n",
            "fn f() -> unit:\n    model.loss()\n",
        ] {
            let errors = parse(&Source::new("unsupported-import.nr", text)).unwrap_err();
            assert!(
                errors
                    .iter()
                    .any(|error| error.code == "NR-UNSUPPORTED-001"),
                "{text}: {errors:?}"
            );
        }
    }

    #[test]
    fn recovery_retains_diagnostics_at_later_imports_and_functions() {
        let text = "from model import loss as\nfrom model import forward as 2\nfn bad() -> unit:\n    let x =\nfrom good import loss\nfn fine() -> unit:\n    return\n";
        let errors = parse(&Source::new("bad-import.nr", text)).unwrap_err();
        assert_eq!(errors.len(), 3);
        assert_eq!(errors[0].primary_span.as_ref().unwrap().line_start, 1);
        assert_eq!(errors[1].primary_span.as_ref().unwrap().line_start, 2);
        assert_eq!(errors[2].primary_span.as_ref().unwrap().line_start, 4);
    }

    #[test]
    fn reduction_keywords_normalize_to_positional_arguments() {
        for expression in [
            "mean(x, axis=1, keepdims=true)",
            "mean(x, keepdims=true, axis=1)",
            "mean(x, 1, keepdims=true)",
        ] {
            let expr = returned(expression);
            let ExprKind::Call { args, .. } = expr.kind else {
                panic!("call expected")
            };
            assert!(matches!(&args[0].kind, ExprKind::Name(name) if name == "x"));
            assert!(matches!(args[1].kind, ExprKind::Int(1)));
            assert!(matches!(args[2].kind, ExprKind::Bool(true)));
        }
    }

    #[test]
    fn reduction_keywords_reject_duplicates_missing_axes_and_bad_order() {
        for expression in [
            "mean(x, 1, axis=1)",
            "mean(x, axis=1, axis=0)",
            "mean(x, axis=1, true)",
            "mean(x, keepdims=true)",
            "mean(axis=1)",
            "mean(x, axes=1)",
            "softmax(x, axis=1, keepdims=true)",
            "custom(x, axis=1)",
        ] {
            let source = Source::new("test.nr", format!("fn main() -> unit:\n    {expression}\n"));
            assert!(parse(&source).is_err(), "{expression}");
        }
    }
}
