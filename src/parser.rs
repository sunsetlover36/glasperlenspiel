use crate::ast::{BinOp, EverySystem, Expr, SolveConstraint, SolveKind, SolveSystem, Stmt};
use crate::{GlasError, Result};

#[derive(Clone, Debug, PartialEq)]
pub enum Token {
    Ident(String),
    Str(String),
    Number(f64),
    Plus,
    Minus,
    Star,
    Amp,
    Shuffle,
    Colon,
    ColonColon,
    At,
    Question,
    QuestionOp,
    Assign,
    Neq,
    In,
    NotIn,
    PlusEq,
    MinusEq,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Semi,
    Newline,
    Comma,
    DotDot,
    Underscore,
    WitnessRef(usize),
    BeadRef(usize),
    MoveRef(usize),
    MoveWitnessRef(usize, usize),
    ClusterRef(usize),
    EmptySet,
    Eof,
}

/// True when a trimmed line begins a comment rather than a witness reference.
/// `#2` is an expression (`WitnessRef`), while `# comment`, `#foo`, and `#`
/// are comments.
pub fn is_comment_line(line: &str) -> bool {
    let trimmed = line.trim_start();
    let mut chars = trimmed.chars();
    match chars.next() {
        Some('#') => !matches!(chars.next(), Some(c) if c.is_ascii_digit()),
        _ => false,
    }
}

pub fn lex(src: &str) -> Result<Vec<Token>> {
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0usize;
    let mut out = Vec::new();
    let mut brace_depth: i32 = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '\n' {
            if brace_depth > 0 {
                out.push(Token::Newline);
            }
            i += 1;
            continue;
        }
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        match c {
            '#' => {
                if i + 1 < chars.len() && chars[i + 1].is_ascii_digit() {
                    i += 1;
                    let start = i;
                    while i < chars.len() && chars[i].is_ascii_digit() {
                        i += 1;
                    }
                    let s: String = chars[start..i].iter().collect();
                    let n: usize = s
                        .parse()
                        .map_err(|_| GlasError::msg(format!("bad witness ref #{}", s)))?;
                    out.push(Token::WitnessRef(n));
                } else {
                    while i < chars.len() && chars[i] != '\n' {
                        i += 1;
                    }
                }
            }
            '/' if i + 1 < chars.len() && chars[i + 1] == '/' => {
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                }
            }
            '$' => {
                i += 1;
                let start = i;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                if start == i {
                    return Err(GlasError::msg("expected bead id after $"));
                }
                let s: String = chars[start..i].iter().collect();
                let n: usize = s
                    .parse()
                    .map_err(|_| GlasError::msg(format!("bad bead ref ${}", s)))?;
                out.push(Token::BeadRef(n));
            }
            '%' => {
                i += 1;
                let start = i;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                if start == i {
                    return Err(GlasError::msg(
                        "expected move number after % (use %N or %N#K)",
                    ));
                }
                let s: String = chars[start..i].iter().collect();
                let n: usize = s
                    .parse()
                    .map_err(|_| GlasError::msg(format!("bad move ref %{}", s)))?;
                if n == 0 {
                    return Err(GlasError::msg("move references are 1-based (%1 is move 01)"));
                }
                if i < chars.len() && chars[i] == '#' {
                    i += 1;
                    let kstart = i;
                    while i < chars.len() && chars[i].is_ascii_digit() {
                        i += 1;
                    }
                    if kstart == i {
                        return Err(GlasError::msg(
                            "expected witness index after # (use %N#K)",
                        ));
                    }
                    let ks: String = chars[kstart..i].iter().collect();
                    let k: usize = ks
                        .parse()
                        .map_err(|_| GlasError::msg(format!("bad witness ref %{}#{}", n, ks)))?;
                    if k == 0 {
                        return Err(GlasError::msg(
                            "witness references are 1-based (%N#1 is witness #1)",
                        ));
                    }
                    out.push(Token::MoveWitnessRef(n, k));
                } else {
                    out.push(Token::MoveRef(n));
                }
            }
            '^' => {
                i += 1;
                let start = i;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                if start == i {
                    return Err(GlasError::msg(
                        "expected cluster number after ^ (use ^1, ^2, ...)",
                    ));
                }
                let s: String = chars[start..i].iter().collect();
                let n: usize = s
                    .parse()
                    .map_err(|_| GlasError::msg(format!("bad cluster ref ^{}", s)))?;
                if n == 0 {
                    return Err(GlasError::msg(
                        "cluster references are 1-based (^1 is the first cluster)",
                    ));
                }
                out.push(Token::ClusterRef(n));
            }
            '~' => {
                i += 1;
                let start = i;
                if i < chars.len() && (chars[i].is_alphabetic() || chars[i] == '_') {
                    while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                        i += 1;
                    }
                    let s: String = chars[start..i].iter().collect();
                    out.push(Token::Ident(format!("~{}", s)));
                } else {
                    return Err(GlasError::msg("expected identifier after ~"));
                }
            }
            '?' => {
                let is_op = i + 2 < chars.len()
                    && chars[i + 1] == 'o'
                    && chars[i + 2] == 'p'
                    && (i + 3 >= chars.len()
                        || !(chars[i + 3].is_alphanumeric() || chars[i + 3] == '_'));
                if is_op {
                    out.push(Token::QuestionOp);
                    i += 3;
                } else {
                    out.push(Token::Question);
                    i += 1;
                }
            }
            '+' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    out.push(Token::PlusEq);
                    i += 2;
                } else {
                    out.push(Token::Plus);
                    i += 1;
                }
            }
            '-' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    out.push(Token::MinusEq);
                    i += 2;
                } else {
                    out.push(Token::Minus);
                    i += 1;
                }
            }
            '*' => {
                out.push(Token::Star);
                i += 1;
            }
            '&' => {
                out.push(Token::Amp);
                i += 1;
            }
            '>' => {
                if i + 1 < chars.len() && chars[i + 1] == '>' {
                    out.push(Token::Shuffle);
                    i += 2;
                } else {
                    return Err(GlasError::msg("unexpected '>' (did you mean '>>'?)"));
                }
            }
            ':' => {
                if i + 1 < chars.len() && chars[i + 1] == ':' {
                    out.push(Token::ColonColon);
                    i += 2;
                } else {
                    out.push(Token::Colon);
                    i += 1;
                }
            }
            '@' => {
                out.push(Token::At);
                i += 1;
            }
            '=' => {
                out.push(Token::Assign);
                i += 1;
            }
            '!' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    out.push(Token::Neq);
                    i += 2;
                } else if i + 2 < chars.len()
                    && chars[i + 1] == 'i'
                    && chars[i + 2] == 'n'
                    && (i + 3 >= chars.len()
                        || !(chars[i + 3].is_alphanumeric() || chars[i + 3] == '_'))
                {
                    out.push(Token::NotIn);
                    i += 3;
                } else {
                    return Err(GlasError::msg(
                        "unexpected '!' (did you mean '!=', '!in', or 'not'?)",
                    ));
                }
            }
            '(' => {
                out.push(Token::LParen);
                i += 1;
            }
            ')' => {
                out.push(Token::RParen);
                i += 1;
            }
            '[' => {
                out.push(Token::LBracket);
                i += 1;
            }
            ']' => {
                out.push(Token::RBracket);
                i += 1;
            }
            '{' => {
                out.push(Token::LBrace);
                brace_depth += 1;
                i += 1;
            }
            '}' => {
                out.push(Token::RBrace);
                brace_depth = (brace_depth - 1).max(0);
                i += 1;
            }
            ';' => {
                out.push(Token::Semi);
                i += 1;
            }
            ',' => {
                out.push(Token::Comma);
                i += 1;
            }
            '∅' => {
                out.push(Token::EmptySet);
                i += 1;
            }
            '.' => {
                if i + 1 < chars.len() && chars[i + 1] == '.' {
                    out.push(Token::DotDot);
                    i += 2;
                } else {
                    return Err(GlasError::msg("unexpected '.'"));
                }
            }
            '"' | '\'' => {
                let quote = c;
                i += 1;
                let mut s = String::new();
                let mut closed = false;
                while i < chars.len() {
                    let ch = chars[i];
                    if ch == '\\' && i + 1 < chars.len() {
                        let nxt = chars[i + 1];
                        match nxt {
                            'n' => s.push('\n'),
                            't' => s.push('\t'),
                            'r' => s.push('\r'),
                            other => s.push(other),
                        }
                        i += 2;
                        continue;
                    }
                    if ch == quote {
                        closed = true;
                        i += 1;
                        break;
                    }
                    s.push(ch);
                    i += 1;
                }
                if !closed {
                    return Err(GlasError::msg("unterminated string literal"));
                }
                out.push(Token::Str(s));
            }
            ch if ch.is_ascii_digit() => {
                let start = i;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                if i + 1 < chars.len() && chars[i] == '.' && chars[i + 1].is_ascii_digit() {
                    i += 1;
                    while i < chars.len() && chars[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                let s: String = chars[start..i].iter().collect();
                let n: f64 = s
                    .parse()
                    .map_err(|_| GlasError::msg(format!("bad number '{}'", s)))?;
                out.push(Token::Number(n));
            }
            ch if ch.is_alphabetic() || ch == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                if s == "_" {
                    out.push(Token::Underscore);
                } else if s == "in" {
                    out.push(Token::In);
                } else {
                    out.push(Token::Ident(s));
                }
            }
            other => {
                return Err(GlasError::msg(format!("unexpected character '{}'", other)));
            }
        }
    }
    out.push(Token::Eof);
    Ok(out)
}

pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    pub fn new(src: &str) -> Result<Self> {
        Ok(Parser {
            tokens: lex(src)?,
            pos: 0,
        })
    }

    pub fn peek(&self) -> &Token {
        self.tokens.get(self.pos).unwrap_or(&Token::Eof)
    }

    pub fn peek_at(&self, delta: usize) -> &Token {
        self.tokens.get(self.pos + delta).unwrap_or(&Token::Eof)
    }

    pub fn next(&mut self) -> Token {
        let t = self.peek().clone();
        if self.pos < self.tokens.len() {
            self.pos += 1;
        }
        t
    }

    fn expect(&mut self, expected: &Token, what: &str) -> Result<()> {
        let got = self.next();
        if &got == expected {
            Ok(())
        } else {
            Err(GlasError::msg(format!(
                "expected {}, found {:?}",
                what, got
            )))
        }
    }

    fn expect_ident(&mut self) -> Result<String> {
        match self.next() {
            Token::Ident(s) => Ok(s),
            other => Err(GlasError::msg(format!(
                "expected identifier, found {:?}",
                other
            ))),
        }
    }

    fn expect_year(&mut self) -> Result<i32> {
        match self.next() {
            Token::Number(n) => Ok(n as i32),
            other => Err(GlasError::msg(format!(
                "expected year number, found {:?}",
                other
            ))),
        }
    }

    fn parse_args(&mut self) -> Result<Vec<Expr>> {
        // LParen already consumed.
        let mut args = Vec::new();
        if self.peek() == &Token::RParen {
            self.next();
            return Ok(args);
        }
        loop {
            let e = self.parse_expr_bp(0)?;
            args.push(e);
            match self.peek() {
                Token::Comma => {
                    self.next();
                }
                Token::RParen => {
                    self.next();
                    break;
                }
                other => {
                    return Err(GlasError::msg(format!(
                        "expected ',' or ')' in argument list, found {:?}",
                        other
                    )));
                }
            }
        }
        Ok(args)
    }

    fn parse_prefix(&mut self) -> Result<Expr> {
        let tok = self.next();
        match tok {
            Token::Number(n) => Ok(Expr::Number(n)),
            Token::Str(s) => Ok(Expr::Str(s)),
            Token::At => match self.next() {
                Token::Str(s) => Ok(Expr::Doc(s)),
                other => Err(GlasError::msg(format!(
                    "expected quoted title after '@' (use @\"Title\"), found {:?}",
                    other
                ))),
            },
            Token::Ident(name) => {
                if self.peek() == &Token::LParen {
                    self.next();
                    let args = self.parse_args()?;
                    Ok(Expr::Call { name, args })
                } else {
                    Ok(Expr::Ident(name))
                }
            }
            Token::Underscore => Ok(Expr::Underscore),
            Token::WitnessRef(n) => Ok(Expr::WitnessRef(n)),
            Token::BeadRef(n) => Ok(Expr::BeadRef(n)),
            Token::MoveRef(n) => Ok(Expr::MoveRef(n)),
            Token::MoveWitnessRef(n, k) => Ok(Expr::MoveWitnessRef(n, k)),
            Token::ClusterRef(n) => Ok(Expr::ClusterRef(n)),
            Token::EmptySet => Ok(Expr::EmptySet),
            Token::Question => {
                if matches!(
                    self.peek(),
                    Token::Eof
                        | Token::RParen
                        | Token::RBracket
                        | Token::Comma
                        | Token::Assign
                        | Token::Neq
                        | Token::QuestionOp
                ) {
                    Ok(Expr::QuestionMark)
                } else {
                    let e = self.parse_expr_bp(7)?;
                    Ok(Expr::Probe(Box::new(e)))
                }
            }
            Token::LParen => {
                if self.peek() == &Token::RParen {
                    self.next();
                    Ok(Expr::EmptySet)
                } else {
                    let e = self.parse_expr_bp(0)?;
                    self.expect(&Token::RParen, "')'")?;
                    Ok(e)
                }
            }
            Token::LBracket => {
                if self.peek() == &Token::RBracket {
                    return Err(GlasError::msg(
                        "empty list [] is not allowed (list at least one operand)",
                    ));
                }
                let mut items = Vec::new();
                loop {
                    let item = self.parse_expr_bp(0)?;
                    if matches!(item, Expr::List(_)) {
                        return Err(GlasError::msg(
                            "nested lists are not allowed",
                        ));
                    }
                    items.push(item);
                    match self.next() {
                        Token::Comma => {
                            if self.peek() == &Token::RBracket {
                                return Err(GlasError::msg(
                                    "trailing comma in list is not allowed",
                                ));
                            }
                        }
                        Token::RBracket => break,
                        other => {
                            return Err(GlasError::msg(format!(
                                "expected ',' or ']' in list, found {:?}",
                                other
                            )));
                        }
                    }
                }
                Ok(Expr::List(items))
            }
            Token::Minus => {
                let e = self.parse_prefix()?;
                match e {
                    Expr::Number(n) => Ok(Expr::Number(-n)),
                    other => Err(GlasError::msg(format!(
                        "unary '-' is only supported on numbers, found {}",
                        other
                    ))),
                }
            }
            other => Err(GlasError::msg(format!(
                "unexpected token in expression: {:?}",
                other
            ))),
        }
    }

    pub fn parse_expr_bp(&mut self, min_bp: u8) -> Result<Expr> {
        let mut lhs = self.parse_prefix()?;
        loop {
            let tok = self.peek().clone();
            if tok == Token::At {
                if 6 < min_bp {
                    break;
                }
                self.next();
                let lo = self.expect_year()?;
                let mut hi = lo;
                if self.peek() == &Token::DotDot {
                    self.next();
                    hi = self.expect_year()?;
                }
                lhs = Expr::TimeFilter {
                    target: Box::new(lhs),
                    lo,
                    hi,
                };
                continue;
            }
            if tok == Token::Star {
                if 7 < min_bp {
                    break;
                }
                self.next();
                let rhs = self.parse_expr_bp(8)?;
                lhs = Self::make_scale(lhs, rhs)?;
                continue;
            }
            let (lbp, rbp, op) = match tok {
                Token::ColonColon => (1, 2, BinOp::Desugar),
                Token::Shuffle => (2, 3, BinOp::Shuffle),
                Token::Amp => (3, 4, BinOp::And),
                Token::Plus => (4, 5, BinOp::Add),
                Token::Minus => (4, 5, BinOp::Sub),
                Token::Colon => (5, 6, BinOp::Rotor),
                _ => break,
            };
            if lbp < min_bp {
                break;
            }
            self.next();
            let rhs_parsed = self.parse_expr_bp(rbp)?;
            let rhs = if op == BinOp::Desugar {
                match rhs_parsed {
                    Expr::Binary {
                        op: BinOp::Rotor,
                        lhs,
                        rhs,
                    } if *rhs == Expr::QuestionMark => *lhs,
                    other => other,
                }
            } else {
                rhs_parsed
            };
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn make_scale(lhs: Expr, rhs: Expr) -> Result<Expr> {
        match (lhs, rhs) {
            (Expr::Number(f), expr) | (expr, Expr::Number(f)) => {
                let factor = crate::ast::validate_scale_factor(f)?;
                Ok(Expr::Scale {
                    factor,
                    expr: Box::new(expr),
                })
            }
            (l, r) => Err(GlasError::msg(format!(
                "scaling requires a numeric factor (use X * 2.5 or 0.5 * X), found {} * {}",
                l, r
            ))),
        }
    }

    pub fn parse_expr(&mut self) -> Result<Expr> {
        let e = self.parse_expr_bp(0)?;
        if self.peek() != &Token::Eof {
            return Err(GlasError::msg(format!(
                "unexpected trailing token {:?}",
                self.peek()
            )));
        }
        Ok(e)
    }

    fn skip_separators(&mut self) {
        while matches!(self.peek(), Token::Newline | Token::Semi) {
            self.next();
        }
    }

    fn try_parse_empty_marker(&mut self) -> bool {
        match self.peek() {
            Token::EmptySet => {
                self.next();
                true
            }
            Token::Ident(s) if s == "empty" || s == "∅" => {
                self.next();
                true
            }
            Token::LParen if self.peek_at(1) == &Token::RParen => {
                self.next();
                self.next();
                true
            }
            _ => false,
        }
    }

    fn parse_system(&mut self, var: String, horizon: Option<Expr>, verb: &str) -> Result<SolveSystem> {
        self.expect(&Token::LBrace, "'{'")?;
        let mut constraints: Vec<SolveConstraint> = Vec::new();
        loop {
            self.skip_separators();
            if self.peek() == &Token::RBrace {
                self.next();
                break;
            }
            let lhs = self.parse_expr_bp(0)?;
            let constraint = match self.peek().clone() {
                Token::Assign => {
                    self.next();
                    if self.try_parse_empty_marker() {
                        SolveConstraint::Silence { lhs }
                    } else {
                        let rhs = self.parse_expr_bp(0)?;
                        SolveConstraint::Equation { lhs, rhs }
                    }
                }
                Token::Neq => {
                    self.next();
                    if self.try_parse_empty_marker() {
                        SolveConstraint::Existence { lhs }
                    } else {
                        let rhs = self.parse_expr_bp(0)?;
                        SolveConstraint::NonIdentity { lhs, rhs }
                    }
                }
                Token::In => {
                    self.next();
                    let rhs = self.parse_expr_bp(0)?;
                    SolveConstraint::Member { lhs, rhs }
                }
                Token::NotIn => {
                    self.next();
                    let rhs = self.parse_expr_bp(0)?;
                    SolveConstraint::NotMember { lhs, rhs }
                }
                other => {
                    return Err(GlasError::msg(format!(
                        "expected '=', '!=', 'in', or '!in' in {} constraint, found {:?}",
                        verb,
                        other
                    )));
                }
            };
            constraints.push(constraint);
            match self.peek() {
                Token::Newline | Token::Semi => self.skip_separators(),
                Token::RBrace => {
                    self.next();
                    break;
                }
                other => {
                    return Err(GlasError::msg(format!(
                        "expected constraint separator or '}}' in {} system, found {:?}",
                        verb,
                        other
                    )));
                }
            }
        }
        if constraints.is_empty() {
            return Err(GlasError::msg(format!(
                "{} system requires at least one constraint inside '{{ ... }}'",
                verb
            )));
        }
        if !constraints.iter().any(|c| {
            c.exprs()
                .into_iter()
                .any(|e| crate::ast::contains_ident(e, &var))
        }) {
            return Err(GlasError::msg(format!(
                "{} variable '{}' is not used in any system constraint",
                verb, var
            )));
        }
        Ok(SolveSystem {
            var,
            horizon,
            constraints,
        })
    }

    fn finish_system(&mut self, system: SolveSystem) -> Result<Stmt> {
        if self.peek() != &Token::Eof {
            return Err(GlasError::msg(format!(
                "unexpected trailing token {:?} in solve",
                self.peek()
            )));
        }
        Ok(Stmt::Solve(SolveKind::System(system)))
    }

    fn every_horizon_error() -> GlasError {
        GlasError::msg("every requires a horizon domain (e.g. every x: Religion { ... })")
    }

    fn parse_every(&mut self) -> Result<Stmt> {
        let var = match self.peek().clone() {
            Token::Ident(v) => v,
            _ => return Err(Self::every_horizon_error()),
        };
        if self.peek_at(1) != &Token::Colon {
            return Err(Self::every_horizon_error());
        }
        self.next();
        self.next();
        let horizon = match self.parse_expr_bp(0) {
            Ok(h) => h,
            Err(_) => return Err(Self::every_horizon_error()),
        };
        if self.peek() != &Token::LBrace {
            return Err(Self::every_horizon_error());
        }
        let sys = self.parse_system(var, Some(horizon), "every")?;
        if self.peek() != &Token::Eof {
            return Err(GlasError::msg(format!(
                "unexpected trailing token {:?} in every",
                self.peek()
            )));
        }
        let horizon = sys.horizon.ok_or_else(Self::every_horizon_error)?;
        Ok(Stmt::Every(EverySystem {
            var: sys.var,
            horizon,
            constraints: sys.constraints,
        }))
    }

    fn parse_solve(&mut self) -> Result<Stmt> {
        // `solve { ... }` — implicit unknown `x`, no horizon.
        if self.peek() == &Token::LBrace {
            let system = self.parse_system("x".to_string(), None, "solve")?;
            return self.finish_system(system);
        }
        // `solve <var> { ... }` or `solve <var>: <horizon> { ... }`.
        // The colon is a horizon separator only when a `{...}` block follows;
        // otherwise backtrack and parse legacy `solve x : B = C` (rotor).
        if let Token::Ident(var) = self.peek().clone() {
            if self.peek_at(1) == &Token::LBrace {
                self.next();
                let system = self.parse_system(var, None, "solve")?;
                return self.finish_system(system);
            }
            if self.peek_at(1) == &Token::Colon {
                let save = self.pos;
                self.next();
                self.next();
                let parsed = self.parse_expr_bp(0);
                if let Ok(horizon) = parsed {
                    if self.peek() == &Token::LBrace {
                        let system = self.parse_system(var, Some(horizon), "solve")?;
                        return self.finish_system(system);
                    }
                }
                self.pos = save;
            }
        }
        let a = self.parse_expr_bp(0)?;
        match self.peek().clone() {
            Token::QuestionOp => {
                self.next();
                let b = self.parse_expr_bp(0)?;
                self.expect(&Token::Assign, "'='")?;
                let c = self.parse_expr_bp(0)?;
                if self.peek() != &Token::Eof {
                    return Err(GlasError::msg(format!(
                        "unexpected trailing token {:?} in solve",
                        self.peek()
                    )));
                }
                Ok(Stmt::Solve(SolveKind::OpSearch { a, b, c }))
            }
            Token::Assign => {
                self.next();
                if self.try_parse_empty_marker() {
                    if self.peek() != &Token::Eof {
                        return Err(GlasError::msg(format!(
                            "unexpected trailing token {:?} in solve",
                            self.peek()
                        )));
                    }
                    return Ok(Stmt::Solve(SolveKind::System(SolveSystem {
                        var: "x".to_string(),
                        horizon: None,
                        constraints: vec![SolveConstraint::Silence { lhs: a }],
                    })));
                }
                let rhs = self.parse_expr_bp(0)?;
                if self.peek() != &Token::Eof {
                    return Err(GlasError::msg(format!(
                        "unexpected trailing token {:?} in solve",
                        self.peek()
                    )));
                }
                Ok(Stmt::Solve(SolveKind::Equation { lhs: a, rhs }))
            }
            Token::Neq => {
                self.next();
                if self.try_parse_empty_marker() {
                    if self.peek() != &Token::Eof {
                        return Err(GlasError::msg(format!(
                            "unexpected trailing token {:?} in solve",
                            self.peek()
                        )));
                    }
                    return Ok(Stmt::Solve(SolveKind::Existence { lhs: a }));
                }
                let rhs = self.parse_expr_bp(0)?;
                if self.peek() != &Token::Eof {
                    return Err(GlasError::msg(format!(
                        "unexpected trailing token {:?} in solve",
                        self.peek()
                    )));
                }
                if rhs == Expr::EmptySet {
                    return Ok(Stmt::Solve(SolveKind::Existence { lhs: a }));
                }
                Ok(Stmt::Solve(SolveKind::System(SolveSystem {
                    var: "x".to_string(),
                    horizon: None,
                    constraints: vec![SolveConstraint::NonIdentity { lhs: a, rhs }],
                })))
            }
            Token::In | Token::NotIn => {
                let negated = matches!(self.peek(), Token::NotIn);
                self.next();
                let rhs = self.parse_expr_bp(0)?;
                if self.peek() != &Token::Eof {
                    return Err(GlasError::msg(format!(
                        "unexpected trailing token {:?} in solve",
                        self.peek()
                    )));
                }
                let constraint = if negated {
                    SolveConstraint::NotMember { lhs: a, rhs }
                } else {
                    SolveConstraint::Member { lhs: a, rhs }
                };
                Ok(Stmt::Solve(SolveKind::System(SolveSystem {
                    var: "x".to_string(),
                    horizon: None,
                    constraints: vec![constraint],
                })))
            }
            other => Err(GlasError::msg(format!(
                "solve expects '=', '!=', 'in', '!in', '?op', or a '{{ ... }}' system, found {:?}",
                other
            ))),
        }
    }

    pub fn parse_statement(&mut self) -> Result<Stmt> {
        if self.peek() == &Token::Eof {
            return Err(GlasError::msg("empty statement"));
        }
        match self.peek().clone() {
            Token::Ident(kw) if kw == "let" => {
                self.next();
                let name = self.expect_ident()?;
                if self.peek() == &Token::LParen {
                    self.next();
                    let mut params = Vec::new();
                    if self.peek() != &Token::RParen {
                        loop {
                            let p = self.expect_ident()?;
                            params.push(p);
                            match self.peek() {
                                Token::Comma => {
                                    self.next();
                                }
                                Token::RParen => break,
                                other => {
                                    return Err(GlasError::msg(format!(
                                        "expected ',' or ')' in parameter list, found {:?}",
                                        other
                                    )));
                                }
                            }
                        }
                    }
                    self.expect(&Token::RParen, "')'")?;
                    self.expect(&Token::Assign, "'='")?;
                    let body = self.parse_expr_bp(0)?;
                    if self.peek() != &Token::Eof {
                        return Err(GlasError::msg(format!(
                            "unexpected trailing token {:?}",
                            self.peek()
                        )));
                    }
                    let is_live = params.is_empty();
                    Ok(Stmt::Let {
                        name,
                        params,
                        body,
                        is_live,
                    })
                } else if self.peek() == &Token::Eof {
                    // `let a` — empty PolesOnly symbol declaration.
                    Ok(Stmt::LetEmpty { name })
                } else {
                    self.expect(&Token::Assign, "'='")?;
                    let expr = self.parse_expr_bp(0)?;
                    if self.peek() != &Token::Eof {
                        return Err(GlasError::msg(format!(
                            "unexpected trailing token {:?}",
                            self.peek()
                        )));
                    }
                    Ok(Stmt::LetStatic { name, expr })
                }
            }
            Token::Ident(kw) if kw == "solve" => {
                self.next();
                self.parse_solve()
            }
            Token::Ident(kw) if kw == "every" => {
                self.next();
                self.parse_every()
            }
            Token::Ident(name)
                if matches!(self.peek_at(1), Token::PlusEq | Token::MinusEq) =>
            {
                self.next();
                let sign = match self.next() {
                    Token::PlusEq => 1i8,
                    Token::MinusEq => -1i8,
                    _ => unreachable!(),
                };
                let rhs = self.parse_expr_bp(0)?;
                if self.peek() != &Token::Eof {
                    return Err(GlasError::msg(format!(
                        "unexpected trailing token {:?}",
                        self.peek()
                    )));
                }
                Ok(Stmt::Cultivate { name, sign, rhs })
            }
            _ => {
                let expr = self.parse_expr_bp(0)?;
                if matches!(self.peek(), Token::In | Token::NotIn) {
                    let negated = matches!(self.peek(), Token::NotIn);
                    self.next();
                    let rhs = self.parse_expr_bp(0)?;
                    if self.peek() != &Token::Eof {
                        return Err(GlasError::msg(format!(
                            "unexpected trailing token {:?}",
                            self.peek()
                        )));
                    }
                    return Ok(Stmt::CheckMember {
                        lhs: expr,
                        rhs,
                        negated,
                    });
                }
                if self.peek() != &Token::Eof {
                    return Err(GlasError::msg(format!(
                        "unexpected trailing token {:?}",
                        self.peek()
                    )));
                }
                Ok(Stmt::Expr(expr))
            }
        }
    }
}

pub fn parse_statement(src: &str) -> Result<Stmt> {
    let mut p = Parser::new(src)?;
    p.parse_statement()
}

pub fn parse_expr_str(src: &str) -> Result<Expr> {
    let mut p = Parser::new(src)?;
    p.parse_expr()
}
