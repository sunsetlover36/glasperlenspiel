use std::fmt;

use crate::{GlasError, Result};

pub fn validate_scale_factor(factor: f64) -> Result<f32> {
    if !factor.is_finite() || factor <= 0.0 || factor > f32::MAX as f64 {
        return Err(GlasError::msg(format!(
            "invalid scaling factor {}: factor must be finite, positive, and within f32 range",
            factor
        )));
    }
    let f = factor as f32;
    if !f.is_finite() || f <= 0.0 {
        return Err(GlasError::msg(format!(
            "invalid scaling factor {}: factor must be finite and positive",
            factor
        )));
    }
    Ok(f)
}

pub fn checked_scale_product(a: f32, b: f32) -> Result<f32> {
    if !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
        return Err(GlasError::msg(format!(
            "invalid scaling product {} * {}: factors must be finite and positive",
            a, b
        )));
    }
    let p = a * b;
    if !p.is_finite() || p <= 0.0 {
        return Err(GlasError::msg(format!(
            "scaling factor overflow: {} * {} is not representable",
            a, b
        )));
    }
    Ok(p)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    And,
    Shuffle,
    Rotor,
    Desugar,
}

impl BinOp {
    pub fn symbol(self) -> &'static str {
        match self {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::And => "&",
            BinOp::Shuffle => ">>",
            BinOp::Rotor => ":",
            BinOp::Desugar => "::",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Ident(String),
    /// Arbitrary natural-language text literal `"..."`.
    Str(String),
    /// Explicit corpus document reference `@"..."`.
    Doc(String),
    Number(f64),
    Underscore,
    WitnessRef(usize),
    BeadRef(usize),
    /// Result of move `%N` (1-based move number on the active branch).
    MoveRef(usize),
    /// Witness `%N#K` (1-based move and witness index on the active branch).
    MoveWitnessRef(usize, usize),
    /// Ephemeral cluster reference `^N` (1-based index in the last `:map`).
    ClusterRef(usize),
    EmptySet,
    QuestionMark,
    Call {
        name: String,
        args: Vec<Expr>,
    },
    Probe(Box<Expr>),
    TimeFilter {
        target: Box<Expr>,
        lo: i32,
        hi: i32,
    },
    /// Explicit scalar influence `X * 2.5` / `0.5 * X`.
    Scale {
        factor: f32,
        expr: Box<Expr>,
    },
    /// Bracket list of expressions (`[A, B, C]`). Allowed contextually for
    /// `in`/`!in`, horizons, and multi-seed `:crawl`/`:links`.
    List(Vec<Expr>),
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Expr::Ident(s) => write!(f, "{}", s),
            Expr::Str(s) => write!(f, "\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"")),
            Expr::Doc(s) => write!(f, "@\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"")),
            Expr::Number(n) => {
                if n.fract() == 0.0 {
                    write!(f, "{}", *n as i64)
                } else {
                    write!(f, "{}", n)
                }
            }
            Expr::Underscore => write!(f, "_"),
            Expr::WitnessRef(n) => write!(f, "#{}", n),
            Expr::BeadRef(n) => write!(f, "${}", n),
            Expr::MoveRef(n) => write!(f, "%{}", n),
            Expr::MoveWitnessRef(n, k) => write!(f, "%{}#{}", n, k),
            Expr::ClusterRef(n) => write!(f, "^{}", n),
            Expr::EmptySet => write!(f, "∅"),
            Expr::QuestionMark => write!(f, "?"),
            Expr::Call { name, args } => {
                write!(f, "{}(", name)?;
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", a)?;
                }
                write!(f, ")")
            }
            Expr::Probe(e) => write!(f, "(?{})", e),
            Expr::TimeFilter { target, lo, hi } => {
                if lo == hi {
                    write!(f, "({} @ {})", target, lo)
                } else {
                    write!(f, "({} @ {}..{})", target, lo, hi)
                }
            }
            Expr::Scale { factor, expr } => write!(f, "({} * {})", factor, expr),
            Expr::List(items) => {
                write!(f, "[")?;
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", item)?;
                }
                write!(f, "]")
            }
            Expr::Binary { op, lhs, rhs } => {
                write!(f, "({} {} {})", lhs, op.symbol(), rhs)
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum SolveConstraint {
    Equation { lhs: Expr, rhs: Expr },
    Existence { lhs: Expr },
    Silence { lhs: Expr },
    NonIdentity { lhs: Expr, rhs: Expr },
    Member { lhs: Expr, rhs: Expr },
    NotMember { lhs: Expr, rhs: Expr },
}

impl SolveConstraint {
    pub fn exprs(&self) -> Vec<&Expr> {
        match self {
            SolveConstraint::Equation { lhs, rhs }
            | SolveConstraint::NonIdentity { lhs, rhs }
            | SolveConstraint::Member { lhs, rhs }
            | SolveConstraint::NotMember { lhs, rhs } => vec![lhs, rhs],
            SolveConstraint::Existence { lhs } | SolveConstraint::Silence { lhs } => vec![lhs],
        }
    }
}

impl fmt::Display for SolveConstraint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SolveConstraint::Equation { lhs, rhs } => write!(f, "{} = {}", lhs, rhs),
            SolveConstraint::Existence { lhs } => write!(f, "{} != ()", lhs),
            SolveConstraint::Silence { lhs } => write!(f, "{} = ()", lhs),
            SolveConstraint::NonIdentity { lhs, rhs } => write!(f, "{} != {}", lhs, rhs),
            SolveConstraint::Member { lhs, rhs } => write!(f, "{} in {}", lhs, rhs),
            SolveConstraint::NotMember { lhs, rhs } => write!(f, "{} !in {}", lhs, rhs),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SolveSystem {
    pub var: String,
    pub horizon: Option<Expr>,
    pub constraints: Vec<SolveConstraint>,
}

impl SolveSystem {
    pub fn all_exprs(&self) -> Vec<&Expr> {
        let mut out = Vec::new();
        if let Some(h) = &self.horizon {
            out.push(h);
        }
        for c in &self.constraints {
            out.extend(c.exprs());
        }
        out
    }

    pub fn uses_var(&self, var: &str) -> bool {
        self.constraints.iter().any(|c| {
            c.exprs()
                .into_iter()
                .any(|e| contains_ident(e, var))
        })
    }

    pub fn summary(&self) -> String {
        let scope = match &self.horizon {
            Some(h) => format!("{}: {}", self.var, h),
            None => self.var.clone(),
        };
        let body = if self.constraints.len() == 1 {
            self.constraints[0].to_string()
        } else {
            format!("{} constraints", self.constraints.len())
        };
        format!("{} {{ {} }}", scope, body)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum SolveKind {
    Equation { lhs: Expr, rhs: Expr },
    Existence { lhs: Expr },
    OpSearch { a: Expr, b: Expr, c: Expr },
    System(SolveSystem),
}

#[derive(Clone, Debug, PartialEq)]
pub struct EverySystem {
    pub var: String,
    pub horizon: Expr,
    pub constraints: Vec<SolveConstraint>,
}

impl EverySystem {
    pub fn all_exprs(&self) -> Vec<&Expr> {
        let mut out = Vec::with_capacity(1 + self.constraints.len() * 2);
        out.push(&self.horizon);
        for c in &self.constraints {
            out.extend(c.exprs());
        }
        out
    }

    pub fn uses_var(&self, var: &str) -> bool {
        self.constraints.iter().any(|c| {
            c.exprs()
                .into_iter()
                .any(|e| contains_ident(e, var))
        })
    }

    pub fn summary(&self) -> String {
        let body = if self.constraints.len() == 1 {
            self.constraints[0].to_string()
        } else {
            format!("{} constraints", self.constraints.len())
        };
        format!("{}: {} {{ {} }}", self.var, self.horizon, body)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    Let {
        name: String,
        params: Vec<String>,
        body: Expr,
        is_live: bool,
    },
    LetStatic {
        name: String,
        expr: Expr,
    },
    /// `let a` — declare an empty PolesOnly symbol without wiping existing poles.
    LetEmpty {
        name: String,
    },
    Cultivate {
        name: String,
        sign: i8,
        rhs: Expr,
    },
    Solve(SolveKind),
    Every(EverySystem),
    CheckMember {
        lhs: Expr,
        rhs: Expr,
        negated: bool,
    },
    Expr(Expr),
}

pub fn contains_ident(expr: &Expr, name: &str) -> bool {
    match expr {
        Expr::Ident(s) => s == name,
        Expr::Call { args, .. } => args.iter().any(|a| contains_ident(a, name)),
        Expr::List(items) => items.iter().any(|e| contains_ident(e, name)),
        Expr::Probe(e) | Expr::TimeFilter { target: e, .. } | Expr::Scale { expr: e, .. } => {
            contains_ident(e, name)
        }
        Expr::Binary { lhs, rhs, .. } => {
            contains_ident(lhs, name) || contains_ident(rhs, name)
        }
        _ => false,
    }
}

/// Collect bare identifier names used in an expression (excluding call heads and `x`/`_`).
pub fn collect_idents(expr: &Expr, out: &mut Vec<String>) {
    match expr {
        Expr::Ident(s) => {
            if s != "x" && s != "_" && s != "links" && s != "~links" {
                out.push(s.clone());
            }
        }
        Expr::Call { name: _, args } => {
            for a in args {
                collect_idents(a, out);
            }
        }
        Expr::List(items) => {
            for e in items {
                collect_idents(e, out);
            }
        }
        Expr::Probe(e) | Expr::TimeFilter { target: e, .. } | Expr::Scale { expr: e, .. } => {
            collect_idents(e, out)
        }
        Expr::Binary { lhs, rhs, .. } => {
            collect_idents(lhs, out);
            collect_idents(rhs, out);
        }
        _ => {}
    }
}

/// Collect explicit corpus document references (`@"..."`).
pub fn collect_doc_refs(expr: &Expr, out: &mut Vec<String>) {
    match expr {
        Expr::Doc(s) => out.push(s.clone()),
        Expr::Call { args, .. } => {
            for a in args {
                collect_doc_refs(a, out);
            }
        }
        Expr::List(items) => {
            for e in items {
                collect_doc_refs(e, out);
            }
        }
        Expr::Probe(e) | Expr::TimeFilter { target: e, .. } | Expr::Scale { expr: e, .. } => {
            collect_doc_refs(e, out)
        }
        Expr::Binary { lhs, rhs, .. } => {
            collect_doc_refs(lhs, out);
            collect_doc_refs(rhs, out);
        }
        _ => {}
    }
}

/// Collect ephemeral cluster references (`^N`).
pub fn collect_cluster_refs(expr: &Expr, out: &mut Vec<usize>) {
    match expr {
        Expr::ClusterRef(k) => out.push(*k),
        Expr::Call { args, .. } => {
            for a in args {
                collect_cluster_refs(a, out);
            }
        }
        Expr::List(items) => {
            for e in items {
                collect_cluster_refs(e, out);
            }
        }
        Expr::Probe(e) | Expr::TimeFilter { target: e, .. } | Expr::Scale { expr: e, .. } => {
            collect_cluster_refs(e, out)
        }
        Expr::Binary { lhs, rhs, .. } => {
            collect_cluster_refs(lhs, out);
            collect_cluster_refs(rhs, out);
        }
        _ => {}
    }
}

/// Collect arbitrary text literals (`"..."`).
pub fn collect_text_literals(expr: &Expr, out: &mut Vec<String>) {
    match expr {
        Expr::Str(s) => out.push(s.clone()),
        Expr::Call { args, .. } => {
            for a in args {
                collect_text_literals(a, out);
            }
        }
        Expr::List(items) => {
            for e in items {
                collect_text_literals(e, out);
            }
        }
        Expr::Probe(e) | Expr::TimeFilter { target: e, .. } | Expr::Scale { expr: e, .. } => {
            collect_text_literals(e, out)
        }
        Expr::Binary { lhs, rhs, .. } => {
            collect_text_literals(lhs, out);
            collect_text_literals(rhs, out);
        }
        _ => {}
    }
}

/// True when an expression contains a move-history reference (`%N` / `%N#K`).
pub fn contains_move_ref(expr: &Expr) -> bool {
    match expr {
        Expr::MoveRef(_) | Expr::MoveWitnessRef(_, _) => true,
        Expr::Call { args, .. } => args.iter().any(contains_move_ref),
        Expr::List(items) => items.iter().any(contains_move_ref),
        Expr::Probe(e) | Expr::TimeFilter { target: e, .. } | Expr::Scale { expr: e, .. } => {
            contains_move_ref(e)
        }
        Expr::Binary { lhs, rhs, .. } => contains_move_ref(lhs) || contains_move_ref(rhs),
        _ => false,
    }
}

/// True when an expression contains an ephemeral cluster reference (`^N`).
pub fn contains_cluster_ref(expr: &Expr) -> bool {
    match expr {
        Expr::ClusterRef(_) => true,
        Expr::Call { args, .. } => args.iter().any(contains_cluster_ref),
        Expr::List(items) => items.iter().any(contains_cluster_ref),
        Expr::Probe(e) | Expr::TimeFilter { target: e, .. } | Expr::Scale { expr: e, .. } => {
            contains_cluster_ref(e)
        }
        Expr::Binary { lhs, rhs, .. } => {
            contains_cluster_ref(lhs) || contains_cluster_ref(rhs)
        }
        _ => false,
    }
}

/// True when an expression contains a session-ephemeral reference
/// (`%N` / `%N#K` or `^N`) that must not be captured inside persisted function bodies.
pub fn contains_ephemeral_ref(expr: &Expr) -> bool {
    match expr {
        Expr::MoveRef(_) | Expr::MoveWitnessRef(_, _) | Expr::ClusterRef(_) => true,
        Expr::Call { args, .. } => args.iter().any(contains_ephemeral_ref),
        Expr::List(items) => items.iter().any(contains_ephemeral_ref),
        Expr::Probe(e) | Expr::TimeFilter { target: e, .. } | Expr::Scale { expr: e, .. } => {
            contains_ephemeral_ref(e)
        }
        Expr::Binary { lhs, rhs, .. } => contains_ephemeral_ref(lhs) || contains_ephemeral_ref(rhs),
        _ => false,
    }
}

/// Backwards-compatible helper: collect explicit document reference strings.
pub fn collect_strings(expr: &Expr, out: &mut Vec<String>) {
    collect_doc_refs(expr, out)
}

pub fn collect_system_text_literals(system: &SolveSystem, out: &mut Vec<String>) {
    for e in system.all_exprs() {
        collect_text_literals(e, out);
    }
}

pub fn collect_system_doc_refs(system: &SolveSystem, out: &mut Vec<String>) {
    for e in system.all_exprs() {
        collect_doc_refs(e, out);
    }
}

pub fn collect_system_idents(system: &SolveSystem, out: &mut Vec<String>) {
    for e in system.all_exprs() {
        collect_idents(e, out);
    }
}


/// Convert plain string tokens in an old persisted `fn:` body to explicit
/// corpus document references, preserving old semantics without embedding calls.
pub fn legacy_strings_to_docs(expr: Expr) -> Expr {
    match expr {
        Expr::Str(s) => Expr::Doc(s),
        Expr::Call { name, args } => Expr::Call {
            name,
            args: args.into_iter().map(legacy_strings_to_docs).collect(),
        },
        Expr::List(items) => Expr::List(
            items.into_iter().map(legacy_strings_to_docs).collect(),
        ),
        Expr::Probe(e) => Expr::Probe(Box::new(legacy_strings_to_docs(*e))),
        Expr::TimeFilter { target, lo, hi } => Expr::TimeFilter {
            target: Box::new(legacy_strings_to_docs(*target)),
            lo,
            hi,
        },
        Expr::Scale { factor, expr } => Expr::Scale {
            factor,
            expr: Box::new(legacy_strings_to_docs(*expr)),
        },
        Expr::Binary { op, lhs, rhs } => Expr::Binary {
            op,
            lhs: Box::new(legacy_strings_to_docs(*lhs)),
            rhs: Box::new(legacy_strings_to_docs(*rhs)),
        },
        other => other,
    }
}
