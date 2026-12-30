use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::env;
use std::fs;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rustyline::completion::{Completer, Pair};
use rustyline::error::ReadlineError;
use rustyline::highlight::Highlighter;
use rustyline::hint::Hinter;
use rustyline::history::DefaultHistory;
use rustyline::validate::Validator;
use rustyline::{CompletionType, Config, Context, Editor};

use crate::ast::Stmt;
use crate::algebra::{
    Crystal, LawMode, Outcome, ScoredBead, Value, COHERENCE_MIN, TAU_FLOOR,
};
use crate::cartridge::CartridgeData;
use crate::config;
use crate::crawl;
use crate::engine::{
    CheckMemberReport, Engine, EveryReport, MapClusterSummary, RunResult, SolveReport, SymbolKind,
    WebCandidate,
};
use crate::ingest;
use crate::jev::JevClient;
use crate::parser::{self, Token};
use crate::prepare::{self, ChatCompleter, PrepareOptions};
use crate::reader;
use crate::{GlasError, Result};

fn split_read_through(arg: &str) -> (String, Option<String>) {
    let trimmed = arg.trim();
    if let Some(rest) = trimmed.strip_prefix("through ") {
        return (String::new(), Some(rest.trim().to_string()));
    }
    let chars: Vec<(usize, char)> = trimmed.char_indices().collect();
    let mut quote: Option<char> = None;
    let mut i = 0usize;
    while i < chars.len() {
        let (byte_idx, c) = chars[i];
        if let Some(q) = quote {
            if c == '\\' && i + 1 < chars.len() {
                i += 2;
                continue;
            }
            if c == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if c == '"' || c == '\'' {
            quote = Some(c);
            i += 1;
            continue;
        }
        if trimmed[byte_idx..].starts_with("through")
            && (i == 0 || chars[i - 1].1.is_whitespace())
            && (i + 7 >= chars.len() || chars[i + 7].1.is_whitespace())
        {
            let target = trimmed[..byte_idx].trim().to_string();
            let after = trimmed[byte_idx + "through".len()..].trim().to_string();
            return (target, if after.is_empty() { None } else { Some(after) });
        }
        i += 1;
    }
    (trimmed.to_string(), None)
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedLensCommand {
    pub name: String,
    pub seed_expr: Option<String>,
    pub rubric: String,
}

fn glas_quote(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

fn glas_number(value: f64) -> String {
    let s = value.to_string();
    if !s.contains('e') && !s.contains('E') {
        return s;
    }
    let mut t = format!("{:.17}", value);
    while t.contains('.') && t.ends_with('0') {
        t.pop();
    }
    if t.ends_with('.') {
        t.pop();
    }
    t
}

fn token_source(token: &Token) -> Option<String> {
    Some(match token {
        Token::Ident(name) => name.clone(),
        Token::Str(value) => glas_quote(value),
        Token::Number(n) => glas_number(*n),
        Token::Plus => "+".into(),
        Token::Minus => "-".into(),
        Token::Star => "*".into(),
        Token::Amp => "&".into(),
        Token::Shuffle => ">>".into(),
        Token::Colon => ":".into(),
        Token::ColonColon => "::".into(),
        Token::At => "@".into(),
        Token::Question => "?".into(),
        Token::QuestionOp => "?op".into(),
        Token::Assign => "=".into(),
        Token::Neq => "!=".into(),
        Token::In => "in".into(),
        Token::NotIn => "!in".into(),
        Token::PlusEq => "+=".into(),
        Token::MinusEq => "-=".into(),
        Token::LParen => "(".into(),
        Token::RParen => ")".into(),
        Token::LBracket => "[".into(),
        Token::RBracket => "]".into(),
        Token::LBrace => "{".into(),
        Token::RBrace => "}".into(),
        Token::Semi => ";".into(),
        Token::Newline => "\n".into(),
        Token::Comma => ",".into(),
        Token::DotDot => "..".into(),
        Token::Underscore => "_".into(),
        Token::WitnessRef(n) => format!("#{}", n),
        Token::BeadRef(n) => format!("${}", n),
        Token::MoveRef(n) => format!("%{}", n),
        Token::MoveWitnessRef(n, k) => format!("%{}#{}", n, k),
        Token::ClusterRef(n) => format!("^{}", n),
        Token::EmptySet => "∅".into(),
        Token::Eof => return None,
    })
}

fn tokens_to_source(tokens: &[Token]) -> String {
    let mut out = String::new();
    let mut prev: Option<&Token> = None;
    for token in tokens {
        let Some(part) = token_source(token) else {
            continue;
        };
        if let Some(p) = prev {
            let no_space_before = matches!(
                token,
                Token::RParen
                    | Token::RBracket
                    | Token::RBrace
                    | Token::Comma
                    | Token::DotDot
                    | Token::Colon
                    | Token::ColonColon
                    | Token::Semi
            );
            let no_space_after_prev = matches!(
                p,
                Token::LParen
                    | Token::LBracket
                    | Token::LBrace
                    | Token::At
                    | Token::Question
                    | Token::QuestionOp
            );
            if !no_space_before && !no_space_after_prev {
                out.push(' ');
            }
        }
        out.push_str(&part);
        prev = Some(token);
    }
    out
}

fn token_can_end_expr(token: &Token) -> bool {
    matches!(
        token,
        Token::Ident(_)
            | Token::Str(_)
            | Token::Number(_)
            | Token::RParen
            | Token::RBracket
            | Token::RBrace
            | Token::Underscore
            | Token::WitnessRef(_)
            | Token::BeadRef(_)
            | Token::MoveRef(_)
            | Token::MoveWitnessRef(_, _)
            | Token::ClusterRef(_)
            | Token::EmptySet
            | Token::Question
    )
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedMapCommand {
    pub expr_source: String,
    pub threshold: Option<f32>,
}

/// Parse `:map [<expr>] [threshold]`.
///
/// A trailing numeric token is treated as a threshold only when it follows a
/// complete expression (or is the sole argument). This keeps infix, time-slice,
/// and reference expressions intact.
pub fn parse_map_command(arg: &str) -> Result<ParsedMapCommand> {
    let trimmed = arg.trim();
    if trimmed.is_empty() {
        return Ok(ParsedMapCommand {
            expr_source: "_".to_string(),
            threshold: None,
        });
    }
    let tokens = parser::lex(trimmed)?;
    let end = if matches!(tokens.last(), Some(Token::Eof)) {
        tokens.len().saturating_sub(1)
    } else {
        tokens.len()
    };
    if end == 0 {
        return Ok(ParsedMapCommand {
            expr_source: "_".to_string(),
            threshold: None,
        });
    }
    let mut expr_end = end;
    let mut threshold = None;
    if let Some(Token::Number(n)) = tokens.get(end - 1) {
        let is_trailing_threshold = end == 1 || token_can_end_expr(&tokens[end - 2]);
        if is_trailing_threshold {
            let f = *n as f32;
            if !f.is_finite() || f <= 0.0 || f >= 1.0 {
                return Err(GlasError::msg(
                    ":map threshold must be strictly between 0 and 1",
                ));
            }
            threshold = Some(f);
            expr_end = end - 1;
        }
    }
    let expr_source = if expr_end == 0 {
        "_".to_string()
    } else {
        tokens_to_source(&tokens[..expr_end])
    };
    if expr_source.trim().is_empty() {
        return Err(GlasError::msg("usage: :map [<expr>] [threshold]"));
    }
    parser::parse_expr_str(&expr_source)
        .map_err(|e| GlasError::msg(format!("invalid :map expression: {}", e)))?;
    Ok(ParsedMapCommand {
        expr_source,
        threshold,
    })
}

pub fn parse_lens_command(arg: &str) -> Result<ParsedLensCommand> {
    let usage = || GlasError::msg("usage: :lens <name> [@ <seed expr>] = \"<rubric>\"");
    let tokens = parser::lex(arg).map_err(|_| usage())?;
    let mut idx = 0usize;
    let name = match tokens.get(idx) {
        Some(Token::Ident(name)) if !name.is_empty() => name.clone(),
        _ => return Err(usage()),
    };
    idx += 1;
    let mut seed_expr = None;
    if matches!(tokens.get(idx), Some(Token::At)) {
        idx += 1;
        let start = idx;
        while idx < tokens.len()
            && !matches!(tokens.get(idx), Some(Token::Assign | Token::Eof))
        {
            idx += 1;
        }
        if start == idx {
            return Err(usage());
        }
        let mut seed_src = String::new();
        for (i, token) in tokens[start..idx].iter().enumerate() {
            let Some(part) = token_source(token) else {
                return Err(usage());
            };
            if i > 0
                && !matches!(
                    token,
                    Token::RParen
                        | Token::RBrace
                        | Token::Comma
                        | Token::DotDot
                        | Token::Colon
                        | Token::ColonColon
                        | Token::Semi
                )
            {
                let prev = &tokens[start + i - 1];
                if !matches!(
                    prev,
                    Token::LParen
                        | Token::LBrace
                        | Token::At
                        | Token::Question
                        | Token::QuestionOp
                ) {
                    seed_src.push(' ');
                }
            }
            seed_src.push_str(&part);
        }
        parser::parse_expr_str(&seed_src)
            .map_err(|e| GlasError::msg(format!("invalid seed expression: {}", e)))?;
        seed_expr = Some(seed_src);
    }
    if !matches!(tokens.get(idx), Some(Token::Assign)) {
        return Err(usage());
    }
    idx += 1;
    let rubric = match tokens.get(idx) {
        Some(Token::Str(value)) => value.clone(),
        _ => return Err(usage()),
    };
    idx += 1;
    if idx + 1 != tokens.len() || !matches!(tokens.get(idx), Some(Token::Eof)) {
        return Err(usage());
    }
    if rubric.trim().is_empty() {
        return Err(usage());
    }
    Ok(ParsedLensCommand {
        name,
        seed_expr,
        rubric,
    })
}

/// Render kept staged rows grouped by document, one line per `doc_key`.
pub fn format_kept_inspect_lines(rows: &[serde_json::Value]) -> Vec<String> {
    crawl::group_kept_rows(rows)
        .into_iter()
        .map(|(_doc_key, title, _chunks)| format!("  keep  {}", title))
        .collect()
}

#[derive(Debug, Clone, PartialEq)]
pub struct InspectItem {
    pub id: String,
    pub kept: bool,
    pub title: String,
    pub doc_key: String,
    pub source_url: String,
    pub chunks: usize,
    pub reason: Option<String>,
    pub jev_score: Option<f64>,
    pub excerpt: String,
}

pub fn build_inspect_items(
    kept_rows: &[serde_json::Value],
    rejected_rows: &[serde_json::Value],
) -> Vec<InspectItem> {
    let mut items: Vec<InspectItem> = Vec::new();
    let mut index: HashMap<(String, String), usize> = HashMap::new();
    for row in kept_rows {
        let doc_key = row
            .get("doc_key")
            .and_then(|v| v.as_str())
            .unwrap_or("?")
            .to_string();
        let title = row
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or("?")
            .to_string();
        let key = (doc_key.clone(), title.clone());
        if let Some(&i) = index.get(&key) {
            items[i].chunks += 1;
            continue;
        }
        let source_url = row
            .get("source_url")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let excerpt = row
            .get("snippet")
            .and_then(|v| v.as_str())
            .or_else(|| row.get("full_text").and_then(|v| v.as_str()))
            .unwrap_or("")
            .to_string();
        index.insert(key, items.len());
        items.push(InspectItem {
            id: String::new(),
            kept: true,
            title,
            doc_key,
            source_url,
            chunks: 1,
            reason: None,
            jev_score: None,
            excerpt,
        });
    }
    let mut k = 0usize;
    for item in items.iter_mut() {
        k += 1;
        item.id = format!("K{}", k);
    }
    for (idx, row) in rejected_rows.iter().enumerate() {
        let title = row
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or("?")
            .to_string();
        let doc_key = row
            .get("doc_key")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let source_url = row
            .get("source_url")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let reason = row
            .get("reason")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let jev_score = row.get("jev_score").and_then(|v| v.as_f64());
        let excerpt = row
            .get("full_text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        items.push(InspectItem {
            id: format!("R{}", idx + 1),
            kept: false,
            title,
            doc_key,
            source_url,
            chunks: 0,
            reason,
            jev_score,
            excerpt,
        });
    }
    items
}

/// Parse a `pick` selection such as `K1 K3`, `K1,K3`, `K1-K3`, `all`, or `none`.
pub fn parse_pick_selection(arg: &str, items: &[InspectItem]) -> Result<BTreeSet<String>> {
    parse_kept_selection(arg, items, "pick")
}

/// Parse an `exclude` selection using the same K-id/range syntax as `pick`.
pub fn parse_exclude_selection(arg: &str, items: &[InspectItem]) -> Result<BTreeSet<String>> {
    parse_kept_selection(arg, items, "exclude")
}

/// Subtract `excluded` ids from `base`, preserving `base` order semantics.
pub fn subtract_selection(
    base: &BTreeSet<String>,
    excluded: &BTreeSet<String>,
) -> BTreeSet<String> {
    base.difference(excluded).cloned().collect()
}

fn parse_kept_selection(
    arg: &str,
    items: &[InspectItem],
    verb: &str,
) -> Result<BTreeSet<String>> {
    let tokens: Vec<&str> = arg
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .collect();
    if tokens.is_empty() {
        return Err(GlasError::msg(format!(
            "usage: {} K1 K3 [K4-K6 | all | none]",
            verb
        )));
    }
    let mut selected = BTreeSet::new();
    for token in &tokens {
        let token = *token;
        let lower = token.to_ascii_lowercase();
        if matches!(lower.as_str(), "all" | "kept" | "keep") {
            for item in items.iter().filter(|i| i.kept) {
                selected.insert(item.id.clone());
            }
            continue;
        }
        if matches!(lower.as_str(), "none" | "clear") {
            if tokens.len() != 1 {
                return Err(GlasError::msg(format!(
                    "{} none cannot be combined with other ids",
                    verb
                )));
            }
            return Ok(BTreeSet::new());
        }
        if let Some((a, b)) = token
            .split_once("..")
            .or_else(|| token.split_once('-'))
        {
            let (a, b) = (a.trim(), b.trim());
            let start = parse_kept_id_number(a).ok_or_else(|| {
                GlasError::msg(format!(
                    "invalid {} range '{}' (expected K1-K3 or K1..K3)",
                    verb, token
                ))
            })?;
            let end = parse_kept_id_number(b).ok_or_else(|| {
                GlasError::msg(format!(
                    "invalid {} range '{}' (expected K1-K3 or K1..K3)",
                    verb, token
                ))
            })?;
            if start > end {
                return Err(GlasError::msg(format!(
                    "invalid {} range '{}': start is greater than end",
                    verb, token
                )));
            }
            for n in start..=end {
                let id = format!("K{}", n);
                let item = items
                    .iter()
                    .find(|it| it.id.eq_ignore_ascii_case(&id))
                    .ok_or_else(|| GlasError::msg(format!("unknown inspect item '{}'", id)))?;
                if !item.kept {
                    return Err(GlasError::msg(format!(
                        "rejected items cannot be ingested: '{}' (use show/open)",
                        id
                    )));
                }
                selected.insert(item.id.clone());
            }
            continue;
        }
        let Some(item) = items.iter().find(|it| it.id.eq_ignore_ascii_case(token)) else {
            return Err(GlasError::msg(format!(
                "unknown inspect item '{}' (use K1..K{}; rejected R* cannot be ingested)",
                token,
                items.iter().filter(|it| it.kept).count()
            )));
        };
        if !item.kept {
            return Err(GlasError::msg(format!(
                "rejected items cannot be ingested: '{}' (use show/open to inspect)",
                item.id
            )));
        }
        selected.insert(item.id.clone());
    }
    Ok(selected)
}

/// Return only the kept `.jsonl` rows belonging to the selected `K#` documents.
pub fn selected_keep_rows(
    keep_rows: &[serde_json::Value],
    items: &[InspectItem],
    ids: &BTreeSet<String>,
) -> Vec<serde_json::Value> {
    keep_rows
        .iter()
        .filter(|row| {
            let dk = row
                .get("doc_key")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let title = row
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or("?");
            items.iter().any(|it| {
                it.kept && ids.contains(&it.id) && it.doc_key == dk && it.title == title
            })
        })
        .cloned()
        .collect()
}

/// Parse targets for `show`: exact ids, ranges (`K1-K3`, `K1..K3`, `R1-R3`),
/// comma/space lists, or `all` / `kept` / `rejected`.
pub fn parse_show_selection(arg: &str, items: &[InspectItem]) -> Result<Vec<String>> {
    let tokens: Vec<&str> = arg
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .collect();
    if tokens.is_empty() {
        return Err(GlasError::msg(
            "usage: show K1-K3 | show K1,K3 | show R1..R5 | show all",
        ));
    }
    let mut wanted = BTreeSet::new();
    for token in &tokens {
        let token = *token;
        let lower = token.to_ascii_lowercase();
        match lower.as_str() {
            "all" => {
                wanted.extend(items.iter().map(|it| it.id.clone()));
                continue;
            }
            "kept" | "keep" => {
                wanted.extend(items.iter().filter(|it| it.kept).map(|it| it.id.clone()));
                continue;
            }
            "rejected" | "reject" => {
                wanted.extend(items.iter().filter(|it| !it.kept).map(|it| it.id.clone()));
                continue;
            }
            _ => {}
        }
        if let Some((a, b)) = token
            .split_once("..")
            .or_else(|| token.split_once('-'))
        {
            let (a, b) = (a.trim(), b.trim());
            let Some((pa, start)) = parse_any_id_number(a) else {
                return Err(GlasError::msg(format!(
                    "invalid show range '{}' (expected K1-K3 or R1-R3)",
                    token
                )));
            };
            let Some((pb, end)) = parse_any_id_number(b) else {
                return Err(GlasError::msg(format!(
                    "invalid show range '{}' (expected K1-K3 or R1-R3)",
                    token
                )));
            };
            if pa != pb {
                return Err(GlasError::msg(format!(
                    "invalid show range '{}': endpoints must have the same prefix",
                    token
                )));
            }
            if start > end {
                return Err(GlasError::msg(format!(
                    "invalid show range '{}': start is greater than end",
                    token
                )));
            }
            for n in start..=end {
                let id = format!("{}{}", pa, n);
                if let Some(item) = items.iter().find(|it| it.id.eq_ignore_ascii_case(&id)) {
                    wanted.insert(item.id.clone());
                } else {
                    return Err(GlasError::msg(format!("unknown inspect item '{}'", id)));
                }
            }
            continue;
        }
        let Some(item) = items.iter().find(|it| it.id.eq_ignore_ascii_case(token)) else {
            return Err(GlasError::msg(format!(
                "unknown inspect item '{}' (use K1..K{} or R1..R{})",
                token,
                items.iter().filter(|it| it.kept).count(),
                items.iter().filter(|it| !it.kept).count()
            )));
        };
        wanted.insert(item.id.clone());
    }
    Ok(items
        .iter()
        .filter(|it| wanted.contains(&it.id))
        .map(|it| it.id.clone())
        .collect())
}

fn parse_any_id_number(token: &str) -> Option<(char, usize)> {
    let mut chars = token.chars();
    let prefix = chars.next()?.to_ascii_uppercase();
    if prefix != 'K' && prefix != 'R' {
        return None;
    }
    let n = chars.as_str().parse::<usize>().ok()?;
    if n == 0 {
        None
    } else {
        Some((prefix, n))
    }
}

fn parse_kept_id_number(token: &str) -> Option<usize> {
    let rest = token.strip_prefix('K').or_else(|| token.strip_prefix('k'))?;
    let n = rest.parse::<usize>().ok()?;
    if n == 0 {
        None
    } else {
        Some(n)
    }
}

/// Format a compact inspect view. `mode` is `kept` (default), `rejected`, or `all`.
pub fn format_inspect_view(items: &[InspectItem], mode: &str) -> Vec<String> {
    let kept_count = items.iter().filter(|it| it.kept).count();
    let rejected_count = items.len().saturating_sub(kept_count);
    let (header, selected): (String, Vec<InspectItem>) = match mode {
        "rejected" => (
            format!("inspect rejected: {} item(s)", rejected_count),
            items.iter().filter(|it| !it.kept).cloned().collect(),
        ),
        "all" => (
            format!(
                "inspect all: {} kept doc(s) · {} rejected item(s)",
                kept_count, rejected_count
            ),
            items.to_vec(),
        ),
        _ => (
            format!(
                "inspect: {} kept doc(s) · {} rejected hidden (inspect rejected to list)",
                kept_count, rejected_count
            ),
            items.iter().filter(|it| it.kept).cloned().collect(),
        ),
    };
    let mut out = vec![header];
    out.extend(format_inspect_lines(&selected));
    out
}

/// Compact one-line-per-item view: title + reason/score for rejected; no URLs,
/// slugs, or chunk counts.
pub fn format_inspect_lines(items: &[InspectItem]) -> Vec<String> {
    items
        .iter()
        .map(|item| {
            if item.kept {
                format!("  {}  keep  {}", item.id, item.title)
            } else {
                let reason = item.reason.as_deref().unwrap_or("?");
                let score = item
                    .jev_score
                    .map(|s| format!(" jev={:.3}", s))
                    .unwrap_or_default();
                format!(
                    "  {}  reject  {}  ({}{})",
                    item.id, item.title, reason, score
                )
            }
        })
        .collect()
}

pub fn inspect_item_detail_lines(item: &InspectItem) -> Vec<String> {
    let mut out = vec![format!(
        "  [{}] {}  {}",
        item.id,
        if item.kept { "keep" } else { "reject" },
        item.title
    )];
    if !item.doc_key.is_empty() {
        out.push(format!("    doc_key: {}", item.doc_key));
    }
    out.push(format!(
        "    source_url: {}",
        if item.source_url.is_empty() {
            "(none)"
        } else {
            &item.source_url
        }
    ));
    if item.kept {
        out.push(format!("    chunks: {}", item.chunks));
    } else {
        if let Some(reason) = &item.reason {
            out.push(format!("    reason: {}", reason));
        }
        if let Some(score) = item.jev_score {
            out.push(format!("    jev_score: {:.3}", score));
        }
    }
    if !item.excerpt.trim().is_empty() {
        let excerpt = one_line(&item.excerpt);
        out.push(format!("    excerpt: {}", truncate(&excerpt, 600)));
    }
    out
}

fn open_url_in_browser(url: &str) -> Result<()> {
    if url.trim().is_empty() {
        return Err(GlasError::msg("item has no source URL"));
    }
    #[cfg(target_os = "macos")]
    let child = Command::new("open").arg(url).spawn();
    #[cfg(target_os = "windows")]
    let child = Command::new("cmd").args(["/C", "start", ""]).arg(url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let child = Command::new("xdg-open").arg(url).spawn();
    child.map(|_| ()).map_err(|e| {
        GlasError::msg(format!("failed to open browser for {}: {}", url, e))
    })
}

/// True when the cursor sits in code (not inside a string/char literal and
/// not inside a `#` or `//` comment).
fn cursor_in_code(before: &str) -> bool {
    let chars: Vec<char> = before.chars().collect();
    let mut i = 0usize;
    let mut quote: Option<char> = None;
    while i < chars.len() {
        let c = chars[i];
        if let Some(q) = quote {
            if c == '\\' && i + 1 < chars.len() {
                i += 2;
                continue;
            }
            if c == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        match c {
            '"' | '\'' => {
                quote = Some(c);
                i += 1;
            }
            '/' if i + 1 < chars.len() && chars[i + 1] == '/' => return false,
            '#' => {
                if i + 1 < chars.len() && chars[i + 1].is_ascii_digit() {
                    i += 2;
                    while i < chars.len() && chars[i].is_ascii_digit() {
                        i += 1;
                    }
                } else {
                    return false;
                }
            }
            _ => i += 1,
        }
    }
    quote.is_none()
}

const META_COMMANDS: &[&str] = &[
    ":help",
    ":?",
    ":quit",
    ":q",
    ":exit",
    ":clear",
    ":cls",
    ":color",
    ":tree",
    ":goto",
    ":back",
    ":symbols",
    ":delete",
    ":del",
    ":forget",
    ":rm",
    ":unfold",
    ":open",
    ":peek",
    ":save",
    ":load",
    ":lens",
    ":map",
    ":links",
    ":crawl",
    ":add",
    ":solve",
    ":setup",
    ":read",
    ":resume",
    ":expedition",
];

/// Like `cursor_in_code` but for meta-command arguments (URLs may contain
/// `//` and `#fragment`, so only string quoting matters here).
fn cursor_in_quotes(before: &str) -> bool {
    let chars: Vec<char> = before.chars().collect();
    let mut i = 0usize;
    let mut quote: Option<char> = None;
    while i < chars.len() {
        let c = chars[i];
        if let Some(q) = quote {
            if c == '\\' && i + 1 < chars.len() {
                i += 2;
                continue;
            }
            if c == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if c == '"' || c == '\'' {
            quote = Some(c);
        }
        i += 1;
    }
    quote.is_none()
}

/// Return `(command_start, command_end, command_token)` when `before` starts
/// with a `:meta` command token (after optional leading whitespace).
fn split_meta_head(before: &str) -> Option<(usize, usize, &str)> {
    let lead = before.len() - before.trim_start().len();
    let trimmed = &before[lead..];
    if !trimmed.starts_with(':') {
        return None;
    }
    let rel_end = trimmed
        .find(char::is_whitespace)
        .unwrap_or(trimmed.len());
    let cmd_end = lead + rel_end;
    Some((lead, cmd_end, &before[lead..cmd_end]))
}

/// Tokenize a meta-command argument prefix for completion context detection,
/// preserving byte offsets and ignoring whitespace inside quotes/parentheses.
fn meta_tokens(input: &str) -> Vec<(usize, usize, String)> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut depth = 0usize;
    for (i, ch) in input.char_indices() {
        if let Some(q) = quote {
            if start.is_none() {
                start = Some(i);
            }
            if escaped {
                escaped = false;
                continue;
            }
            if ch == '\\' && q == '"' {
                escaped = true;
                continue;
            }
            if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => {
                if start.is_none() {
                    start = Some(i);
                }
                quote = Some(ch);
            }
            '(' | '[' => {
                if start.is_none() {
                    start = Some(i);
                }
                depth += 1;
            }
            ')' | ']' => {
                if start.is_none() {
                    start = Some(i);
                }
                depth = depth.saturating_sub(1);
            }
            c if c.is_whitespace() && depth == 0 => {
                if let Some(s) = start.take() {
                    out.push((s, i, input[s..i].to_string()));
                }
            }
            _ => {
                if start.is_none() {
                    start = Some(i);
                }
            }
        }
    }
    if let Some(s) = start {
        out.push((s, input.len(), input[s..].to_string()));
    }
    out
}

fn complete_symbol_word(
    line: &str,
    pos: usize,
    names: &[String],
    allow_empty: bool,
    reject_flag_prefix: bool,
    meta_mode: bool,
) -> (usize, Vec<String>) {
    let pos = pos.min(line.len());
    if !line.is_char_boundary(pos) {
        return (pos, Vec::new());
    }
    let before = &line[..pos];
    let in_code = if meta_mode {
        cursor_in_quotes(before)
    } else {
        cursor_in_code(before)
    };
    if !in_code {
        return (pos, Vec::new());
    }
    let mut start = pos;
    for (idx, ch) in before.char_indices().rev() {
        if ch.is_alphanumeric() || ch == '_' {
            start = idx;
        } else {
            break;
        }
    }
    let prefix = &line[start..pos];
    if prefix.is_empty() && !allow_empty {
        return (pos, Vec::new());
    }
    if let Some(prev) = before[..start].chars().next_back() {
        if matches!(prev, '@' | '~' | '$' | '#' | '^' | '"' | '\'') {
            return (pos, Vec::new());
        }
        if reject_flag_prefix && prev == '-' {
            return (pos, Vec::new());
        }
    }
    let mut matches: Vec<String> = names
        .iter()
        .filter(|n| n.starts_with(prefix))
        .cloned()
        .collect();
    matches.sort();
    matches.dedup();
    (start, matches)
}

/// Compute identifier completion candidates at byte offset `pos` for regular
/// glas expressions. `:` meta-command lines return nothing here; use
/// `complete_input` for contextual meta-command completion.
/// Returns `(replace_start_byte, sorted_matches)`.
pub fn complete_symbol_prefix(line: &str, pos: usize, names: &[String]) -> (usize, Vec<String>) {
    let pos = pos.min(line.len());
    if !line.is_char_boundary(pos) {
        return (pos, Vec::new());
    }
    let before = &line[..pos];
    if before.trim_start().starts_with(':') {
        return (pos, Vec::new());
    }
    complete_symbol_word(line, pos, names, false, false, false)
}

fn complete_command_prefix(line: &str, pos: usize) -> (usize, Vec<String>) {
    let pos = pos.min(line.len());
    if !line.is_char_boundary(pos) {
        return (pos, Vec::new());
    }
    let before = &line[..pos];
    let Some((cmd_start, cmd_end, token)) = split_meta_head(before) else {
        return (pos, Vec::new());
    };
    if cmd_end != before.len() {
        return (pos, Vec::new());
    }
    let mut matches: Vec<String> = META_COMMANDS
        .iter()
        .filter(|cmd| cmd.starts_with(token))
        .map(|cmd| (*cmd).to_string())
        .collect();
    matches.sort();
    matches.dedup();
    (cmd_start, matches)
}

fn meta_args_allow_symbols(cmd: &str, args_before: &str) -> bool {
    match cmd {
        ":delete" | ":del" | ":forget" | ":rm" | ":unfold" | ":map" | ":links" => true,
        ":read" => true,
        ":resume" | ":expedition" => false,
        ":lens" => meta_tokens(args_before)
            .iter()
            .any(|(_, _, tok)| tok == "@"),
        ":crawl" => {
            let trimmed = args_before.trim_start();
            if trimmed.is_empty() {
                return true;
            }
            let toks = meta_tokens(trimmed);
            let in_target = toks
                .first()
                .map(|(_, end, _)| *end == trimmed.len())
                .unwrap_or(true);
            if in_target {
                let first = &toks[0].2;
                return !(first.starts_with("http://")
                    || first.starts_with("https://")
                    || first.starts_with("file://"));
            }
            toks.iter()
                .any(|(_, end, tok)| tok == "by" && *end < trimmed.len())
        }
        ":solve" => {
            let trimmed = args_before.trim_start();
            if !trimmed.starts_with("crawl") || trimmed.len() <= "crawl".len() {
                return false;
            }
            trimmed["crawl".len()..]
                .chars()
                .next()
                .map(|c| c.is_whitespace())
                .unwrap_or(false)
        }
        _ => false,
    }
}

/// Contextual tab completion used by the REPL: completes `:meta` commands in
/// command position and explicit symbol/lens names in argument positions where
/// a glas expression or symbol name is expected.
pub fn complete_input(line: &str, pos: usize, names: &[String]) -> (usize, Vec<String>) {
    let pos = pos.min(line.len());
    if !line.is_char_boundary(pos) {
        return (pos, Vec::new());
    }
    let before = &line[..pos];
    if let Some((_, cmd_end, token)) = split_meta_head(before) {
        if cmd_end == before.len() {
            return complete_command_prefix(line, pos);
        }
        let args_before = &before[cmd_end..];
        if meta_args_allow_symbols(token, args_before) {
            return complete_symbol_word(line, pos, names, true, true, true);
        }
        return (pos, Vec::new());
    }
    complete_symbol_prefix(line, pos, names)
}

struct GlasHelper {
    names: Arc<Mutex<Vec<String>>>,
    color: bool,
}

impl Completer for GlasHelper {
    type Candidate = Pair;

    fn complete(
        &self,
        line: &str,
        pos: usize,
        _ctx: &Context<'_>,
    ) -> rustyline::Result<(usize, Vec<Pair>)> {
        let names = match self.names.lock() {
            Ok(guard) => guard.clone(),
            Err(_) => return Ok((pos, Vec::new())),
        };
        let (start, matches) = complete_input(line, pos, &names);
        let pairs = matches
            .into_iter()
            .map(|name| Pair {
                display: name.clone(),
                replacement: name,
            })
            .collect();
        Ok((start, pairs))
    }
}

impl rustyline::Helper for GlasHelper {}
impl Hinter for GlasHelper {
    type Hint = String;
}
impl Highlighter for GlasHelper {
    fn highlight<'l>(&self, line: &'l str, _pos: usize) -> Cow<'l, str> {
        if !self.color || line.is_empty() {
            return Cow::Borrowed(line);
        }
        Cow::Owned(highlight_input_line(line))
    }

    fn highlight_char(
        &self,
        _line: &str,
        _pos: usize,
        _kind: rustyline::highlight::CmdKind,
    ) -> bool {
        self.color
    }
}
impl Validator for GlasHelper {}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedAddCommand {
    pub target: String,
    pub extra_targets: Vec<String>,
    pub from_file: Option<String>,
    pub depth: Option<usize>,
    pub max_pages: Option<usize>,
    pub focus: Option<String>,
    pub rubric: Option<String>,
    pub min_score: Option<f32>,
    pub no_jev: bool,
    pub yes: bool,
    pub by_expr: Option<String>,
}

fn split_standalone_by(input: &str) -> Result<(String, Option<String>)> {
    let mut single = false;
    let mut double = false;
    let mut escaped = false;
    for (i, ch) in input.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if double && ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == '\'' && !double {
            single = !single;
            continue;
        }
        if ch == '"' && !single {
            double = !double;
            continue;
        }
        if single || double {
            continue;
        }
        let prev_boundary = i == 0
            || input[..i]
                .chars()
                .next_back()
                .map(|c| c.is_whitespace())
                .unwrap_or(true);
        if prev_boundary && input[i..].starts_with("by") {
            let rest = &input[i + 2..];
            let next_boundary = rest
                .chars()
                .next()
                .map(|c| c.is_whitespace())
                .unwrap_or(true);
            if next_boundary {
                let left = input[..i].trim().to_string();
                let expr = rest.trim().to_string();
                if expr.is_empty() {
                    return Err(GlasError::msg("usage: ... by <glas expression>"));
                }
                return Ok((left, Some(expr)));
            }
        }
    }
    if single || double {
        return Err(GlasError::msg("unterminated quote in :add/:crawl arguments"));
    }
    Ok((input.trim().to_string(), None))
}

fn shell_tokens(input: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut has_token = false;
    let mut single = false;
    let mut double = false;
    let mut escaped = false;
    for ch in input.chars() {
        if escaped {
            cur.push(ch);
            has_token = true;
            escaped = false;
            continue;
        }
        if double && ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == '\'' && !double {
            single = !single;
            has_token = true;
            continue;
        }
        if ch == '"' && !single {
            double = !double;
            has_token = true;
            continue;
        }
        if !single && !double && ch.is_whitespace() {
            if has_token {
                out.push(std::mem::take(&mut cur));
                has_token = false;
            }
            continue;
        }
        cur.push(ch);
        has_token = true;
    }
    if single || double {
        return Err(GlasError::msg("unterminated quote in :add/:crawl arguments"));
    }
    if has_token {
        out.push(cur);
    }
    Ok(out)
}

fn take_add_target_prefix(input: &str) -> Result<(String, String)> {
    let input = input.trim_start();
    let mut single = false;
    let mut double = false;
    let mut escaped = false;
    let mut depth = 0usize;
    let mut end = 0usize;
    for (i, ch) in input.char_indices() {
        if escaped {
            escaped = false;
            end = i + ch.len_utf8();
            continue;
        }
        if double && ch == '\\' {
            escaped = true;
            end = i + ch.len_utf8();
            continue;
        }
        if ch == '\'' && !double {
            single = !single;
            end = i + ch.len_utf8();
            continue;
        }
        if ch == '"' && !single {
            double = !double;
            end = i + ch.len_utf8();
            continue;
        }
            if !single && !double {
            if ch == '(' || ch == '[' {
                depth += 1;
                end = i + ch.len_utf8();
                continue;
            }
            if ch == ')' || ch == ']' {
                depth = depth.saturating_sub(1);
                end = i + ch.len_utf8();
                continue;
            }
            if depth == 0 && ch.is_whitespace() {
                break;
            }
        }
        end = i + ch.len_utf8();
    }
    if single || double {
        return Err(GlasError::msg("unterminated quote in :add/:crawl arguments"));
    }
    if end == 0 {
        return Err(GlasError::msg(
            "usage: :add <local-path> [options] · :crawl <url-or-expr> [more urls...] [options] [by <expr>]",
        ));
    }
    let target = input[..end].trim().to_string();
    let rest = input[end..].trim().to_string();
    Ok((target, rest))
}

fn unquote_add_target(raw: &str) -> String {
    let trimmed = raw.trim();
    let mut chars = trimmed.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    if (first == '"' || first == '\'') && trimmed.len() >= 2 && trimmed.ends_with(first) {
        let inner = &trimmed[first.len_utf8()..trimmed.len() - first.len_utf8()];
        let mut out = String::with_capacity(inner.len());
        let mut escaped = false;
        for ch in inner.chars() {
            if escaped {
                out.push(ch);
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else {
                out.push(ch);
            }
        }
        if escaped {
            out.push('\\');
        }
        return out;
    }
    trimmed.to_string()
}

pub fn parse_add_command(arg: &str) -> Result<ParsedAddCommand> {
    let (left, by_expr) = split_standalone_by(arg)?;
    let trimmed_left = left.trim();
    let (parsed_target, rest) = if trimmed_left.starts_with("--") {
        (None, trimmed_left.to_string())
    } else {
        let (t, r) = take_add_target_prefix(trimmed_left)?;
        (Some(t), r)
    };
    let tokens = shell_tokens(&rest)?;
    let mut targets: Vec<String> = Vec::new();
    if let Some(t) = parsed_target {
        targets.push(t);
    }
    let mut from_file: Option<String> = None;
    let mut depth = None;
    let mut max_pages = None;
    let mut focus = None;
    let mut rubric = None;
    let mut min_score = None;
    let mut no_jev = false;
    let mut yes = false;
    let mut i = 0usize;
    while i < tokens.len() {
        let t = &tokens[i];
        match t.as_str() {
            "--from-file" => {
                i += 1;
                let v = tokens
                    .get(i)
                    .ok_or_else(|| GlasError::msg("usage: --from-file <path>"))?;
                if v.trim().is_empty() {
                    return Err(GlasError::msg("--from-file path cannot be empty"));
                }
                from_file = Some(v.clone());
            }
            "--depth" => {
                i += 1;
                let v = tokens.get(i).ok_or_else(|| GlasError::msg("usage: --depth <n>"))?;
                depth = Some(v.parse::<usize>().map_err(|_| GlasError::msg("--depth must be an integer"))?);
            }
            "--max-pages" => {
                i += 1;
                let v = tokens.get(i).ok_or_else(|| GlasError::msg("usage: --max-pages <n>"))?;
                max_pages = Some(v.parse::<usize>().map_err(|_| GlasError::msg("--max-pages must be an integer"))?);
            }
            "--focus" => {
                i += 1;
                let v = tokens.get(i).ok_or_else(|| GlasError::msg("usage: --focus \"<rubric>\""))?;
                focus = Some(v.clone());
            }
            "--rubric" => {
                i += 1;
                let v = tokens.get(i).ok_or_else(|| GlasError::msg("usage: --rubric \"<rubric>\""))?;
                if v.trim().is_empty() {
                    return Err(GlasError::msg("--rubric cannot be empty"));
                }
                rubric = Some(v.clone());
            }
            "--min-score" => {
                i += 1;
                let v = tokens.get(i).ok_or_else(|| GlasError::msg("usage: --min-score <0..1>"))?;
                let score = v.parse::<f32>().map_err(|_| {
                    GlasError::msg("--min-score must be a number between 0 and 1")
                })?;
                if !score.is_finite() || !(0.0..=1.0).contains(&score) {
                    return Err(GlasError::msg("--min-score must be between 0 and 1"));
                }
                min_score = Some(score);
            }
            "--no-jev" | "--no-jev-gate" => no_jev = true,
            "-y" | "--yes" => yes = true,
            other if other.starts_with("--") => {
                return Err(GlasError::msg(format!("unknown :add/:crawl option '{}'", other)));
            }
            other if other.starts_with("http://") || other.starts_with("https://") => {
                targets.push(other.to_string());
            }
            other if other.starts_with('-') => {
                return Err(GlasError::msg(format!(
                    "unknown :add/:crawl option '{}'",
                    other
                )));
            }
            other => {
                return Err(GlasError::msg(format!(
                    "unexpected extra argument '{}' (quote paths or expressions containing spaces)",
                    other
                )));
            }
        }
        i += 1;
    }
    if targets.is_empty() && from_file.is_none() {
        return Err(GlasError::msg(
            "usage: :add <local-path> [--rubric \"...\"] [--min-score N] [--no-jev] [-y|--yes] · :crawl <url-or-expr> [more urls...] [--from-file urls.txt] [--depth N] [--max-pages N] [--focus \"...\"] [by <expr>]",
        ));
    }
    if focus.is_some() && by_expr.is_some() {
        return Err(GlasError::msg(
            "cannot mix --focus and by <expr> in the same :add/:crawl call (use one)",
        ));
    }
    if max_pages == Some(0) {
        return Err(GlasError::msg("--max-pages must be greater than zero"));
    }
    let target = targets.first().cloned().unwrap_or_default();
    let extra_targets = targets.into_iter().skip(1).collect();
    Ok(ParsedAddCommand {
        target,
        extra_targets,
        from_file,
        depth,
        max_pages,
        focus,
        rubric,
        min_score,
        no_jev,
        yes,
        by_expr,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedSolveCrawl {
    pub max_pages: Option<usize>,
    pub depth: Option<usize>,
    pub no_jev: bool,
    pub rubric: Option<String>,
    pub min_score: Option<f32>,
    pub yes: bool,
    pub no_ingest: bool,
    pub body: String,
}

fn take_leading_token(input: &str) -> Result<(String, &str)> {
    let input = input.trim_start();
    let mut out = String::new();
    let mut single = false;
    let mut double = false;
    let mut escaped = false;
    let mut end = input.len();
    for (i, ch) in input.char_indices() {
        if escaped {
            out.push(ch);
            escaped = false;
            continue;
        }
        if double && ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == '\'' && !double {
            single = !single;
            continue;
        }
        if ch == '"' && !single {
            double = !double;
            continue;
        }
        if !single && !double && ch.is_whitespace() {
            end = i;
            break;
        }
        out.push(ch);
    }
    if single || double {
        return Err(GlasError::msg("unterminated quote in :solve crawl arguments"));
    }
    Ok((out, &input[end..]))
}

/// Parse arguments after `:solve crawl`: leading flags followed by a solve
/// body (the same body accepted by `solve`, e.g. `x { ... }`, `x: H { ... }`,
/// `f(x) = x`, `(A >> x) = B`).
pub fn parse_solve_crawl_args(arg: &str) -> Result<ParsedSolveCrawl> {
    let mut rest = arg.trim_start();
    let mut max_pages = None;
    let mut depth = None;
    let mut no_jev = false;
    let mut rubric = None;
    let mut min_score = None;
    let mut yes = false;
    let mut no_ingest = false;
    loop {
        let trimmed = rest.trim_start();
        if trimmed.is_empty() {
            rest = trimmed;
            break;
        }
        let (tok, after) = take_leading_token(trimmed)?;
        let after_trim = after.trim_start();
        match tok.as_str() {
            "--max-pages" => {
                let (v, after2) = take_leading_token(after_trim)?;
                max_pages = Some(
                    v.parse::<usize>()
                        .map_err(|_| GlasError::msg("--max-pages must be an integer"))?,
                );
                rest = after2;
            }
            "--depth" => {
                let (v, after2) = take_leading_token(after_trim)?;
                depth = Some(
                    v.parse::<usize>()
                        .map_err(|_| GlasError::msg("--depth must be an integer"))?,
                );
                rest = after2;
            }
            "--rubric" => {
                let (v, after2) = take_leading_token(after_trim)?;
                if v.trim().is_empty() {
                    return Err(GlasError::msg("--rubric cannot be empty"));
                }
                rubric = Some(v);
                rest = after2;
            }
            "--min-score" => {
                let (v, after2) = take_leading_token(after_trim)?;
                let score = v.parse::<f32>().map_err(|_| {
                    GlasError::msg("--min-score must be a number between 0 and 1")
                })?;
                if !score.is_finite() || !(0.0..=1.0).contains(&score) {
                    return Err(GlasError::msg("--min-score must be between 0 and 1"));
                }
                min_score = Some(score);
                rest = after2;
            }
            "--no-jev" | "--no-jev-gate" => {
                no_jev = true;
                rest = after;
            }
            "-y" | "--yes" => {
                yes = true;
                rest = after;
            }
            "-n" | "--no-ingest" | "--dry-run" => {
                no_ingest = true;
                rest = after;
            }
            other if other.starts_with("--")
                || other == "-y"
                || other == "-n"
                || other.starts_with("-y")
                || other.starts_with("-n") =>
            {
                return Err(GlasError::msg(format!(
                    "unknown :solve crawl option '{}'",
                    other
                )));
            }
            _ => {
                rest = trimmed;
                break;
            }
        }
    }
    if depth == Some(0) {
        return Err(GlasError::msg("--depth must be greater than zero"));
    }
    if max_pages == Some(0) {
        return Err(GlasError::msg("--max-pages must be greater than zero"));
    }
    let body = rest.trim().to_string();
    if body.is_empty() {
        return Err(GlasError::msg(
            "usage: :solve crawl [--max-pages N] [--depth D] [--no-jev] [--rubric \"...\"] [--min-score F] <solve-body>",
        ));
    }
    Ok(ParsedSolveCrawl {
        max_pages,
        depth,
        no_jev,
        rubric,
        min_score,
        yes,
        no_ingest,
        body,
    })
}

/// Build ephemeral web candidates from staged crawl JSONL rows, embedding each
/// kept chunk in a single batch via the cartridge's embedding configuration.
fn build_web_candidates(
    cart_dir: &Path,
    out_path: &Path,
    dim: usize,
) -> Result<Vec<WebCandidate>> {
    let rows = crawl::parse_rejected_rows(out_path).unwrap_or_default();
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    struct Group {
        doc_key: String,
        title: String,
        source_url: String,
        year: Option<i32>,
        texts: Vec<String>,
    }
    let mut order: Vec<String> = Vec::new();
    let mut groups: BTreeMap<String, Group> = BTreeMap::new();
    for row in rows {
        let Some(doc_key) = row.get("doc_key").and_then(|v| v.as_str()) else {
            continue;
        };
        let title = row
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or(doc_key)
            .to_string();
        let source_url = row
            .get("source_url")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let year = row.get("year").and_then(|v| v.as_i64()).map(|y| y as i32);
        let full_text = row
            .get("full_text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let entry = groups.entry(doc_key.to_string()).or_insert_with(|| {
            order.push(doc_key.to_string());
            Group {
                doc_key: doc_key.to_string(),
                title: title.clone(),
                source_url: source_url.clone(),
                year,
                texts: Vec::new(),
            }
        });
        entry.texts.push(full_text);
    }
    let mut all_texts: Vec<String> = Vec::new();
    for dk in &order {
        if let Some(g) = groups.get(dk) {
            all_texts.extend(g.texts.iter().cloned());
        }
    }
    let (vectors, _model) = ingest::embed_texts_for_cartridge(cart_dir, dim, &all_texts)
        .map_err(|e| {
            GlasError::msg(format!(
                "solve crawl: embedding crawled chunks failed: {}",
                e
            ))
        })?;
    let mut it = vectors.into_iter();
    let mut out = Vec::with_capacity(order.len());
    for dk in &order {
        let Some(g) = groups.get(dk) else {
            continue;
        };
        let mut chunks = Vec::with_capacity(g.texts.len());
        for _ in 0..g.texts.len() {
            if let Some(v) = it.next() {
                chunks.push(v);
            }
        }
        if chunks.is_empty() {
            continue;
        }
        out.push(WebCandidate::from_chunks(
            g.doc_key.clone(),
            g.title.clone(),
            g.source_url.clone(),
            g.year,
            chunks,
        ));
    }
    Ok(out)
}

struct Paint {
    color: bool,
}

impl Paint {
    fn style(&self, code: &str, s: &str) -> String {
        if self.color {
            format!("\x1b[{}m{}\x1b[0m", code, s)
        } else {
            s.to_string()
        }
    }
    fn bold(&self, s: &str) -> String {
        self.style("1", s)
    }
    fn dim(&self, s: &str) -> String {
        self.style("2", s)
    }
    fn green(&self, s: &str) -> String {
        self.style("2;32", s)
    }
    fn yellow(&self, s: &str) -> String {
        self.style("2;33", s)
    }
    fn red(&self, s: &str) -> String {
        self.style("2;31", s)
    }
    fn cyan(&self, s: &str) -> String {
        self.style("2;36", s)
    }
}

/// Colorize the interactive input line without changing its visible width.
fn highlight_input_line(line: &str) -> String {
    const RESET: &str = "\x1b[0m";
    let chars: Vec<char> = line.chars().collect();
    let mut out = String::with_capacity(line.len() + 32);
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        // Comments: `//...` and `#...` (but `#1` is a witness reference).
        if (c == '/' && i + 1 < chars.len() && chars[i + 1] == '/')
            || (c == '#' && !(i + 1 < chars.len() && chars[i + 1].is_ascii_digit()))
        {
            let start = i;
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            let seg: String = chars[start..i].iter().collect();
            out.push_str(&format!("\x1b[2m{}{}", seg, RESET));
            continue;
        }
        // Explicit corpus reference `@"..."` / `@'...'`.
        if c == '@' && i + 1 < chars.len() && (chars[i + 1] == '"' || chars[i + 1] == '\'') {
            let start = i;
            let quote = chars[i + 1];
            i += 2;
            while i < chars.len() {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    i += 2;
                    continue;
                }
                if chars[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            let seg: String = chars[start..i].iter().collect();
            out.push_str(&format!("\x1b[2;36m{}{}", seg, RESET));
            continue;
        }
        // Arbitrary text literal `"..."` / `'...'`.
        if c == '"' || c == '\'' {
            let start = i;
            let quote = c;
            i += 1;
            while i < chars.len() {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    i += 2;
                    continue;
                }
                if chars[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            let seg: String = chars[start..i].iter().collect();
            out.push_str(&format!("\x1b[2;33m{}{}", seg, RESET));
            continue;
        }
        if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            if matches!(
                word.as_str(),
                "solve" | "every" | "let" | "bridge" | "in" | "link" | "links"
            ) {
                out.push_str(&format!("\x1b[1;36m{}{}", word, RESET));
            } else {
                out.push_str(&word);
            }
            continue;
        }
        // Multi-character operators.
        if c == '>' && i + 1 < chars.len() && chars[i + 1] == '>' {
            out.push_str("\x1b[1;36m>>\x1b[0m");
            i += 2;
            continue;
        }
        if c == ':' && i + 1 < chars.len() && chars[i + 1] == ':' {
            out.push_str("\x1b[1;36m::\x1b[0m");
            i += 2;
            continue;
        }
        if c == '!' && i + 2 < chars.len() && chars[i + 1] == 'i' && chars[i + 2] == 'n' {
            let boundary = i + 3 >= chars.len()
                || !(chars[i + 3].is_alphanumeric() || chars[i + 3] == '_');
            if boundary {
                out.push_str("\x1b[1;36m!in\x1b[0m");
                i += 3;
                continue;
            }
        }
        if matches!(c, '&' | ':' | '=' | '+' | '-' | '*' | '@') {
            out.push_str(&format!("\x1b[1;36m{}{}", c, RESET));
            i += 1;
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

/// Lexer-aware brace balance for `{ ... }` blocks, ignoring braces inside
/// single/double-quoted strings and `#` / `//` comments.
pub fn brace_balance_delta(src: &str) -> i32 {
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0usize;
    let mut bal = 0i32;
    while i < chars.len() {
        let c = chars[i];
        if c == '"' || c == '\'' {
            let quote = c;
            i += 1;
            while i < chars.len() {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    i += 2;
                    continue;
                }
                if chars[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if c == '#' {
            if i + 1 < chars.len() && chars[i + 1].is_ascii_digit() {
                i += 1;
                continue;
            }
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '{' {
            bal += 1;
        } else if c == '}' {
            bal -= 1;
        }
        i += 1;
    }
    bal
}

pub fn collect_script_statements(text: &str) -> Vec<(usize, String)> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < lines.len() {
        let raw = lines[i].trim();
        if raw.is_empty() || parser::is_comment_line(raw) {
            i += 1;
            continue;
        }
        let start_line = i + 1;
        let mut buf = String::from(lines[i]);
        let mut bal = brace_balance_delta(&buf);
        while bal > 0 && i + 1 < lines.len() {
            i += 1;
            buf.push('\n');
            buf.push_str(lines[i]);
            bal = brace_balance_delta(&buf);
        }
        out.push((start_line, buf));
        i += 1;
    }
    out
}

fn compact_line_header(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate(s: &str, max: usize) -> String {
    let collapsed: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max {
        collapsed
    } else {
        let mut out: String = collapsed.chars().take(max.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn wrap_text(text: &str, width: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let mut cur = String::new();
    for word in text.split_whitespace() {
        if cur.is_empty() {
            cur.push_str(word);
        } else if cur.len() + 1 + word.len() <= width {
            cur.push(' ');
            cur.push_str(word);
        } else {
            lines.push(cur);
            cur = word.to_string();
        }
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines
}

fn weight_label(w: f32) -> String {
    if (w - 1.0).abs() < 1e-6 {
        "w=1".to_string()
    } else {
        format!("w={}", w)
    }
}

fn crystal_label(c: &Crystal) -> String {
    match &c.outcome {
        Outcome::Named { title, .. } => title.clone(),
        Outcome::Unnamed { .. } => "unnamed".to_string(),
        Outcome::Empty { .. } => "silence".to_string(),
    }
}

fn render_witness_line(p: &Paint, rank: usize, w: &ScoredBead) -> String {
    let title = truncate(&w.title, 42);
    let year = w
        .year
        .map(|y| format!(" ({})", y))
        .unwrap_or_default();
    let snippet = truncate(&w.snippet, 64);
    let provenance = if w.provenance.is_empty() {
        String::new()
    } else {
        format!(" [{}]", w.provenance.join(" · "))
    };
    format!(
        "  {}  {}{}{}   {}  {}",
        p.cyan(&format!("#{}", rank)),
        title,
        p.dim(&year),
        p.dim(&provenance),
        p.cyan(&format!("{:.2}", w.score)),
        p.dim(&format!("\"{}\"", snippet))
    )
 }

pub fn render_value_lines(
    value: &Value,
    _data: &CartridgeData,
    _law: LawMode,
    color: bool,
) -> Vec<String> {
    let p = Paint { color };
    let mut lines = Vec::new();
    match value {
        Value::Crystal(c) => {
            let header = if c.is_probe {
                let rest = format!(
                    "  [fit {:.2}{}]",
                    c.max_score,
                    if c.witnesses.is_empty() {
                        " · none"
                    } else {
                        ""
                    }
                );
                let label = if c.witnesses.iter().any(|w| !w.provenance.is_empty()) {
                    "? sharp frontier"
                } else {
                    "? boundary probe"
                };
                format!("{}{}", p.cyan(label), p.bold(&rest))
            } else {
                match &c.outcome {
                    Outcome::Named {
                        title,
                        fit,
                        coherence,
                    } => {
                        let rest = format!(
                            "  [fit {:.2} · coh {:.2}]",
                            fit,
                            coherence
                        );
                        format!(
                            "{} {}{}",
                            p.green("●"),
                            p.bold(title),
                            p.bold(&rest)
                        )
                    }
                    Outcome::Unnamed { fit, coherence } => {
                        let rest = format!(
                            " [unnamed crystal · fit {:.2} · coh {:.2}]",
                            fit,
                            coherence
                        );
                        format!("{}{}", p.yellow("◇"), p.bold(&rest))
                    }
                    Outcome::Empty { max_score } => {
                        let rest = if *max_score < TAU_FLOOR {
                            format!(
                                " [silence · max {:.2} < {:.2}]",
                                max_score,
                                TAU_FLOOR
                            )
                        } else {
                            format!(
                                " [silence · max {:.2} · coh < {:.2}]",
                                max_score,
                                COHERENCE_MIN
                            )
                        };
                        format!("{}{}", p.red("∅"), p.dim(&rest))
                    }
                }
            };
            lines.push(header);
            // Up to 4 distinct-source witnesses (already doc_key-deduplicated).
            for (i, w) in c.witnesses.iter().take(4).enumerate() {
                lines.push(render_witness_line(&p, i + 1, w));
            }
        }
        Value::Rotor(r) => {
            let rest = format!(
                " rotor  {} → {}",
                crystal_label(&r.from),
                crystal_label(&r.to)
            );
            lines.push(format!("{}{}", p.cyan("⟳"), p.bold(&rest)));
            for (i, w) in r.to.witnesses.iter().take(4).enumerate() {
                lines.push(render_witness_line(&p, i + 1, w));
            }
        }
    }
    lines
}

pub fn render_map_lines(
    report: &crate::algebra::MapClusterReport,
    expr_source: &str,
    color: bool,
) -> Vec<String> {
    let p = Paint { color };
    let mut rest = format!(
        " · {}  [{} source(s) · {} cluster(s) · thr {:.2}",
        expr_source, report.total_sources, report.cluster_count, report.threshold
    );
    if report.neg_count > 0 {
        rest.push_str(&format!(" · {} neg", report.neg_count));
    }
    rest.push(']');
    let mut lines = vec![format!("{}{}", p.cyan("map"), p.bold(&rest))];
    for cluster in &report.clusters {
        let mut list: Vec<String> = cluster.sources.iter().take(5).cloned().collect();
        if cluster.sources.len() > 5 {
            list.push(format!("+{} more", cluster.sources.len() - 5));
        }
        let meta = if cluster.singleton {
            format!(
                "{} src · {:.0}% · singleton · coh {:.2}",
                cluster.source_count, cluster.share_percent, cluster.coherence
            )
        } else {
            format!(
                "{} src · {:.0}% · coh {:.2}",
                cluster.source_count, cluster.share_percent, cluster.coherence
            )
        };
        lines.push(format!(
            "  {}  [{}]  {}",
            p.yellow(&format!("^{}", cluster.index)),
            p.dim(&meta),
            list.join(", ")
        ));
        if !cluster.external_pulls.is_empty() {
            lines.push(p.dim(&format!(
                "        → pulls: {}",
                cluster.external_pulls.join(", ")
            )));
        }
    }
    lines
}

pub fn render_solve_lines(
    report: &SolveReport,
    _data: &CartridgeData,
    _law: LawMode,
    color: bool,
) -> Vec<String> {
    let p = Paint { color };
    let mut lines = Vec::new();
    let eq = truncate(&report.equation, 72);
    let rest = format!(" · {}  {}", report.kind, eq);
    lines.push(format!("{}{}", p.cyan("solve"), p.bold(&rest)));
    let label = if report.kind == "op-search" {
        "op"
    } else if report.kind == "system" {
        report.var.as_str()
    } else {
        "x"
    };
    for (i, sol) in report.solutions.iter().take(4).enumerate() {
        let title = match &sol.value {
            Value::Crystal(c) => {
                if let Some(w) = c.witnesses.first() {
                    format!("  \"{}\"", truncate(&w.title, 40))
                } else if let Outcome::Named { title, .. } = &c.outcome {
                    format!("  \"{}\"", truncate(title, 40))
                } else {
                    String::new()
                }
            }
            Value::Rotor(r) => format!("  → {}", crystal_label(&r.to)),
        };
        let alias = sol
            .alias_doc
            .as_ref()
            .map(|d| format!("  [@\"{}\"]", d))
            .unwrap_or_default();
        let web = sol
            .web_url
            .as_ref()
            .map(|_| format!("  {}", p.cyan("[web]")))
            .unwrap_or_default();
        lines.push(format!(
            "  {}  {} = {}{}   {}{}{}",
            p.cyan(&format!("#{}", i + 1)),
            label,
            sol.label,
            web,
            p.cyan(&format!("{:.2}", sol.score)),
            p.dim(&alias),
            p.dim(&title)
        ));
    }
    if let Some(win) = report.solutions.first() {
        lines.push(p.dim(&format!(
            "  _ = {}  (winning {})",
            win.label, label
        )));
    }
    lines
}

pub fn render_every_lines(
    report: &EveryReport,
    _law: LawMode,
    color: bool,
) -> Vec<String> {
    let p = Paint { color };
    let mut lines = Vec::new();
    let pct = if report.total == 0 {
        0
    } else {
        ((report.held as f32 / report.total as f32) * 100.0).round() as i32
    };
    let holds = report.counterexamples.is_empty();
    let verdict = if holds { "✓ holds" } else { "✗ refuted" };
    let verdict_styled = if holds {
        p.green(verdict)
    } else {
        p.red(verdict)
    };
    let head = format!(
        " · every {}: {}  [held {}/{} ({}%)]",
        report.var,
        report.horizon,
        report.held,
        report.total,
        pct
    );
    lines.push(format!("{}{}", verdict_styled, p.bold(&head)));
    if !report.counterexamples.is_empty() {
        lines.push(p.dim("  counterexamples:"));
        for (i, it) in report.counterexamples.iter().take(4).enumerate() {
            let title = it
                .value
                .witnesses()
                .first()
                .map(|w| format!("  \"{}\"", truncate(&w.title, 40)))
                .unwrap_or_default();
            let fail = it
                .failed
                .as_deref()
                .map(|f| format!("  fails: {}", truncate(f, 56)))
                .unwrap_or_default();
            lines.push(format!(
                "    {}  {} = {}   {}{}{}",
                p.cyan(&format!("#{}", i + 1)),
                report.var,
                it.label,
                p.cyan(&format!("{:.2}", it.score)),
                p.red(&fail),
                p.dim(&title)
            ));
        }
        let holding_summary = if report.holding.is_empty() {
            "  holding (0): none".to_string()
        } else {
            let names: Vec<String> = report
                .holding
                .iter()
                .take(3)
                .map(|it| format!("{} ({:.2})", it.label, it.score))
                .collect();
            format!("  holding ({}): {}", report.held, names.join(", "))
        };
        lines.push(p.dim(&holding_summary));
        lines.push(p.dim(&format!(
            "  _ = {}  (chief counterexample)",
            report.winner_label
        )));
    } else {
        lines.push(p.dim("  witnesses:"));
        for (i, it) in report.holding.iter().take(4).enumerate() {
            let title = it
                .value
                .witnesses()
                .first()
                .map(|w| format!("  \"{}\"", truncate(&w.title, 40)))
                .unwrap_or_default();
            let alias = it
                .alias_doc
                .as_ref()
                .map(|d| format!("  [@\"{}\"]", d))
                .unwrap_or_default();
            lines.push(format!(
                "    {}  {} = {}   {}{}{}",
                p.cyan(&format!("#{}", i + 1)),
                report.var,
                it.label,
                p.cyan(&format!("{:.2}", it.score)),
                p.dim(&alias),
                p.dim(&title)
            ));
        }
        lines.push(p.dim(&format!(
            "  _ = {}  (chief witness)",
            report.winner_label
        )));
    }
    lines
}

pub fn render_check_member_lines(
    report: &CheckMemberReport,
    _law: LawMode,
    color: bool,
) -> Vec<String> {
    let p = Paint { color };
    let op = if report.negated { "!in" } else { "in" };
    if report.unscored {
        let rest = format!(
            " · {} {} {}  [0/{} beads scored by lens]",
            truncate(&report.lhs, 42),
            op,
            truncate(&report.rhs, 42),
            report.total_count
        );
        return vec![format!("{}{}", p.cyan("? unscored"), p.bold(&rest))];
    }
    let verdict = if report.holds { "✓ true" } else { "✗ false" };
    let verdict_styled = if report.holds {
        p.green(verdict)
    } else {
        p.red(verdict)
    };
    let cmp = match (report.negated, report.holds) {
        (false, true) | (true, false) => ">=",
        (false, false) | (true, true) => "<",
    };
    let rest = format!(
        " · {} {} {}  [support {:.2} {} {:.2}]",
        truncate(&report.lhs, 42),
        op,
        truncate(&report.rhs, 42),
        report.support,
        cmp,
        report.threshold
    );
    vec![format!("{}{}", verdict_styled, p.bold(&rest))]
}

#[derive(Clone)]
pub struct Node {
    pub id: usize,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub line: String,
    pub output: Vec<String>,
    pub value: Option<Value>,
    pub witnesses: Vec<ScoredBead>,
    pub is_move: bool,
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub struct Session {
    pub engine: Engine,
    pub nodes: Vec<Node>,
    pub current: usize,
    pub quit: bool,
    /// Expression from the most recent `?sym`/`?expr` probe move, used as
    /// the default lens when entering the reader.
    pub last_probe_lens: Option<String>,
}

impl Session {
    pub fn new(engine: Engine) -> Self {
        let root = Node {
            id: 0,
            parent: None,
            children: Vec::new(),
            line: "<root>".to_string(),
            output: Vec::new(),
            value: None,
            witnesses: Vec::new(),
            is_move: false,
        };
        Session {
            engine,
            nodes: vec![root],
            current: 0,
            quit: false,
            last_probe_lens: None,
        }
    }

    fn node_depth(&self, id: usize) -> usize {
        let mut d = 0usize;
        let mut cur = id;
        while let Some(parent) = self.nodes[cur].parent {
            d += 1;
            cur = parent;
        }
        d
    }

    fn path_to_current(&self) -> Vec<usize> {
        let mut path = Vec::new();
        let mut cur = self.current;
        loop {
            path.push(cur);
            match self.nodes[cur].parent {
                Some(p) => cur = p,
                None => break,
            }
        }
        path.reverse();
        path
    }

    fn move_number_for_node(&self, id: usize) -> usize {
        let mut n = 0usize;
        let mut cur = Some(id);
        while let Some(c) = cur {
            if self.nodes[c].is_move {
                n += 1;
            }
            cur = self.nodes[c].parent;
        }
        n
    }

    fn sync_move_history(&mut self) {
        let mut history: HashMap<usize, (Value, Vec<ScoredBead>)> = HashMap::new();
        let mut move_no = 0usize;
        for id in self.path_to_current() {
            let node = &self.nodes[id];
            if node.is_move {
                move_no += 1;
                if let Some(value) = &node.value {
                    history.insert(move_no, (value.clone(), node.witnesses.clone()));
                }
            }
        }
        self.engine.set_move_history(history);
    }

    pub fn prompt(&self) -> String {
        let path = self.path_to_current();
        let moves = path
            .iter()
            .filter(|id| self.nodes[**id].is_move)
            .count();
        let next = moves + 1;
        let mut letter = String::new();
        let cur = &self.nodes[self.current];
        if let Some(parent_id) = cur.parent {
            let parent = &self.nodes[parent_id];
            if let Some(pos) = parent.children.iter().position(|id| *id == self.current) {
                if pos > 0 {
                    letter.push((b'a' + pos as u8) as char);
                }
            }
        }
        format!("{:02}{}> ", next, letter)
    }

    fn push_node(
        &mut self,
        line: &str,
        output: Vec<String>,
        value: Option<Value>,
        witnesses: Vec<ScoredBead>,
        is_move: bool,
    ) -> usize {
        let parent = self.current;
        let id = self.nodes.len();
        self.nodes[parent].children.push(id);
        self.nodes.push(Node {
            id,
            parent: Some(parent),
            children: Vec::new(),
            line: line.to_string(),
            output,
            value,
            witnesses,
            is_move,
        });
        self.current = id;
        self.sync_move_history();
        id
    }

    pub fn handle_line(&mut self, line: &str, color: bool) -> Result<Vec<String>> {
        let trimmed = line.trim();
        if trimmed.is_empty() || parser::is_comment_line(trimmed) {
            return Ok(Vec::new());
        }
        if trimmed.starts_with(':') {
            return self.handle_command(trimmed, color);
        }
        let res = self.engine.execute(trimmed)?;
        if let Some(rest) = trimmed.strip_prefix('?') {
            if matches!(&res, RunResult::Value(Value::Crystal(c)) if c.is_probe) {
                let lens = rest.trim();
                if !lens.is_empty() {
                    self.last_probe_lens = Some(lens.to_string());
                }
            }
        }
        let witnesses = self.engine.last_witnesses().to_vec();
        let law = self.engine.law;
        match &res {
            RunResult::Value(v) => {
                let lines = render_value_lines(v, self.engine.data(), law, color);
                self.push_node(trimmed, lines.clone(), Some(v.clone()), witnesses, true);
                Ok(lines)
            }
            RunResult::Solved(report) => {
                let lines = render_solve_lines(report, self.engine.data(), law, color);
                self.push_node(
                    trimmed,
                    lines.clone(),
                    Some(report.winner.clone()),
                    witnesses,
                    true,
                );
                Ok(lines)
            }
            RunResult::Every(report) => {
                let lines = render_every_lines(report, law, color);
                self.push_node(
                    trimmed,
                    lines.clone(),
                    Some(report.winner.clone()),
                    witnesses,
                    true,
                );
                Ok(lines)
            }
            RunResult::CheckMember(report) => {
                let lines = render_check_member_lines(report, law, color);
                self.push_node(
                    trimmed,
                    lines.clone(),
                    Some(report.lhs_value.clone()),
                    witnesses,
                    true,
                );
                Ok(lines)
            }
            RunResult::Defined { detail, .. } => {
                let p = Paint { color };
                let lines = vec![format!("{} {}", p.green("✓"), p.dim(&detail))];
                self.push_node(trimmed, lines.clone(), None, Vec::new(), false);
                Ok(lines)
            }
            RunResult::Cultivated { detail, .. } => {
                let p = Paint { color };
                let lines = vec![p.dim(&format!("  {}", detail))];
                self.push_node(trimmed, lines.clone(), None, Vec::new(), false);
                Ok(lines)
            }
            RunResult::Empty => Ok(Vec::new()),
        }
    }

    fn resolve_read_target(&mut self, target: &str) -> Result<(String, usize)> {
        let target = target.trim();
        if target.is_empty() {
            if let Some(w) = self.engine.last_witnesses().first() {
                return Ok((w.doc_key.clone(), w.bead_id));
            }
            if let Some(value) = self.engine.last_value() {
                if let Some(w) = value.witnesses().first() {
                    return Ok((w.doc_key.clone(), w.bead_id));
                }
            }
            return Err(GlasError::msg(
                ":read needs a target (no current card witness available)",
            ));
        }
        if let Some(rest) = target.strip_prefix('#') {
            let n: usize = rest.trim().parse().map_err(|_| {
                GlasError::msg("usage: :read [#1..#4 | $bead_id | @\"Title\" | expression] [through <expr>]")
            })?;
            let witnesses = self.engine.last_witnesses();
            if n == 0 || n > witnesses.len() {
                return Err(GlasError::msg(format!(
                    ":read #{}: current card has {} witness(es)",
                    n,
                    witnesses.len()
                )));
            }
            let w = &witnesses[n - 1];
            return Ok((w.doc_key.clone(), w.bead_id));
        }
        if let Some(rest) = target.strip_prefix('$') {
            let id: usize = rest
                .trim()
                .parse()
                .map_err(|_| GlasError::msg("usage: :read $<bead_id>"))?;
            if id >= self.engine.data().len() {
                return Err(GlasError::msg(format!(
                    "bead ${} does not exist (cartridge has {})",
                    id,
                    self.engine.data().len()
                )));
            }
            let doc_key = self.engine.data().bead(id).doc_key.clone();
            return Ok((doc_key, id));
        }
        let title_query = if let Some(rest) = target.strip_prefix("@\"") {
            rest.strip_suffix('"').unwrap_or(rest).to_string()
        } else if target.starts_with('"') && target.ends_with('"') && target.len() >= 2 {
            target[1..target.len() - 1].to_string()
        } else {
            target.to_string()
        };
        if let Some(dk) = self.engine.data().resolve_doc_title(&title_query) {
            let ids = self.engine.data().doc_bead_ids(&dk);
            if let Some(id) = ids.first().copied() {
                return Ok((dk, id));
            }
        }
        let expr = parser::parse_expr_str(target)?;
        match self.engine.eval_ast(&expr)? {
            Value::Crystal(c) => {
                if let Some(w) = c.witnesses.first() {
                    Ok((w.doc_key.clone(), w.bead_id))
                } else {
                    Err(GlasError::msg(
                        ":read target expression produced no witnesses",
                    ))
                }
            }
            Value::Rotor(r) => {
                if let Some(w) = r.to.witnesses.first() {
                    Ok((w.doc_key.clone(), w.bead_id))
                } else {
                    Err(GlasError::msg(":read target rotor produced no witnesses"))
                }
            }
        }
    }

    fn reader_width() -> usize {
        crossterm::terminal::size()
            .map(|(w, _)| w as usize)
            .unwrap_or(100)
            .max(20)
    }

    fn reader_outcome_line(outcome: reader::ReaderOutcome) -> String {
        match outcome {
            reader::ReaderOutcome::Committed => {
                "reader closed · sandbox committed to meta.sqlite".to_string()
            }
            reader::ReaderOutcome::Discarded => {
                "reader closed · sandbox discarded".to_string()
            }
            reader::ReaderOutcome::Suspended { path } => {
                format!("reader suspended · {}", path.display())
            }
        }
    }

    fn handle_read(&mut self, arg: &str) -> Result<Vec<String>> {
        if !io::stdout().is_terminal() {
            return Err(GlasError::msg(
                ":read requires an interactive terminal (PTY)",
            ));
        }
        let (target, through) = split_read_through(arg);
        let (doc_key, bead_id) = self.resolve_read_target(&target)?;
        let lens = through.or_else(|| self.last_probe_lens.clone());
        let active_sym = lens
            .as_deref()
            .map(str::trim)
            .filter(|s| self.engine.symbol(s).is_some())
            .map(str::to_string);
        let width = Self::reader_width();
        let state = reader::ReaderState::open(
            &mut self.engine,
            &doc_key,
            Some(bead_id),
            lens.as_deref(),
            active_sym.as_deref(),
            width,
        )?;
        let outcome = reader::run_tui(&mut self.engine, state)?;
        Ok(vec![Self::reader_outcome_line(outcome)])
    }

    fn handle_resume(&mut self, arg: &str) -> Result<Vec<String>> {
        if !io::stdout().is_terminal() {
            return Err(GlasError::msg(
                ":resume requires an interactive terminal (PTY)",
            ));
        }
        let name = arg.trim();
        if name.is_empty() {
            return Err(GlasError::msg("usage: :resume <expedition>"));
        }
        let dir = self.engine.cartridge.dir.clone();
        let width = Self::reader_width();
        let outcome = reader::run_expedition_tui(&mut self.engine, &dir, name, width)?;
        Ok(vec![Self::reader_outcome_line(outcome)])
    }

    fn handle_expedition(&mut self, arg: &str) -> Result<Vec<String>> {
        let mut parts = arg.splitn(2, char::is_whitespace);
        let sub = parts.next().unwrap_or("").trim();
        let rest = parts.next().unwrap_or("").trim();
        match sub {
            "" | "list" => {
                let names = reader::list_expeditions(&self.engine.cartridge.dir)?;
                if names.is_empty() {
                    Ok(vec!["(no suspended expeditions)".to_string()])
                } else {
                    Ok(names
                        .into_iter()
                        .map(|name| format!("expedition {}", name))
                        .collect())
                }
            }
            "load" | "resume" => self.handle_resume(rest),
            "save" | "suspend" => Err(GlasError::msg(
                "save expeditions from inside the reader with `:suspend <name>` or q → s",
            )),
            other => Err(GlasError::msg(format!(
                "unknown :expedition subcommand '{}' (use list|load <name>)",
                other
            ))),
        }
    }

    fn handle_command(&mut self, line: &str, color: bool) -> Result<Vec<String>> {
        let p = Paint { color };
        let mut parts = line.splitn(2, char::is_whitespace);
        let cmd = parts.next().unwrap_or("");
        let arg = parts.next().unwrap_or("").trim();
        match cmd {
            ":setup" => {
                let mut cfg = config::GlasConfig::load()?;
                if arg.trim().eq_ignore_ascii_case("show") || arg.trim() == "--show" {
                    let lines = cfg
                        .masked()
                        .into_iter()
                        .map(|line| {
                            if let Some((k, v)) = line.split_once(": ") {
                                format!("{} {}", p.cyan(&format!("{}:", k)), v)
                            } else {
                                line
                            }
                        })
                        .collect();
                    Ok(lines)
                } else if arg.trim().is_empty() {
                    cfg.prompt_setup()?;
                    Ok(Vec::new())
                } else {
                    Err(GlasError::msg("usage: :setup [show]"))
                }
            }
            ":add" => self.handle_add(":add", arg, color),
            ":crawl" => self.handle_add(":crawl", arg, color),
            ":links" => self.handle_links(arg, color),
            ":read" => self.handle_read(arg),
            ":resume" => self.handle_resume(arg),
            ":expedition" => self.handle_expedition(arg),
            ":map" => self.handle_map(arg, color),
            ":open" => {
                let n: usize = arg.parse().map_err(|_| {
                    GlasError::msg("usage: :open <1..4>  (current position card witness)")
                })?;
                self.render_open_witness(n, color)
            }
            ":peek" => {
                if !self.engine.is_peek_available() {
                    return Ok(vec![p.dim(
                        ":peek is only available after a crystal move (last move was solve/every)",
                    )]);
                }
                let peek = self.engine.last_peek().to_vec();
                if peek.is_empty() {
                    return Err(GlasError::msg(
                        ":peek: no scored candidates for the last move yet",
                    ));
                }
                let mut out = vec![format!(
                    "{}{}",
                    p.cyan(":peek"),
                    p.bold(&format!(
                        "  top {} candidate(s)  [floor {:.2}]",
                        peek.len().min(3),
                        TAU_FLOOR
                    ))
                )];
                for (i, w) in peek.iter().take(3).enumerate() {
                    let mark = if w.score >= TAU_FLOOR {
                        "above floor"
                    } else {
                        "sub-threshold"
                    };
                    let year = w
                        .year
                        .map(|y| format!(" ({})", y))
                        .unwrap_or_default();
                    let line = format!(
                        "  {}  {}{}   {}  {}  {}",
                        p.cyan(&format!("~{}", i + 1)),
                        truncate(&w.title, 42),
                        p.dim(&year),
                        p.cyan(&format!("{:.3}", w.score)),
                        p.dim(&format!("[{}]", mark)),
                        p.dim(&format!("\"{}\"", truncate(&w.snippet, 64)))
                    );
                    out.push(line);
                }
                Ok(out)
            }
            ":unfold" => self.handle_unfold(arg, color),
            ":symbols" => self.render_symbols(color),
            ":delete" | ":del" | ":forget" | ":rm" => {
                let names: Vec<&str> = arg.split_whitespace().collect();
                if names.is_empty() {
                    return Err(GlasError::msg(
                        "usage: :delete <name> [name...]  (removes personal symbols / Jev lenses)",
                    ));
                }
                let mut out = Vec::new();
                for name in names {
                    let rep = self.engine.delete_personal(name)?;
                    let mut what = Vec::new();
                    if rep.removed_symbol {
                        what.push(format!("symbol ({} pole(s))", rep.removed_poles));
                    }
                    if rep.removed_lens {
                        what.push("lens + cached scores".to_string());
                    }
                    out.push(format!(
                        "{} {}  {}",
                        p.red("deleted"),
                        p.bold(&rep.name),
                        p.dim(&what.join(" · "))
                    ));
                }
                Ok(out)
            }
            ":tree" => Ok(self.render_tree(color)),
            ":goto" => {
                let id: usize = arg
                    .parse()
                    .map_err(|_| GlasError::msg("usage: :goto <node number>"))?;
                if id >= self.nodes.len() {
                    return Err(GlasError::msg(format!(
                        "no tree node {} (nodes 0..{})",
                        id,
                        self.nodes.len().saturating_sub(1)
                    )));
                }
                self.current = id;
                let node = self.nodes[id].clone();
                self.engine.restore_last(node.value.clone(), node.witnesses.clone());
                self.sync_move_history();
                let mut out = vec![format!(
                    "{} {}  {}",
                    p.cyan("goto"),
                    p.cyan(&format!("#{}", id)),
                    node.line
                )];
                out.extend(node.output.clone());
                Ok(out)
            }
            ":back" => {
                let cur = self.nodes[self.current].clone();
                match cur.parent {
                    None => Ok(vec![p.dim("already at the root")]),
                    Some(parent) => {
                        self.current = parent;
                        let node = self.nodes[parent].clone();
                        self.engine.restore_last(node.value.clone(), node.witnesses.clone());
                        self.sync_move_history();
                        Ok(vec![format!(
                            "{} {}  {}",
                            p.dim("← back to"),
                            p.cyan(&format!("#{}", parent)),
                            node.line
                        )])
                    }
                }
            }
            ":save" => {
                if arg.is_empty() {
                    return Err(GlasError::msg("usage: :save <path.glas>"));
                }
                let path = Path::new(arg);
                let mut lines = Vec::new();
                for id in self.path_to_current() {
                    let node = &self.nodes[id];
                    if node.id == 0 {
                        continue;
                    }
                    lines.push(node.line.clone());
                }
                if let Some(parent) = path.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent)?;
                    }
                }
                fs::write(path, lines.join("\n") + "\n")?;
                let saved_count = lines.iter().filter(|l| !l.starts_with(':')).count();
                Ok(vec![format!(
                    "{} {} {} {}",
                    p.green("saved"),
                    p.cyan(&format!("{} move(s)", saved_count)),
                    p.dim("to"),
                    p.dim(&path.display().to_string())
                )])
            }
            ":load" => self.handle_load(arg, color),
            ":lens" => {
                let parsed = parse_lens_command(arg)?;
                let report = if let Some(seed) = parsed.seed_expr.as_deref() {
                    self.engine.compile_lens(
                        &parsed.name,
                        &parsed.rubric,
                        Some(seed),
                        120,
                        false,
                    )?
                } else {
                    self.engine
                        .compile_lens_rubric(&parsed.name, &parsed.rubric, 120)?
                };
                let mut out = vec![format!(
                    "{} {}",
                    p.cyan("lens"),
                    p.bold(&format!("{} compiled", report.name))
                )];
                let card = render_value_lines(
                    &Value::Crystal(report.crystal.clone()),
                    self.engine.data(),
                    self.engine.law,
                    color,
                );
                out.extend(card);
                Ok(out)
            }
            ":solve" => {
                if arg == "crawl"
                    || arg.starts_with("crawl ")
                    || arg.starts_with("crawl\n")
                    || arg.starts_with("crawl\t")
                {
                    let after = arg.strip_prefix("crawl").unwrap_or("").trim_start();
                    return self.handle_solve_crawl(line, after, color);
                }
                if arg == "full" {
                    self.engine.solve_full = true;
                    Ok(vec![format!(
                        "{} {}",
                        p.cyan("solve pool →"),
                        p.bold("full scan")
                    )])
                } else if arg == "default" || arg.is_empty() {
                    self.engine.solve_full = false;
                    Ok(vec![format!(
                        "{} {}",
                        p.cyan("solve pool →"),
                        p.bold(if self.engine.solve_full {
                            "full scan"
                        } else {
                            "top-400 coarse"
                        })
                    )])
                } else {
                    Err(GlasError::msg(
                        "usage: :solve full | :solve default | :solve crawl [flags] <solve-body>",
                    ))
                }
            }
            ":help" | ":?" => {
                if !arg.trim().is_empty() {
                    return Err(GlasError::msg("usage: :help"));
                }
                let raw = vec![
                    "moves: A + B | A - B | A & B | A >> B | A : B | A >> links | A >> ~links".to_string(),
                    "       A @ 1960..1980 | @\"Title\" | \"arbitrary text\" | ?A | A >> ?".into(),
                    "       let x = ... | let live() = ... | f(x) = ... | let a | a += #1 | a -= _".into(),
                    "       a += @\"Title\" | a += \"personal note\" | a += X * 2.5 | bridge(A, B) | solve ...".into(),
                    "       X * 2.5 or 0.5 * X scales weight/influence; :load replays in a session-only scope".into(),
                    "       () or ∅ = empty crystal | solve { ... } · solve x: H { ... } (multi-line blocks ok)".into(),
                    "       every x: H { ... } universal claim across horizon H (surfaces Socratic counterexamples)".into(),
                    "       A in B | A !in B first-class membership audit; lists [A, B, C] = any/none (also in solve/every)".into(),
                    "       solve/every horizons accept lists: solve x: [craft, indep] { ... } (union, not mixed)".into(),
                    "       :links [^1, ^3] by me and :crawl [^2, ^4] --max-pages 15 by ^1 take multi-seed lists".into(),
                    "       %N result of move N on active branch · %N#K witness K of move N · ^N map cluster N".into(),
                    "meta :open <n> · :peek · :unfold <name> · :symbols · :delete <name> · :tree".into(),
                    "     :goto <n> · :back · :save <file> · :load <file> · :solve full".into(),
                    "     :lens <name> [@ <seed expr>] = \"<rubric>\" · :setup [show] · :quit".into(),
                    "     :add <local-path> [--rubric \"...\"] [--min-score N] [--no-jev] [-y]  (local .md/.txt/.jsonl/.pdf)".into(),
                    "     :crawl <url-or-expr|[...]> [more urls...] [--from-file urls.txt] [--depth N] [--max-pages N] [--focus \"...\"] [--rubric \"...\"] [--min-score N] [--no-jev] [-y] [by <expr>]".into(),
                    "       :crawl accepts raw URL(s), --from-file (one URL per line), or a glas expression (#1, _, ^1, %4#2, @\"Title\", symbol); default --depth 0; hot-reloads after ingest".into(),
                    "       bridge(A, B) midpoint between two crystals; composable in any expression".into(),
                    "     :links <expr> [by <steer_expr>] preview uncrawled outbound links from a crystal's source_urls".into(),
                    "     :clear (clear the terminal screen; alias :cls) · :color [auto|on|off] · :map [<expr>] [thr] · :help".into(),
                    "     :read [target] [through <expr>] open turn-based reader (target: #1..#4, $id, @\"Title\", expression; default lens = last ?probe, else me)".into(),
                    "     :resume <expedition> · :expedition list|load <name> reopen or list suspended reading expeditions".into(),
                    "     :solve crawl [--max-pages N] [--depth D] [--no-jev] [--rubric \"...\"] [--min-score F] [-y|--yes] [-n|--no-ingest] <solve-body>".into(),
                    "       offline solve first, then steered crawl from its seed URLs, re-solve with [web] candidates + ingest".into(),
                ];
                let lines = raw
                    .into_iter()
                    .map(|line| {
                        if let Some(rest) = line.strip_prefix("moves: ") {
                            format!("{} {}", p.cyan("moves:"), p.dim(rest))
                        } else if let Some(rest) = line.strip_prefix("meta ") {
                            format!("{} {}", p.cyan("meta"), p.dim(rest))
                        } else {
                            p.dim(&line)
                        }
                    })
                    .collect();
                Ok(lines)
            }
            ":clear" | ":cls" => Ok(vec![CLEAR_SCREEN.to_string()]),
            ":quit" | ":q" | ":exit" => {
                self.quit = true;
                Ok(vec![p.dim("bye")])
            }
            other => Err(GlasError::msg(format!(
                "unknown meta-command '{}' (try :help)",
                other
            ))),
        }
    }

    /// `:solve crawl [flags] <solve-body>` — three-phase chaordic solve:
    ///   1. offline local solve + seed URL extraction,
    ///   2. steered crawl of those seeds into staging,
    ///   3. re-solve with ephemeral `[web]` candidates and offer to ingest.
    fn handle_solve_crawl(
        &mut self,
        raw_line: &str,
        after_crawl: &str,
        color: bool,
    ) -> Result<Vec<String>> {
        if self.engine.is_replay_scope() {
            return Err(GlasError::msg(
                ":solve crawl is disabled during a :load replay overlay (it is session-only and read-only). Finish or :load from the prompt instead.",
            ));
        }
        let p = Paint { color };
        let parsed = parse_solve_crawl_args(after_crawl)?;
        let stmt_src = format!("solve {}", parsed.body);
        let stmt = parser::parse_statement(&stmt_src)?;
        if !matches!(stmt, Stmt::Solve(_)) {
            return Err(GlasError::msg(
                ":solve crawl expects a solve body (e.g. x { ... }, x: H { ... }, (A >> x) = B)",
            ));
        }

        // Phase 1: offline local hypothesis (a missing local solution is fine —
        // document constants / horizon docs may still provide crawl seeds).
        let local_report = match self.engine.solve_local(&stmt) {
            Ok(r) => Some(r),
            Err(e) => {
                let msg = e.to_string();
                if msg.starts_with("solve found no solution")
                    || msg.starts_with("solve found no candidates")
                    || msg.starts_with("solve horizon lens")
                    || msg.starts_with("solve: no candidate")
                {
                    None
                } else {
                    return Err(e);
                }
            }
        };
        let seeds = self.engine.solve_web_seeds(&stmt, local_report.as_ref(), 6)?;
        let steer_crystal = self.engine.solve_steer_crystal(&stmt, local_report.as_ref())?;

        // Phase 2: steered crawl into <cartridge>/staging/<ts>/.
        let cart_dir = self.engine.cartridge.dir.clone();
        let staging_root = cart_dir.join("staging");
        fs::create_dir_all(&staging_root)?;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let secs = now.as_secs();
        let mut stage_dir = staging_root.join(format!("{}", secs));
        let mut suffix = 1usize;
        while stage_dir.exists() {
            stage_dir = staging_root.join(format!("{}-{}", secs, suffix));
            suffix += 1;
        }
        fs::create_dir_all(&stage_dir)?;
        let out_path = stage_dir.join("staged.jsonl");
        let rejected_path = stage_dir.join("rejected.jsonl");

        let jev_client = if parsed.no_jev {
            None
        } else {
            JevClient::from_env().ok()
        };
        let gate_enabled = jev_client.is_some();
        let scorer = jev_client.as_ref().map(|c| c as &dyn prepare::JevScorer);
        let rubric = parsed
            .rubric
            .clone()
            .unwrap_or_else(|| prepare::DEFAULT_JEV_RUBRIC.to_string());
        let min_score = parsed.min_score.unwrap_or(0.35);
        let steer = steer_crystal.map(|crystal| crawl::SteerTarget {
            crystal,
            data: self.engine.cartridge.data.clone(),
            mode: self.engine.law,
            cartridge_dir: cart_dir.clone(),
        });
        let opts = crawl::CrawlOptions {
            out: out_path.clone(),
            rejected_out: Some(rejected_path.clone()),
            cartridge: Some(cart_dir.clone()),
            depth: parsed.depth.unwrap_or(1),
            max_pages: parsed.max_pages.unwrap_or(12),
            same_domain: false,
            skip_existing: true,
            jev_gate: gate_enabled,
            rubric,
            min_score,
            focus: None,
            steer,
            cache_dir: Some(staging_root.clone()),
        };
        let summary = crawl::crawl_urls(&seeds, &opts, scorer)?;

        // Phase 3: embed staged chunks, re-evaluate the equation over the
        // combined local + ephemeral `[web]` candidate pool.
        let dim = self.engine.data().dim;
        let web_candidates = build_web_candidates(&cart_dir, &out_path, dim)?;
        let report = self.engine.solve_with_extra_candidates(&stmt, &web_candidates)?;

        let mut lines = render_solve_lines(&report, self.engine.data(), self.engine.law, color);
        for (idx, (title, jev_score, steer_score)) in summary.top_docs.iter().take(5).enumerate() {
            let score = if let Some(s) = steer_score {
                p.dim(&format!("  [steer {:.2}]", s))
            } else if let Some(j) = jev_score {
                p.dim(&format!("  [jev {:.2}]", j))
            } else {
                String::new()
            };
            lines.push(format!(
                "  {}  {}{}",
                p.cyan(&format!("#{}", idx + 1)),
                truncate(title, 64),
                score
            ));
        }
        let witnesses = self.engine.last_witnesses().to_vec();
        self.push_node(
            raw_line,
            lines.clone(),
            Some(report.winner.clone()),
            witnesses,
            true,
        );

        if web_candidates.is_empty() || parsed.no_ingest {
            return Ok(lines);
        }

        // Order the winning web documents by solve rank; they are the default
        // selection for bare `y`/Enter in the staging prompt.
        let keep_rows = crawl::parse_rejected_rows(&out_path).unwrap_or_default();
        let rejected_rows = crawl::parse_rejected_rows(&rejected_path).unwrap_or_default();
        let inspect_items = build_inspect_items(&keep_rows, &rejected_rows);
        let mut default_ids: BTreeSet<String> = BTreeSet::new();
        for sol in &report.solutions {
            if sol.web_url.is_none() {
                continue;
            }
            if let Some(item) = inspect_items
                .iter()
                .find(|it| it.kept && it.doc_key == sol.label)
            {
                default_ids.insert(item.id.clone());
            }
        }
        let default_ids = if default_ids.is_empty() {
            None
        } else {
            Some(default_ids)
        };
        let print_inline = io::stdout().is_terminal();
        self.run_staging_prompt(
            &stage_dir,
            lines,
            default_ids,
            parsed.yes,
            print_inline,
            color,
        )
    }

    fn handle_add(&mut self, cmd: &str, arg: &str, color: bool) -> Result<Vec<String>> {
        if self.engine.is_replay_scope() {
            return Err(GlasError::msg(format!(
                "{} is disabled during a :load replay overlay (it is session-only and read-only). Finish or :load from the prompt instead.",
                cmd
            )));
        }
        let parsed = parse_add_command(arg)?;
        let p = Paint { color };
        let raw_target = parsed.target.clone();
        let normalized_target = unquote_add_target(&raw_target);
        let target_is_url = normalized_target.starts_with("http://")
            || normalized_target.starts_with("https://");
        let local_path_exists =
            !normalized_target.is_empty() && !target_is_url && Path::new(&normalized_target).exists();
        let has_extra_targets = !parsed.extra_targets.is_empty();
        let crawl_options_present = parsed.depth.is_some()
            || parsed.max_pages.is_some()
            || parsed.focus.is_some()
            || parsed.by_expr.is_some()
            || parsed.from_file.is_some()
            || has_extra_targets;
        match cmd {
            ":add" => {
                if parsed.from_file.is_some() {
                    return Err(GlasError::msg("--from-file is only valid with :crawl"));
                }
                if has_extra_targets {
                    return Err(GlasError::msg(":add accepts a single local path"));
                }
                if target_is_url {
                    return Err(GlasError::msg(
                        ":add ingests local files/dirs only; use :crawl <url-or-expr> for web sources",
                    ));
                }
                if crawl_options_present {
                    return Err(GlasError::msg(
                        "--depth, --max-pages, --focus and by <expr> are only valid with :crawl",
                    ));
                }
                if !local_path_exists {
                    return Err(GlasError::msg(format!(
                        ":add: no such file or directory '{}' (use :crawl <url-or-expr> for web sources)",
                        normalized_target
                    )));
                }
            }
            ":crawl" => {
                if local_path_exists {
                    return Err(GlasError::msg(format!(
                        ":crawl handles web URLs and glas expressions; use :add {} for local files",
                        normalized_target
                    )));
                }
                if !normalized_target.is_empty()
                    && !target_is_url
                    && (parsed.from_file.is_some() || has_extra_targets)
                {
                    return Err(GlasError::msg(
                        "cannot mix a glas expression with raw URL seeds",
                    ));
                }
            }
            _ => {}
        }
        let cart_dir = self.engine.cartridge.dir.clone();
        let staging_root = cart_dir.join("staging");
        fs::create_dir_all(&staging_root)?;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let secs = now.as_secs();
        let mut stage_dir = staging_root.join(format!("{}", secs));
        let mut suffix = 1usize;
        while stage_dir.exists() {
            stage_dir = staging_root.join(format!("{}-{}", secs, suffix));
            suffix += 1;
        }
        fs::create_dir_all(&stage_dir)?;
        let out_path = stage_dir.join("staged.jsonl");
        let rejected_path = stage_dir.join("rejected.jsonl");

        let jev_client = if parsed.no_jev {
            None
        } else {
            JevClient::from_env().ok()
        };
        let gate_enabled = jev_client.is_some();
        let scorer = jev_client.as_ref().map(|c| c as &dyn prepare::JevScorer);
        let rubric = parsed
            .rubric
            .clone()
            .unwrap_or_else(|| prepare::DEFAULT_JEV_RUBRIC.to_string());
        let min_score = parsed.min_score.unwrap_or(0.35);

        let (kept_chunks, top_docs) = if cmd == ":crawl" {
            let steer = if let Some(expr) = parsed.by_expr.as_deref() {
                let crystal = self.engine.eval_steer_crystal(expr)?;
                Some(crawl::SteerTarget {
                    crystal,
                    data: self.engine.cartridge.data.clone(),
                    mode: self.engine.law,
                    cartridge_dir: cart_dir.clone(),
                })
            } else {
                None
            };
            let mut raw_urls: Vec<String> = Vec::new();
            if target_is_url {
                raw_urls.push(normalized_target.clone());
            }
            for extra in &parsed.extra_targets {
                let u = unquote_add_target(extra);
                if !(u.starts_with("http://") || u.starts_with("https://")) {
                    return Err(GlasError::msg(format!(
                        ":crawl extra seed '{}' is not an http(s) URL",
                        u
                    )));
                }
                raw_urls.push(u);
            }
            if let Some(file) = parsed.from_file.as_deref() {
                raw_urls.extend(crawl::read_url_list_file(Path::new(file))?);
            }
            let seeds = if !raw_urls.is_empty() {
                raw_urls
            } else {
                let (_, seeds) = self.engine.resolve_crawl_seeds(&raw_target, 4)?;
                seeds
            };
            if seeds.is_empty() {
                return Err(GlasError::msg("no crawlable seed URLs provided"));
            }
            let depth = parsed.depth.unwrap_or(0);
            if let Some(m) = parsed.max_pages {
                if m < seeds.len() {
                    return Err(GlasError::msg(format!(
                        "--max-pages {} is smaller than {} seed URL(s)",
                        m,
                        seeds.len()
                    )));
                }
            }
            let max_pages = parsed.max_pages.unwrap_or_else(|| {
                if depth == 0 {
                    seeds.len()
                } else {
                    seeds.len().max(30)
                }
            });
            let opts = crawl::CrawlOptions {
                out: out_path.clone(),
                rejected_out: Some(rejected_path.clone()),
                cartridge: Some(cart_dir.clone()),
                depth,
                max_pages,
                same_domain: false,
                skip_existing: true,
                jev_gate: gate_enabled,
                rubric: rubric.clone(),
                min_score,
                focus: parsed.focus.clone(),
                steer,
                cache_dir: Some(staging_root.clone()),
            };
            let summary = crawl::crawl_urls(&seeds, &opts, scorer)?;
            (summary.kept_chunks, summary.top_docs)
        } else {
            let llm = prepare::OpenRouterChatClient::from_env().ok();
            let opts = PrepareOptions {
                out: out_path.clone(),
                rejected_out: Some(rejected_path.clone()),
                cartridge: Some(cart_dir.clone()),
                skip_existing: true,
                jev_gate: gate_enabled,
                rubric: rubric.clone(),
                min_score,
                cache_dir: Some(staging_root.clone()),
            };
            let summary = prepare::prepare_path_optional_llm(
                Path::new(&normalized_target),
                &opts,
                llm.as_ref().map(|c| c as &dyn ChatCompleter),
                scorer,
            )?;
            (summary.kept_chunks, summary.top_docs)
        };

        let mut lines = Vec::new();
        for (idx, (title, jev_score, steer_score)) in top_docs.iter().take(5).enumerate() {
            let score = if let Some(s) = steer_score {
                p.dim(&format!("  [steer {:.2}]", s))
            } else if let Some(j) = jev_score {
                p.dim(&format!("  [jev {:.2}]", j))
            } else {
                String::new()
            };
            lines.push(format!(
                "  {}  {}{}",
                p.cyan(&format!("#{}", idx + 1)),
                truncate(title, 64),
                score
            ));
        }
        if kept_chunks == 0 {
            lines.push(p.dim("  nothing to ingest"));
            return Ok(lines);
        }

        let header_lines = lines;
        self.run_staging_prompt(&stage_dir, header_lines, None, parsed.yes, true, color)
    }

    /// Interactive staging confirmation shared by `:add` / `:crawl` and
    /// `:solve crawl`. `default_ids` picks which kept docs are ingested on a
    /// bare `y`/Enter (None = all kept docs). When stdin reaches EOF (e.g.
    /// non-interactive scripts or tests) the prompt cancels cleanly.
    fn run_staging_prompt(
        &mut self,
        stage_dir: &Path,
        header_lines: Vec<String>,
        default_ids: Option<BTreeSet<String>>,
        parsed_yes: bool,
        print_inline: bool,
        color: bool,
    ) -> Result<Vec<String>> {
        let p = Paint { color };
        let cart_dir = self.engine.cartridge.dir.clone();
        let out_path = stage_dir.join("staged.jsonl");
        let rejected_path = stage_dir.join("rejected.jsonl");
        let keep_rows = crawl::parse_rejected_rows(&out_path).unwrap_or_default();
        let rejected_rows = crawl::parse_rejected_rows(&rejected_path).unwrap_or_default();
        let inspect_items = build_inspect_items(&keep_rows, &rejected_rows);
        let kept_docs = inspect_items.iter().filter(|it| it.kept).count();
        let kept_chunks: usize = inspect_items
            .iter()
            .filter(|it| it.kept)
            .map(|it| it.chunks)
            .sum();
        let inspect_lines = |mode: &str| -> Vec<String> {
            let kept_count = inspect_items.iter().filter(|it| it.kept).count();
            let rejected_count = inspect_items.len().saturating_sub(kept_count);
            let (header, selected): (String, Vec<&InspectItem>) = match mode {
                "rejected" => (
                    format!(" rejected: {} item(s)", rejected_count),
                    inspect_items.iter().filter(|it| !it.kept).collect(),
                ),
                "all" => (
                    format!(
                        " all: {} kept doc(s) · {} rejected item(s)",
                        kept_count, rejected_count
                    ),
                    inspect_items.iter().collect(),
                ),
                _ => (
                    format!(
                        ": {} kept doc(s) · {} rejected hidden (inspect rejected to list)",
                        kept_count, rejected_count
                    ),
                    inspect_items.iter().filter(|it| it.kept).collect(),
                ),
            };
            let mut out = vec![format!("{}{}", p.cyan("inspect"), p.bold(&header))];
            for item in selected {
                if item.kept {
                    out.push(format!(
                        "  {}  {}  {}",
                        p.cyan(&item.id),
                        p.green("keep"),
                        item.title
                    ));
                } else {
                    let reason = item.reason.as_deref().unwrap_or("?");
                    let score = item
                        .jev_score
                        .map(|s| format!(" jev={:.3}", s))
                        .unwrap_or_default();
                    out.push(format!(
                        "  {}  {}  {}  {}",
                        p.yellow(&item.id),
                        p.red("reject"),
                        item.title,
                        p.dim(&format!("({}{})", reason, score))
                    ));
                }
            }
            out
        };
        let show_detail = |item: &InspectItem| -> Vec<String> {
            let mut out = vec![format!(
                "  [{}] {}  {}",
                p.cyan(&item.id),
                if item.kept {
                    p.green("keep")
                } else {
                    p.red("reject")
                },
                p.bold(&item.title)
            )];
            if !item.doc_key.is_empty() {
                out.push(format!("    {} {}", p.dim("doc_key:"), item.doc_key));
            }
            out.push(format!(
                "    {} {}",
                p.dim("source_url:"),
                if item.source_url.is_empty() {
                    p.dim("(none)").to_string()
                } else {
                    item.source_url.clone()
                }
            ));
            if item.kept {
                out.push(format!(
                    "    {} {}",
                    p.dim("chunks:"),
                    p.cyan(&item.chunks.to_string())
                ));
            } else {
                if let Some(reason) = &item.reason {
                    out.push(format!("    {} {}", p.dim("reason:"), p.yellow(reason)));
                }
                if let Some(score) = item.jev_score {
                    out.push(format!(
                        "    {} {}",
                        p.dim("jev_score:"),
                        p.cyan(&format!("{:.3}", score))
                    ));
                }
            }
            if !item.excerpt.trim().is_empty() {
                let excerpt = one_line(&item.excerpt);
                out.push(format!(
                    "    {} {}",
                    p.dim("excerpt:"),
                    truncate(&excerpt, 600)
                ));
            }
            out
        };

        let write_selected_rows = |ids: &BTreeSet<String>| -> Result<Option<PathBuf>> {
            let mut body = String::new();
            for row in selected_keep_rows(&keep_rows, &inspect_items, ids) {
                body.push_str(&serde_json::to_string(&row)?);
                body.push('\n');
            }
            if body.is_empty() {
                return Ok(None);
            }
            let path = stage_dir.join("selected.jsonl");
            fs::write(&path, body)?;
            Ok(Some(path))
        };

        let selection_stats = |ids: &BTreeSet<String>| -> (usize, usize) {
            let docs = ids.len();
            let chunks = inspect_items
                .iter()
                .filter(|it| ids.contains(&it.id))
                .map(|it| it.chunks)
                .sum();
            (docs, chunks)
        };

        let mut do_ingest = |target: &Path| -> Result<Vec<String>> {
            let inserted = ingest::ingest_path_with_options(target, &cart_dir, None, false)?;
            let total = self.engine.reload_cartridge()?;
            let cart_label = cart_dir.display().to_string();
            Ok(vec![
                p.dim(&format!("ingested {} bead(s)", inserted)),
                format!(
                    "{} {} updated ({} beads) · hot-reloaded",
                    p.green("✓"),
                    p.bold(&cart_label),
                    p.cyan(&total.to_string())
                ),
            ])
        };

        if parsed_yes {
            let mut all = header_lines;
            let target = match &default_ids {
                Some(ids) if !ids.is_empty() => write_selected_rows(ids)?,
                _ => Some(out_path.clone()),
            };
            if let Some(target) = target {
                all.extend(do_ingest(&target)?);
            }
            return Ok(all);
        }

        let mut collected = if print_inline {
            let mut handle = io::stdout().lock();
            for l in &header_lines {
                writeln!(handle, "{}", l)?;
            }
            handle.flush()?;
            Vec::new()
        } else {
            header_lines
        };
        let effective_defaults = default_ids.as_ref().filter(|ids| !ids.is_empty());
        let prompt_docs = effective_defaults
            .map(|ids| ids.len())
            .unwrap_or(kept_docs);
        let prompt_chunks = effective_defaults
            .map(|ids| selection_stats(ids).1)
            .unwrap_or(kept_chunks);
        let mut selected_ids: Option<BTreeSet<String>> = None;
        loop {
            print!(
                "Ingest {} chunk(s) from {} doc(s) into {}? [Y/n/inspect/pick/exclude/show/open] ",
                prompt_chunks,
                prompt_docs,
                cart_dir.display()
            );
            let _ = io::stdout().flush();
            let mut answer = String::new();
            let n = io::stdin().read_line(&mut answer)?;
            if n == 0 {
                let cancel = p.dim("cancelled");
                if print_inline {
                    return Ok(vec![cancel]);
                }
                collected.push(cancel);
                return Ok(collected);
            }
            let trimmed_answer = answer.trim();
            let mut parts = trimmed_answer.splitn(2, char::is_whitespace);
            let cmd = parts
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            let rest = parts.next().unwrap_or("").trim();
            match cmd.as_str() {
                "" | "y" | "yes" => {
                    let ids = if rest.is_empty() {
                        match &selected_ids {
                            Some(ids) if ids.is_empty() => {
                                println!(
                                    "{}",
                                    p.dim("nothing selected · use pick all or pick K1 K3 first")
                                );
                                continue;
                            }
                            Some(ids) => Some(ids.clone()),
                            None => default_ids.clone().filter(|ids| !ids.is_empty()),
                        }
                    } else {
                        match parse_pick_selection(rest, &inspect_items) {
                            Ok(ids) if ids.is_empty() => {
                                println!("{}", p.dim("nothing selected"));
                                continue;
                            }
                            Ok(ids) => Some(ids),
                            Err(e) => {
                                println!("{} {}", p.red("!"), e);
                                continue;
                            }
                        }
                    };
                    let target = if let Some(ids) = ids {
                        let Some(path) = write_selected_rows(&ids)? else {
                            println!("{}", p.dim("nothing selected"));
                            continue;
                        };
                        path
                    } else {
                        out_path.clone()
                    };
                    let result = do_ingest(&target)?;
                    if print_inline {
                        return Ok(result);
                    }
                    collected.extend(result);
                    return Ok(collected);
                }
                "n" | "no" => {
                    let cancel = p.dim("cancelled");
                    if print_inline {
                        return Ok(vec![cancel]);
                    }
                    collected.push(cancel);
                    return Ok(collected);
                }
                "i" | "inspect" => {
                    let mode = match rest.to_ascii_lowercase().as_str() {
                        "" | "kept" | "keep" | "k" => "kept",
                        "rejected" | "reject" | "r" | "rej" => "rejected",
                        "all" => "all",
                        _ => {
                            println!("{}", p.dim("usage: inspect [kept|rejected|all]"));
                            continue;
                        }
                    };
                    let mut handle = io::stdout().lock();
                    for l in inspect_lines(mode) {
                        writeln!(handle, "{}", l)?;
                    }
                    handle.flush()?;
                }
                "pick" | "p" => {
                    match parse_pick_selection(rest, &inspect_items) {
                        Ok(ids) => {
                            let (docs, chunks) = selection_stats(&ids);
                            if docs == 0 {
                                println!("{}", p.dim("selected 0 doc(s) · pick cleared"));
                            } else {
                                println!(
                                    "{} {} {} {}",
                                    p.green("selected"),
                                    p.cyan(&format!("{} doc(s)", docs)),
                                    p.cyan(&format!("{} chunk(s)", chunks)),
                                    p.dim("· [Y to ingest, pick none to clear]")
                                );
                            }
                            selected_ids = Some(ids);
                        }
                        Err(e) => println!("{} {}", p.red("!"), e),
                    }
                }
                "exclude" | "e" | "x" => {
                    if rest.is_empty() {
                        println!("{}", p.dim("usage: exclude K1 K3 | exclude K1-K3 | exclude all"));
                        continue;
                    }
                    match parse_exclude_selection(rest, &inspect_items) {
                        Ok(excluded) => {
                            let base = match &selected_ids {
                                Some(ids) => ids.clone(),
                                None => default_ids
                                    .clone()
                                    .filter(|ids| !ids.is_empty())
                                    .unwrap_or_else(|| {
                                        inspect_items
                                            .iter()
                                            .filter(|it| it.kept)
                                            .map(|it| it.id.clone())
                                            .collect()
                                    }),
                            };
                            let next = subtract_selection(&base, &excluded);
                            let mut removed: Vec<String> = excluded
                                .iter()
                                .filter(|id| base.contains(*id))
                                .cloned()
                                .collect();
                            removed.sort_by_key(|id| {
                                parse_kept_id_number(id).unwrap_or(usize::MAX)
                            });
                            let (docs, _chunks) = selection_stats(&next);
                            if removed.is_empty() {
                                println!(
                                    "{} {} · {} {} {}",
                                    p.yellow("excluded"),
                                    p.cyan("0 doc(s)"),
                                    p.green("selected"),
                                    p.cyan(&format!("{} of {} doc(s)", docs, kept_docs)),
                                    p.dim("· pick all to reset")
                                );
                            } else if docs == 0 {
                                println!(
                                    "{} {} · {} {} {}",
                                    p.yellow("excluded"),
                                    p.cyan(&removed.join(", ")),
                                    p.green("selected"),
                                    p.cyan(&format!("0 of {} doc(s)", kept_docs)),
                                    p.dim("· pick all to reset")
                                );
                            } else {
                                println!(
                                    "{} {} · {} {} {}",
                                    p.yellow("excluded"),
                                    p.cyan(&removed.join(", ")),
                                    p.green("selected"),
                                    p.cyan(&format!("{} of {} doc(s)", docs, kept_docs)),
                                    p.dim("· [Y to ingest, pick all to reset]")
                                );
                            }
                            selected_ids = Some(next);
                        }
                        Err(e) => println!("{} {}", p.red("!"), e),
                    }
                }
                "show" | "s" => {
                    if rest.is_empty() {
                        println!("{}", p.dim("usage: show K1-K3 | show K1,K3 | show R1..R5 | show all"));
                        continue;
                    }
                    match parse_show_selection(rest, &inspect_items) {
                        Ok(ids) => {
                            let mut handle = io::stdout().lock();
                            for id in ids {
                                if let Some(item) = inspect_items
                                    .iter()
                                    .find(|it| it.id.eq_ignore_ascii_case(&id))
                                {
                                    for l in show_detail(item) {
                                        writeln!(handle, "{}", l)?;
                                    }
                                }
                            }
                            handle.flush()?;
                        }
                        Err(e) => println!("{} {}", p.red("!"), e),
                    }
                }
                "open" | "o" => {
                    if rest.is_empty() {
                        println!("{}", p.dim("usage: open K1|R2"));
                        continue;
                    }
                    let Some(item) = inspect_items
                        .iter()
                        .find(|it| it.id.eq_ignore_ascii_case(rest))
                    else {
                        println!(
                            "{}",
                            p.red(&format!(
                                "unknown inspect item '{}' (use K1..K{} or R1..R{})",
                                rest,
                                inspect_items.iter().filter(|it| it.kept).count(),
                                inspect_items.iter().filter(|it| !it.kept).count()
                            ))
                        );
                        continue;
                    };
                    println!(
                        "{} {}  {}",
                        p.cyan("opening"),
                        p.bold(&item.id),
                        p.dim(&item.source_url)
                    );
                    let _ = io::stdout().flush();
                    if let Err(e) = open_url_in_browser(&item.source_url) {
                        println!("{}", p.red(&e.to_string()));
                    }
                }
                _ => {
                    println!(
                        "{}",
                        p.dim(
                            "please answer y, n, inspect, pick K1 K3, exclude K3 K7, show K1-K3, show all, or open K1|R2"
                        )
                    );
                }
            }
        }
    }

    fn handle_links(&mut self, arg: &str, color: bool) -> Result<Vec<String>> {
        let (left, by_expr) = split_standalone_by(arg)?;
        let expr_src = if left.trim().is_empty() {
            "_".to_string()
        } else {
            left.trim().to_string()
        };
        let p = Paint { color };
        let cart_dir = self.engine.cartridge.dir.clone();
        let staging_root = cart_dir.join("staging");
        fs::create_dir_all(&staging_root)?;
        let steer = if let Some(expr) = by_expr.as_deref() {
            let crystal = self.engine.eval_steer_crystal(expr)?;
            Some(crawl::SteerTarget {
                crystal,
                data: self.engine.cartridge.data.clone(),
                mode: self.engine.law,
                cartridge_dir: cart_dir.clone(),
            })
        } else {
            None
        };
        let (label, seeds) = self.engine.resolve_crawl_seeds(&expr_src, 4)?;
        let opts = crawl::CrawlOptions {
            out: staging_root.join("links_preview.jsonl"),
            rejected_out: None,
            cartridge: Some(cart_dir.clone()),
            depth: 1,
            max_pages: 1,
            same_domain: false,
            skip_existing: true,
            jev_gate: false,
            rubric: prepare::DEFAULT_JEV_RUBRIC.to_string(),
            min_score: 0.35,
            focus: None,
            steer,
            cache_dir: Some(staging_root.clone()),
        };
        let fetcher = crawl::ReqwestFetcher::new()?;
        let links = crawl::discover_links(&seeds, &opts, &fetcher)?;
        let mut header = format!(
            " {}  [{} uncrawled link(s) · {} seed(s)",
            label,
            links.len(),
            seeds.len()
        );
        if let Some(expr) = by_expr.as_deref() {
            header.push_str(&format!(" · by {}", expr.trim()));
        }
        header.push(']');
        let mut lines = vec![format!("{}{}", p.cyan(":links"), p.bold(&header))];
        for (i, (cand, score)) in links.iter().take(15).enumerate() {
            let score_cell = match score {
                Some(s) => p.cyan(&format!("{:.2}", s)),
                None => p.dim("--"),
            };
            lines.push(format!(
                "  {}  {}  {}  {}",
                p.cyan(&format!("#{}", i + 1)),
                score_cell,
                p.bold(&truncate(&cand.anchor_text, 60)),
                p.dim(&cand.target_url)
            ));
            let ctx = cand.surrounding_context.split_whitespace().collect::<Vec<_>>().join(" ");
            let anchor_norm = cand.anchor_text.split_whitespace().collect::<Vec<_>>().join(" ");
            if !ctx.is_empty() && ctx != anchor_norm {
                lines.push(p.dim(&format!("      {}", truncate(&ctx, 110))));
            }
        }
        if links.is_empty() {
            lines.push(p.dim("  no uncrawled outbound links"));
        }
        Ok(lines)
    }

    fn handle_map(&mut self, arg: &str, color: bool) -> Result<Vec<String>> {
        let parsed = parse_map_command(arg)?;
        let expr = parser::parse_expr_str(&parsed.expr_source)
            .map_err(|e| GlasError::msg(format!("invalid :map expression: {}", e)))?;
        let value = match self.engine.eval_ast(&expr) {
            Ok(v) => v,
            Err(e) if parsed.expr_source == "_" => {
                return Err(GlasError::msg(format!(
                    ":map: nothing to map yet ({})",
                    e
                )))
            }
            Err(e) => return Err(e),
        };
        let crystal = match value {
            Value::Crystal(c) => c,
            Value::Rotor(_) => {
                return Err(GlasError::msg(
                    ":map requires a Crystal (expression produced a Rotor)",
                ))
            }
        };
        if crystal.is_empty() {
            return Err(GlasError::msg("nothing to map (empty / silence)"));
        }
        let threshold = parsed.threshold.unwrap_or(0.26);
        let law = self.engine.law;
        let report = crate::algebra::cluster_crystal(
            self.engine.data(),
            &crystal,
            law,
            threshold,
        );
        if report.clusters.is_empty() {
            return Err(GlasError::msg(
                "nothing to map (crystal has no positive sources)",
            ));
        }
        let clusters: Vec<Crystal> = report
            .clusters
            .iter()
            .map(|c| c.crystal.clone())
            .collect();
        let summaries: Vec<MapClusterSummary> = report
            .clusters
            .iter()
            .map(|c| MapClusterSummary {
                index: c.index,
                source_count: c.source_count,
                sources: c.sources.clone(),
            })
            .collect();
        self.engine
            .set_map_clusters_with_summaries(clusters, summaries);
        Ok(render_map_lines(&report, &parsed.expr_source, color))
    }

    fn handle_load(&mut self, arg: &str, color: bool) -> Result<Vec<String>> {
        if arg.is_empty() {
            return Err(GlasError::msg("usage: :load <path.glas>"));
        }
        let path = Path::new(arg);
        let text = fs::read_to_string(path).map_err(|e| {
            GlasError::msg(format!("failed to read {}: {}", path.display(), e))
        })?;
        let p = Paint { color };
        let snapshot = self.engine.snapshot_working_state();
        self.engine.begin_replay_scope()?;
        let mut streamed: Vec<String> = Vec::new();
        let mut executed = 0usize;
        let mut stopped: Option<String> = None;
        let statements = collect_script_statements(&text);
        for (start_line, stmt) in statements {
            if self.engine.is_interrupted() || crate::interrupt::is_interrupted() {
                stopped = Some("interrupted".to_string());
                break;
            }
            let header = p.dim(&format!(
                "{:02}> {}",
                executed + 1,
                compact_line_header(&stmt)
            ));
            println!("{}", header);
            let _ = io::stdout().flush();
            streamed.push(header);
            match self.handle_line(&stmt, color) {
                Ok(lines) => {
                    for l in lines {
                        println!("{}", l);
                        let _ = io::stdout().flush();
                        streamed.push(l);
                    }
                    executed += 1;
                }
                Err(e) => {
                    let msg = e.to_string();
                    let line = if msg == "interrupted" {
                        p.dim("interrupted")
                    } else {
                        format!("{} line {}: {}", p.red("!"), start_line, msg)
                    };
                    println!("{}", line);
                    let _ = io::stdout().flush();
                    streamed.push(line);
                    self.engine.clear_interrupt();
                    crate::interrupt::clear();
                    stopped = Some(msg);
                    break;
                }
            }
            if self.quit {
                break;
            }
        }
        if stopped.is_some() && executed == 0 {
            self.engine.restore_working_state(snapshot);
        }
        if let Some(reason) = &stopped {
            if reason == "interrupted"
                && !streamed
                    .last()
                    .map(|s| s.contains("interrupted"))
                    .unwrap_or(false)
            {
                let line = p.dim("interrupted");
                println!("{}", line);
                let _ = io::stdout().flush();
                streamed.push(line);
            }
            self.engine.clear_interrupt();
            crate::interrupt::clear();
        }
        let summary = p.dim(&format!(
            "replayed {} line(s) from {}{} · session scope (non-persistent; use :save)",
            executed,
            path.display(),
            if stopped.is_some() { " (stopped)" } else { "" }
        ));
        println!("{}", summary);
        let _ = io::stdout().flush();
        streamed.push(summary);
        Ok(streamed)
    }

    fn render_open_witness(&self, n: usize, color: bool) -> Result<Vec<String>> {
        let p = Paint { color };
        let witnesses = self.engine.last_witnesses();
        if n == 0 || n > witnesses.len() {
            return Err(GlasError::msg(format!(
                ":open {}: current card has {} witness(es)",
                n,
                witnesses.len()
            )));
        }
        let sb = &witnesses[n - 1];
        let data = self.engine.data();
        let b = data.bead(sb.bead_id);
        let mut out = vec![format!(
            "{}  {}  {}",
            p.cyan(&format!("#{}", n)),
            p.bold(&b.title),
            p.dim(&format!("[{}]", b.doc_key))
        )];
        let year = b
            .year
            .map(|y| y.to_string())
            .unwrap_or_else(|| "—".to_string());
        out.push(format!(
            "  {} · {} · score {} · year {}",
            p.dim(&b.section),
            p.dim(&b.source_url),
            p.cyan(&format!("{:.2}", sb.score)),
            p.dim(&year)
        ));
        out.push(format!("  {} {}", p.dim("snippet:"), b.snippet));
        out.push(p.dim("  full passage:"));
        let full_text = self.engine.bead_full_text(sb.bead_id)?;
        for l in wrap_text(&full_text, 100) {
            out.push(format!("    {}", l));
        }
        let outs: Vec<String> = data
            .out_links(sb.bead_id)
            .iter()
            .map(|l| format!("{} ({})", data.bead(l.to_id).title, l.kind))
            .collect();
        let ins: Vec<String> = data
            .in_links(sb.bead_id)
            .iter()
            .map(|l| format!("{} ({})", data.bead(l.from_id).title, l.kind))
            .collect();
        out.push(format!(
            "  {} {}",
            p.cyan("→ links:"),
            if outs.is_empty() {
                p.dim("(none)").to_string()
            } else {
                outs.join(", ")
            }
        ));
        out.push(format!(
            "  {} {}",
            p.cyan("← ~links:"),
            if ins.is_empty() {
                p.dim("(none)").to_string()
            } else {
                ins.join(", ")
            }
        ));
        let mut poles = Vec::new();
        for name in self.engine.symbol_names() {
            for pole in self.engine.poles_for(&name) {
                if pole.bead_id == sb.bead_id {
                    poles.push(format!(
                        "{}{} {}",
                        name,
                        if pole.polarity > 0 {
                            p.green("+")
                        } else {
                            p.red("-")
                        },
                        p.dim(&weight_label(pole.weight))
                    ));
                }
            }
        }
        out.push(format!(
            "  {} {}",
            p.cyan("poles:"),
            if poles.is_empty() {
                p.dim("(none)").to_string()
            } else {
                poles.join(", ")
            }
        ));
        Ok(out)
    }

    fn handle_unfold(&self, arg: &str, color: bool) -> Result<Vec<String>> {
        let arg = arg.trim();
        let arg = arg
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .or_else(|| arg.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
            .unwrap_or(arg);
        if arg.is_empty() {
            return Err(GlasError::msg(
                "usage: :unfold <symbol|#witness|title>",
            ));
        }
        let p = Paint { color };
        let witness_idx = if let Some(rest) = arg.strip_prefix('#') {
            rest.parse::<usize>().ok()
        } else {
            arg.parse::<usize>().ok()
        };
        if let Some(n) = witness_idx {
            if n >= 1 && n <= self.engine.last_witnesses().len() {
                return self.render_open_witness(n, color);
            }
        }
        if let Some(sym) = self.engine.symbol(arg) {
            let mut out = vec![format!(
                "{} {}",
                p.cyan("symbol"),
                p.bold(&sym.name)
            )];
            match &sym.source {
                Some(s) if s.starts_with("fn:") => {
                    let rest = &s[3..];
                    out.push(format!("  definition: {}", rest));
                    if matches!(&sym.kind, SymbolKind::Function { live: true, .. }) {
                        out.push(p.dim(
                            "  live: re-evaluated on every use (dynamic 0-arg symbol)",
                        ));
                    }
                }
                Some(s) if s.starts_with("snap:") => {
                    out.push(p.dim("  frozen snapshot: does not change with later pole edits"));
                }
                _ => {}
            }
            let poles = self.engine.poles_for(arg);
            if poles.is_empty() {
                out.push(format!("  {} {}", p.cyan("poles:"), p.dim("(none)")));
            } else {
                out.push(format!("  {} ({})", p.cyan("poles"), poles.len()));
                let data = self.engine.data();
                for pole in poles {
                    if pole.bead_id < data.len() {
                        let b = data.bead(pole.bead_id);
                        let year = b
                            .year
                            .map(|y| format!(" ({})", y))
                            .unwrap_or_default();
                        out.push(format!(
                            "    {} {} {} {}  {}",
                            if pole.polarity > 0 {
                                p.green("+")
                            } else {
                                p.red("-")
                            },
                            p.cyan(&format!("#{}", pole.bead_id)),
                            b.title,
                            p.dim(&year),
                            p.dim(&weight_label(pole.weight))
                        ));
                        let full_text = self.engine.bead_full_text(pole.bead_id)?;
                        if !full_text.is_empty() {
                            out.push(p.dim(&format!(
                                "       \"{}\"",
                                truncate(&full_text, 110)
                            )));
                        }
                    }
                }
            }
            return Ok(out);
        }
        if let Some(lens) = self.engine.lens(arg) {
            let mut out = vec![format!(
                "{} {}",
                p.cyan("lens"),
                p.bold(&lens.name)
            )];
            out.push(format!("  {} {}", p.dim("rubric:"), lens.rubric));
            if let Some(crystal) = self.engine.lens_crystal(arg) {
                out.extend(render_value_lines(
                    &Value::Crystal(crystal),
                    self.engine.data(),
                    self.engine.law,
                    color,
                ));
            }
            return Ok(out);
        }
        if let Some(dk) = self.engine.data().resolve_title(arg) {
            return self.render_doc_unfold(&dk, color);
        }
        Err(GlasError::msg(format!(
            "nothing named '{}' to unfold (not a symbol, lens, witness, or title)",
            arg
        )))
    }

    fn render_doc_unfold(&self, doc_key: &str, color: bool) -> Result<Vec<String>> {
        let p = Paint { color };
        let data = self.engine.data();
        let ids = data.doc_bead_ids(doc_key);
        if ids.is_empty() {
            return Err(GlasError::msg(format!("document '{}' has no beads", doc_key)));
        }
        let first = data.bead(ids[0]);
        let mut out = vec![format!(
            "{}  {}  {}",
            p.bold(&first.title),
            p.dim(&format!("[{}]", doc_key)),
            p.dim(&format!("· {} passage(s)", ids.len()))
        )];
        if let Some(c) = data.centroids.get(doc_key) {
            let _ = c;
        }
        let year = first
            .year
            .map(|y| y.to_string())
            .unwrap_or_else(|| "—".to_string());
        out.push(format!(
            "  {} {} · {} {}",
            p.dim("year"),
            p.cyan(&year),
            p.dim("source:"),
            p.dim(&first.source_url)
        ));
        for (i, id) in ids.iter().take(8).enumerate() {
            let b = data.bead(*id);
            out.push(p.dim(&format!(
                "  ── passage {} / {}  {}",
                i + 1,
                ids.len(),
                b.section
            )));
            let full_text = self.engine.bead_full_text(*id)?;
            for l in wrap_text(&full_text, 100) {
                out.push(format!("    {}", l));
            }
        }
        if ids.len() > 8 {
            out.push(p.dim(&format!("  … {} more passages", ids.len() - 8)));
        }
        let mut outs = Vec::new();
        let mut ins = Vec::new();
        for id in &ids {
            for l in data.out_links(*id) {
                outs.push(format!("{} ({})", data.bead(l.to_id).title, l.kind));
            }
            for l in data.in_links(*id) {
                ins.push(format!("{} ({})", data.bead(l.from_id).title, l.kind));
            }
        }
        outs.sort();
        outs.dedup();
        ins.sort();
        ins.dedup();
        out.push(format!(
            "  {} {}",
            p.cyan("→ links:"),
            if outs.is_empty() {
                p.dim("(none)").to_string()
            } else {
                outs.join(", ")
            }
        ));
        out.push(format!(
            "  {} {}",
            p.cyan("← ~links:"),
            if ins.is_empty() {
                p.dim("(none)").to_string()
            } else {
                ins.join(", ")
            }
        ));
        let mut poles = Vec::new();
        for name in self.engine.symbol_names() {
            for pole in self.engine.poles_for(&name) {
                if ids.contains(&pole.bead_id) {
                    poles.push(format!(
                        "{}{} {}",
                        name,
                        if pole.polarity > 0 {
                            p.green("+")
                        } else {
                            p.red("-")
                        },
                        p.dim(&weight_label(pole.weight))
                    ));
                }
            }
        }
        out.push(format!(
            "  {} {}",
            p.cyan("poles:"),
            if poles.is_empty() {
                p.dim("(none)").to_string()
            } else {
                poles.join(", ")
            }
        ));
        Ok(out)
    }

    fn render_symbols(&self, color: bool) -> Result<Vec<String>> {
        let p = Paint { color };
        let names = self.engine.symbol_names();
        let lens_names = self.engine.lens_names();
        if names.is_empty() && lens_names.is_empty() {
            return Ok(vec![p.dim("no symbols cultivated yet")]);
        }
        let mut out = vec![p.bold(&format!(
            "symbols ({}) · lenses ({})",
            names.len(),
            lens_names.len()
        ))];
        for name in names {
            if self.engine.symbol(&name).is_some() {
                let poles = self.engine.poles_for(&name);
                let pos = poles.iter().filter(|p| p.polarity > 0).count();
                let neg = poles.iter().filter(|p| p.polarity < 0).count();
                out.push(format!(
                    "  {} {}/{}",
                    p.bold(&format!("{:<16}", name)),
                    p.green(&format!("+{}", pos)),
                    p.red(&format!("-{}", neg))
                ));
            }
        }
        for name in lens_names {
            if let Some(lens) = self.engine.lens(&name) {
                out.push(format!(
                    "  {}  {}",
                    p.bold(&format!("{:<16}", name)),
                    truncate(&lens.rubric, 60)
                ));
            }
        }
        Ok(out)
    }

    fn render_tree(&self, color: bool) -> Vec<String> {
        let p = Paint { color };
        let mut out = vec![p.bold("move tree")];
        for node in self.nodes.iter().skip(1) {
            let depth = self.node_depth(node.id);
            let indent = "  ".repeat(depth);
            let mark = if node.id == self.current {
                p.green("*").to_string()
            } else {
                " ".to_string()
            };
            let kind = if node.is_move {
                " ".to_string()
            } else {
                p.dim("·").to_string()
            };
            let mut variant = String::new();
            if let Some(parent_id) = node.parent {
                let parent = &self.nodes[parent_id];
                if let Some(pos) = parent.children.iter().position(|id| *id == node.id) {
                    if pos > 0 {
                        variant.push((b'a' + pos as u8) as char);
                    }
                }
            }
            let mnum = if node.is_move {
                p.cyan(&format!("{:02}>", self.move_number_for_node(node.id)))
            } else {
                "   ".to_string()
            };
            out.push(format!(
                "{}{} {} {} {}{} {}",
                mark,
                kind,
                p.dim(&format!("#{:<3}", node.id)),
                mnum,
                indent,
                variant,
                truncate(&node.line, 68)
            ));
        }
        out
    }
}

pub const CLEAR_SCREEN: &str = "\x1b[2J\x1b[3J\x1b[H";

fn repl_color_for(
    no_color: bool,
    term: Option<&str>,
    glas_color: Option<&str>,
    is_tty: bool,
) -> bool {
    if no_color {
        return false;
    }
    match glas_color {
        Some("always") | Some("on") | Some("1") | Some("true") => true,
        Some("never") | Some("off") | Some("0") | Some("false") => false,
        _ => {
            if term
                .map(|t| t.eq_ignore_ascii_case("dumb"))
                .unwrap_or(false)
            {
                false
            } else {
                is_tty
            }
        }
    }
}

fn repl_color_auto() -> bool {
    repl_color_for(
        env::var_os("NO_COLOR").is_some(),
        env::var("TERM").ok().as_deref(),
        env::var("GLAS_COLOR").ok().as_deref(),
        io::stdout().is_terminal(),
    )
}

pub fn run_repl(mut engine: Engine) -> Result<()> {
    crate::interrupt::install();
    engine.set_interrupt_flag(crate::interrupt::global_flag());
    let mut session = Session::new(engine);
    let completion_names = Arc::new(Mutex::new(session.engine.completion_names()));
    let mut rl: Editor<GlasHelper, DefaultHistory> =
        Editor::with_config(Config::builder().completion_type(CompletionType::List).build())
            .map_err(|e| GlasError::msg(format!("failed to start line editor: {}", e)))?;
    let mut color = repl_color_auto();
    rl.set_helper(Some(GlasHelper {
        names: completion_names.clone(),
        color,
    }));
    let banner = Paint { color };
    println!(
        "{} — {} cartridge: {} bead(s) · {}",
        banner.bold("glas"),
        banner.bold("Glasperlenspiel"),
        banner.cyan(&session.engine.data().len().to_string()),
        banner.dim(":help for moves")
    );
    let mut pending = String::new();
    loop {
        if let Ok(mut slot) = completion_names.lock() {
            *slot = session.engine.completion_names();
        }
        let prompt = if pending.is_empty() {
            session.prompt()
        } else {
            "..> ".to_string()
        };
        match rl.readline(&prompt) {
            Ok(line) => {
                if !pending.is_empty()
                    && (session.engine.is_interrupted() || crate::interrupt::is_interrupted())
                {
                    pending.clear();
                    session.engine.clear_interrupt();
                    crate::interrupt::clear();
                    println!("cancelled");
                    continue;
                }
                if pending.is_empty() {
                    pending.push_str(&line);
                } else {
                    pending.push('\n');
                    pending.push_str(&line);
                }
                let bal = brace_balance_delta(&pending);
                if bal < 0 {
                    let ep = Paint { color };
                    println!("{} unbalanced closing brace", ep.red("!"));
                    pending.clear();
                    session.engine.clear_interrupt();
                    crate::interrupt::clear();
                    continue;
                }
                if bal > 0 {
                    // Continue reading the multi-line `{ ... }` block.
                    continue;
                }
                let complete = std::mem::take(&mut pending);
                if !complete.trim().is_empty() {
                    let _ = rl.add_history_entry(complete.as_str());
                }
                session.engine.clear_interrupt();
                crate::interrupt::clear();
                let trimmed = complete.trim();
                if trimmed == ":color" || trimmed.starts_with(":color ") {
                    let arg = trimmed.strip_prefix(":color").unwrap_or("").trim();
                    let new_color = match arg.to_ascii_lowercase().as_str() {
                        "" => {
                            let cp = Paint { color };
                            println!(
                                "{} {}",
                                cp.cyan("color:"),
                                cp.bold(if color { "on" } else { "off" })
                            );
                            continue;
                        }
                        "auto" => repl_color_auto(),
                        "on" | "always" | "true" | "1" => true,
                        "off" | "never" | "false" | "0" => false,
                        _ => {
                            let cp = Paint { color };
                            println!("{} usage: :color [auto|on|off]", cp.red("!"));
                            continue;
                        }
                    };
                    color = new_color;
                    rl.set_helper(Some(GlasHelper {
                        names: completion_names.clone(),
                        color,
                    }));
                    let cp = Paint { color };
                    println!(
                        "{} {}",
                        cp.cyan("color →"),
                        cp.bold(if color { "on" } else { "off" })
                    );
                    continue;
                }
                let is_load = trimmed == ":load" || trimmed.starts_with(":load ");
                let started = Instant::now();
                match session.handle_line(&complete, color) {
                    Ok(lines) => {
                        if !is_load {
                            for l in lines {
                                if l == CLEAR_SCREEN {
                                    print!("{}", l);
                                    let _ = io::stdout().flush();
                                } else {
                                    println!("{}", l);
                                }
                            }
                        }
                        let elapsed = started.elapsed();
                        if elapsed >= Duration::from_millis(250) {
                            let tp = Paint { color };
                            println!(
                                "{}",
                                tp.dim(&format!(
                                    "  took {}",
                                    crate::engine::format_elapsed_short(elapsed)
                                ))
                            );
                        }
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        let ep = Paint { color };
                        if msg == "interrupted" {
                            println!("{}", ep.dim("interrupted"));
                        } else {
                            println!("{} {}", ep.red("!"), msg);
                        }
                        session.engine.clear_interrupt();
                        crate::interrupt::clear();
                    }
                }
                if let Ok(mut slot) = completion_names.lock() {
                    *slot = session.engine.completion_names();
                }
                if session.quit {
                    break;
                }
            }
            Err(ReadlineError::Interrupted) => {
                session.engine.clear_interrupt();
                crate::interrupt::clear();
                if !pending.is_empty() {
                    pending.clear();
                    println!("cancelled");
                }
                continue;
            }
            Err(ReadlineError::Eof) => break,
            Err(e) => {
                let ep = Paint { color };
                println!("{} input error: {}", ep.red("!"), e);
                break;
            }
        }
    }
    Ok(())
}

pub fn run_play(file: &Path, engine: Engine, color: bool) -> Result<()> {
    let text = fs::read_to_string(file).map_err(|e| {
        GlasError::msg(format!("failed to read {}: {}", file.display(), e))
    })?;
    let mut engine = engine;
    engine.begin_replay_scope()?;
    let mut session = Session::new(engine);
    let statements = collect_script_statements(&text);
    for (start_line, stmt) in statements {
        let trimmed = stmt.trim();
        match session.handle_line(&stmt, color) {
            Ok(lines) => {
                if trimmed.starts_with(':') || !lines.is_empty() {
                    if trimmed.starts_with(':') {
                        println!("{}> {}", format!("{:02}", start_line), trimmed);
                    }
                    for l in lines {
                        if l == CLEAR_SCREEN {
                            print!("{}", l);
                            let _ = io::stdout().flush();
                        } else {
                            println!("{}", l);
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!("{}:{}: {}", file.display(), start_line, e);
                return Err(e);
            }
        }
        if session.quit {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod color_tests {
    use super::*;

    fn strip_ansi(s: &str) -> String {
        let mut out = String::new();
        let mut chars = s.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\x1b' {
                if chars.peek() == Some(&'[') {
                    chars.next();
                    while let Some(ch) = chars.next() {
                        if ch.is_ascii_alphabetic() {
                            break;
                        }
                    }
                }
            } else {
                out.push(c);
            }
        }
        out
    }

    #[test]
    fn color_auto_respects_no_color_dumb_term_and_override() {
        assert!(repl_color_for(false, Some("xterm-256color"), None, true));
        assert!(!repl_color_for(false, Some("xterm-256color"), None, false));
        assert!(!repl_color_for(true, Some("xterm-256color"), None, true));
        assert!(!repl_color_for(false, Some("dumb"), None, true));
        assert!(repl_color_for(false, Some("dumb"), Some("always"), true));
        assert!(!repl_color_for(false, Some("xterm"), Some("never"), true));
    }

    #[test]
    fn paint_respects_color_flag() {
        let plain = Paint { color: false };
        assert_eq!(plain.green("●"), "●");
        assert_eq!(plain.red("∅"), "∅");
        assert_eq!(plain.yellow("◇"), "◇");
        assert_eq!(plain.cyan("#1"), "#1");
        assert_eq!(plain.bold("x"), "x");
        assert_eq!(plain.dim("x"), "x");

        let colored = Paint { color: true };
        assert!(colored.green("●").contains("\x1b[2;32m●\x1b[0m"));
        assert!(colored.red("∅").contains("\x1b[2;31m∅\x1b[0m"));
        assert!(colored.yellow("◇").contains("\x1b[2;33m◇\x1b[0m"));
        assert!(colored.cyan("#1").contains("\x1b[2;36m#1\x1b[0m"));
    }

    #[test]
    fn input_highlighter_distinguishes_doc_and_text_literals() {
        let line = r#"let x = @"Solaris" + "Solaris"  # keep"#;
        let colored = highlight_input_line(line);
        assert!(colored.contains("\x1b[2;36m@\"Solaris\"\x1b[0m"));
        assert!(colored.contains("\x1b[2;33m\"Solaris\"\x1b[0m"));
        assert!(colored.contains("\x1b[2m# keep\x1b[0m"));
        assert_eq!(strip_ansi(&colored), line);
    }

    #[test]
    fn input_highlighter_preserves_operators_and_ignores_strings() {
        let line = r#"TempleOS >> ?link"#;
        let colored = highlight_input_line(line);
        assert!(colored.contains("\x1b[1;36m>>\x1b[0m"));
        assert!(!highlight_input_line("\"quoted >> text\"").contains("\x1b[1;36m>>\x1b[0m"));
        assert_eq!(strip_ansi(&highlight_input_line("A >> B")), "A >> B");
    }
}
