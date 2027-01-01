use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use reqwest::blocking::Client;
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::json;

use crate::prepare::OPENROUTER_CHAT_ENDPOINT;
use crate::{GlasError, Result};

pub const DEFAULT_EXPLAIN_MODEL: &str = "google/gemini-2.5-flash";
pub const EXPLAIN_MAX_DOC_CHARS: usize = 12_000;

/// Plain-prose explanation instructions. Keep this strict: the reader is
/// asking for understanding, not a summary deck or a list of takeaways.
pub const EXPLAIN_SYSTEM_PROMPT: &str = "\
Explain what the supplied text is actually saying in plain, direct, natural prose.

- Compress away verbosity, filler, and academic padding, but preserve concrete mechanisms, names, distinctions, examples, and important details.
- NEVER use bullet points, numbered lists, headings, bold lead-ins, or markdown formatting.
- NEVER use meta-framing or throat-clearing such as \"This text discusses...\", \"In this passage the author argues...\", \"Summary:\", or \"Key points:\". Start directly with the substance.
- NEVER invent external connections, analogies, comparisons, or interpretations that are not in the text. Explain only what the text itself says or directly implies.
- Do not impose an artificial one-paragraph length limit; use as many short natural paragraphs as the ideas actually need.
";

pub fn system_prompt(language: Option<&str>) -> String {
    let mut prompt = EXPLAIN_SYSTEM_PROMPT.to_string();
    match language.and_then(|l| {
        let t = l.trim();
        if t.is_empty() { None } else { Some(t) }
    }) {
        Some(lang) => {
            prompt.push_str(&format!(
                "\nWrite the explanation in the language identified by the code `{}`.\n",
                lang
            ));
        }
        None => {
            prompt.push_str("\nWrite the explanation in the same language as the source text.\n");
        }
    }
    prompt
}

pub fn user_prompt(title: &str, text: &str) -> String {
    if title.trim().is_empty() {
        format!("Text:\n\n{}", text.trim())
    } else {
        format!("Title: {}\n\nText:\n\n{}", title.trim(), text.trim())
    }
}

pub fn limit_explanation_text(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max_chars).collect();
    out.push_str("\n\n[text truncated]");
    out
}

pub fn content_hash(text: &str) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in text.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{:016x}", hash)
}

fn env_nonempty(name: &str) -> Option<String> {
    env::var(name).ok().and_then(|v| {
        let t = v.trim().to_string();
        if t.is_empty() { None } else { Some(t) }
    })
}

pub fn explain_model() -> String {
    env_nonempty("GLAS_EXPLAIN_MODEL")
        .or_else(|| {
            crate::config::GlasConfig::load()
                .unwrap_or_default()
                .openrouter_explain_model()
        })
        .unwrap_or_else(|| DEFAULT_EXPLAIN_MODEL.to_string())
}

pub fn explain_language() -> Option<String> {
    env_nonempty("GLAS_EXPLAIN_LANG").or_else(|| {
        crate::config::GlasConfig::load()
            .unwrap_or_default()
            .explain_language()
    })
}

pub trait ExplainClient: Send + Sync {
    fn model(&self) -> String;
    fn explain(&self, system: &str, user: &str) -> Result<String>;
}

pub struct OpenRouterExplainClient {
    client: Client,
    api_key: String,
    model: String,
}

impl OpenRouterExplainClient {
    pub fn from_env() -> Result<Self> {
        Self::from_env_with(explain_model())
    }

    pub fn from_env_with(model: String) -> Result<Self> {
        let api_key = crate::config::openrouter_api_key().ok_or_else(|| {
            GlasError::msg(
                "OPENROUTER_API_KEY is required for explanations (set OPENROUTER_API_KEY or config)",
            )
        })?;
        let client = Client::builder()
            .user_agent("glas/0.1 (Glasperlenspiel explanation view)")
            .build()?;
        Ok(Self {
            client,
            api_key,
            model,
        })
    }
}

impl ExplainClient for OpenRouterExplainClient {
    fn model(&self) -> String {
        self.model.clone()
    }

    fn explain(&self, system: &str, user: &str) -> Result<String> {
        let request = json!({
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": user }
            ]
        });
        let resp = self
            .client
            .post(OPENROUTER_CHAT_ENDPOINT)
            .bearer_auth(&self.api_key)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .json(&request)
            .send()?;
        let status = resp.status();
        let text = resp.text()?;
        if !status.is_success() {
            return Err(GlasError::msg(format!(
                "OpenRouter explanation failed ({}): {}",
                status,
                truncate_chars(&text, 300)
            )));
        }
        let body: serde_json::Value = serde_json::from_str(&text)?;
        let content = body
            .pointer("/choices/0/message/content")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                GlasError::msg(
                    "OpenRouter explanation response missing choices[0].message.content",
                )
            })?;
        Ok(content.trim().to_string())
    }
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max).collect();
        out.push('…');
        out
    }
}

pub fn cache_path(cartridge_dir: &Path) -> PathBuf {
    cartridge_dir.join("explanations_cache.sqlite")
}

fn open_cache(cartridge_dir: &Path) -> Result<Connection> {
    fs::create_dir_all(cartridge_dir)?;
    let conn = Connection::open(cache_path(cartridge_dir))?;
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS explanations (
            scope_key TEXT NOT NULL,
            model TEXT NOT NULL,
            lang TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            explanation TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            PRIMARY KEY (scope_key, model, lang, content_hash)
        );",
    )?;
    Ok(conn)
}

pub fn cache_get(
    cartridge_dir: &Path,
    scope_key: &str,
    model: &str,
    lang: &str,
    content_hash: &str,
) -> Result<Option<String>> {
    let conn = open_cache(cartridge_dir)?;
    let found: Option<String> = conn
        .query_row(
            "SELECT explanation FROM explanations
             WHERE scope_key = ?1 AND model = ?2 AND lang = ?3 AND content_hash = ?4",
            params![scope_key, model, lang, content_hash],
            |row| row.get(0),
        )
        .optional()?;
    Ok(found)
}

pub fn cache_put(
    cartridge_dir: &Path,
    scope_key: &str,
    model: &str,
    lang: &str,
    content_hash: &str,
    explanation: &str,
) -> Result<()> {
    let conn = open_cache(cartridge_dir)?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    conn.execute(
        "INSERT OR REPLACE INTO explanations
         (scope_key, model, lang, content_hash, explanation, created_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        params![scope_key, model, lang, content_hash, explanation, now],
    )?;
    Ok(())
}
