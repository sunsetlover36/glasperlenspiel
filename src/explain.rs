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

/// Plain-prose compression instructions. The reader asks for compression,
/// not a 1:1 paraphrase or a summary deck.
pub const EXPLAIN_SYSTEM_PROMPT: &str = "\
Compress the supplied text into plain, direct, natural prose that explains what it is actually saying.

- Compress the document to roughly 15-25% of its original length (a genuine 4-5x reduction in words). Never write a sentence-by-sentence paraphrase.
- Keep only the load-bearing thesis, the core mechanism or argument, and non-obvious distinctions. Ruthlessly cut background, repetition, rhetorical setup, anecdotes, and secondary examples.
- NEVER use bullet points, numbered lists, headings, bold lead-ins, or markdown formatting.
- NEVER use meta-framing or throat-clearing such as \"This text discusses...\", \"In summary...\", \"The author argues...\", \"Summary:\", or \"Key points:\". Start directly with the substance.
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

/// Version tag derived from the active prompt. Stored inside explanation
/// cache keys so prompt changes automatically bypass stale paraphrases.
pub fn prompt_version() -> String {
    format!("compress-v2-{}", content_hash(EXPLAIN_SYSTEM_PROMPT))
}

/// Content hash used by the explanation cache. Includes the prompt version so
/// old cached explanations (for a previous prompt) are never reused.
pub fn cache_content_hash(text: &str) -> String {
    let mut material = String::with_capacity(prompt_version().len() + 1 + text.len());
    material.push_str(&prompt_version());
    material.push('\n');
    material.push_str(text);
    content_hash(&material)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explanation_prompt_enforces_real_compression_and_prose_rules() {
        let prompt = system_prompt(None);
        assert!(prompt.contains("15-25%"));
        assert!(prompt.contains("4-5x reduction"));
        assert!(prompt.contains("sentence-by-sentence paraphrase"));
        assert!(prompt.contains("load-bearing thesis"));
        assert!(prompt.contains("core mechanism or argument"));
        assert!(prompt.contains("background, repetition, rhetorical setup, anecdotes"));
        assert!(prompt.contains("NEVER use bullet points"));
        assert!(prompt.contains("numbered lists"));
        assert!(prompt.contains("NEVER use meta-framing"));
        assert!(prompt.contains("In summary..."));
        assert!(prompt.contains("The author argues..."));
        assert!(prompt.contains("NEVER invent external connections"));
        assert!(prompt.contains("same language as the source text"));
        let ru = system_prompt(Some("ru"));
        assert!(ru.contains("`ru`"));
    }

    #[test]
    fn prompt_version_is_in_cache_key_and_invalidates_old_raw_hashes() {
        let tmp = tempfile::tempdir().unwrap();
        let text = "some document text";
        let old_hash = content_hash(text);
        let new_hash = cache_content_hash(text);
        assert_ne!(old_hash, new_hash);
        assert!(prompt_version().contains(&content_hash(EXPLAIN_SYSTEM_PROMPT)));
        cache_put(
            tmp.path(),
            "doc:sample",
            "model-x",
            "auto",
            &old_hash,
            "old 1:1 paraphrase",
        )
        .unwrap();
        assert!(cache_get(
            tmp.path(),
            "doc:sample",
            "model-x",
            "auto",
            &new_hash,
        )
        .unwrap()
        .is_none());
        cache_put(
            tmp.path(),
            "doc:sample",
            "model-x",
            "auto",
            &new_hash,
            "new compressed explanation",
        )
        .unwrap();
        assert_eq!(
            cache_get(
                tmp.path(),
                "doc:sample",
                "model-x",
                "auto",
                &new_hash,
            )
            .unwrap()
            .as_deref(),
            Some("new compressed explanation")
        );
    }
}
