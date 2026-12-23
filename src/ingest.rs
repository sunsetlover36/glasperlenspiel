use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rusqlite::types::Value as SqlValue;
use rusqlite::{params, Connection};
use serde_json::{json, Value};

use crate::algebra::{normalize, dot};
use crate::cartridge::{rebuild_cartridge_preserving, Cartridge, NewBead, NewLink};
use crate::{GlasError, Result};

const SEED_ARTICLES: &[&str] = &[
    "Francis Bacon",
    "New Atlantis",
    "Salomon's House",
    "Hermann Hesse",
    "The Glass Bead Game",
    "Castalia",
    "Journey to the East",
    "Douglas Engelbart",
    "Augmenting Human Intellect",
    "Mother of All Demos",
    "The WELL",
    "Howard Rheingold",
    "Ted Nelson",
    "Project Xanadu",
    "Memex",
    "Vannevar Bush",
    "Gottfried Wilhelm Leibniz",
    "Characteristica universalis",
    "Ramon Llull",
    "Aby Warburg",
    "Mnemosyne Atlas",
    "Niklas Luhmann",
    "Zettelkasten",
    "TempleOS",
    "Terry A. Davis",
    "Stanisław Lem",
    "Solaris (novel)",
    "Solaris (1972 film)",
    "Andrei Tarkovsky",
    "Interstellar (film)",
    "Alfred North Whitehead",
    "Kenneth E. Iverson",
    "APL (programming language)",
    "Marshall McLuhan",
    "George Kelly (psychologist)",
    "Personal construct theory",
    "Michael Polanyi",
    "Tacit knowledge",
    "Christopher Alexander",
    "Jorge Luis Borges",
    "The Library of Babel",
    "Umberto Eco",
    "Foucault's Pendulum",
    "Hermeticism",
    "Rosicrucianism",
    "Freemasonry",
    "Christian monasticism",
    "Scriptorium",
    "Stylite",
    "Pythagoreanism",
    "Platonic Academy",
    "Bauhaus",
    "Nicolas Bourbaki",
    "Homebrew Computer Club",
    "Smalltalk",
    "Oberon (operating system)",
    "Plan 9 from Bell Labs",
    "HyperCard",
    "Cybernetics",
    "Gordon Pask",
    "Norbert Wiener",
    "Cellular automaton",
    "Tuple space",
    "Samizdat",
    "Duende",
    "Flâneur",
    "Chess",
    "Johann Sebastian Bach",
    "The Art of Fugue",
];

pub const OPENROUTER_EMBED_URL: &str = "https://openrouter.ai/api/v1/embeddings";
pub const OPENAI_EMBED_URL: &str = "https://api.openai.com/v1/embeddings";
pub const OPENROUTER_DEFAULT_EMBED_MODEL: &str = "openai/text-embedding-3-large";
pub const OPENAI_DEFAULT_EMBED_MODEL: &str = "text-embedding-3-large";
pub const LOCAL_DIM: usize = 512;

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn fnv_hex(s: &str) -> String {
    format!("{:016x}", fnv1a(s.as_bytes()))
}

/// Stable document key for a personal note bead created by `a += "text: ..."`.
pub fn note_doc_key(text: &str) -> String {
    format!("note:{}", fnv_hex(text))
}

/// Short title used for a personal note bead.
pub fn note_title(text: &str) -> String {
    truncate_chars(text, 64)
}

pub fn slug(s: &str) -> String {
    let mut out = String::new();
    let mut last_us = false;
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            last_us = false;
        } else if !last_us && !out.is_empty() {
            out.push('_');
            last_us = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() {
        "untitled".to_string()
    } else {
        out
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let collapsed: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max_chars {
        collapsed
    } else {
        let mut out: String = collapsed.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

pub(crate) fn extract_year(text: &str) -> Option<i32> {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i + 4 <= bytes.len() {
        if bytes[i].is_ascii_digit() {
            // Only consider tokens bounded by non-digits.
            let left_ok = i == 0 || !bytes[i - 1].is_ascii_digit();
            if left_ok {
                let mut j = i;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j - i == 4 {
                    if let Ok(s) = std::str::from_utf8(&bytes[i..j]) {
                        if let Ok(y) = s.parse::<i32>() {
                            if (1000..=2030).contains(&y) {
                                return Some(y);
                            }
                        }
                    }
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
    None
}

fn parse_wikilinks(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("[[") {
        let after = &rest[start + 2..];
        if let Some(end) = after.find("]]") {
            let target = &after[..end];
            let target = target.split('|').next().unwrap_or(target).trim();
            if !target.is_empty() {
                out.push(target.to_string());
            }
            rest = &after[end + 2..];
        } else {
            break;
        }
    }
    out
}

fn is_noisy_wiki_section(title: &str) -> bool {
    let t = title
        .trim()
        .trim_matches('=')
        .trim()
        .to_lowercase();
    matches!(
        t.as_str(),
        "see also"
            | "references"
            | "notes"
            | "citations"
            | "bibliography"
            | "further reading"
            | "external links"
            | "sources"
            | "footnotes"
            | "works cited"
            | "publications"
    )
}

/// Split markdown/wiki text into sectioned chunks of roughly 150–320 words.
/// Wikipedia footer/bibliography sections are stripped before chunking so
/// citation lists never become semantic beads.
pub fn chunk_text(text: &str) -> Vec<(String, String)> {
    let mut chunks: Vec<(String, String)> = Vec::new();
    let mut section = String::new();
    let mut paragraphs: Vec<(String, String)> = Vec::new();
    let mut current_lines: Vec<String> = Vec::new();
    let mut skip_section = false;

    let flush_para = |lines: &mut Vec<String>, para_list: &mut Vec<(String, String)>, sec: &str| {
        if !lines.is_empty() {
            para_list.push((sec.to_string(), lines.join(" ")));
            lines.clear();
        }
    };

    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("==") {
            if !skip_section {
                flush_para(&mut current_lines, &mut paragraphs, &section);
            } else {
                current_lines.clear();
            }
            let clean = rest.trim_matches('=').trim();
            if !clean.is_empty() {
                section = clean.to_string();
                skip_section = is_noisy_wiki_section(clean);
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("# ") {
            if !skip_section {
                flush_para(&mut current_lines, &mut paragraphs, &section);
            } else {
                current_lines.clear();
            }
            section = rest.trim().to_string();
            skip_section = is_noisy_wiki_section(&section);
            continue;
        }
        if trimmed.is_empty() {
            if !skip_section {
                flush_para(&mut current_lines, &mut paragraphs, &section);
            } else {
                current_lines.clear();
            }
        } else if !skip_section {
            current_lines.push(trimmed.to_string());
        }
    }
    if !skip_section {
        flush_para(&mut current_lines, &mut paragraphs, &section);
    }

    let mut cur_words: Vec<String> = Vec::new();
    let mut cur_section = String::new();
    let push_chunk = |words: &mut Vec<String>, sec: &str, out: &mut Vec<(String, String)>| {
        if !words.is_empty() {
            out.push((sec.to_string(), words.join(" ")));
            words.clear();
        }
    };
    for (sec, para) in paragraphs {
        let words: Vec<String> = para.split_whitespace().map(|w| w.to_string()).collect();
        if words.is_empty() {
            continue;
        }
        if cur_words.is_empty() {
            cur_section = sec.clone();
        }
        if cur_words.len() >= 150 && cur_words.len() + words.len() > 320 {
            push_chunk(&mut cur_words, &cur_section, &mut chunks);
            cur_section = sec.clone();
        }
        if words.len() > 320 {
            push_chunk(&mut cur_words, &cur_section, &mut chunks);
            let mut idx = 0usize;
            while idx < words.len() {
                let take = 320.min(words.len() - idx);
                let part: Vec<String> = words[idx..idx + take].to_vec();
                if take < 40 && !chunks.is_empty() {
                    // Fold a tiny remainder into the previous chunk.
                    if let Some(last) = chunks.last_mut() {
                        last.1.push(' ');
                        last.1.push_str(&part.join(" "));
                        break;
                    }
                }
                chunks.push((sec.clone(), part.join(" ")));
                idx += take;
            }
        } else {
            if cur_words.len() + words.len() > 320 && !cur_words.is_empty() {
                push_chunk(&mut cur_words, &cur_section, &mut chunks);
                cur_section = sec.clone();
            }
            cur_words.extend(words);
        }
    }
    push_chunk(&mut cur_words, &cur_section, &mut chunks);
    chunks
}

pub fn hash_embed_dim(text: &str, dim: usize) -> Vec<f32> {
    if dim == 0 {
        return Vec::new();
    }
    let mut v = vec![0.0f32; dim];
    let tokens: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(|t| t.to_lowercase())
        .collect();
    for (i, tok) in tokens.iter().enumerate() {
        let h = fnv1a(tok.as_bytes());
        let idx = (h as usize) % dim;
        let sign = if (h >> 32) & 1 == 0 { 1.0 } else { -1.0 };
        v[idx] += sign;
        if i + 1 < tokens.len() {
            let bigram = format!("{}_{}", tok, tokens[i + 1]);
            let h2 = fnv1a(bigram.as_bytes());
            let idx2 = (h2 as usize) % dim;
            let sign2 = if (h2 >> 32) & 1 == 0 { 1.0 } else { -1.0 };
            v[idx2] += 0.5 * sign2;
        }
    }
    normalize(&v)
}

pub fn hash_embed(text: &str) -> Vec<f32> {
    hash_embed_dim(text, LOCAL_DIM)
}

// ----------------------------------------------------------------------
// Resumable batched embeddings: OpenRouter first, OpenAI fallback
// ----------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbeddingProviderKind {
    OpenRouter,
    OpenAI,
}

impl EmbeddingProviderKind {
    pub fn label(self) -> &'static str {
        match self {
            EmbeddingProviderKind::OpenRouter => "openrouter",
            EmbeddingProviderKind::OpenAI => "openai",
        }
    }
}

#[derive(Clone, Debug)]
pub struct EmbeddingConfig {
    pub provider: EmbeddingProviderKind,
    pub endpoint: &'static str,
    pub model: String,
    pub api_key: String,
}

/// Resolve the embedding provider from explicit env-style values.
/// OpenRouter wins when both are present.
pub fn embedding_config_from(
    openrouter_key: Option<String>,
    openai_key: Option<String>,
    openrouter_model: Option<String>,
) -> Option<EmbeddingConfig> {
    let nonempty = |v: Option<String>| v.filter(|s| !s.trim().is_empty());
    if let Some(api_key) = nonempty(openrouter_key) {
        let model = nonempty(openrouter_model)
            .unwrap_or_else(|| OPENROUTER_DEFAULT_EMBED_MODEL.to_string());
        return Some(EmbeddingConfig {
            provider: EmbeddingProviderKind::OpenRouter,
            endpoint: OPENROUTER_EMBED_URL,
            model,
            api_key,
        });
    }
    if let Some(api_key) = nonempty(openai_key) {
        return Some(EmbeddingConfig {
            provider: EmbeddingProviderKind::OpenAI,
            endpoint: OPENAI_EMBED_URL,
            model: OPENAI_DEFAULT_EMBED_MODEL.to_string(),
            api_key,
        });
    }
    None
}

pub fn embedding_config_from_env() -> Option<EmbeddingConfig> {
    embedding_config_from(
        crate::config::openrouter_api_key(),
        crate::config::openai_api_key(),
        crate::config::openrouter_embedding_model(),
    )
}

fn encode_f32_blob(vec: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 4);
    for x in vec {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn decode_f32_blob(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % 4 != 0 {
        return Err(GlasError::msg(format!(
            "embedding cache blob has {} bytes (not a multiple of 4)",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn decode_legacy_json_vector(text: &str) -> Result<Vec<f32>> {
    let vals: Vec<f64> = serde_json::from_str(text).map_err(|e| {
        GlasError::msg(format!("invalid legacy embedding cache JSON vector: {}", e))
    })?;
    Ok(vals.into_iter().map(|v| v as f32).collect())
}

fn decode_cache_vector(value: SqlValue, expected_dim: usize) -> Result<Vec<f32>> {
    let vec = match value {
        SqlValue::Blob(bytes) => decode_f32_blob(&bytes)?,
        SqlValue::Text(text) => decode_legacy_json_vector(&text)?,
        other => {
            return Err(GlasError::msg(format!(
                "embedding cache vector has unsupported SQLite type {:?}",
                other
            )))
        }
    };
    if expected_dim > 0 && vec.len() != expected_dim {
        return Err(GlasError::msg(format!(
            "embedding cache vector dimension {} does not match expected {}",
            vec.len(),
            expected_dim
        )));
    }
    Ok(vec)
}

fn migrate_vector_table(tx: &rusqlite::Transaction<'_>, table: &str) -> Result<usize> {
    let mut updates: Vec<(i64, i64, Vec<u8>)> = Vec::new();
    {
        let sql = format!(
            "SELECT rowid, dim, vector FROM {table}"
        );
        let mut stmt = tx.prepare(&sql)?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, Option<i64>>(1)?.unwrap_or(0),
                r.get::<_, SqlValue>(2)?,
            ))
        })?;
        for row in rows {
            let (rowid, dim, value) = row?;
            let expected = if dim > 0 { dim as usize } else { 0 };
            match value {
                SqlValue::Blob(bytes) => {
                    let vec = decode_f32_blob(&bytes)?;
                    let actual = vec.len();
                    if expected > 0 && actual != expected {
                        return Err(GlasError::msg(format!(
                            "{} row {} blob dimension {} mismatches dim {}",
                            table, rowid, actual, expected
                        )));
                    }
                    if dim <= 0 {
                        updates.push((rowid, actual as i64, bytes));
                    }
                }
                SqlValue::Text(text) => {
                    let vec = decode_legacy_json_vector(&text)?;
                    let actual = vec.len();
                    if expected > 0 && actual != expected {
                        return Err(GlasError::msg(format!(
                            "{} row {} legacy vector dimension {} mismatches dim {}",
                            table, rowid, actual, expected
                        )));
                    }
                    updates.push((rowid, actual as i64, encode_f32_blob(&vec)));
                }
                other => {
                    return Err(GlasError::msg(format!(
                        "{} row {} has unsupported vector SQLite type {:?}",
                        table, rowid, other
                    )))
                }
            }
        }
    }
    let changed = updates.len();
    let sql = format!(
        "UPDATE {table} SET vector=?1, dim=?2 WHERE rowid=?3"
    );
    for (rowid, dim, bytes) in updates {
        tx.execute(&sql, params![bytes, dim, rowid])?;
    }
    Ok(changed)
}

struct EmbedCache {
    conn: Connection,
}

impl EmbedCache {
    fn open(path: &Path) -> Result<Self> {
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS embeddings(
                key TEXT PRIMARY KEY,
                dim INTEGER,
                vector TEXT
            );
            CREATE TABLE IF NOT EXISTS literal_embeddings(
                model TEXT NOT NULL,
                dim INTEGER NOT NULL,
                text_hash TEXT NOT NULL,
                text TEXT NOT NULL,
                vector TEXT NOT NULL,
                PRIMARY KEY(model, dim, text_hash)
            );",
        )?;
        let changed = {
            let tx = conn.unchecked_transaction()?;
            let a = migrate_vector_table(&tx, "embeddings")?;
            let b = migrate_vector_table(&tx, "literal_embeddings")?;
            tx.commit()?;
            a + b
        };
        if changed > 0 {
            conn.execute_batch("VACUUM;")?;
        }
        Ok(EmbedCache { conn })
    }

    fn get(&self, key: &str) -> Result<Option<Vec<f32>>> {
        let mut stmt = self.conn.prepare("SELECT dim, vector FROM embeddings WHERE key=?1")?;
        let mut rows = stmt.query(params![key])?;
        if let Some(row) = rows.next()? {
            let dim = row.get::<_, Option<i64>>(0)?.unwrap_or(0).max(0) as usize;
            let value: SqlValue = row.get(1)?;
            Ok(Some(decode_cache_vector(value, dim)?))
        } else {
            Ok(None)
        }
    }

    fn put(&self, key: &str, vec: &[f32]) -> Result<()> {
        let blob = encode_f32_blob(vec);
        self.conn.execute(
            "INSERT INTO embeddings(key, dim, vector) VALUES (?1, ?2, ?3)
             ON CONFLICT(key) DO UPDATE SET dim=excluded.dim, vector=excluded.vector",
            params![key, vec.len() as i64, blob],
        )?;
        Ok(())
    }

    fn get_literal(&self, model: &str, dim: usize, text_hash: &str) -> Result<Option<Vec<f32>>> {
        let mut stmt = self.conn.prepare(
            "SELECT vector FROM literal_embeddings WHERE model=?1 AND dim=?2 AND text_hash=?3",
        )?;
        let mut rows = stmt.query(params![model, dim as i64, text_hash])?;
        if let Some(row) = rows.next()? {
            let value: SqlValue = row.get(0)?;
            return Ok(Some(decode_cache_vector(value, dim)?));
        }
        Ok(None)
    }

    /// Offline fallback when no provider/model env is configured: reuse a
    /// cached literal embedding for the same dim+text, preferring the
    /// cartridge's model and otherwise the lexicographically first model.
    fn get_literal_any_model(
        &self,
        dim: usize,
        text_hash: &str,
        preferred_model: &str,
    ) -> Result<Option<(String, Vec<f32>)>> {
        let mut stmt = self.conn.prepare(
            "SELECT model, vector FROM literal_embeddings
             WHERE dim=?1 AND text_hash=?2
             ORDER BY CASE WHEN model=?3 THEN 0 ELSE 1 END, model ASC",
        )?;
        let mut rows = stmt.query(params![dim as i64, text_hash, preferred_model])?;
        while let Some(row) = rows.next()? {
            let model: String = row.get(0)?;
            let value: SqlValue = row.get(1)?;
            let vals = decode_cache_vector(value, dim)?;
            if vals.len() == dim {
                return Ok(Some((model, vals)));
            }
        }
        Ok(None)
    }

    fn put_literal(
        &self,
        model: &str,
        dim: usize,
        text: &str,
        text_hash: &str,
        vec: &[f32],
    ) -> Result<()> {
        let vector_blob = encode_f32_blob(vec);
        self.conn.execute(
            "INSERT INTO literal_embeddings(model, dim, text_hash, text, vector)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(model, dim, text_hash) DO UPDATE SET
                text=excluded.text, vector=excluded.vector",
            params![model, dim as i64, text_hash, text, vector_blob],
        )?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct EmbeddingStats {
    pub total: usize,
    pub cache_hits: usize,
    pub fetched: usize,
    pub batches: usize,
}

pub struct OpenAiEmbedder {
    config: EmbeddingConfig,
    cache: EmbedCache,
    client: reqwest::blocking::Client,
    batch_size: usize,
}

impl OpenAiEmbedder {
    pub fn new(cache_path: &Path) -> Result<Option<Self>> {
        let config = match embedding_config_from_env() {
            Some(c) => c,
            None => return Ok(None),
        };
        let cache = EmbedCache::open(cache_path)?;
        let client = reqwest::blocking::Client::builder()
            .user_agent("glas/0.1 (Glasperlenspiel offline cartridge builder)")
            .build()?;
        Ok(Some(OpenAiEmbedder {
            config,
            cache,
            client,
            batch_size: 64,
        }))
    }

    pub fn model(&self) -> &str {
        &self.config.model
    }

    pub fn provider(&self) -> EmbeddingProviderKind {
        self.config.provider
    }

    fn request_embedding_batch(&self, batch: &[String]) -> Result<Vec<Vec<f32>>> {
        let resp = self
            .client
            .post(self.config.endpoint)
            .bearer_auth(&self.config.api_key)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .json(&json!({
                "model": self.config.model,
                "input": batch,
            }))
            .send()?
            .error_for_status()?;
        let body: serde_json::Value = resp.json()?;
        let data = body
            .get("data")
            .and_then(|d| d.as_array())
            .ok_or_else(|| {
                GlasError::msg(format!(
                    "{} embeddings response missing data",
                    self.config.provider.label()
                ))
            })?;
        let mut indexed: Vec<(usize, Vec<f32>)> = Vec::with_capacity(data.len());
        for item in data {
            let i = item
                .get("index")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            let arr = item
                .get("embedding")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    GlasError::msg(format!(
                        "{} embedding item missing vector",
                        self.config.provider.label()
                    ))
                })?;
            let v: Vec<f32> = arr
                .iter()
                .map(|x| x.as_f64().unwrap_or(0.0) as f32)
                .collect();
            indexed.push((i, normalize(&v)));
        }
        indexed.sort_by_key(|(i, _)| *i);
        if indexed.len() != batch.len() {
            return Err(GlasError::msg(format!(
                "{} returned {} embeddings for batch of {}",
                self.config.provider.label(),
                indexed.len(),
                batch.len()
            )));
        }
        Ok(indexed.into_iter().map(|(_, vec)| vec).collect())
    }

    fn embed_missing_internal(
        &self,
        texts: &[String],
        progress: bool,
    ) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(texts.len());
        let total_batches = (texts.len() + self.batch_size - 1) / self.batch_size;
        for (batch_idx, batch) in texts.chunks(self.batch_size).enumerate() {
            if progress {
                eprintln!(
                    "[seed] embedding batch {}/{} ({} text(s), {})...",
                    batch_idx + 1,
                    total_batches,
                    batch.len(),
                    self.config.provider.label()
                );
            }
            let vectors = self.request_embedding_batch(batch)?;
            for (vec, text) in vectors.into_iter().zip(batch.iter()) {
                let key = format!("{}:{}", self.config.model, fnv_hex(text));
                self.cache.put(&key, &vec)?;
                out.push(vec);
            }
        }
        Ok(out)
    }

    fn embed_literal_texts(&self, dim: usize, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(texts.len());
        let total_batches = (texts.len() + self.batch_size - 1) / self.batch_size;
        for (batch_idx, batch) in texts.chunks(self.batch_size).enumerate() {
            if total_batches > 1 {
                eprintln!(
                    "[literal] embedding batch {}/{} ({} text(s), {})...",
                    batch_idx + 1,
                    total_batches,
                    batch.len(),
                    self.config.provider.label()
                );
            }
            let vectors = self.request_embedding_batch(batch)?;
            for (vec, text) in vectors.into_iter().zip(batch.iter()) {
                if vec.len() != dim {
                    return Err(GlasError::msg(format!(
                        "embedding provider returned dim {}, cartridge expects {} for text literal. Check the embedding model.",
                        vec.len(),
                        dim
                    )));
                }
                let normalized = normalize(&vec);
                let hash = literal_text_hash(text);
                self.cache
                    .put_literal(&self.config.model, dim, text, &hash, &normalized)?;
                out.push(normalized);
            }
        }
        Ok(out)
    }

    fn embed_internal_with_stats(
        &self,
        texts: &[String],
        progress: bool,
    ) -> Result<(Vec<Vec<f32>>, EmbeddingStats)> {
        let mut results: Vec<Option<Vec<f32>>> = Vec::with_capacity(texts.len());
        let mut missing_indices = Vec::new();
        let mut missing_texts = Vec::new();
        for (i, t) in texts.iter().enumerate() {
            let key = format!("{}:{}", self.config.model, fnv_hex(t));
            match self.cache.get(&key)? {
                Some(v) => results.push(Some(v)),
                None => {
                    results.push(None);
                    missing_indices.push(i);
                    missing_texts.push(t.clone());
                }
            }
        }
        if progress {
            eprintln!(
                "[seed] embeddings: {} cached, {} to fetch ({})",
                texts.len() - missing_texts.len(),
                missing_texts.len(),
                self.config.model
            );
        }
        let stats = EmbeddingStats {
            total: texts.len(),
            cache_hits: texts.len() - missing_texts.len(),
            fetched: missing_texts.len(),
            batches: if missing_texts.is_empty() {
                0
            } else {
                (missing_texts.len() + self.batch_size - 1) / self.batch_size
            },
        };
        if !missing_texts.is_empty() {
            for (pos, vec) in self
                .embed_missing_internal(&missing_texts, progress)?
                .into_iter()
                .enumerate()
            {
                let orig = missing_indices[pos];
                results[orig] = Some(vec);
            }
        }
        let vectors = results
            .into_iter()
            .map(|v| v.unwrap_or_else(|| vec![0.0; LOCAL_DIM]))
            .collect();
        Ok((vectors, stats))
    }

    fn embed_internal(&self, texts: &[String], progress: bool) -> Result<Vec<Vec<f32>>> {
        Ok(self.embed_internal_with_stats(texts, progress)?.0)
    }

    pub fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed_internal(texts, false)
    }

    pub fn embed_with_progress(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed_internal(texts, true)
    }

    pub fn embed_with_progress_and_stats(
        &self,
        texts: &[String],
    ) -> Result<(Vec<Vec<f32>>, EmbeddingStats)> {
        self.embed_internal_with_stats(texts, true)
    }
}

pub struct EmbeddedNote {
    pub vector: Vec<f32>,
    pub model: String,
}

/// Batch-embed arbitrary texts into an existing cartridge dimension. Reuses
/// embed_cache.sqlite for semantic cartridges and deterministic hashed vectors
/// for small/local synthetic cartridges.
pub fn embed_texts_for_cartridge(
    cartridge_dir: &Path,
    dim: usize,
    texts: &[String],
) -> Result<(Vec<Vec<f32>>, String)> {
    if dim == 0 {
        return Err(GlasError::msg(
            "cannot embed text into an empty cartridge with no vector dimension",
        ));
    }
    if texts.is_empty() {
        return Ok((Vec::new(), if dim == 3072 { String::new() } else { format!("local-hash-{}", dim) }));
    }
    if dim == 3072 {
        let embedder = OpenAiEmbedder::new(&cartridge_dir.join("embed_cache.sqlite"))?
            .ok_or_else(|| {
                GlasError::msg(
                    "OPENROUTER_API_KEY is required to embed new text into a 3072-dim cartridge (set OPENROUTER_API_KEY=...; OPENAI_API_KEY is also accepted as fallback)",
                )
            })?;
        let vectors = embedder.embed(texts)?;
        if vectors.len() != texts.len() {
            return Err(GlasError::msg(format!(
                "embedding provider returned {} vectors for {} text(s)",
                vectors.len(),
                texts.len()
            )));
        }
        let mut out = Vec::with_capacity(vectors.len());
        for vec in vectors {
            if vec.len() != dim {
                return Err(GlasError::msg(format!(
                    "embedding provider returned dim {}, cartridge expects {}. Check the embedding model.",
                    vec.len(),
                    dim
                )));
            }
            out.push(normalize(&vec));
        }
        return Ok((out, embedder.model().to_string()));
    }
    let out = texts
        .iter()
        .map(|text| hash_embed_dim(text, dim))
        .collect::<Vec<_>>();
    Ok((out, format!("local-hash-{}", dim)))
}

/// Embed a raw personal note into an existing cartridge dimension.
/// Real 3072-dim cartridges require OPENROUTER_API_KEY (or OPENAI_API_KEY).
/// Small/local synthetic cartridges use deterministic hashed embeddings offline.
pub fn embed_for_cartridge(
    cartridge_dir: &Path,
    dim: usize,
    text: &str,
) -> Result<EmbeddedNote> {
    let (mut vectors, model) = embed_texts_for_cartridge(cartridge_dir, dim, &[text.to_string()])?;
    let vector = vectors
        .pop()
        .ok_or_else(|| GlasError::msg("embedding provider returned no vector"))?;
    Ok(EmbeddedNote { vector, model })
}

fn literal_text_hash(text: &str) -> String {
    format!("{}:{:x}", fnv_hex(text), text.len())
}

fn cartridge_requires_semantic_api(dim: usize, cartridge_model: &str) -> bool {
    dim == 3072
        || cartridge_model.starts_with("openai/")
        || cartridge_model.starts_with("text-embedding-")
}

#[derive(Clone, Debug)]
pub struct LiteralEmbedding {
    pub text: String,
    pub vector: Vec<f32>,
    pub model: String,
    pub dim: usize,
}

/// Resolve arbitrary text literals to normalized embeddings.
///
/// Cache identity is `(model, dim, text)`. Literal vectors are persisted in
/// `embed_cache.sqlite` (including the original text) without inserting beads
/// into `meta.sqlite` / `vectors.f16`. Cached literals resolve offline without
/// credentials; hashed fallback is only used for non-semantic synthetic
/// cartridges, never for a real semantic cartridge.
pub fn resolve_text_literals(
    cartridge_dir: &Path,
    dim: usize,
    cartridge_model: &str,
    texts: &[String],
) -> Result<Vec<LiteralEmbedding>> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    if dim == 0 {
        return Err(GlasError::msg(
            "cannot embed arbitrary text for an empty cartridge with no vector dimension",
        ));
    }
    let cache_path = cartridge_dir.join("embed_cache.sqlite");
    let config = embedding_config_from_env();

    // Deduplicate preserving first-seen order.
    let mut unique: Vec<String> = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for t in texts {
        if seen.insert(t.clone()) {
            unique.push(t.clone());
        }
    }

    let semantic = cartridge_requires_semantic_api(dim, cartridge_model);
    let mut resolved: HashMap<String, LiteralEmbedding> = HashMap::new();
    let mut missing: Vec<String> = Vec::new();
    {
        let cache = EmbedCache::open(&cache_path)?;
        for text in unique {
            let hash = literal_text_hash(&text);
            let hit = if !semantic {
                cache.get_literal_any_model(dim, &hash, cartridge_model)?
            } else if let Some(cfg) = &config {
                cache
                    .get_literal(&cfg.model, dim, &hash)?
                    .map(|vector| (cfg.model.clone(), vector))
            } else {
                cache.get_literal_any_model(dim, &hash, cartridge_model)?
            };
            match hit {
                Some((model, vector)) => {
                    resolved.insert(
                        text.clone(),
                        LiteralEmbedding {
                            text,
                            vector: normalize(&vector),
                            model,
                            dim,
                        },
                    );
                }
                None => missing.push(text),
            }
        }
    }

    if !missing.is_empty() {
        if !semantic {
            // Synthetic / local-hash cartridges stay deterministic and offline;
            // never substitute hashes in a real semantic cartridge.
            let model = format!("local-hash-{}", dim);
            let cache = EmbedCache::open(&cache_path)?;
            for text in missing {
                let vector = normalize(&hash_embed_dim(&text, dim));
                let hash = literal_text_hash(&text);
                cache.put_literal(&model, dim, &text, &hash, &vector)?;
                resolved.insert(
                    text.clone(),
                    LiteralEmbedding {
                        text,
                        vector,
                        model: model.clone(),
                        dim,
                    },
                );
            }
        } else if config.is_some() {
            let embedder = OpenAiEmbedder::new(&cache_path)?.ok_or_else(|| {
                GlasError::msg("embedding provider configuration disappeared while resolving text literals")
            })?;
            let model = embedder.model().to_string();
            let vectors = embedder.embed_literal_texts(dim, &missing)?;
            for (text, vector) in missing.into_iter().zip(vectors.into_iter()) {
                resolved.insert(
                    text.clone(),
                    LiteralEmbedding {
                        text,
                        vector,
                        model: model.clone(),
                        dim,
                    },
                );
            }
        } else {
            let sample = missing
                .first()
                .map(|s| format!(" \"{}\"", truncate_chars(s, 48)))
                .unwrap_or_default();
            return Err(GlasError::msg(format!(
                "OPENROUTER_API_KEY (or OPENAI_API_KEY) is required to embed uncached text literal{} into this {}-dim cartridge; cached literals replay offline",
                sample,
                dim
            )));
        }
    }

    let mut out = Vec::with_capacity(texts.len());
    for t in texts {
        if let Some(entry) = resolved.get(t) {
            out.push(entry.clone());
        } else {
            return Err(GlasError::msg(format!(
                "internal error: text literal '{}' was not resolved",
                truncate_chars(t, 48)
            )));
        }
    }
    Ok(out)
}

// ----------------------------------------------------------------------
// Local ingestion
// ----------------------------------------------------------------------

#[derive(Clone, Debug)]
struct RawBead {
    doc_key: String,
    title: String,
    section: String,
    year: Option<i32>,
    source_url: String,
    snippet: String,
    full_text: String,
    vector: Option<Vec<f32>>,
    model: Option<String>,
}

fn read_text_file(path: &Path) -> Result<String> {
    fs::read_to_string(path).map_err(|e| {
        GlasError::msg(format!("failed to read {}: {}", path.display(), e))
    })
}

fn collect_files(path: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if path.is_dir() {
        let mut entries: Vec<PathBuf> = fs::read_dir(path)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();
        entries.sort();
        for e in entries {
            if e.is_dir() {
                collect_files(&e, out)?;
            } else if let Some(ext) = e.extension().and_then(|s| s.to_str()) {
                let ext = ext.to_lowercase();
                if ext == "md" || ext == "txt" || ext == "jsonl" || ext == "json" {
                    out.push(e);
                }
            }
        }
    } else {
        out.push(path.to_path_buf());
    }
    Ok(())
}

fn parse_jsonl_file(path: &Path, raw: &mut Vec<RawBead>, doc_links: &mut Vec<(String, Vec<String>)>) -> Result<()> {
    let text = read_text_file(path)?;
    let source_url = format!("file://{}", path.display());
    for (line_no, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(trimmed).map_err(|e| {
            GlasError::msg(format!(
                "{}:{}: bad JSON: {}",
                path.display(),
                line_no + 1,
                e
            ))
        })?;
        let title = val
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or("Untitled")
            .to_string();
        let doc_key = val
            .get("doc_key")
            .or_else(|| val.get("slug"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| slug(&title));
        let section = val
            .get("section")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let full_text = val
            .get("full_text")
            .or_else(|| val.get("text"))
            .or_else(|| val.get("content"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let year = val
            .get("year")
            .and_then(|v| {
                v.as_i64()
                    .or_else(|| v.as_str().and_then(|s| s.parse::<i64>().ok()))
            })
            .map(|y| y as i32)
            .or_else(|| extract_year(&full_text));
        let snippet = val
            .get("snippet")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| truncate_chars(&full_text, 180));
        let source_url = val
            .get("source_url")
            .or_else(|| val.get("url"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| source_url.clone());
        let vector = val
            .get("vector")
            .or_else(|| val.get("embedding"))
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .map(|x| x.as_f64().unwrap_or(0.0) as f32)
                    .collect::<Vec<f32>>()
            });
        let model = val
            .get("model")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        if let Some(links) = val.get("links").and_then(|v| v.as_array()) {
            let targets: Vec<String> = links
                .iter()
                .filter_map(|v| v.as_str().map(|s| s.trim().to_string()))
                .filter(|s| !s.is_empty())
                .collect();
            if !targets.is_empty() {
                doc_links.push((doc_key.clone(), targets));
            }
        }
        raw.push(RawBead {
            doc_key,
            title,
            section,
            year,
            source_url,
            snippet,
            full_text,
            vector,
            model,
        });
    }
    Ok(())
}

fn parse_text_doc(path: &Path, raw: &mut Vec<RawBead>, doc_links: &mut Vec<(String, Vec<String>)>) -> Result<()> {
    let text = read_text_file(path)?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("untitled");
    let mut title = stem.to_string();
    for line in text.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("# ") {
            title = rest.trim().to_string();
            break;
        }
    }
    let doc_key = slug(&title);
    let source_url = format!("file://{}", path.display());
    let links = parse_wikilinks(&text);
    if !links.is_empty() {
        doc_links.push((doc_key.clone(), links));
    }
    let chunks = chunk_text(&text);
    let doc_year = extract_year(&text);
    if chunks.is_empty() {
        raw.push(RawBead {
            doc_key,
            title,
            section: String::new(),
            year: doc_year,
            source_url,
            snippet: String::new(),
            full_text: text,
            vector: None,
            model: None,
        });
    } else {
        for (section, chunk) in chunks {
            let year = extract_year(&chunk).or(doc_year);
            raw.push(RawBead {
                doc_key: doc_key.clone(),
                title: title.clone(),
                section,
                year,
                source_url: source_url.clone(),
                snippet: truncate_chars(&chunk, 180),
                full_text: chunk,
                vector: None,
                model: None,
            });
        }
    }
    Ok(())
}

fn parse_json_array_file(path: &Path, raw: &mut Vec<RawBead>, _doc_links: &mut Vec<(String, Vec<String>)>) -> Result<()> {
    let text = read_text_file(path)?;
    let val: serde_json::Value = serde_json::from_str(&text)?;
    if let Some(arr) = val.as_array() {
        let source_url = format!("file://{}", path.display());
        for item in arr {
            let title = item
                .get("title")
                .and_then(|v| v.as_str())
                .unwrap_or("Untitled")
                .to_string();
            let doc_key = item
                .get("doc_key")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| slug(&title));
            let full_text = item
                .get("full_text")
                .or_else(|| item.get("text"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let vector = item
                .get("vector")
                .or_else(|| item.get("embedding"))
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect());
            raw.push(RawBead {
                doc_key,
                title,
                section: item
                    .get("section")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                year: item.get("year").and_then(|v| v.as_i64()).map(|y| y as i32),
                source_url: item
                    .get("source_url")
                    .and_then(|v| v.as_str())
                    .unwrap_or(&source_url)
                    .to_string(),
                snippet: truncate_chars(&full_text, 180),
                full_text,
                vector,
                model: item.get("model").and_then(|v| v.as_str()).map(|s| s.to_string()),
            });
        }
    }
    Ok(())
}

fn normalize_ref(s: &str) -> String {
    let mut out = String::new();
    let mut last_space = true;
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            last_space = false;
        } else if !last_space {
            out.push(' ');
            last_space = true;
        }
    }
    out.trim().to_string()
}

pub fn ingest_path(path: &Path, cartridge_dir: &Path, limit: Option<usize>) -> Result<usize> {
    ingest_path_with_options(path, cartridge_dir, limit, false)
}

pub fn ingest_path_with_options(
    path: &Path,
    cartridge_dir: &Path,
    limit: Option<usize>,
    allow_duplicates: bool,
) -> Result<usize> {
    let mut files = Vec::new();
    collect_files(path, &mut files)?;
    if files.is_empty() {
        return Err(GlasError::msg(format!(
            "no .md/.txt/.jsonl files found at {}",
            path.display()
        )));
    }
    let mut raw: Vec<RawBead> = Vec::new();
    let mut doc_links: Vec<(String, Vec<String>)> = Vec::new();
    for f in &files {
        let ext = f
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_lowercase();
        match ext.as_str() {
            "jsonl" => parse_jsonl_file(f, &mut raw, &mut doc_links)?,
            "json" => parse_json_array_file(f, &mut raw, &mut doc_links)?,
            _ => parse_text_doc(f, &mut raw, &mut doc_links)?,
        }
    }
    let existing = if cartridge_dir.join("meta.sqlite").exists() {
        Some(Cartridge::open(cartridge_dir)?)
    } else {
        None
    };
    if let Some(c) = &existing {
        if !allow_duplicates {
            let existing_keys: std::collections::HashSet<String> = c
                .data
                .centroid_order
                .iter()
                .map(|dk| dk.to_lowercase())
                .collect();
            let mut kept = Vec::with_capacity(raw.len());
            let mut skipped_beads = 0usize;
            let mut skipped_docs = std::collections::BTreeSet::new();
            for r in raw.into_iter() {
                if existing_keys.contains(&r.doc_key.to_lowercase()) {
                    skipped_beads += 1;
                    skipped_docs.insert(r.doc_key.clone());
                } else {
                    kept.push(r);
                }
            }
            raw = kept;
            if skipped_beads > 0 {
                eprintln!(
                    "[ingest] skipped {} chunk(s) from {} existing doc_key(s)",
                    skipped_beads,
                    skipped_docs.len()
                );
            }
        }
    }
    if raw.is_empty() {
        eprintln!("[ingest] nothing new to ingest");
        return Ok(0);
    }
    if let Some(lim) = limit {
        if raw.len() > lim {
            raw.truncate(lim);
        }
    }
    let existing_dim = existing.as_ref().map(|c| c.data.dim).unwrap_or(0);
    fs::create_dir_all(cartridge_dir)?;

    // Determine embedding dimension and fill missing vectors.
    let explicit_dim = raw
        .iter()
        .find_map(|r| r.vector.as_ref().map(|v| v.len()))
        .or(if existing_dim > 0 { Some(existing_dim) } else { None });
    let embedder = OpenAiEmbedder::new(&cartridge_dir.join("embed_cache.sqlite"))?;
    let (model_used, mut dim);
    if let Some(emb) = &embedder {
        let missing_texts: Vec<String> = raw
            .iter()
            .filter(|r| r.vector.is_none())
            .map(|r| r.full_text.clone())
            .collect();
        if !missing_texts.is_empty() {
            let vecs = emb.embed(&missing_texts)?;
            let mut it = vecs.into_iter();
            for r in raw.iter_mut() {
                if r.vector.is_none() {
                    if let Some(v) = it.next() {
                        r.vector = Some(v);
                    }
                }
            }
        }
        dim = raw
            .iter()
            .find_map(|r| r.vector.as_ref().map(|v| v.len()))
            .unwrap_or(0);
        model_used = emb.model().to_string();
    } else {
        // Offline deterministic fallback.
        for r in raw.iter_mut() {
            if r.vector.is_none() {
                r.vector = Some(hash_embed(&format!("{} {}", r.title, r.full_text)));
            }
        }
        dim = raw
            .iter()
            .find_map(|r| r.vector.as_ref().map(|v| v.len()))
            .unwrap_or(LOCAL_DIM);
        model_used = format!("local-hash-{}", dim);
    }
    if existing_dim > 0 && dim != existing_dim {
        return Err(GlasError::msg(format!(
            "embedding dim mismatch: cartridge uses {}, new beads use {}. Set OPENROUTER_API_KEY (or OPENAI_API_KEY) or supply matching vectors.",
            existing_dim, dim
        )));
    }
    if let Some(explicit) = explicit_dim {
        dim = explicit;
    }

    let base_id = existing.as_ref().map(|c| c.data.len()).unwrap_or(0);
    // Map known doc_keys to their lead bead id.
    let mut lead_id: HashMap<String, usize> = HashMap::new();
    let mut ref_to_doc: HashMap<String, String> = HashMap::new();
    if let Some(c) = &existing {
        for dk in &c.data.centroid_order {
            if let Some(ids) = c.data.centroids.get(dk) {
                if let Some(first) = ids.bead_ids.first() {
                    lead_id.insert(dk.clone(), *first);
                    ref_to_doc
                        .entry(normalize_ref(dk))
                        .or_insert_with(|| dk.clone());
                    if let Some(b) = c.data.beads.get(*first) {
                        ref_to_doc
                            .entry(normalize_ref(&b.title))
                            .or_insert_with(|| dk.clone());
                    }
                }
            }
        }
    }
    for (idx, r) in raw.iter().enumerate() {
        lead_id.entry(r.doc_key.clone()).or_insert(base_id + idx);
        ref_to_doc
            .entry(normalize_ref(&r.doc_key))
            .or_insert_with(|| r.doc_key.clone());
        ref_to_doc
            .entry(normalize_ref(&r.title))
            .or_insert_with(|| r.doc_key.clone());
    }

    let mut links = Vec::new();
    let mut seen_links: std::collections::BTreeSet<(usize, usize)> =
        std::collections::BTreeSet::new();
    for (src_doc, targets) in &doc_links {
        let from_id = match lead_id.get(src_doc) {
            Some(id) => *id,
            None => continue,
        };
        for target in targets {
            let norm = normalize_ref(target);
            let to_id = ref_to_doc
                .get(&norm)
                .and_then(|dk| lead_id.get(dk).copied())
                .or_else(|| lead_id.get(target).copied())
                .or_else(|| {
                    existing.as_ref().and_then(|c| {
                        c.data
                            .resolve_title(target)
                            .and_then(|dk| lead_id.get(&dk).copied())
                    })
                });
            if let Some(to) = to_id {
                if to != from_id && seen_links.insert((from_id, to)) {
                    links.push(NewLink {
                        from_id,
                        to_id: to,
                        kind: "wikilink".to_string(),
                    });
                }
            }
        }
    }

    let mut new_beads: Vec<NewBead> = Vec::with_capacity(raw.len());
    for r in raw {
        let mut vec = r.vector.unwrap_or_else(|| vec![0.0; dim]);
        vec = normalize(&vec);
        let model = r.model.unwrap_or_else(|| model_used.clone());
        new_beads.push(NewBead {
            doc_key: r.doc_key,
            title: r.title,
            section: r.section,
            year: r.year,
            source_url: r.source_url,
            snippet: r.snippet,
            full_text: r.full_text,
            model,
            vector: vec,
        });
    }
    let count = new_beads.len();
    if let Some(c) = existing {
        // Existing cartridge: append beads and links.
        c.append_beads(&new_beads, &links)?;
    } else {
        Cartridge::create(cartridge_dir, &new_beads, &links)?;
    }
    Ok(count)
}

// ----------------------------------------------------------------------
// Wikipedia seeding
// ----------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WikiPage {
    pub title: String,
    pub extract: String,
    pub url: String,
    pub links: Vec<String>,
}

fn page_key(title: &str) -> String {
    title.trim().to_lowercase()
}

/// Accumulates MediaWiki query responses across continuation calls.
#[derive(Clone, Debug, Default)]
pub struct WikiBatchAccumulator {
    pub titles: HashMap<String, String>,
    pub extracts: HashMap<String, String>,
    pub urls: HashMap<String, String>,
    pub links: HashMap<String, Vec<String>>,
}

impl WikiBatchAccumulator {
    pub fn apply_metadata_response(&mut self, val: &Value) -> usize {
        let mut seen = 0usize;
        if let Some(page_map) = val
            .get("query")
            .and_then(|q| q.get("pages"))
            .and_then(|p| p.as_object())
        {
            for (_id, p) in page_map {
                if p.get("missing").is_some() {
                    continue;
                }
                let title = p
                    .get("title")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if title.is_empty() {
                    continue;
                }
                let key = page_key(&title);
                self.titles.entry(key.clone()).or_insert(title.clone());
                if let Some(url) = p.get("fullurl").and_then(|v| v.as_str()) {
                    if !url.is_empty() {
                        self.urls.entry(key.clone()).or_insert_with(|| url.to_string());
                    }
                }
                let entry = self.links.entry(key).or_default();
                if let Some(arr) = p.get("links").and_then(|v| v.as_array()) {
                    for l in arr {
                        if let Some(t) = l.get("title").and_then(|t| t.as_str()) {
                            if !t.is_empty() && !entry.iter().any(|x| x == t) {
                                entry.push(t.to_string());
                            }
                        }
                    }
                }
                seen += 1;
            }
        }
        seen
    }

    pub fn apply_extract_response(&mut self, val: &Value) -> usize {
        let mut found = 0usize;
        if let Some(page_map) = val
            .get("query")
            .and_then(|q| q.get("pages"))
            .and_then(|p| p.as_object())
        {
            for (_id, p) in page_map {
                if p.get("missing").is_some() {
                    continue;
                }
                let title = p
                    .get("title")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let extract = p
                    .get("extract")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if title.is_empty() || extract.is_empty() {
                    continue;
                }
                let key = page_key(&title);
                self.titles.entry(key.clone()).or_insert(title);
                // A continuation should yield each page's full extract once; if
                // repeated, keep the longest (complete) version.
                match self.extracts.get(&key) {
                    Some(old) if old.len() >= extract.len() => {}
                    _ => {
                        self.extracts.insert(key, extract);
                    }
                }
                found += 1;
            }
        }
        found
    }

    pub fn into_pages(self) -> Vec<WikiPage> {
        let mut keys: BTreeSet<String> = BTreeSet::new();
        keys.extend(self.titles.keys().cloned());
        keys.extend(self.extracts.keys().cloned());
        keys.extend(self.urls.keys().cloned());
        let mut pages = Vec::new();
        for key in keys {
            let title = self
                .titles
                .get(&key)
                .cloned()
                .or_else(|| self.urls.get(&key).and_then(|u| u.rsplit('/').next()).map(|s| s.replace('_', " ")))
                .unwrap_or_else(|| key.clone());
            pages.push(WikiPage {
                title,
                extract: self.extracts.get(&key).cloned().unwrap_or_default(),
                url: self.urls.get(&key).cloned().unwrap_or_default(),
                links: self.links.get(&key).cloned().unwrap_or_default(),
            });
        }
        pages.sort_by(|a, b| a.title.cmp(&b.title));
        pages
    }
}

fn json_scalar_to_string(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

/// Extract generic MediaWiki continuation parameters (excontinue, plcontinue, ...).
pub fn wiki_continuation_params(val: &Value) -> Vec<(String, String)> {
    let mut out = Vec::new();
    if let Some(obj) = val.get("continue").and_then(|c| c.as_object()) {
        for (k, v) in obj {
            if let Some(s) = json_scalar_to_string(v) {
                out.push((k.clone(), s));
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// Links that dilute the 1-hop cultural horizon and should not be expanded.
pub fn is_noisy_wiki_link(title: &str) -> bool {
    let t = title.trim();
    let lower = t.to_lowercase();
    if lower.starts_with("list of ")
        || lower.starts_with("index of ")
        || lower.starts_with("timeline of ")
        || lower.contains("(disambiguation)")
    {
        return true;
    }
    matches!(
        lower.as_str(),
        "isbn"
            | "issn"
            | "oclc"
            | "pubmed"
            | "doi (identifier)"
            | "digital object identifier"
            | "wayback machine"
            | "international standard book number"
            | "international standard serial number"
            | "online computer library center"
            | "wikipedia"
            | "wikidata"
    )
}

const WIKI_API_ENDPOINT: &str = "https://en.wikipedia.org/w/api.php";

fn nonempty_env(name: &str) -> Option<String> {
    env::var(name).ok().and_then(|v| {
        let t = v.trim();
        if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        }
    })
}

fn env_u64(name: &str, default: u64) -> u64 {
    nonempty_env(name)
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(default)
}

/// HTTP/client configuration for Wikipedia ingestion.
#[derive(Clone, Debug)]
pub struct WikiFetchConfig {
    pub endpoint: String,
    pub user_agent: String,
    /// Minimum delay between the starts of two network requests.
    pub min_interval: Duration,
    pub max_retries: u32,
    /// First exponential-backoff delay when Retry-After is absent.
    pub backoff_base: Duration,
    pub backoff_max: Duration,
    pub timeout: Duration,
    /// Directory for persisted raw MediaWiki JSON responses.
    pub cache_dir: Option<PathBuf>,
}

impl WikiFetchConfig {
    pub fn from_env() -> Self {
        let contact = nonempty_env("GLAS_WIKI_CONTACT")
            .or_else(|| nonempty_env("WIKI_CONTACT"))
            .or_else(|| nonempty_env("GLAS_CONTACT"))
            .unwrap_or_else(|| {
                "unconfigured; set GLAS_WIKI_CONTACT=you@example.com or your URL".to_string()
            });
        let user_agent = nonempty_env("GLAS_WIKI_USER_AGENT").unwrap_or_else(|| {
            format!(
                "glas/{} (Glasperlenspiel offline cartridge seeder; contact: {})",
                env!("CARGO_PKG_VERSION"),
                contact
            )
        });
        let endpoint = nonempty_env("GLAS_WIKI_ENDPOINT")
            .unwrap_or_else(|| WIKI_API_ENDPOINT.to_string());
        WikiFetchConfig {
            endpoint,
            user_agent,
            min_interval: Duration::from_millis(env_u64("GLAS_WIKI_MIN_INTERVAL_MS", 1000)),
            max_retries: env_u64("GLAS_WIKI_MAX_RETRIES", 7) as u32,
            backoff_base: Duration::from_millis(env_u64("GLAS_WIKI_BACKOFF_MS", 5000)),
            backoff_max: Duration::from_millis(env_u64("GLAS_WIKI_BACKOFF_MAX_MS", 120_000)),
            timeout: Duration::from_secs(env_u64("GLAS_WIKI_TIMEOUT_SECS", 30)),
            cache_dir: nonempty_env("GLAS_WIKI_CACHE_DIR").map(PathBuf::from),
        }
    }

    pub fn with_cache_dir(mut self, dir: PathBuf) -> Self {
        self.cache_dir = Some(dir);
        self
    }
}

#[derive(Clone, Debug, Default)]
pub struct WikiProgress {
    /// Network HTTP attempts, including retries.
    pub network_requests: u64,
    pub cache_hits: u64,
    pub retries: u64,
    pub total_wait_ms: u64,
    /// Number of distinct articles whose extract has been collected.
    pub articles: usize,
}

impl WikiProgress {
    pub fn summary(&self) -> String {
        format!(
            "requests={} cache_hits={} retries={} wait={:.1}s articles={}",
            self.network_requests,
            self.cache_hits,
            self.retries,
            self.total_wait_ms as f64 / 1000.0,
            self.articles
        )
    }
}

#[derive(Clone, Debug)]
enum AttemptError {
    Fatal(String),
    Retryable {
        status: Option<u16>,
        message: String,
        retry_after: Option<Duration>,
    },
}

fn canonical_params(params: &[(String, String)]) -> Vec<(String, String)> {
    let mut sorted = params.to_vec();
    sorted.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    sorted
}

fn wiki_cache_key(endpoint: &str, params: &[(String, String)]) -> String {
    let sorted = canonical_params(params);
    let mut payload = String::from(endpoint);
    payload.push('?');
    for (k, v) in &sorted {
        payload.push_str(k);
        payload.push('=');
        payload.push_str(v);
        payload.push('&');
    }
    let h1 = fnv1a(payload.as_bytes());
    let h2 = fnv1a(format!("glas-wiki-cache-v1|{}", payload).as_bytes());
    format!("{:016x}-{:016x}", h1, h2)
}

fn wiki_cache_load(dir: &Path, key: &str) -> Option<Value> {
    let path = dir.join(format!("{}.json", key));
    let text = fs::read_to_string(path).ok()?;
    serde_json::from_str::<Value>(&text).ok()
}

fn wiki_cache_store(dir: &Path, key: &str, value: &Value) -> Result<()> {
    fs::create_dir_all(dir).map_err(|e| {
        GlasError::msg(format!(
            "failed to create Wikipedia cache dir {}: {}",
            dir.display(),
            e
        ))
    })?;
    let final_path = dir.join(format!("{}.json", key));
    let tmp_path = dir.join(format!(".{}.{}.tmp", key, std::process::id()));
    let bytes = serde_json::to_vec(value)?;
    fs::write(&tmp_path, &bytes).map_err(|e| {
        GlasError::msg(format!(
            "failed to write Wikipedia response cache {}: {}",
            tmp_path.display(),
            e
        ))
    })?;
    if let Err(e) = fs::rename(&tmp_path, &final_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(GlasError::msg(format!(
            "failed to finalize Wikipedia response cache {}: {}",
            final_path.display(),
            e
        )));
    }
    Ok(())
}

/// Parse Retry-After as delta-seconds or an HTTP-date (IMF-fixdate).
pub fn parse_retry_after(value: &str) -> Option<Duration> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(secs) = trimmed.parse::<u64>() {
        return Some(Duration::from_secs(secs));
    }
    if let Ok(secs) = trimmed.parse::<f64>() {
        if secs.is_finite() && secs >= 0.0 {
            return Some(Duration::from_secs_f64(secs));
        }
        return None;
    }
    parse_http_date_retry_after(trimmed)
}

fn parse_http_date_retry_after(date: &str) -> Option<Duration> {
    // Example: Sun, 06 Nov 1994 08:49:37 GMT
    let parts: Vec<&str> = date.split_whitespace().collect();
    if parts.len() < 5 {
        return None;
    }
    let day = parts[1].parse::<i64>().ok()?;
    let month = match parts[2].to_ascii_lowercase().as_str() {
        "jan" => 1,
        "feb" => 2,
        "mar" => 3,
        "apr" => 4,
        "may" => 5,
        "jun" => 6,
        "jul" => 7,
        "aug" => 8,
        "sep" => 9,
        "oct" => 10,
        "nov" => 11,
        "dec" => 12,
        _ => return None,
    };
    let year = parts[3].parse::<i64>().ok()?;
    let time: Vec<&str> = parts[4].split(':').collect();
    if time.len() != 3 {
        return None;
    }
    let hour = time[0].parse::<i64>().ok()?;
    let minute = time[1].parse::<i64>().ok()?;
    let second = time[2].parse::<i64>().ok()?;
    let days = days_from_civil(year, month, day);
    let target_unix = days * 86_400 + hour * 3600 + minute * 60 + second;
    let now_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()?
        .as_secs() as i64;
    if target_unix <= now_unix {
        Some(Duration::ZERO)
    } else {
        Some(Duration::from_secs((target_unix - now_unix).max(0) as u64))
    }
}

fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (month + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn jitter_fraction(seed: u64) -> f64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos() as u64;
    let mut z = seed
        ^ nanos.rotate_left(17)
        ^ std::process::id() as u64;
    z = z.wrapping_add(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^= z >> 31;
    (z >> 11) as f64 / ((1u64 << 53) as f64)
}

fn backoff_delay(
    base: Duration,
    max: Duration,
    attempt: u32,
    seed: u64,
) -> Duration {
    let base_ms = base.as_millis().max(1) as u64;
    let max_ms = max.as_millis().max(base_ms as u128) as u64;
    let shift = attempt.min(20);
    let raw_ms = base_ms
        .saturating_mul(1u64 << shift)
        .min(max_ms);
    let jitter = jitter_fraction(seed ^ (attempt as u64).wrapping_mul(0x9e3779b97f4a7c15));
    let grown = raw_ms as f64 * (1.0 + 0.25 * jitter);
    Duration::from_millis((grown.round() as u64).clamp(1, max_ms))
}

pub struct WikiFetcher {
    client: reqwest::blocking::Client,
    pub config: WikiFetchConfig,
    last_request: Option<Instant>,
    progress: WikiProgress,
    extracted_keys: BTreeSet<String>,
}

impl WikiFetcher {
    pub fn new(config: WikiFetchConfig) -> Result<Self> {
        let client = reqwest::blocking::Client::builder()
            .user_agent(&config.user_agent)
            .timeout(config.timeout)
            .build()?;
        Ok(WikiFetcher {
            client,
            config,
            last_request: None,
            progress: WikiProgress::default(),
            extracted_keys: BTreeSet::new(),
        })
    }

    pub fn with_client(client: reqwest::blocking::Client, config: WikiFetchConfig) -> Self {
        WikiFetcher {
            client,
            config,
            last_request: None,
            progress: WikiProgress::default(),
            extracted_keys: BTreeSet::new(),
        }
    }

    pub fn progress(&self) -> &WikiProgress {
        &self.progress
    }

    pub fn summary_line(&self) -> String {
        self.progress.summary()
    }

    fn note_extracted(&mut self, acc: &WikiBatchAccumulator) {
        for key in acc.extracts.keys() {
            self.extracted_keys.insert(key.clone());
        }
        self.progress.articles = self.extracted_keys.len();
    }

    fn perform_request(&self, params: &[(String, String)]) -> std::result::Result<Value, AttemptError> {
        let mut req = self
            .client
            .get(&self.config.endpoint)
            .header(reqwest::header::USER_AGENT, &self.config.user_agent);
        for (k, v) in params {
            req = req.query(&[(k.as_str(), v.as_str())]);
        }
        let resp = req.send().map_err(|e| AttemptError::Retryable {
            status: None,
            message: format!("network error: {}", e),
            retry_after: None,
        })?;
        let status = resp.status();
        let code = status.as_u16();
        let retry_after = if code == 429 || code == 503 {
            resp.headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(parse_retry_after)
        } else {
            None
        };
        if status.is_success() {
            let val: Value = resp.json().map_err(|e| AttemptError::Retryable {
                status: Some(code),
                message: format!("invalid JSON response: {}", e),
                retry_after: None,
            })?;
            if let Some(err) = val.get("error") {
                let err_code = err
                    .get("code")
                    .and_then(|c| c.as_str())
                    .unwrap_or("unknown");
                let info = err
                    .get("info")
                    .and_then(|i| i.as_str())
                    .unwrap_or("");
                let msg = format!("MediaWiki API error {}: {}", err_code, info);
                let lower = err_code.to_ascii_lowercase();
                if lower.contains("rate")
                    || lower.contains("maxlag")
                    || lower.contains("timeout")
                {
                    return Err(AttemptError::Retryable {
                        status: Some(code),
                        message: msg,
                        retry_after: None,
                    });
                }
                return Err(AttemptError::Fatal(msg));
            }
            return Ok(val);
        }
        if code == 429 || code == 503 || code == 408 || status.is_server_error() {
            return Err(AttemptError::Retryable {
                status: Some(code),
                message: format!("HTTP {}", code),
                retry_after,
            });
        }
        Err(AttemptError::Fatal(format!(
            "MediaWiki HTTP {} for request {}",
            code,
            canonical_params(params)
                .iter()
                .map(|(k, v)| format!("{}={}", k, v))
                .collect::<Vec<_>>()
                .join("&")
        )))
    }

    fn fetch_json(&mut self, params: &[(String, String)], label: &str) -> Result<Value> {
        let key = wiki_cache_key(&self.config.endpoint, params);
        if let Some(dir) = self.config.cache_dir.clone() {
            if let Some(val) = wiki_cache_load(&dir, &key) {
                self.progress.cache_hits += 1;
                eprintln!(
                    "[wiki] cache hit #{} ({}): {}",
                    self.progress.cache_hits,
                    self.progress.summary(),
                    label
                );
                return Ok(val);
            }
        }
        let mut attempt: u32 = 0;
        loop {
            if let Some(last) = self.last_request {
                let elapsed = last.elapsed();
                if elapsed < self.config.min_interval {
                    let wait = self.config.min_interval - elapsed;
                    eprintln!(
                        "[wiki] rate-limit wait {:.2}s (min interval {:.2}s)",
                        wait.as_secs_f64(),
                        self.config.min_interval.as_secs_f64()
                    );
                    self.progress.total_wait_ms += wait.as_millis() as u64;
                    std::thread::sleep(wait);
                }
            }
            self.last_request = Some(Instant::now());
            self.progress.network_requests += 1;
            eprintln!(
                "[wiki] request #{} ({}): {}",
                self.progress.network_requests,
                self.progress.summary(),
                label
            );
            match self.perform_request(params) {
                Ok(val) => {
                    if let Some(dir) = &self.config.cache_dir {
                        wiki_cache_store(dir, &key, &val)?;
                    }
                    return Ok(val);
                }
                Err(AttemptError::Fatal(msg)) => {
                    return Err(GlasError::msg(msg));
                }
                Err(AttemptError::Retryable {
                    status,
                    message,
                    retry_after,
                }) => {
                    if attempt >= self.config.max_retries {
                        return Err(GlasError::msg(format!(
                            "MediaWiki request failed after {} retries ({}): {} [{}]",
                            attempt,
                            status
                                .map(|s| format!("HTTP {}", s))
                                .unwrap_or_else(|| "network".to_string()),
                            message,
                            label
                        )));
                    }
                    let seed = fnv1a(format!("{}|{}|{}", label, message, attempt).as_bytes());
                    let (delay, reason) = match retry_after {
                        Some(d) => (
                            d,
                            format!("Retry-After {:.1}s", d.as_secs_f64()),
                        ),
                        None => (
                            backoff_delay(
                                self.config.backoff_base,
                                self.config.backoff_max,
                                attempt,
                                seed,
                            ),
                            "exponential backoff + jitter".to_string(),
                        ),
                    };
                    attempt += 1;
                    self.progress.retries += 1;
                    self.progress.total_wait_ms += delay.as_millis() as u64;
                    eprintln!(
                        "[wiki] retry {}/{} {} — {}; waiting {:.2}s ({}) [{}]",
                        attempt,
                        self.config.max_retries,
                        status
                            .map(|s| format!("HTTP {}", s))
                            .unwrap_or_else(|| "network".to_string()),
                        message,
                        delay.as_secs_f64(),
                        reason,
                        self.progress.summary()
                    );
                    std::thread::sleep(delay);
                }
            }
        }
    }
}

fn wiki_continuation_request(
    fetcher: &mut WikiFetcher,
    base: &[(String, String)],
    acc: &mut WikiBatchAccumulator,
    extract_mode: bool,
    label: &str,
) -> Result<()> {
    let mut cont: Vec<(String, String)> = Vec::new();
    for page in 0..1000 {
        let mut params = base.to_vec();
        params.extend(cont.iter().cloned());
        let page_label = if page == 0 {
            label.to_string()
        } else {
            format!("{} [page {}]", label, page + 1)
        };
        let val = fetcher.fetch_json(&params, &page_label)?;
        if extract_mode {
            acc.apply_extract_response(&val);
            fetcher.note_extracted(acc);
        } else {
            acc.apply_metadata_response(&val);
        }
        cont = wiki_continuation_params(&val);
        if cont.is_empty() {
            return Ok(());
        }
    }
    Err(GlasError::msg(format!(
        "MediaWiki continuation exceeded 1000 responses for {}",
        label
    )))
}

fn wiki_metadata_batch(
    fetcher: &mut WikiFetcher,
    base: &[(String, String)],
    acc: &mut WikiBatchAccumulator,
    label: &str,
    link_budget: Option<usize>,
    filtered_links: &mut BTreeSet<String>,
) -> Result<()> {
    let mut cont: Vec<(String, String)> = Vec::new();
    for page in 0..1000 {
        let mut params = base.to_vec();
        params.extend(cont.iter().cloned());
        if params.iter().any(|(k, _)| k == "prop") {
            let pllimit = match link_budget {
                Some(budget) => budget
                    .saturating_sub(filtered_links.len())
                    .clamp(1, 500)
                    .to_string(),
                None => "max".to_string(),
            };
            params.push(("pllimit".to_string(), pllimit));
        }
        let page_label = if page == 0 {
            label.to_string()
        } else {
            format!("{} [page {}]", label, page + 1)
        };
        let val = fetcher.fetch_json(&params, &page_label)?;
        acc.apply_metadata_response(&val);
        for links in acc.links.values() {
            for link in links {
                if !is_noisy_wiki_link(link) {
                    filtered_links.insert(link.trim().to_lowercase());
                }
            }
        }
        let next_cont = wiki_continuation_params(&val);
        if let Some(budget) = link_budget {
            if filtered_links.len() >= budget {
                if !next_cont.is_empty() {
                    eprintln!(
                        "[wiki] link budget reached ({}/{}); stopping metadata pagination for {}",
                        filtered_links.len(),
                        budget,
                        label
                    );
                }
                return Ok(());
            }
        }
        if next_cont.is_empty() {
            return Ok(());
        }
        cont = next_cont;
    }
    Err(GlasError::msg(format!(
        "MediaWiki metadata continuation exceeded 1000 responses for {}",
        label
    )))
}

fn fetch_single_extract(fetcher: &mut WikiFetcher, title: &str) -> Result<Option<String>> {
    let base = vec![
        ("action".to_string(), "query".to_string()),
        ("format".to_string(), "json".to_string()),
        ("prop".to_string(), "extracts".to_string()),
        ("explaintext".to_string(), "1".to_string()),
        ("exsectionformat".to_string(), "wiki".to_string()),
        ("exlimit".to_string(), "1".to_string()),
        ("redirects".to_string(), "1".to_string()),
        ("titles".to_string(), title.to_string()),
    ];
    let mut acc = WikiBatchAccumulator::default();
    let label = format!("extract '{}'", title);
    wiki_continuation_request(fetcher, &base, &mut acc, true, &label)?;
    Ok(acc.extracts.values().max_by_key(|s| s.len()).cloned())
}

/// Fetch full-text extracts and metadata for titles, with serialized,
/// rate-limited, retrying, cache-backed MediaWiki requests.
pub fn fetch_wiki_pages_with_fetcher(
    fetcher: &mut WikiFetcher,
    titles: &[String],
    include_links: bool,
    link_budget: Option<usize>,
    label: &str,
) -> Result<Vec<WikiPage>> {
    let mut pages: Vec<WikiPage> = Vec::new();
    let chunk_count = titles.len().div_ceil(20).max(1);
    let mut filtered_link_keys: BTreeSet<String> = BTreeSet::new();

    for (chunk_idx, chunk) in titles.chunks(20).enumerate() {
        let batch_no = chunk_idx + 1;
        let mut acc = WikiBatchAccumulator::default();
        let joined = chunk.join("|");

        let remaining_links = match link_budget {
            Some(budget) => Some(budget.saturating_sub(filtered_link_keys.len())),
            None => None,
        };
        let links_needed = include_links && remaining_links.map_or(true, |r| r > 0);
        let mut meta_base = vec![
            ("action".to_string(), "query".to_string()),
            ("format".to_string(), "json".to_string()),
            ("inprop".to_string(), "url".to_string()),
            ("redirects".to_string(), "1".to_string()),
            ("titles".to_string(), joined.clone()),
        ];
        if links_needed {
            meta_base.push(("prop".to_string(), "info|links".to_string()));
            meta_base.push(("plnamespace".to_string(), "0".to_string()));
        } else {
            meta_base.push(("prop".to_string(), "info".to_string()));
        }
        let meta_label = format!(
            "{} metadata batch {}/{} ({} titles, links={})",
            label,
            batch_no,
            chunk_count,
            chunk.len(),
            links_needed
        );
        if links_needed {
            wiki_metadata_batch(
                fetcher,
                &meta_base,
                &mut acc,
                &meta_label,
                link_budget,
                &mut filtered_link_keys,
            )?;
        } else {
            wiki_continuation_request(fetcher, &meta_base, &mut acc, false, &meta_label)?;
        }

        let extract_base = vec![
            ("action".to_string(), "query".to_string()),
            ("format".to_string(), "json".to_string()),
            ("prop".to_string(), "extracts".to_string()),
            ("explaintext".to_string(), "1".to_string()),
            ("exsectionformat".to_string(), "wiki".to_string()),
            ("exlimit".to_string(), "1".to_string()),
            ("redirects".to_string(), "1".to_string()),
            ("titles".to_string(), joined),
        ];
        let extract_label = format!(
            "{} extracts batch {}/{} ({} titles)",
            label,
            batch_no,
            chunk_count,
            chunk.len()
        );
        wiki_continuation_request(fetcher, &extract_base, &mut acc, true, &extract_label)?;

        // Safety net: if any page still lacks an extract, fetch it individually.
        let partial = acc.clone().into_pages();
        for page in partial {
            let key = page_key(&page.title);
            let missing = acc
                .extracts
                .get(&key)
                .map(|s| s.trim().is_empty())
                .unwrap_or(true);
            if missing {
                if let Some(extract) = fetch_single_extract(fetcher, &page.title)? {
                    acc.titles
                        .entry(key.clone())
                        .or_insert_with(|| page.title.clone());
                    acc.extracts.insert(key.clone(), extract);
                    fetcher.extracted_keys.insert(key);
                }
            }
        }
        fetcher.progress.articles = fetcher.extracted_keys.len();
        let batch_pages = acc.into_pages();
        eprintln!(
            "[wiki] {} batch {}/{} ready: {} page(s) [{}]",
            label,
            batch_no,
            chunk_count,
            batch_pages.len(),
            fetcher.summary_line()
        );
        pages.extend(batch_pages);
    }

    pages.sort_by(|a, b| a.title.cmp(&b.title));
    let mut dedup: Vec<WikiPage> = Vec::new();
    let mut seen = BTreeSet::new();
    for p in pages {
        if seen.insert(page_key(&p.title)) {
            dedup.push(p);
        }
    }
    eprintln!(
        "[wiki] {} complete: {} page(s) [{}]",
        label,
        dedup.len(),
        fetcher.summary_line()
    );
    Ok(dedup)
}

/// Backwards-compatible entry point: serialized, rate-limited, retrying fetch
/// with links and no disk cache unless GLAS_WIKI_CACHE_DIR is set.
pub fn fetch_wiki_pages(
    client: &reqwest::blocking::Client,
    titles: &[String],
) -> Result<Vec<WikiPage>> {
    let config = WikiFetchConfig::from_env();
    let mut fetcher = WikiFetcher::with_client(client.clone(), config);
    fetch_wiki_pages_with_fetcher(&mut fetcher, titles, true, None, "wiki")
}

/// Deterministic default sampling seed (ASCII "glas") for Wikipedia link
/// shuffling and 1-hop expansion.
pub const DEFAULT_SAMPLING_SEED: u64 = 0x676c6173;

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// Reproducibly derive a per-article PRNG seed from the global sampling seed
/// and the stable source document key (`slug(title)`).
pub fn derive_link_shuffle_seed(global_sampling_seed: u64, source_doc_key: &str) -> u64 {
    let mut state = global_sampling_seed
        ^ fnv1a64(source_doc_key.as_bytes())
        ^ 0x9e3779b97f4a7c15;
    splitmix64_next(&mut state)
}

/// Return the complete eligible outgoing link list of one page, deterministically
/// shuffled with a PRNG seeded from the global seed and the source document key.
/// No alphabetical truncation occurs here; filtering keeps only the existing
/// noise rules and empty titles.
pub fn shuffled_eligible_links(
    page: &WikiPage,
    global_sampling_seed: u64,
) -> Vec<String> {
    let mut links: Vec<String> = page
        .links
        .iter()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !is_noisy_wiki_link(l))
        .map(|l| l.to_string())
        .collect();
    let doc_key = slug(&page.title);
    let mut rng_state = derive_link_shuffle_seed(global_sampling_seed, &doc_key);
    // Fisher-Yates over the complete list (uniform over all permutations,
    // including duplicates if MediaWiki returned any).
    if links.len() > 1 {
        for i in (1..links.len()).rev() {
            let j = (splitmix64_next(&mut rng_state) % (i as u64 + 1)) as usize;
            links.swap(i, j);
        }
    }
    links
}

/// Interleave outgoing wikilinks round-robin across all seed pages after
/// deterministically shuffling each page's complete eligible outgoing link
/// list. Global deduplication/seen filtering happens only during round-robin
/// selection, after shuffling.
pub fn round_robin_link_titles_seeded(
    pages: &[WikiPage],
    seen: &BTreeSet<String>,
    limit: usize,
    sampling_seed: u64,
) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if limit == 0 || pages.is_empty() {
        return out;
    }
    let shuffled: Vec<Vec<String>> = pages
        .iter()
        .map(|p| shuffled_eligible_links(p, sampling_seed))
        .collect();
    let mut taken: BTreeSet<String> = seen
        .iter()
        .map(|s| s.trim().to_lowercase())
        .collect();
    let mut cursors: Vec<usize> = vec![0; pages.len()];
    loop {
        let mut progressed = false;
        for (pi, page_links) in shuffled.iter().enumerate() {
            if out.len() >= limit {
                return out;
            }
            while cursors[pi] < page_links.len() {
                let link = &page_links[cursors[pi]];
                cursors[pi] += 1;
                if is_noisy_wiki_link(link) {
                    continue;
                }
                let key = link.trim().to_lowercase();
                if key.is_empty() || !taken.insert(key) {
                    continue;
                }
                out.push(link.trim().to_string());
                progressed = true;
                break;
            }
        }
        if !progressed {
            break;
        }
    }
    out
}

/// Backwards-compatible wrapper using the deterministic default sampling seed.
pub fn round_robin_link_titles(
    pages: &[WikiPage],
    seen: &BTreeSet<String>,
    limit: usize,
) -> Vec<String> {
    round_robin_link_titles_seeded(pages, seen, limit, DEFAULT_SAMPLING_SEED)
}

/// Page budget scales with --limit (no arbitrary 900-page hard cap), while
/// preserving the minimum floor and always leaving room for every seed article.
pub fn seed_max_pages(limit: usize, seed_count: usize) -> usize {
    (limit / 6).max(120).max(seed_count)
}

pub fn seed_wikipedia(out_dir: &Path, limit: usize) -> Result<usize> {
    seed_wikipedia_with_seed(out_dir, limit, DEFAULT_SAMPLING_SEED)
}

pub fn seed_wikipedia_with_seed(
    out_dir: &Path,
    limit: usize,
    sampling_seed: u64,
) -> Result<usize> {
    fs::create_dir_all(out_dir)?;
    let embedder = OpenAiEmbedder::new(&out_dir.join("embed_cache.sqlite"))?.ok_or_else(|| {
        GlasError::msg(
            "OPENROUTER_API_KEY is required for `glas seed` embedding (set OPENROUTER_API_KEY=...; OPENAI_API_KEY is accepted as fallback)",
        )
    })?;
    let embed_model = embedder.model().to_string();

    let mut wiki_config = WikiFetchConfig::from_env();
    if wiki_config.cache_dir.is_none() {
        wiki_config.cache_dir = Some(out_dir.join("wiki_cache"));
    }
    let cache_dir_show = wiki_config
        .cache_dir
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "(disabled)".to_string());
    let mut fetcher = WikiFetcher::new(wiki_config)?;
    eprintln!(
        "[wiki] user-agent: {}",
        fetcher.config.user_agent
    );
    eprintln!(
        "[wiki] rate limit: {}ms between requests; max retries: {}; cache: {}",
        fetcher.config.min_interval.as_millis(),
        fetcher.config.max_retries,
        cache_dir_show
    );

    let seed_titles: Vec<String> = SEED_ARTICLES.iter().map(|s| s.to_string()).collect();
    let max_pages = seed_max_pages(limit, seed_titles.len());
    let link_budget = max_pages.saturating_sub(seed_titles.len());
    eprintln!(
        "[seed] sampling seed: {} (deterministic; override with --sampling-seed <u64>)",
        sampling_seed
    );
    eprintln!(
        "[seed] fetching {} seed articles (max pages {}, 1-hop budget {})...",
        seed_titles.len(),
        max_pages,
        link_budget
    );
    // Fetch complete links for all seeds (never truncated before shuffling),
    // then select the 1-hop horizon round-robin after per-page deterministic
    // shuffling.
    let seed_pages = fetch_wiki_pages_with_fetcher(
        &mut fetcher,
        &seed_titles,
        true,
        None,
        "seed",
    )?;
    let resolved_seeds = seed_pages.len();
    eprintln!(
        "[seed] fetched {}/{} seed pages (resolved seeds {}/{}) [{}]",
        resolved_seeds,
        seed_titles.len(),
        resolved_seeds,
        seed_titles.len(),
        fetcher.summary_line()
    );
    let mut pages = seed_pages;
    let mut seen: BTreeSet<String> = pages.iter().map(|p| page_key(&p.title)).collect();

    // Expand one hop round-robin across ALL seed pages, bounded deterministically.
    let room = max_pages.saturating_sub(pages.len());
    let link_titles =
        round_robin_link_titles_seeded(&pages, &seen, room, sampling_seed);
    if !link_titles.is_empty() {
        eprintln!(
            "[seed] fetching {} 1-hop page(s) with links for full cross-link graph...",
            link_titles.len()
        );
        // Fetch outgoing links for 1-hop pages too so build_wiki_links can record
        // edges between ANY two loaded pages (including backlink queries).
        let extra = fetch_wiki_pages_with_fetcher(
            &mut fetcher,
            &link_titles,
            true,
            None,
            "1-hop",
        )?;
        // Preserve the shuffled selection order instead of fetching's sorted
        // title order so any downstream truncation cannot reintroduce alpha bias.
        let mut extra_by_key: HashMap<String, WikiPage> = extra
            .into_iter()
            .map(|p| (page_key(&p.title), p))
            .collect();
        for title in &link_titles {
            if let Some(p) = extra_by_key.remove(&page_key(title)) {
                if seen.insert(page_key(&p.title)) {
                    pages.push(p);
                }
            }
        }
        let mut leftovers: Vec<WikiPage> = extra_by_key.into_values().collect();
        leftovers.sort_by(|a, b| a.title.cmp(&b.title));
        for p in leftovers {
            if seen.insert(page_key(&p.title)) {
                pages.push(p);
            }
        }
    }
    eprintln!(
        "[seed] Wikipedia ingestion summary: {} pages, {}",
        pages.len(),
        fetcher.summary_line()
    );
    if pages.is_empty() {
        return Err(GlasError::msg("Wikipedia returned no pages"));
    }
    eprintln!("[seed] fetched {}/{} pages", pages.len(), pages.len());

    // Chunk pages into beads with a fair per-article cap (12 chunks) and
    // round-robin chunk placement across pages so truncation never favors an
    // alphabetical prefix of pages.
    const MAX_CHUNKS_PER_ARTICLE: usize = 12;
    let mut per_page_chunks: Vec<(usize, Option<i32>, Vec<(String, String)>)> = Vec::new();
    for (pi, p) in pages.iter().enumerate() {
        let chunks = chunk_text(&p.extract);
        if chunks.is_empty() {
            // All usable prose was filtered out (e.g. only bibliography/noise).
            continue;
        }
        per_page_chunks.push((
            pi,
            extract_year(&p.extract),
            chunks.into_iter().take(MAX_CHUNKS_PER_ARTICLE).collect(),
        ));
    }
    let mut raw: Vec<RawBead> = Vec::new();
    let mut page_lead_local: HashMap<String, usize> = HashMap::new();
    let mut cursors: Vec<usize> = vec![0; per_page_chunks.len()];
    'chunk_round_robin: loop {
        let mut progressed = false;
        for (ci, (pi, doc_year, chunks)) in per_page_chunks.iter().enumerate() {
            if raw.len() >= limit {
                break 'chunk_round_robin;
            }
            if cursors[ci] >= chunks.len() {
                continue;
            }
            let p = &pages[*pi];
            let doc_key = slug(&p.title);
            if cursors[ci] == 0 {
                page_lead_local.insert(p.title.to_lowercase(), raw.len());
            }
            let (section, chunk) = &chunks[cursors[ci]];
            cursors[ci] += 1;
            raw.push(RawBead {
                doc_key,
                title: p.title.clone(),
                section: section.clone(),
                year: extract_year(chunk).or(*doc_year),
                source_url: p.url.clone(),
                snippet: truncate_chars(chunk, 180),
                full_text: chunk.clone(),
                vector: None,
                model: None,
            });
            progressed = true;
        }
        if !progressed {
            break;
        }
    }
    if raw.len() > limit {
        raw.truncate(limit);
    }
    eprintln!(
        "[seed] chunked {} page(s) -> {} bead(s) (cap {} chunks/article, round-robin)",
        pages.len(),
        raw.len(),
        MAX_CHUNKS_PER_ARTICLE
    );

    let links = build_wiki_links(&pages, &raw, &page_lead_local);

    let texts: Vec<String> = raw.iter().map(|r| r.full_text.clone()).collect();
    let (vectors, embed_stats) = embedder.embed_with_progress_and_stats(&texts)?;
    let mut items = Vec::with_capacity(raw.len());
    for (r, v) in raw.into_iter().zip(vectors.into_iter()) {
        let v = normalize(&v);
        items.push(NewBead {
            doc_key: r.doc_key,
            title: r.title,
            section: r.section,
            year: r.year,
            source_url: r.source_url,
            snippet: r.snippet,
            full_text: r.full_text,
            model: embed_model.clone(),
            vector: v,
        });
    }
    let rebuilt = rebuild_cartridge_preserving(out_dir, &items, &links)?;
    print_seed_stats(
        &rebuilt,
        links.len(),
        resolved_seeds,
        seed_titles.len(),
        &embed_stats,
    );
    Ok(rebuilt.data.len())
}

fn print_seed_stats(
    rebuilt: &Cartridge,
    link_count: usize,
    resolved_seeds: usize,
    seed_total: usize,
    embed_stats: &EmbeddingStats,
) {
    let mut doc_titles: BTreeMap<String, String> = BTreeMap::new();
    for bead in &rebuilt.data.beads {
        doc_titles
            .entry(bead.doc_key.clone())
            .or_insert_with(|| bead.title.clone());
    }
    let bead_count = rebuilt.data.len();
    let doc_count = doc_titles.len();
    let mut letters: BTreeMap<char, usize> = BTreeMap::new();
    for title in doc_titles.values() {
        let ch = title
            .chars()
            .find(|c| c.is_alphabetic())
            .map(|c| c.to_ascii_uppercase())
            .unwrap_or('#');
        *letters.entry(ch).or_insert(0) += 1;
    }
    let dist = letters
        .iter()
        .map(|(ch, n)| format!("{}={}", ch, n))
        .collect::<Vec<_>>()
        .join(" ");
    let abc = ['A', 'B', 'C']
        .iter()
        .filter_map(|c| letters.get(c))
        .sum::<usize>();
    let abc_pct = if doc_count > 0 {
        (abc as f64) * 100.0 / (doc_count as f64)
    } else {
        0.0
    };
    eprintln!(
        "[seed] final corpus stats: documents={} beads={} links={} resolved seeds={}/{} embedding cache hits={}/{}",
        doc_count,
        bead_count,
        link_count,
        resolved_seeds,
        seed_total,
        embed_stats.cache_hits,
        embed_stats.total
    );
    eprintln!(
        "[seed] initial-letter distribution: {} (A+B+C share {:.1}%)",
        dist, abc_pct
    );
}

fn build_wiki_links(
    pages: &[WikiPage],
    raw: &[RawBead],
    page_lead_local: &HashMap<String, usize>,
) -> Vec<NewLink> {
    let lead_local: HashMap<String, usize> = page_lead_local.clone();
    let mut links = Vec::new();
    let mut seen_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    for p in pages {
        let from_local = match lead_local.get(&p.title.to_lowercase()) {
            Some(idx) => *idx,
            None => continue,
        };
        if from_local >= raw.len() {
            continue;
        }
        for target in &p.links {
            let to_local = lead_local.get(&target.to_lowercase());
            if let Some(to) = to_local {
                if *to != from_local
                    && *to < raw.len()
                    && seen_pairs.insert((from_local, *to))
                {
                    links.push(NewLink {
                        from_id: from_local,
                        to_id: *to,
                        kind: "wikilink".to_string(),
                    });
                }
            }
        }
    }
    links
}

#[allow(dead_code)]
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    dot(a, b)
}
