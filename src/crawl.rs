use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use reqwest::blocking::Client;
use rusqlite::{params, Connection, OpenFlags};
use scraper::{ElementRef, Html, Selector};
use serde_json::{json, Value};
use url::Url;

use crate::algebra::{self, Crystal, LawMode};
use crate::cartridge::CartridgeData;
use crate::ingest;
use crate::pdf;
use crate::prepare::{self, JevScorer};
use crate::{GlasError, Result};

pub const CRAWL_SKIP_EXTENSIONS: &[&str] = &[
    ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".mp3", ".mp4", ".wav", ".zip",
    ".tar", ".gz",
];

pub const CRAWL_SKIP_DOMAINS: &[&str] = &[
    "youtube.com",
    "youtu.be",
    "vimeo.com",
    "player.fm",
    "open.spotify.com",
    "podcasts.apple.com",
    "x.com",
    "twitter.com",
    "facebook.com",
    "instagram.com",
    "tiktok.com",
    "reddit.com",
];

const MIN_PAGE_WORDS: usize = 150;

const WIKI_SKIP_NAMESPACES: &[&str] = &[
    "special",
    "file",
    "help",
    "category",
    "talk",
    "wikipedia",
    "template",
    "portal",
    "draft",
    "module",
    "mediawiki",
    "user",
    "book",
    "timedtext",
    "media",
    "gadget",
    "topic",
    "wikimedia",
];

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push(hi * 16 + lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn urlencode_component(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.as_bytes() {
        let keep = b.is_ascii_alphanumeric() || matches!(*b, b'-' | b'_' | b'.' | b'~');
        if keep {
            out.push(*b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

fn is_noise_wikipedia_link(title: &str) -> bool {
    let lower = title.trim().to_lowercase();
    lower.starts_with("list of ")
        || lower.starts_with("outline of ")
        || lower.starts_with("index of ")
        || lower.contains("(disambiguation)")
        || matches!(
            lower.as_str(),
            "isbn (identifier)"
                | "doi (identifier)"
                | "wayback machine"
                | "issn"
                | "oclc"
                | "pubmed"
        )
}

/// Returns `(language, title)` when `url` points at a Wikipedia article
/// (`https://<lang>.wikipedia.org/wiki/<Title>`), excluding project and
/// special namespaces such as `Special:`, `File:`, `Help:`, `Category:`,
/// `Talk:` and `Wikipedia:`.
pub fn wikipedia_article_url(url: &str) -> Option<(String, String)> {
    let u = Url::parse(url).ok()?;
    let host = u.host_str()?.to_ascii_lowercase();
    let host = host.strip_prefix("www.").unwrap_or(&host).to_string();
    let lang_raw = host.strip_suffix(".wikipedia.org")?;
    let lang = lang_raw.strip_suffix(".m").unwrap_or(lang_raw);
    if lang.is_empty() || lang.contains('.') {
        return None;
    }
    let mut segs = u.path_segments()?;
    if segs.next()? != "wiki" {
        return None;
    }
    let rest: Vec<&str> = segs.filter(|s| !s.is_empty()).collect();
    if rest.is_empty() {
        return None;
    }
    let decoded = percent_decode(&rest.join("/"));
    let title = decoded.replace('_', " ").trim().to_string();
    if title.is_empty() {
        return None;
    }
    if let Some((ns, _)) = title.split_once(':') {
        let ns = ns.trim().to_ascii_lowercase();
        if WIKI_SKIP_NAMESPACES.contains(&ns.as_str()) || ns.ends_with(" talk") {
            return None;
        }
    }
    Some((lang.to_string(), title))
}

fn wiki_user_agent() -> String {
    let contact = ["GLAS_WIKI_CONTACT", "WIKI_CONTACT", "GLAS_CONTACT"]
        .iter()
        .find_map(|k| {
            std::env::var(k)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        })
        .unwrap_or_else(|| {
            "unconfigured; set GLAS_WIKI_CONTACT=you@example.com or your URL".to_string()
        });
    std::env::var("GLAS_WIKI_USER_AGENT")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| {
            format!(
                "glas/{} (Glasperlenspiel deterministic web crawler; contact: {})",
                env!("CARGO_PKG_VERSION"),
                contact
            )
        })
}

fn fetch_wikipedia_extract(
    client: &Client,
    lang: &str,
    title: &str,
    original_url: &str,
) -> Result<FetchedPage> {
    let api_url = format!(
        "https://{}.wikipedia.org/w/api.php?action=query&prop=extracts%7Cinfo%7Clinks&explaintext=1&inprop=url&plnamespace=0&pllimit=max&redirects=1&format=json&titles={}",
        lang,
        urlencode_component(title)
    );
    let resp = client
        .get(&api_url)
        .header(reqwest::header::USER_AGENT, wiki_user_agent())
        .send()?;
    let status = resp.status().as_u16();
    let text = resp.text().unwrap_or_default();
    if !(200..300).contains(&status) {
        return Ok(FetchedPage {
            status,
            content_type: "text/plain; charset=utf-8".to_string(),
            final_url: original_url.to_string(),
            body: String::new(),
            body_bytes: None,
            extra_anchors: Vec::new(),
            page_title: None,
        });
    }
    let parsed: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    let pages = parsed.pointer("/query/pages").and_then(|v| v.as_object());
    let mut extract = String::new();
    let mut resolved_url = original_url.to_string();
    let mut extra_anchors = Vec::new();
    let mut page_title = None;
    if let Some(obj) = pages {
        if let Some(page) = obj.values().next() {
            if let Some(e) = page.get("extract").and_then(|v| v.as_str()) {
                extract = e.replace("\r\n", "\n");
            }
            page_title = page
                .get("title")
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            if let Some(u) = page.get("fullurl").and_then(|v| v.as_str()) {
                if !u.trim().is_empty() {
                    resolved_url = u.to_string();
                }
            }
            if let Some(links) = page.get("links").and_then(|v| v.as_array()) {
                for link in links {
                    let Some(link_title) = link.get("title").and_then(|v| v.as_str()) else {
                        continue;
                    };
                    if is_noise_wikipedia_link(link_title) {
                        continue;
                    }
                    let encoded = urlencode_component(&link_title.replace(' ', "_"));
                    let target = format!("https://{}.wikipedia.org/wiki/{}", lang, encoded);
                    let Some(canon) = canonicalize_url(&target) else {
                        continue;
                    };
                    extra_anchors.push(AnchorCandidate {
                        target_url: canon,
                        anchor_text: link_title.to_string(),
                        surrounding_context: String::new(),
                    });
                }
            }
        }
    }
    Ok(FetchedPage {
        status: 200,
        content_type: "text/plain; charset=utf-8".to_string(),
        final_url: resolved_url,
        body: extract,
        body_bytes: None,
        extra_anchors,
        page_title,
    })
}

#[derive(Clone, Debug)]
pub struct SteerTarget {
    pub crystal: Crystal,
    pub data: Arc<CartridgeData>,
    pub mode: LawMode,
    pub cartridge_dir: PathBuf,
}

#[derive(Clone, Debug)]
pub struct CrawlOptions {
    pub out: PathBuf,
    pub rejected_out: Option<PathBuf>,
    pub cartridge: Option<PathBuf>,
    pub depth: usize,
    pub max_pages: usize,
    pub same_domain: bool,
    pub skip_existing: bool,
    pub jev_gate: bool,
    pub rubric: String,
    pub min_score: f32,
    pub focus: Option<String>,
    pub steer: Option<SteerTarget>,
    pub cache_dir: Option<PathBuf>,
}

impl CrawlOptions {
    pub fn rejected_path(&self) -> PathBuf {
        self.rejected_out
            .clone()
            .unwrap_or_else(|| PathBuf::from(format!("{}.rejected.jsonl", self.out.display())))
    }

    pub fn cache_path(&self) -> PathBuf {
        if let Some(dir) = &self.cache_dir {
            return dir.join("crawl_cache.sqlite");
        }
        let dir = self
            .out
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        dir.join("crawl_cache.sqlite")
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CrawlSummary {
    pub pages_fetched: usize,
    pub kept_docs: usize,
    pub kept_chunks: usize,
    pub rejected: usize,
    pub links_resolved: usize,
    pub jev_cache_hits: usize,
    pub jev_fetched: usize,
    pub top_docs: Vec<(String, Option<f32>, Option<f32>)>,
}

struct CrawlProgress {
    enabled: bool,
    state: Arc<Mutex<String>>,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl CrawlProgress {
    fn new(enabled: bool) -> Self {
        let state = Arc::new(Mutex::new(String::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let handle = if enabled {
            let state = Arc::clone(&state);
            let stop = Arc::clone(&stop);
            Some(thread::spawn(move || {
                const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
                let started = std::time::Instant::now();
                let mut frame = 0usize;
                while !stop.load(Ordering::Relaxed) {
                    if let Ok(line) = state.lock() {
                        if !line.is_empty() {
                            eprint!(
                                "\r\x1b[2K{} {} · {}",
                                FRAMES[frame % FRAMES.len()],
                                *line,
                                crate::engine::format_elapsed_short(started.elapsed())
                            );
                            let _ = io::stderr().flush();
                        }
                    }
                    frame = frame.wrapping_add(1);
                    thread::sleep(Duration::from_millis(90));
                }
            }))
        } else {
            None
        };
        Self {
            enabled,
            state,
            stop,
            handle,
        }
    }

    fn set(&self, text: impl Into<String>) {
        if !self.enabled {
            return;
        }
        if let Ok(mut line) = self.state.lock() {
            *line = text.into();
        }
    }

    fn clear_line(&self) {
        if self.enabled {
            eprint!("\r\x1b[2K");
            let _ = io::stderr().flush();
        }
    }
}

impl Drop for CrawlProgress {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        self.clear_line();
    }
}

fn compact_url_for_progress(raw: &str) -> String {
    let short = if let Ok(u) = Url::parse(raw) {
        let host = u.host_str().unwrap_or("");
        let path = u.path().trim_end_matches('/');
        if path.is_empty() {
            host.to_string()
        } else {
            format!("{}{}", host, path)
        }
    } else {
        raw.to_string()
    };
    if short.chars().count() > 48 {
        let tail: String = short
            .chars()
            .rev()
            .take(45)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        format!("…{}", tail)
    } else {
        short
    }
}

#[derive(Clone, Debug)]
pub struct FetchedPage {
    pub status: u16,
    pub content_type: String,
    pub final_url: String,
    pub body: String,
    pub body_bytes: Option<Vec<u8>>,
    pub extra_anchors: Vec<AnchorCandidate>,
    pub page_title: Option<String>,
}

impl FetchedPage {
    pub fn raw_bytes(&self) -> &[u8] {
        self.body_bytes
            .as_deref()
            .unwrap_or_else(|| self.body.as_bytes())
    }
}

pub trait PageFetcher {
    fn fetch(&self, url: &str) -> Result<FetchedPage>;
}

pub struct ReqwestFetcher {
    client: Client,
}

impl ReqwestFetcher {
    pub fn new() -> Result<Self> {
        let client = Client::builder()
            .user_agent("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
            .timeout(std::time::Duration::from_secs(30))
            .build()?;
        Ok(Self { client })
    }
}

impl PageFetcher for ReqwestFetcher {
    fn fetch(&self, url: &str) -> Result<FetchedPage> {
        // Wikipedia article pages are JS-heavy HTML shells for an HTML
        // scraper; pull clean plain text through the MediaWiki Action API.
        if let Some((lang, title)) = wikipedia_article_url(url) {
            return fetch_wikipedia_extract(&self.client, &lang, &title, url);
        }
        let resp = self.client.get(url).send()?;
        let status = resp.status().as_u16();
        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let final_url = resp.url().to_string();
        let bytes = resp.bytes().unwrap_or_default().to_vec();
        let body = String::from_utf8_lossy(&bytes).into_owned();
        Ok(FetchedPage {
            status,
            content_type,
            final_url,
            body,
            body_bytes: Some(bytes),
            extra_anchors: Vec::new(),
            page_title: None,
        })
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct AnchorCandidate {
    pub target_url: String,
    pub anchor_text: String,
    pub surrounding_context: String,
}

#[derive(Clone, Debug)]
struct CrawledDoc {
    doc_key: String,
    title: String,
    year: Option<i32>,
    source_url: String,
    full_text: String,
    pages: Vec<ExtractedPage>,
    anchors: Vec<AnchorCandidate>,
    resolved_links: Vec<String>,
    jev_score: Option<f32>,
    steer_score: Option<f32>,
}

#[derive(Clone, Debug)]
struct RejectedItem {
    doc_key: String,
    title: String,
    reason: String,
    jev_score: Option<f32>,
    full_text: String,
    source_url: String,
}

struct CrawlCache {
    conn: Connection,
}

impl CrawlCache {
    fn open(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let conn = Connection::open(path)?;
        conn.execute_batch(
            "            CREATE TABLE IF NOT EXISTS http_cache (
                url TEXT PRIMARY KEY,
                status INTEGER NOT NULL,
                content_type TEXT NOT NULL,
                final_url TEXT NOT NULL,
                body TEXT NOT NULL,
                body_blob BLOB,
                fetched_at INTEGER NOT NULL,
                extra_anchors TEXT NOT NULL DEFAULT '[]',
                page_title TEXT
            );
            CREATE TABLE IF NOT EXISTS jev_cache (
                model TEXT NOT NULL,
                rubric TEXT NOT NULL,
                key TEXT NOT NULL,
                score REAL NOT NULL,
                PRIMARY KEY(model, rubric, key)
            );",
        )?;
        // Existing crawl caches predate extra_anchors; add the column lazily.
        let _ = conn.execute(
            "ALTER TABLE http_cache ADD COLUMN extra_anchors TEXT NOT NULL DEFAULT '[]'",
            [],
        );
        let _ = conn.execute("ALTER TABLE http_cache ADD COLUMN body_blob BLOB", []);
        let _ = conn.execute("ALTER TABLE http_cache ADD COLUMN page_title TEXT", []);
        Ok(Self { conn })
    }

    fn get_http(&self, url: &str) -> Result<Option<FetchedPage>> {
        let mut stmt = self.conn.prepare(
            "SELECT status, content_type, final_url, body, extra_anchors, body_blob, page_title FROM http_cache WHERE url = ?1",
        )?;
        let mut rows = stmt.query(params![url])?;
        if let Some(row) = rows.next()? {
            let raw_anchors: String = row.get(4).unwrap_or_else(|_| "[]".to_string());
            let extra_anchors = serde_json::from_str(&raw_anchors).unwrap_or_default();
            let body_bytes: Option<Vec<u8>> = row.get(5).ok().flatten();
            let page_title: Option<String> = row.get(6).ok().flatten();
            Ok(Some(FetchedPage {
                status: row.get::<_, i64>(0)? as u16,
                content_type: row.get(1)?,
                final_url: row.get(2)?,
                body: row.get(3)?,
                body_bytes,
                extra_anchors,
                page_title,
            }))
        } else {
            Ok(None)
        }
    }

    fn put_http(&self, url: &str, page: &FetchedPage) -> Result<()> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let extra_anchors = serde_json::to_string(&page.extra_anchors)
            .unwrap_or_else(|_| "[]".to_string());
        self.conn.execute(
            "INSERT OR REPLACE INTO http_cache (url, status, content_type, final_url, body, fetched_at, extra_anchors, body_blob, page_title)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                url,
                page.status as i64,
                page.content_type,
                page.final_url,
                page.body,
                now,
                extra_anchors,
                page.body_bytes.as_deref(),
                page.page_title.as_deref()
            ],
        )?;
        Ok(())
    }

    fn get_jev(&self, model: &str, rubric: &str, key: &str) -> Result<Option<f32>> {
        let mut stmt = self.conn.prepare(
            "SELECT score FROM jev_cache WHERE model = ?1 AND rubric = ?2 AND key = ?3",
        )?;
        let mut rows = stmt.query(params![model, rubric, key])?;
        if let Some(row) = rows.next()? {
            Ok(Some(row.get::<_, f64>(0)? as f32))
        } else {
            Ok(None)
        }
    }

    fn put_jev(&self, model: &str, rubric: &str, key: &str, score: f32) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO jev_cache (model, rubric, key, score) VALUES (?1, ?2, ?3, ?4)",
            params![model, rubric, key, score as f64],
        )?;
        Ok(())
    }
}

#[derive(Default)]
struct ExistingIndex {
    doc_keys: HashSet<String>,
    urls: HashMap<String, (String, String)>,
    by_norm: HashMap<String, String>,
}

impl ExistingIndex {
    fn load(cartridge: Option<&Path>) -> Result<Self> {
        let mut idx = ExistingIndex::default();
        let Some(dir) = cartridge else {
            return Ok(idx);
        };
        let meta = dir.join("meta.sqlite");
        if !meta.exists() {
            return Ok(idx);
        }
        let conn = Connection::open_with_flags(&meta, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        let mut stmt =
            conn.prepare("SELECT DISTINCT doc_key, title, source_url FROM beads")?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, Option<String>>(0)?.unwrap_or_default(),
                r.get::<_, Option<String>>(1)?.unwrap_or_default(),
                r.get::<_, Option<String>>(2)?.unwrap_or_default(),
            ))
        })?;
        for row in rows {
            let (doc_key, title, source_url) = row?;
            if doc_key.is_empty() {
                continue;
            }
            idx.doc_keys.insert(doc_key.to_lowercase());
            idx.by_norm
                .entry(normalize_ref(&doc_key))
                .or_insert_with(|| doc_key.clone());
            if !title.is_empty() {
                idx.by_norm
                    .entry(normalize_ref(&title))
                    .or_insert_with(|| doc_key.clone());
            }
            if let Some(canon) = canonicalize_crawl_url(&source_url) {
                idx.urls
                    .entry(canon)
                    .or_insert_with(|| (doc_key.clone(), title.clone()));
            }
            idx.urls
                .entry(source_url)
                .or_insert_with(|| (doc_key.clone(), title));
        }
        Ok(idx)
    }
}

pub fn read_url_list_file(path: &Path) -> Result<Vec<String>> {
    let text = fs::read_to_string(path).map_err(|e| {
        GlasError::msg(format!(
            "--from-file: failed to read {}: {}",
            path.display(),
            e
        ))
    })?;
    let mut urls = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let mut t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some(pos) = t.find(" #") {
            t = t[..pos].trim();
        }
        for part in t.split_whitespace() {
            let u = part.trim_matches(|c| c == '"' || c == '\'');
            if !(u.starts_with("http://") || u.starts_with("https://")) {
                return Err(GlasError::msg(format!(
                    "--from-file {} line {}: expected http(s) URL, got '{}'",
                    path.display(),
                    idx + 1,
                    part
                )));
            }
            urls.push(u.to_string());
        }
    }
    if urls.is_empty() {
        return Err(GlasError::msg(format!(
            "--from-file {}: no URLs found",
            path.display()
        )));
    }
    Ok(urls)
}

fn validate_crawl_opts(opts: &CrawlOptions, jev: Option<&dyn JevScorer>) -> Result<()> {
    if opts.max_pages == 0 {
        return Err(GlasError::msg("--max-pages must be greater than zero"));
    }
    if opts.jev_gate && jev.is_none() {
        return Err(GlasError::msg(
            "JEV_API_KEY (or TYPESAFE_API_KEY) is required when --jev-gate is enabled",
        ));
    }
    if opts.focus.is_some() && jev.is_none() {
        return Err(GlasError::msg(
            "JEV_API_KEY (or TYPESAFE_API_KEY) is required for --focus link prioritization",
        ));
    }
    Ok(())
}

fn canonicalize_crawl_seeds(seeds: &[String]) -> Result<Vec<String>> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for raw in seeds {
        if raw.starts_with("glas://") || raw.starts_with("file://") {
            continue;
        }
        let Some(canon) = canonicalize_crawl_url(raw) else {
            continue;
        };
        if is_filtered_url_allowing_pdf(&canon) {
            continue;
        }
        if seen.insert(canon.clone()) {
            out.push(canon);
        }
    }
    if out.is_empty() {
        return Err(GlasError::msg(
            "no crawlable http(s) seed URLs after filtering",
        ));
    }
    Ok(out)
}

fn anchor_embed_text(cand: &AnchorCandidate) -> String {
    let ctx = truncate_chars(&cand.surrounding_context, 240);
    let raw = if ctx.trim().is_empty() {
        cand.anchor_text.clone()
    } else {
        format!("{} — {}", cand.anchor_text, ctx)
    };
    truncate_chars(&raw, 420)
}

fn score_anchors_with_steer(
    candidates: Vec<AnchorCandidate>,
    steer: &SteerTarget,
) -> Result<Vec<(f32, AnchorCandidate)>> {
    let texts: Vec<String> = candidates.iter().map(anchor_embed_text).collect();
    let (vecs, _model) =
        ingest::embed_texts_for_cartridge(&steer.cartridge_dir, steer.data.dim, &texts)?;
    if vecs.len() != candidates.len() {
        return Err(GlasError::msg(format!(
            "link steer embedding returned {} vector(s) for {} link(s)",
            vecs.len(),
            candidates.len()
        )));
    }
    let mut scored: Vec<(f32, AnchorCandidate)> = Vec::with_capacity(candidates.len());
    for (cand, vec) in candidates.into_iter().zip(vecs.iter()) {
        let score =
            algebra::score_external_vector(&steer.crystal, &steer.data, vec, steer.mode);
        scored.push((score, cand));
    }
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.target_url.cmp(&b.1.target_url))
    });
    Ok(scored)
}

pub fn crawl_url(url: &str, opts: &CrawlOptions, jev: Option<&dyn JevScorer>) -> Result<CrawlSummary> {
    crawl_urls(&[url.to_string()], opts, jev)
}

pub fn crawl_urls(
    seeds: &[String],
    opts: &CrawlOptions,
    jev: Option<&dyn JevScorer>,
) -> Result<CrawlSummary> {
    let fetcher = ReqwestFetcher::new()?;
    crawl_urls_with_fetcher(seeds, opts, &fetcher, jev)
}

pub fn crawl_url_with_fetcher(
    seed_url: &str,
    opts: &CrawlOptions,
    fetcher: &dyn PageFetcher,
    jev: Option<&dyn JevScorer>,
) -> Result<CrawlSummary> {
    crawl_urls_with_fetcher(&[seed_url.to_string()], opts, fetcher, jev)
}

pub fn crawl_urls_with_fetcher(
    seeds: &[String],
    opts: &CrawlOptions,
    fetcher: &dyn PageFetcher,
    jev: Option<&dyn JevScorer>,
) -> Result<CrawlSummary> {
    validate_crawl_opts(opts, jev)?;
    let seeds = canonicalize_crawl_seeds(seeds)?;
    let mut seed_hosts: HashSet<String> = HashSet::new();
    for seed in &seeds {
        let parsed =
            Url::parse(seed).map_err(|e| GlasError::msg(format!("invalid seed URL: {}", e)))?;
        seed_hosts.insert(parsed.host_str().unwrap_or("").to_lowercase());
    }
    let seed = seeds[0].clone();

    if let Some(parent) = opts.out.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    if let Some(parent) = opts.rejected_path().parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let cache = CrawlCache::open(&opts.cache_path())?;
    let existing = ExistingIndex::load(opts.cartridge.as_deref())?;
    let progress = CrawlProgress::new(false);
    progress.set(format!("crawl starting · {}", compact_url_for_progress(&seed)));

    let mut rejected: Vec<RejectedItem> = Vec::new();
    let mut docs: Vec<CrawledDoc> = Vec::new();
    let mut used_doc_keys: HashSet<String> = HashSet::new();
    let mut used_source_urls: HashSet<String> = HashSet::new();
    let mut seen_urls: HashSet<String> = HashSet::new();
    let mut queue: VecDeque<(String, usize)> = VecDeque::new();
    let mut pages_fetched = 0usize;
    let mut jev_cache_hits = 0usize;
    let mut jev_fetched = 0usize;
    let mut jev_checked = 0usize;
    let mut steer_scores_by_url: HashMap<String, f32> = HashMap::new();

    for seed in &seeds {
        if seen_urls.contains(seed) {
            continue;
        }
        if opts.skip_existing {
            if let Some((dk, title)) = existing.urls.get(seed) {
                if opts.depth > 0 && opts.max_pages > 1 {
                    // Existing hub/index pages still need to be traversed so their
                    // outgoing links can surface new articles.
                    seen_urls.insert(seed.clone());
                    queue.push_back((seed.clone(), 0));
                } else {
                    rejected.push(RejectedItem {
                        doc_key: dk.clone(),
                        title: title.clone(),
                        reason: "existing_source_url".to_string(),
                        jev_score: None,
                        full_text: String::new(),
                        source_url: seed.clone(),
                    });
                }
                continue;
            }
        }
        seen_urls.insert(seed.clone());
        queue.push_back((seed.clone(), 0));
    }

    while !queue.is_empty() {
        if pages_fetched >= opts.max_pages {
            break;
        }
        let wave_depth = queue.front().map(|(_, d)| *d).unwrap_or(0);
        let mut wave: Vec<String> = Vec::new();
        while let Some((u, d)) = queue.pop_front() {
            if d != wave_depth {
                queue.push_front((u, d));
                break;
            }
            wave.push(u);
        }
        let mut wave_candidates: Vec<AnchorCandidate> = Vec::new();
        let mut wave_seen: HashSet<String> = HashSet::new();
        for url in wave {
            if pages_fetched >= opts.max_pages {
                break;
            }
        if is_filtered_url_allowing_pdf(&url) {
            rejected.push(RejectedItem {
                doc_key: ingest::slug(&title_from_url_str(&url)),
                title: title_from_url_str(&url),
                reason: "filtered_url".to_string(),
                jev_score: None,
                full_text: String::new(),
                source_url: url.clone(),
            });
            continue;
        }

        // A Wikipedia article whose normalized title/doc_key already exists in
        // the cartridge is skipped before spending a fetch on the API, unless
        // we still need to traverse its outgoing links.
        if opts.skip_existing {
            if let Some((_, wtitle)) = wikipedia_article_url(&url) {
                if let Some(dk) = existing.by_norm.get(&normalize_ref(&wtitle)) {
                    if wave_depth >= opts.depth || opts.max_pages <= 1 {
                        rejected.push(RejectedItem {
                            doc_key: dk.clone(),
                            title: wtitle,
                            reason: "existing_doc_key".to_string(),
                            jev_score: None,
                            full_text: String::new(),
                            source_url: url.clone(),
                        });
                        continue;
                    }
                }
            }
        }

        progress.set(format!(
            "crawl {}/{} · kept {} · rej {} · jev {} · fetching {}",
            pages_fetched + 1,
            opts.max_pages,
            docs.len(),
            rejected.len(),
            jev_checked,
            compact_url_for_progress(&url)
        ));
        pages_fetched += 1;
        let needs_anchor_refresh =
            wikipedia_article_url(&url).is_some() && wave_depth < opts.depth;
        let (page, _cached) = {
            let cached_page = cache.get_http(&url)?;
            match cached_page {
                Some(p) if !(needs_anchor_refresh && p.extra_anchors.is_empty()) => (p, true),
                _ => {
                    let fetched = match fetcher.fetch(&url) {
                    Ok(p) => p,
                    Err(e) => {
                        rejected.push(RejectedItem {
                            doc_key: ingest::slug(&title_from_url_str(&url)),
                            title: title_from_url_str(&url),
                            reason: "fetch_error".to_string(),
                            jev_score: None,
                            full_text: e.to_string(),
                            source_url: url.clone(),
                        });
                        continue;
                    }
                };
                cache.put_http(&url, &fetched)?;
                (fetched, false)
                }
            }
        };
        progress.set(format!(
            "crawl {}/{} · kept {} · rej {} · jev {} · {}",
            pages_fetched,
            opts.max_pages,
            docs.len(),
            rejected.len(),
            jev_checked,
            compact_url_for_progress(&url)
        ));

        if !(200..300).contains(&page.status) {
            rejected.push(RejectedItem {
                doc_key: ingest::slug(&title_from_url_str(&url)),
                title: title_from_url_str(&url),
                reason: format!("http_status_{}", page.status),
                jev_score: None,
                full_text: String::new(),
                source_url: canonicalize_url(&page.final_url).unwrap_or(page.final_url),
            });
            continue;
        }

        let mime = effective_content_type(&page.content_type, &page.final_url, &page.body);
        let is_pdf = mime == "application/pdf";
        let mut extracted = if is_pdf {
            let source_url = canonicalize_url(&page.final_url)
                .unwrap_or_else(|| pdf::clean_pdf_url(&page.final_url));
            match pdf::extract_pdf(page.raw_bytes()) {
                Ok(doc) => {
                    let full_text = doc.combined_text();
                    let title = doc
                        .title
                        .clone()
                        .filter(|t| !t.trim().is_empty())
                        .unwrap_or_else(|| title_from_url_str(&source_url));
                    let year = doc
                        .year
                        .or_else(|| year_from_url(&source_url))
                        .or_else(|| ingest::extract_year(&full_text));
                    let pages = doc
                        .pages
                        .into_iter()
                        .map(|p| ExtractedPage {
                            number: p.number,
                            text: p.text,
                        })
                        .collect();
                    ExtractedArticle {
                        title,
                        year,
                        canonical_url: Some(source_url),
                        full_text,
                        pages,
                        anchors: Vec::new(),
                    }
                }
                Err(e) => {
                    let title = title_from_url_str(&source_url);
                    rejected.push(RejectedItem {
                        doc_key: ingest::slug(&title),
                        title,
                        reason: e.reason.to_string(),
                        jev_score: None,
                        full_text: e.detail,
                        source_url,
                    });
                    continue;
                }
            }
        } else if mime == "text/plain" {
            extract_plain_text(&page.body, &page.final_url, page.page_title.as_deref())
        } else if mime == "text/html" {
            extract_html_article(&page.body, &page.final_url)
        } else {
            let source_url = canonicalize_url(&page.final_url).unwrap_or(page.final_url);
            let title = title_from_url_str(&source_url);
            rejected.push(RejectedItem {
                doc_key: ingest::slug(&title),
                title,
                reason: "unsupported_content_type".to_string(),
                jev_score: None,
                full_text: page.content_type.clone(),
                source_url,
            });
            continue;
        };
        if !page.extra_anchors.is_empty() {
            extracted.anchors.extend(page.extra_anchors.clone());
        }
        let source_url = extracted
            .canonical_url
            .clone()
            .and_then(|u| canonicalize_url(&u))
            .unwrap_or_else(|| canonicalize_url(&page.final_url).unwrap_or(page.final_url.clone()));
        let title = if extracted.title.trim().is_empty() {
            title_from_url_str(&source_url)
        } else {
            extracted.title.trim().to_string()
        };
        let base_key = ingest::slug(&title);
        let word_count = extracted.full_text.split_whitespace().count();
        if !is_pdf && word_count < MIN_PAGE_WORDS {
            rejected.push(RejectedItem {
                doc_key: base_key,
                title,
                reason: "too_short_or_js_stub".to_string(),
                jev_score: None,
                full_text: extracted.full_text,
                source_url,
            });
            continue;
        }

        let existing_skip_reason = if opts.skip_existing {
            if existing.urls.contains_key(&source_url) {
                Some("existing_source_url")
            } else if existing.doc_keys.contains(&base_key.to_lowercase()) {
                Some("existing_doc_key")
            } else {
                None
            }
        } else {
            None
        };

        // Redirects can make two distinct queued URLs resolve to the same
        // canonical source URL (e.g. Wikipedia redirects). Reject the duplicate
        // instead of minting a `_2` doc_key and staging the same page twice.
        if existing_skip_reason.is_none() && used_source_urls.contains(&source_url) {
            rejected.push(RejectedItem {
                doc_key: base_key,
                title,
                reason: "duplicate_in_batch".to_string(),
                jev_score: None,
                full_text: extracted.full_text,
                source_url,
            });
            continue;
        }

        let mut doc_key = base_key.clone();
        let mut suffix = 2usize;
        while used_doc_keys.contains(&doc_key.to_lowercase()) {
            doc_key = format!("{}_{}", base_key, suffix);
            suffix += 1;
        }

        let mut jev_score: Option<f32> = None;
        let mut jev_rejected: Option<f32> = None;
        if opts.jev_gate && existing_skip_reason.is_none() {
            let scorer = jev.expect("checked above");
            let rubric = opts.rubric.trim();
            if rubric.is_empty() {
                return Err(GlasError::msg("Jev gate rubric cannot be empty"));
            }
            jev_checked += 1;
            let model = scorer.model();
            let key = source_url.clone();
            let score = if let Some(cached_score) = cache.get_jev(&model, rubric, &key)? {
                jev_cache_hits += 1;
                cached_score
            } else {
                let lead = lead_text_for_jev(&title, &extracted.full_text);
                let prob = scorer.score(&title, &lead, rubric)?;
                cache.put_jev(&model, rubric, &key, prob)?;
                jev_fetched += 1;
                prob
            };
            progress.set(format!(
                "crawl {}/{} · kept {} · rej {} · jev {}/{} -> {:.2} · {}",
                pages_fetched,
                opts.max_pages,
                docs.len(),
                rejected.len(),
                jev_checked,
                pages_fetched,
                score,
                compact_url_for_progress(&source_url)
            ));
            if score < opts.min_score {
                jev_rejected = Some(score);
            } else {
                jev_score = Some(score);
            }
        }

        // Collect all valid outbound candidates for this depth wave. A
        // hub/index page rejected by the Jev gate is not kept as a document,
        // but its outgoing links are still traversed.
        if wave_depth < opts.depth {
            for a in &extracted.anchors {
                let target = match canonicalize_url(&a.target_url) {
                    Some(t) => t,
                    None => continue,
                };
                if target == source_url {
                    continue;
                }
                if is_filtered_url(&target) {
                    continue;
                }
                if opts.same_domain {
                    if let Ok(u) = Url::parse(&target) {
                        if !seed_hosts.contains(&u.host_str().unwrap_or("").to_lowercase()) {
                            continue;
                        }
                    }
                }
                if !wave_seen.insert(target.clone()) {
                    continue;
                }
                if seen_urls.contains(&target) {
                    continue;
                }
                if opts.skip_existing {
                    if let Some((dk, existing_title)) = existing.urls.get(&target) {
                        if seen_urls.insert(target.clone()) {
                            rejected.push(RejectedItem {
                                doc_key: dk.clone(),
                                title: existing_title.clone(),
                                reason: "existing_source_url".to_string(),
                                jev_score: None,
                                full_text: String::new(),
                                source_url: target.clone(),
                            });
                        }
                        continue;
                    }
                }
                wave_candidates.push(AnchorCandidate {
                    target_url: target,
                    anchor_text: a.anchor_text.clone(),
                    surrounding_context: a.surrounding_context.clone(),
                });
            }
        }

        if let Some(reason) = existing_skip_reason {
            rejected.push(RejectedItem {
                doc_key: base_key,
                title,
                reason: reason.to_string(),
                jev_score: None,
                full_text: extracted.full_text,
                source_url,
            });
            continue;
        }

        if let Some(score) = jev_rejected {
            rejected.push(RejectedItem {
                doc_key,
                title,
                reason: "jev_below_threshold".to_string(),
                jev_score: Some(score),
                full_text: extracted.full_text,
                source_url,
            });
            continue;
        }

        used_doc_keys.insert(doc_key.to_lowercase());
        used_source_urls.insert(source_url.clone());
        seen_urls.insert(source_url.clone());
        let anchors = extracted.anchors;
        let pages = extracted.pages;
        let steer_score = steer_scores_by_url.get(&source_url).copied();
        docs.push(CrawledDoc {
            doc_key,
            title,
            year: extracted.year,
            source_url,
            full_text: extracted.full_text,
            pages,
            anchors,
            resolved_links: Vec::new(),
            jev_score,
            steer_score,
        });
        }

        // Rank the combined candidate pool from this entire depth wave
        // globally, then enqueue only the top `free` links for the next wave.
        if wave_depth < opts.depth && !wave_candidates.is_empty() {
            let free = opts.max_pages.saturating_sub(pages_fetched);
            if free > 0 {
                let mut candidates = wave_candidates;
                if let Some(steer) = &opts.steer {
                    let scored = score_anchors_with_steer(candidates, steer)?;
                    for (score, cand) in &scored {
                        steer_scores_by_url.insert(cand.target_url.clone(), *score);
                    }
                    candidates = scored.into_iter().take(free).map(|(_, c)| c).collect();
                } else if let Some(focus) = opts.focus.as_deref() {
                    if candidates.len() > free {
                        let scorer = jev.expect("checked above");
                        let model = scorer.model();
                        let rubric = focus.trim();
                        if rubric.is_empty() {
                            return Err(GlasError::msg("--focus rubric cannot be empty"));
                        }
                        let mut scored: Vec<(f32, AnchorCandidate)> =
                            Vec::with_capacity(candidates.len());
                        for cand in candidates.into_iter() {
                            let key = format!("focus:{}", cand.target_url);
                            let score = if let Some(s) = cache.get_jev(&model, rubric, &key)? {
                                jev_cache_hits += 1;
                                s
                            } else {
                                let text = if cand.surrounding_context.trim().is_empty() {
                                    cand.anchor_text.clone()
                                } else {
                                    format!(
                                        "{}\n\n{}",
                                        cand.anchor_text, cand.surrounding_context
                                    )
                                };
                                let prob = scorer.score(&cand.anchor_text, &text, rubric)?;
                                cache.put_jev(&model, rubric, &key, prob)?;
                                jev_fetched += 1;
                                prob
                            };
                            if score >= opts.min_score {
                                scored.push((score, cand));
                            }
                        }
                        scored.sort_by(|a, b| {
                            b.0.partial_cmp(&a.0)
                                .unwrap_or(std::cmp::Ordering::Equal)
                                .then_with(|| a.1.target_url.cmp(&b.1.target_url))
                        });
                        candidates = scored.into_iter().take(free).map(|(_, c)| c).collect();
                    }
                }
                if candidates.len() > free {
                    candidates.truncate(free);
                }
                for cand in candidates {
                    if seen_urls.insert(cand.target_url.clone()) {
                        queue.push_back((cand.target_url, wave_depth + 1));
                    }
                }
            }
        }
    }

    // Resolve inter-article links across the kept crawl batch and existing cartridge.
    let mut batch_urls: HashMap<String, String> = HashMap::new();
    let mut batch_by_norm: HashMap<String, String> = HashMap::new();
    for d in &docs {
        if let Some(u) = canonicalize_url(&d.source_url) {
            batch_urls.entry(u).or_insert_with(|| d.doc_key.clone());
        }
        batch_by_norm
            .entry(normalize_ref(&d.doc_key))
            .or_insert_with(|| d.doc_key.clone());
        batch_by_norm
            .entry(normalize_ref(&d.title))
            .or_insert_with(|| d.doc_key.clone());
    }

    let mut links_resolved = 0usize;
    for d in docs.iter_mut() {
        let mut targets: BTreeSet<String> = BTreeSet::new();
        for a in &d.anchors {
            let target = canonicalize_url(&a.target_url).unwrap_or_else(|| a.target_url.clone());
            let found = batch_urls
                .get(&target)
                .cloned()
                .or_else(|| existing.urls.get(&target).map(|(dk, _)| dk.clone()))
                .or_else(|| {
                    let norm = normalize_ref(&a.anchor_text);
                    batch_by_norm
                        .get(&norm)
                        .cloned()
                        .or_else(|| existing.by_norm.get(&norm).cloned())
                });
            if let Some(dk) = found {
                if dk.to_lowercase() != d.doc_key.to_lowercase() {
                    targets.insert(dk);
                }
            }
        }
        links_resolved += targets.len();
        d.resolved_links = targets.into_iter().collect();
    }

    // Chunk and write clean/rejected JSONL atomically.
    let mut clean_lines: Vec<String> = Vec::new();
    let mut kept_chunks = 0usize;
    for d in &docs {
        if !d.pages.is_empty() {
            let base_url = pdf::strip_page_fragment(&d.source_url);
            let mut emitted = 0usize;
            for page in &d.pages {
                let section_label = format!("p. {}", page.number);
                let chunks = prepare::chunk_document(&page.text, &section_label);
                let page_url = pdf::page_source_url(&base_url, page.number);
                for (section, chunk) in chunks {
                    kept_chunks += 1;
                    emitted += 1;
                    let row = json!({
                        "doc_key": d.doc_key,
                        "title": d.title,
                        "section": section,
                        "year": d.year,
                        "source_url": page_url,
                        "snippet": truncate_chars(&chunk, 180),
                        "full_text": chunk,
                        "mentions": [],
                        "links": d.resolved_links,
                    });
                    clean_lines.push(serde_json::to_string(&row)?);
                }
            }
            if emitted == 0 {
                rejected.push(RejectedItem {
                    doc_key: d.doc_key.clone(),
                    title: d.title.clone(),
                    reason: "empty_chunks".to_string(),
                    jev_score: None,
                    full_text: d.full_text.clone(),
                    source_url: d.source_url.clone(),
                });
            }
            continue;
        }
        let chunks = prepare::chunk_document(&d.full_text, "");
        if chunks.is_empty() {
            rejected.push(RejectedItem {
                doc_key: d.doc_key.clone(),
                title: d.title.clone(),
                reason: "empty_chunks".to_string(),
                jev_score: None,
                full_text: d.full_text.clone(),
                source_url: d.source_url.clone(),
            });
            continue;
        }
        for (section, chunk) in chunks {
            kept_chunks += 1;
            let row = json!({
                "doc_key": d.doc_key,
                "title": d.title,
                "section": section,
                "year": d.year,
                "source_url": d.source_url,
                "snippet": truncate_chars(&chunk, 180),
                "full_text": chunk,
                "mentions": [],
                "links": d.resolved_links,
            });
            clean_lines.push(serde_json::to_string(&row)?);
        }
    }

    let rejected_lines: Vec<String> = rejected
        .iter()
        .map(|r| {
            serde_json::to_string(&json!({
                "doc_key": r.doc_key,
                "title": r.title,
                "reason": r.reason,
                "jev_score": r.jev_score,
                "source_url": r.source_url,
                "full_text": r.full_text,
            }))
            .map_err(GlasError::from)
        })
        .collect::<Result<Vec<_>>>()?;

    atomic_write_lines(&opts.out, &clean_lines)?;
    atomic_write_lines(&opts.rejected_path(), &rejected_lines)?;

    let mut top_docs: Vec<(String, Option<f32>, Option<f32>)> = docs
        .iter()
        .map(|d| (d.title.clone(), d.jev_score, d.steer_score))
        .collect();
    top_docs.sort_by(|a, b| {
        let sa = a.2.or(a.1);
        let sb = b.2.or(b.1);
        sb.partial_cmp(&sa)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    top_docs.truncate(5);
    let summary = CrawlSummary {
        pages_fetched,
        kept_docs: docs.len(),
        kept_chunks,
        rejected: rejected.len(),
        links_resolved,
        jev_cache_hits,
        jev_fetched,
        top_docs,
    };
    drop(progress);
    Ok(summary)
}

/// Inspect uncrawled outbound links from one or more seed URLs without writing
/// staged documents. Cached HTTP responses under `crawl_cache.sqlite` are
/// reused; only missing seeds are fetched.
pub fn discover_links(
    seeds: &[String],
    opts: &CrawlOptions,
    fetcher: &dyn PageFetcher,
) -> Result<Vec<(AnchorCandidate, Option<f32>)>> {
    let seeds = canonicalize_crawl_seeds(seeds)?;
    let mut seed_hosts: HashSet<String> = HashSet::new();
    for seed in &seeds {
        if let Ok(u) = Url::parse(seed) {
            seed_hosts.insert(u.host_str().unwrap_or("").to_lowercase());
        }
    }
    let cache = CrawlCache::open(&opts.cache_path())?;
    let existing = ExistingIndex::load(opts.cartridge.as_deref())?;
    let mut candidates: Vec<AnchorCandidate> = Vec::new();
    let mut seen_targets: HashSet<String> = HashSet::new();
    let mut seen_seeds: HashSet<String> = HashSet::new();

    for seed in seeds {
        if !seen_seeds.insert(seed.clone()) {
            continue;
        }
        let cached_page = cache.get_http(&seed)?;
        let page = match cached_page {
            Some(p) if !(wikipedia_article_url(&seed).is_some() && p.extra_anchors.is_empty()) => p,
            _ => {
                let fetched = match fetcher.fetch(&seed) {
                    Ok(p) => p,
                    Err(_) => continue,
                };
                cache.put_http(&seed, &fetched)?;
                fetched
            }
        };
        if !(200..300).contains(&page.status) {
            continue;
        }
        let mime = effective_content_type(&page.content_type, &page.final_url, &page.body);
        if mime != "text/html" && mime != "text/plain" {
            continue;
        }
        let mut extracted = if mime == "text/plain" {
            extract_plain_text(&page.body, &page.final_url, page.page_title.as_deref())
        } else {
            extract_html_article(&page.body, &page.final_url)
        };
        if !page.extra_anchors.is_empty() {
            extracted.anchors.extend(page.extra_anchors.clone());
        }
        let source_url = extracted
            .canonical_url
            .clone()
            .and_then(|u| canonicalize_url(&u))
            .unwrap_or_else(|| canonicalize_url(&page.final_url).unwrap_or(page.final_url.clone()));

        for a in extracted.anchors {
            let Some(target) = canonicalize_url(&a.target_url) else {
                continue;
            };
            if target == source_url || target == seed {
                continue;
            }
            if is_filtered_url(&target) {
                continue;
            }
            if opts.same_domain {
                if let Ok(u) = Url::parse(&target) {
                    if !seed_hosts.contains(&u.host_str().unwrap_or("").to_lowercase()) {
                        continue;
                    }
                }
            }
            if !seen_targets.insert(target.clone()) {
                continue;
            }
            if opts.skip_existing {
                if existing.urls.contains_key(&target) {
                    continue;
                }
                if let Some((_, wtitle)) = wikipedia_article_url(&target) {
                    if existing.by_norm.contains_key(&normalize_ref(&wtitle)) {
                        continue;
                    }
                }
            }
            candidates.push(AnchorCandidate {
                target_url: target,
                anchor_text: a.anchor_text,
                surrounding_context: a.surrounding_context,
            });
        }
    }

    if let Some(steer) = &opts.steer {
        let scored = score_anchors_with_steer(candidates, steer)?;
        return Ok(scored
            .into_iter()
            .map(|(score, cand)| (cand, Some(score)))
            .collect());
    }
    candidates.sort_by(|a, b| a.target_url.cmp(&b.target_url));
    Ok(candidates.into_iter().map(|c| (c, None)).collect())
}

#[derive(Clone, Debug)]
pub struct ExtractedPage {
    pub number: usize,
    pub text: String,
}

#[derive(Clone, Debug)]
pub struct ExtractedArticle {
    pub title: String,
    pub year: Option<i32>,
    pub canonical_url: Option<String>,
    pub full_text: String,
    pub pages: Vec<ExtractedPage>,
    pub anchors: Vec<AnchorCandidate>,
}

/// Resolve the effective MIME type for a fetched page. Some CDNs serve
/// plain-text documents without any `Content-Type` header (or as a generic
/// `application/octet-stream`), so sniff the URL extension and body when needed.
fn effective_content_type(raw_content_type: &str, final_url: &str, body: &str) -> String {
    let mime = raw_content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if !mime.is_empty()
        && mime != "application/octet-stream"
        && mime != "binary/octet-stream"
        && mime != "application/x-octet-stream"
    {
        return mime;
    }
    let path = url::Url::parse(final_url)
        .map(|u| u.path().to_ascii_lowercase())
        .unwrap_or_else(|_| final_url.to_ascii_lowercase());
    if path.ends_with(".pdf") {
        return "application/pdf".to_string();
    }
    if path.ends_with(".txt") || path.ends_with(".text") || path.ends_with(".md") {
        return "text/plain".to_string();
    }
    let trimmed = body.trim_start();
    let head: String = trimmed.chars().take(1024).collect::<String>().to_ascii_lowercase();
    if head.starts_with("%pdf-") {
        return "application/pdf".to_string();
    }
    if head.starts_with("<!doctype html")
        || head.starts_with("<html")
        || head.contains("<body")
        || head.contains("<article")
        || head.contains("<main")
    {
        return "text/html".to_string();
    }
    // Treat valid UTF-8 text without NUL bytes as plain text.
    if !body.contains('\0') {
        let total = body.chars().count().max(1);
        let printable = body
            .chars()
            .filter(|c| !c.is_control() || c.is_whitespace())
            .count();
        if printable * 20 >= total * 19 && !body.trim().is_empty() {
            return "text/plain".to_string();
        }
    }
    mime
}

fn extract_plain_text(body: &str, final_url: &str, page_title: Option<&str>) -> ExtractedArticle {
    let paragraphs: Vec<String> = body
        .split("\n\n")
        .map(|p| normalize_inline_ws(p))
        .filter(|p| !p.is_empty())
        .collect();
    let full_text = if paragraphs.is_empty() {
        normalize_inline_ws(body)
    } else {
        paragraphs.join("\n\n")
    };
    let title = page_title
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| plain_text_title(body).unwrap_or_else(|| title_from_url_str(final_url)));
    let year = ingest::extract_year(&full_text).or_else(|| year_from_url(final_url));
    ExtractedArticle {
        title,
        year,
        canonical_url: Some(final_url.to_string()),
        full_text,
        pages: Vec::new(),
        anchors: Vec::new(),
    }
}

fn plain_text_title(body: &str) -> Option<String> {
    let first = body
        .lines()
        .map(|l| l.trim())
        .find(|l| !l.is_empty())?;
    let words = first.split_whitespace().count();
    if words == 0 || words > 12 || first.chars().count() > 120 {
        return None;
    }
    if first.ends_with('.') || first.starts_with("http://") || first.starts_with("https://") {
        return None;
    }
    Some(first.to_string())
}

pub fn extract_html_article(html: &str, final_url: &str) -> ExtractedArticle {
    let document = Html::parse_document(html);
    let title = extract_title(&document, final_url);
    let canonical_url = extract_canonical(&document, final_url);
    let year = extract_year_from_html(&document, final_url);

    let p_selector = Selector::parse("p, h1, h2, h3, h4, h5, h6, blockquote, pre, li").unwrap();
    let article_sel = Selector::parse("article").unwrap();
    let main_sel = Selector::parse("main").unwrap();
    let body_sel = Selector::parse("body").unwrap();

    let mut preferred_roots: Vec<ElementRef> = Vec::new();
    preferred_roots.extend(document.select(&article_sel));
    preferred_roots.extend(document.select(&main_sel));

    let mut best_pref: Option<(usize, ElementRef, Vec<String>)> = None;
    for root in &preferred_roots {
        let blocks = extract_blocks(*root, &p_selector);
        let words = blocks
            .iter()
            .map(|b| b.split_whitespace().count())
            .sum::<usize>();
        if best_pref
            .as_ref()
            .map(|(w, _, _)| words > *w)
            .unwrap_or(true)
        {
            best_pref = Some((words, *root, blocks));
        }
    }

    let (root_blocks, root_for_links) = if let Some((words, best_root, blocks)) = best_pref {
        if words >= 50 {
            (blocks, best_root)
        } else if let Some(body) = document.select(&body_sel).next() {
            (extract_blocks(body, &p_selector), body)
        } else {
            (blocks, preferred_roots[0])
        }
    } else if let Some(body) = document.select(&body_sel).next() {
        (extract_blocks(body, &p_selector), body)
    } else {
        (Vec::new(), document.root_element())
    };

    let full_text = root_blocks.join("\n\n");
    let anchors = extract_anchors(root_for_links, final_url);
    ExtractedArticle {
        title,
        year,
        canonical_url,
        full_text,
        pages: Vec::new(),
        anchors,
    }
}

fn clean_title_markup(raw: &str) -> String {
    let fragment = Html::parse_fragment(raw);
    normalize_inline_ws(&fragment.root_element().text().collect::<String>())
}

fn extract_title(document: &Html, final_url: &str) -> String {
    let og_sel = Selector::parse("meta[property=\"og:title\"]").unwrap();
    if let Some(el) = document.select(&og_sel).next() {
        if let Some(content) = el.attr("content") {
            let t = clean_title_markup(content);
            if !t.is_empty() {
                return t;
            }
        }
    }
    let title_sel = Selector::parse("title").unwrap();
    if let Some(el) = document.select(&title_sel).next() {
        let t = clean_title_markup(&el.text().collect::<String>());
        if !t.is_empty() {
            return t;
        }
    }
    let h1_sel = Selector::parse("h1").unwrap();
    if let Some(el) = document.select(&h1_sel).next() {
        let t = normalize_inline_ws(&el.text().collect::<String>());
        if !t.is_empty() {
            return t;
        }
    }
    title_from_url_str(final_url)
}

fn extract_canonical(document: &Html, final_url: &str) -> Option<String> {
    let sel = Selector::parse("link[rel]").unwrap();
    for el in document.select(&sel) {
        let is_canonical = el
            .attr("rel")
            .map(|r| r.split_whitespace().any(|t| t.eq_ignore_ascii_case("canonical")))
            .unwrap_or(false);
        if !is_canonical {
            continue;
        }
        if let Some(href) = el.attr("href") {
            if let Some(u) = resolve_url(final_url, href) {
                return Some(u);
            }
        }
    }
    None
}

fn extract_year_from_html(document: &Html, final_url: &str) -> Option<i32> {
    let meta_sel = Selector::parse("meta[property=\"article:published_time\"]").unwrap();
    for el in document.select(&meta_sel) {
        if let Some(c) = el.attr("content") {
            if let Some(y) = year_from_text(c) {
                return Some(y);
            }
        }
    }
    let time_sel = Selector::parse("time[datetime]").unwrap();
    for el in document.select(&time_sel) {
        if let Some(dt) = el.attr("datetime") {
            if let Some(y) = year_from_text(dt) {
                return Some(y);
            }
        }
    }
    year_from_url(final_url)
}

fn extract_blocks(root: ElementRef, block_sel: &Selector) -> Vec<String> {
    let inner_sel =
        Selector::parse("p, h1, h2, h3, h4, h5, h6, blockquote, pre, li").unwrap();
    let mut out = Vec::new();
    for el in root.select(block_sel) {
        if has_noise_ancestor(&el) {
            continue;
        }
        let tag = el.value().name().to_ascii_lowercase();
        if matches!(tag.as_str(), "blockquote" | "pre" | "li") && el.select(&inner_sel).next().is_some() {
            continue;
        }
        let text = normalize_inline_ws(&el.text().collect::<String>());
        if text.is_empty() {
            continue;
        }
        if out.last().map(|s| s == &text).unwrap_or(false) {
            continue;
        }
        out.push(text);
    }
    out
}

fn extract_anchors(root: ElementRef, base_url: &str) -> Vec<AnchorCandidate> {
    let anchor_sel = Selector::parse("a[href]").unwrap();
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let page_canon = canonicalize_url(base_url);
    let ctx_sel = Selector::parse("p, li, blockquote, figcaption, td").unwrap();
    for a in root.select(&anchor_sel) {
        if has_noise_ancestor(&a) {
            continue;
        }
        let href = match a.attr("href") {
            Some(h) => h.trim(),
            None => continue,
        };
        if href.is_empty()
            || href.starts_with('#')
            || href.to_ascii_lowercase().starts_with("mailto:")
            || href.to_ascii_lowercase().starts_with("javascript:")
            || href.to_ascii_lowercase().starts_with("tel:")
        {
            continue;
        }
        let target = match resolve_url(base_url, href) {
            Some(t) => t,
            None => continue,
        };
        if page_canon.as_deref() == Some(target.as_str()) {
            continue;
        }
        let anchor_text = normalize_inline_ws(&a.text().collect::<String>());
        let anchor_text = if anchor_text.is_empty() {
            a.attr("title")
                .map(normalize_inline_ws)
                .unwrap_or_default()
        } else {
            anchor_text
        };
        if anchor_text.is_empty() {
            continue;
        }
        let mut context = String::new();
        let mut cur = a.parent().and_then(ElementRef::wrap);
        while let Some(e) = cur {
            if ctx_sel.matches(&e) {
                context = truncate_chars(&normalize_inline_ws(&e.text().collect::<String>()), 300);
                if !context.is_empty() {
                    break;
                }
            }
            cur = e.parent().and_then(ElementRef::wrap);
        }
        if context.is_empty() {
            context = anchor_text.clone();
        }
        if seen.insert(target.clone()) {
            out.push(AnchorCandidate {
                target_url: target,
                anchor_text,
                surrounding_context: context,
            });
        }
    }
    out
}

fn is_noise_tag(tag: &str) -> bool {
    matches!(
        tag,
        "script"
            | "style"
            | "noscript"
            | "nav"
            | "header"
            | "footer"
            | "aside"
            | "form"
            | "svg"
            | "template"
    )
}

fn is_noise_attr_text(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    for raw in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        let tok = raw.trim_matches('_');
        if matches!(
            tok,
            "cookie"
                | "cookies"
                | "consent"
                | "subscribe"
                | "subscription"
                | "newsletter"
                | "comment"
                | "comments"
                | "disqus"
                | "share"
                | "sharing"
                | "social"
                | "related"
                | "promo"
                | "promotion"
                | "advert"
                | "advertisement"
                | "sponsor"
                | "sponsored"
                | "sidebar"
                | "breadcrumb"
                | "breadcrumbs"
                | "navbar"
                | "navigation"
                | "menu"
                | "popup"
                | "modal"
                | "paywall"
                | "banner"
                | "signup"
                | "cookiebanner"
                | "cookieconsent"
                | "commentlist"
                | "commentslist"
        ) {
            return true;
        }
    }
    false
}

fn is_noise_element(el: &ElementRef) -> bool {
    let tag = el.value().name().to_ascii_lowercase();
    if is_noise_tag(&tag) {
        return true;
    }
    if let Some(cls) = el.attr("class") {
        if is_noise_attr_text(cls) {
            return true;
        }
    }
    if let Some(id) = el.attr("id") {
        if is_noise_attr_text(id) {
            return true;
        }
    }
    if let Some(role) = el.attr("role") {
        let r = role.to_ascii_lowercase();
        if matches!(r.as_str(), "navigation" | "banner" | "contentinfo" | "complementary" | "search") {
            return true;
        }
    }
    false
}

fn has_noise_ancestor(el: &ElementRef) -> bool {
    let mut cur = Some(*el);
    while let Some(e) = cur {
        if is_noise_element(&e) {
            return true;
        }
        cur = e.parent().and_then(ElementRef::wrap);
    }
    false
}

fn normalize_inline_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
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

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let collapsed = normalize_inline_ws(s);
    if collapsed.chars().count() <= max_chars {
        collapsed
    } else {
        let mut out: String = collapsed
            .chars()
            .take(max_chars.saturating_sub(1))
            .collect();
        out.push('…');
        out
    }
}

fn lead_text_for_jev(title: &str, full_text: &str) -> String {
    let words: Vec<&str> = full_text.split_whitespace().collect();
    let take = words.len().min(280);
    let excerpt = words[..take].join(" ");
    format!("{}\n\n{}", title.trim(), excerpt)
}

fn year_from_text(s: &str) -> Option<i32> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i + 4 <= bytes.len() {
        if bytes[i..i + 4].iter().all(|b| b.is_ascii_digit()) {
            let prev_ok = i == 0 || !bytes[i - 1].is_ascii_digit();
            let next_ok = i + 4 == bytes.len() || !bytes[i + 4].is_ascii_digit();
            if prev_ok && next_ok {
                if let Ok(y) = s[i..i + 4].parse::<i32>() {
                    if (1900..=2100).contains(&y) {
                        return Some(y);
                    }
                }
            }
        }
        i += 1;
    }
    None
}

fn year_from_url(url: &str) -> Option<i32> {
    let u = Url::parse(url).ok()?;
    let path = u.path();
    let segs: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    for seg in segs.iter().rev() {
        if let Some(y) = year_from_text(seg) {
            return Some(y);
        }
    }
    None
}

fn title_from_url_str(url: &str) -> String {
    if let Ok(u) = Url::parse(url) {
        let segs: Vec<&str> = u
            .path_segments()
            .map(|s| s.filter(|x| !x.is_empty()).collect())
            .unwrap_or_default();
        if let Some(last) = segs.last() {
            let decoded = percent_decode(last);
            let cleaned = decoded
                .trim_end_matches(".html")
                .trim_end_matches(".htm")
                .replace(['-', '_'], " ");
            let cleaned = normalize_inline_ws(&cleaned);
            if !cleaned.is_empty() {
                return cleaned;
            }
        }
        if let Some(h) = u.host_str() {
            return h.to_string();
        }
    }
    url.to_string()
}

pub fn canonicalize_url(raw: &str) -> Option<String> {
    let mut u = Url::parse(raw.trim()).ok()?;
    let scheme = u.scheme().to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return None;
    }
    u.set_fragment(None);
    let path = u.path().to_string();
    if path.len() > 1 {
        let trimmed = path.trim_end_matches('/').to_string();
        u.set_path(if trimmed.is_empty() { "/" } else { &trimmed });
    }
    let mut out = u.to_string();
    if pdf::is_pdf_url(&out) {
        let cleaned = pdf::clean_pdf_url(&out);
        if let Ok(mut cu) = Url::parse(&cleaned) {
            cu.set_fragment(None);
            out = cu.to_string();
        }
    }
    Some(out)
}

fn resolve_url(base_url: &str, href: &str) -> Option<String> {
    let base = Url::parse(base_url).ok()?;
    let joined = base.join(href.trim()).ok()?;
    canonicalize_url(joined.as_str())
}

fn canonicalize_crawl_url(raw: &str) -> Option<String> {
    canonicalize_url(raw)
}

pub fn is_filtered_url(raw: &str) -> bool {
    is_filtered_url_inner(raw, false)
}

fn is_filtered_url_allowing_pdf(raw: &str) -> bool {
    is_filtered_url_inner(raw, true)
}

fn is_filtered_url_inner(raw: &str, allow_pdf: bool) -> bool {
    let Ok(u) = Url::parse(raw) else {
        return true;
    };
    let scheme = u.scheme().to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return true;
    }
    let path = u.path().to_ascii_lowercase();
    if CRAWL_SKIP_EXTENSIONS.iter().any(|ext| {
        path.ends_with(ext) && !(allow_pdf && *ext == ".pdf")
    }) {
        return true;
    }
    let host = u.host_str().unwrap_or("").to_ascii_lowercase();
    let host_no_www = host.strip_prefix("www.").unwrap_or(&host);
    for domain in CRAWL_SKIP_DOMAINS {
        if host_no_www == *domain || host_no_www.ends_with(&format!(".{}", domain)) {
            return true;
        }
    }
    false
}

fn atomic_write_lines(path: &Path, lines: &[String]) -> Result<()> {
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| GlasError::msg(format!("invalid output path {}", path.display())))?;
    let tmp = path.with_file_name(format!(".{}.{}.tmp", file_name, std::process::id()));
    {
        let mut f = fs::File::create(&tmp)?;
        for line in lines {
            f.write_all(line.as_bytes())?;
            f.write_all(b"\n")?;
        }
        f.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    Ok(())
}

pub fn parse_rejected_rows(path: &Path) -> Result<Vec<Value>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let text = fs::read_to_string(path)?;
    let mut out = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        out.push(serde_json::from_str(t)?);
    }
    Ok(out)
}

/// Collapse kept JSONL rows into one `(doc_key, title, chunk_count)` entry per
/// document, preserving first-seen order.
pub fn group_kept_rows(rows: &[Value]) -> Vec<(String, String, usize)> {
    let mut order: Vec<(String, String, usize)> = Vec::new();
    let mut index: HashMap<(String, String), usize> = HashMap::new();
    for row in rows {
        let dk = row
            .get("doc_key")
            .and_then(|v| v.as_str())
            .unwrap_or("?")
            .to_string();
        let title = row
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or("?")
            .to_string();
        let key = (dk.clone(), title.clone());
        match index.get(&key) {
            Some(&i) => order[i].2 += 1,
            None => {
                index.insert(key, order.len());
                order.push((dk, title, 1));
            }
        }
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wikipedia_page_title_overrides_truncated_plain_text_lead() {
        let body = "Lý Thái Tổ (\nLý Thái Tổ (Hán tự: 李太祖; 974–1028) was the founder of the Lý dynasty.\n\nHe moved the capital to Thăng Long.";
        let article = extract_plain_text(
            body,
            "https://vi.wikipedia.org/wiki/L%C3%BD_Th%C3%A1i_T%E1%BB%95",
            Some("Lý Thái Tổ"),
        );
        assert_eq!(article.title, "Lý Thái Tổ");
    }
}
