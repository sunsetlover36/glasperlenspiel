use std::io::Write as IoWrite;
use std::process::{Command, Stdio};

use pdf_extract::{decode_text_string, extract_text_from_mem_by_pages, Document, Object, PdfMetadata};
use url::Url;

pub const PDF_REJECTED_REASON: &str = "scanned_or_unreadable_pdf";
pub const MIN_VALID_PAGE_WORDS: usize = 15;
pub const MIN_TOTAL_PDF_WORDS: usize = 60;
pub const MIN_ALPHA_RATIO: f32 = 0.45;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PdfPage {
    pub number: usize,
    pub text: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PdfDocument {
    pub title: Option<String>,
    pub year: Option<i32>,
    pub pages: Vec<PdfPage>,
    pub word_count: usize,
}

impl PdfDocument {
    pub fn combined_text(&self) -> String {
        self.pages
            .iter()
            .map(|p| p.text.as_str())
            .collect::<Vec<_>>()
            .join("\n\n")
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PdfError {
    pub reason: &'static str,
    pub detail: String,
}

impl std::fmt::Display for PdfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.reason, self.detail)
    }
}

impl std::error::Error for PdfError {}

fn rejected(detail: impl Into<String>) -> PdfError {
    PdfError {
        reason: PDF_REJECTED_REASON,
        detail: detail.into(),
    }
}

fn guard_pdf_panic<T>(f: impl FnOnce() -> T) -> std::result::Result<T, PdfError> {
    let previous_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    std::panic::set_hook(previous_hook);
    result.map_err(|payload| {
        let msg = payload
            .downcast_ref::<&str>()
            .map(|s| (*s).to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "unknown parser panic".to_string());
        rejected(format!("PDF parser panicked: {}", msg))
    })
}

fn valid_pages_from_raw(raw_pages: Vec<String>) -> (Vec<PdfPage>, usize) {
    let mut pages = Vec::new();
    let mut word_count = 0usize;
    for (idx, raw) in raw_pages.into_iter().enumerate() {
        let text = normalize_page_text(&raw);
        if !is_valid_page(&text) {
            continue;
        }
        word_count += text.split_whitespace().count();
        pages.push(PdfPage {
            number: idx + 1,
            text,
        });
    }
    (pages, word_count)
}

fn metadata_from_lopdf(doc: &Document) -> (Option<String>, Option<i32>) {
    let info = match doc.trailer.get(b"Info") {
        Ok(Object::Reference(id)) => doc.get_dictionary(*id).ok(),
        Ok(Object::Dictionary(dict)) => Some(dict),
        _ => None,
    };
    let Some(dict) = info else {
        return (None, None);
    };
    let get = |key: &[u8]| {
        dict.get(key)
            .ok()
            .and_then(|obj| decode_text_string(obj).ok())
    };
    let title = get(b"Title")
        .map(|s| clean_title(&s))
        .filter(|t| is_meaningful_pdf_title(t));
    let year = get(b"CreationDate")
        .as_deref()
        .and_then(ingest_year)
        .or_else(|| get(b"ModDate").as_deref().and_then(ingest_year));
    (title, year)
}

fn lopdf_metadata_only(bytes: &[u8]) -> (Option<String>, Option<i32>) {
    guard_pdf_panic(|| {
        Document::load_mem(bytes)
            .ok()
            .map(|doc| metadata_from_lopdf(&doc))
            .unwrap_or((None, None))
    })
    .unwrap_or((None, None))
}

fn extract_via_lopdf(
    bytes: &[u8],
) -> std::result::Result<(Option<String>, Option<i32>, Vec<String>), PdfError> {
    guard_pdf_panic(|| -> std::result::Result<(Option<String>, Option<i32>, Vec<String>), String> {
        let doc = Document::load_mem(bytes).map_err(|e| e.to_string())?;
        let (title, year) = metadata_from_lopdf(&doc);
        let page_numbers: Vec<u32> = doc.get_pages().keys().copied().collect();
        let mut pages = Vec::with_capacity(page_numbers.len());
        for n in page_numbers {
            let text = doc
                .extract_text(&[n])
                .map_err(|e| format!("page {}: {}", n, e))?;
            pages.push(text);
        }
        Ok((title, year, pages))
    })?
    .map_err(|e| rejected(format!("lopdf fallback failed: {}", e)))
}

fn extract_via_pdftotext(bytes: &[u8]) -> Option<std::result::Result<Vec<String>, PdfError>> {
    let mut child = match Command::new("pdftotext")
        .args(["-q", "-", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    {
        Ok(child) => child,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => {
            return Some(Err(rejected(format!(
                "pdftotext fallback failed to start: {}",
                e
            ))))
        }
    };
    if let Some(mut stdin) = child.stdin.take() {
        if let Err(e) = stdin.write_all(bytes) {
            return Some(Err(rejected(format!(
                "pdftotext fallback failed to write stdin: {}",
                e
            ))));
        }
    }
    let output = match child.wait_with_output() {
        Ok(output) => output,
        Err(e) => {
            return Some(Err(rejected(format!(
                "pdftotext fallback failed: {}",
                e
            ))))
        }
    };
    if !output.status.success() {
        return Some(Err(rejected(format!(
            "pdftotext fallback failed (status {})",
            output.status
        ))));
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut pages: Vec<String> = text.split('\u{000C}').map(|s| s.to_string()).collect();
    if pages.len() > 1 && pages.last().map(|p| p.trim().is_empty()).unwrap_or(false) {
        pages.pop();
    }
    if pages.len() == 1 && pages[0].trim().is_empty() {
        pages.clear();
    }
    Some(Ok(pages))
}

/// Extract text page-by-page from a PDF byte buffer, rejecting scanned,
/// empty, garbled, or too-short PDFs deterministically (no LLM involved).
pub fn extract_pdf(bytes: &[u8]) -> std::result::Result<PdfDocument, PdfError> {
    if bytes.is_empty() || !bytes.starts_with(b"%PDF-") {
        return Err(rejected("not a PDF document"));
    }
    let metadata = guard_pdf_panic(|| Document::load_metadata_mem(bytes).ok())
        .ok()
        .flatten();
    let (mut metadata_title, mut metadata_year) = metadata_values(metadata.as_ref());

    let mut chosen: Option<(Vec<PdfPage>, usize)> = None;
    let mut failures: Vec<String> = Vec::new();

    match guard_pdf_panic(|| extract_text_from_mem_by_pages(bytes)) {
        Ok(Ok(raw_pages)) => {
            let (pages, word_count) = valid_pages_from_raw(raw_pages);
            if !pages.is_empty() && word_count >= MIN_TOTAL_PDF_WORDS {
                chosen = Some((pages, word_count));
            } else {
                failures.push(format!(
                    "pdf-extract yielded {} valid word(s) across {} page(s)",
                    word_count,
                    pages.len()
                ));
            }
        }
        Ok(Err(e)) => failures.push(format!("pdf-extract failed: {}", e)),
        Err(e) => failures.push(e.detail),
    }

    if chosen.is_none() {
        match extract_via_lopdf(bytes) {
            Ok((title, year, raw_pages)) => {
                if metadata_title.is_none() {
                    metadata_title = title;
                }
                if metadata_year.is_none() {
                    metadata_year = year;
                }
                let (pages, word_count) = valid_pages_from_raw(raw_pages);
                if !pages.is_empty() && word_count >= MIN_TOTAL_PDF_WORDS {
                    chosen = Some((pages, word_count));
                } else {
                    failures.push(format!(
                        "lopdf yielded {} valid word(s) across {} page(s)",
                        word_count,
                        pages.len()
                    ));
                }
            }
            Err(e) => failures.push(e.detail),
        }
    }

    if chosen.is_none() {
        match extract_via_pdftotext(bytes) {
            Some(Ok(raw_pages)) => {
                let (pages, word_count) = valid_pages_from_raw(raw_pages);
                if !pages.is_empty() && word_count >= MIN_TOTAL_PDF_WORDS {
                    chosen = Some((pages, word_count));
                } else {
                    failures.push(format!(
                        "pdftotext yielded {} valid word(s) across {} page(s)",
                        word_count,
                        pages.len()
                    ));
                }
            }
            Some(Err(e)) => failures.push(e.detail),
            None => failures.push("pdftotext not available".to_string()),
        }
    }

    let Some((pages, word_count)) = chosen else {
        return Err(rejected(format!(
            "PDF extraction failed ({} fallback(s) exhausted): {}",
            failures.len(),
            failures.join("; ")
        )));
    };

    if metadata_title.is_none() || metadata_year.is_none() {
        let (lt, ly) = lopdf_metadata_only(bytes);
        if metadata_title.is_none() {
            metadata_title = lt;
        }
        if metadata_year.is_none() {
            metadata_year = ly;
        }
    }

    Ok(PdfDocument {
        title: metadata_title,
        year: metadata_year,
        pages,
        word_count,
    })
}

fn metadata_values(meta: Option<&PdfMetadata>) -> (Option<String>, Option<i32>) {
    let Some(meta) = meta else {
        return (None, None);
    };
    let title = meta
        .title
        .as_deref()
        .map(clean_title)
        .filter(|t| is_meaningful_pdf_title(t));
    let year = meta
        .creation_date
        .as_deref()
        .and_then(ingest_year)
        .or_else(|| meta.modification_date.as_deref().and_then(ingest_year));
    (title, year)
}

fn clean_title(raw: &str) -> String {
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out: String = collapsed.chars().take(200).collect();
    if collapsed.chars().count() > 200 {
        out.push_str("...");
    }
    out.trim().to_string()
}

fn is_meaningful_pdf_title(title: &str) -> bool {
    let lower = title.trim().to_lowercase();
    if lower.is_empty() {
        return false;
    }
    if matches!(
        lower.as_str(),
        "untitled" | "document" | "pdf" | "paper" | "article" | "title" | "unknown" | "main document"
    ) {
        return false;
    }
    if lower.starts_with("microsoft word -") || lower.starts_with("untitled document") {
        return false;
    }
    true
}

fn ingest_year(raw: &str) -> Option<i32> {
    let bytes = raw.as_bytes();
    if bytes.len() < 4 {
        return None;
    }
    for i in 0..=bytes.len() - 4 {
        if i > 0 && bytes[i - 1].is_ascii_digit() {
            continue;
        }
        if !bytes[i..i + 4].iter().all(|b| b.is_ascii_digit()) {
            continue;
        }
        if let Ok(s) = std::str::from_utf8(&bytes[i..i + 4]) {
            if let Ok(y) = s.parse::<i32>() {
                if (1400..=2100).contains(&y) {
                    return Some(y);
                }
            }
        }
    }
    None
}

fn has_broken_encoding(text: &str) -> bool {
    text.chars().any(|c| {
        c == '\u{FFFD}' || (c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
    })
}

fn normalize_page_text(raw: &str) -> String {
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    let mut joined = String::with_capacity(normalized.len());
    let mut chars = normalized.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '-' {
            let mut look = chars.clone().peekable();
            let mut saw_newline = false;
            while let Some(&n) = look.peek() {
                if n == '\n' {
                    saw_newline = true;
                    look.next();
                } else if n == ' ' || n == '\t' {
                    look.next();
                } else {
                    break;
                }
            }
            if saw_newline {
                if let Some(&next) = look.peek() {
                    if next.is_alphabetic() && next.is_lowercase() {
                        while matches!(chars.peek(), Some('\n' | ' ' | '\t')) {
                            chars.next();
                        }
                        continue;
                    }
                }
            }
        }
        joined.push(c);
    }
    joined
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn is_valid_page(text: &str) -> bool {
    if text.trim().is_empty() || has_broken_encoding(text) {
        return false;
    }
    let words = text.split_whitespace().count();
    if words < MIN_VALID_PAGE_WORDS {
        return false;
    }
    let non_ws = text.chars().filter(|c| !c.is_whitespace()).count();
    if non_ws == 0 {
        return false;
    }
    let alpha = text.chars().filter(|c| c.is_alphabetic()).count();
    (alpha as f32 / non_ws as f32) >= MIN_ALPHA_RATIO
}

pub fn is_pdf_url(raw: &str) -> bool {
    Url::parse(raw)
        .map(|u| u.path().to_ascii_lowercase().ends_with(".pdf"))
        .unwrap_or_else(|_| raw.to_ascii_lowercase().split('?').next().unwrap_or("").ends_with(".pdf"))
}

fn is_tracking_param(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    lower.starts_with("utm_")
        || matches!(
            lower.as_str(),
            "fbclid"
                | "gclid"
                | "dclid"
                | "gbraid"
                | "wbraid"
                | "msclkid"
                | "mc_cid"
                | "mc_eid"
                | "igshid"
                | "yclid"
                | "_ga"
                | "_gl"
        )
}

/// Strip tracking query parameters from a PDF URL while preserving other
/// query parameters and the fragment (which is normalized separately).
pub fn clean_pdf_url(raw: &str) -> String {
    let Ok(mut u) = Url::parse(raw) else {
        return raw.to_string();
    };
    let kept: Vec<(String, String)> = u
        .query_pairs()
        .filter(|(k, _)| !is_tracking_param(k))
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();
    if kept.is_empty() {
        u.set_query(None);
    } else {
        let mut pairs = u.query_pairs_mut();
        pairs.clear();
        for (k, v) in &kept {
            pairs.append_pair(k, v);
        }
    }
    u.to_string()
}

pub fn strip_page_fragment(raw: &str) -> String {
    if let Ok(mut u) = Url::parse(raw) {
        u.set_fragment(None);
        return u.to_string();
    }
    raw.split('#').next().unwrap_or(raw).to_string()
}

pub fn page_source_url(base: &str, page: usize) -> String {
    format!("{}#page={}", strip_page_fragment(base), page)
}
