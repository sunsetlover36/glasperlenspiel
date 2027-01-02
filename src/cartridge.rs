use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use half::f16;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};

use crate::algebra::{dot, normalize};
use crate::{GlasError, Result};

struct MmapFile {
    ptr: *mut libc::c_void,
    len: usize,
}

impl std::fmt::Debug for MmapFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmapFile").field("len", &self.len).finish()
    }
}

impl MmapFile {
    fn from_file(file: &fs::File, len: usize) -> Result<Self> {
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len: 0,
            });
        }
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(GlasError::msg(format!(
                    "failed to mmap vectors.f16: {}",
                    std::io::Error::last_os_error()
                )));
            }
            Ok(Self { ptr, len })
        }
        #[cfg(not(unix))]
        {
            let _ = file;
            Err(GlasError::msg(
                "vectors.f16 mmap is only supported on Unix targets",
            ))
        }
    }

    fn bytes(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
        }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        if self.len > 0 {
            unsafe {
                libc::munmap(self.ptr, self.len);
            }
        }
    }
}

unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

#[derive(Clone, Debug)]
struct RawVectorStore {
    dim: usize,
    disk_len: usize,
    mmap: Option<Arc<MmapFile>>,
    fallback: Vec<f32>,
}

impl RawVectorStore {
    fn empty(dim: usize) -> Self {
        Self {
            dim,
            disk_len: 0,
            mmap: None,
            fallback: Vec::new(),
        }
    }

    fn from_mmap(dim: usize, disk_len: usize, mmap: Option<Arc<MmapFile>>) -> Self {
        Self {
            dim,
            disk_len,
            mmap,
            fallback: Vec::new(),
        }
    }

    fn push_normalized(&mut self, v: &[f32]) {
        debug_assert_eq!(v.len(), self.dim);
        self.fallback.extend_from_slice(v);
    }

    #[inline]
    fn disk_bytes(&self, id: usize) -> &[u8] {
        let start = id * self.dim * 2;
        let end = start + self.dim * 2;
        &self.mmap.as_ref().expect("disk mapping").bytes()[start..end]
    }

    #[inline]
    fn f16_at(bytes: &[u8], off: usize) -> f32 {
        f16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32()
    }

    #[inline]
    fn disk_norm(&self, bytes: &[u8]) -> f32 {
        let mut s = 0.0f32;
        for d in 0..self.dim {
            let x = Self::f16_at(bytes, d * 2);
            s += x * x;
        }
        s.max(0.0).sqrt()
    }

    fn raw_vector_into(&self, id: usize, out: &mut Vec<f32>) {
        out.clear();
        if self.dim == 0 {
            return;
        }
        if id < self.disk_len {
            let bytes = self.disk_bytes(id);
            let n = self.disk_norm(bytes);
            out.reserve(self.dim);
            if n > 1e-12 {
                for d in 0..self.dim {
                    out.push(Self::f16_at(bytes, d * 2) / n);
                }
            } else {
                out.resize(self.dim, 0.0);
            }
        } else {
            let start = (id - self.disk_len) * self.dim;
            out.extend_from_slice(&self.fallback[start..start + self.dim]);
        }
    }

    fn raw_vector(&self, id: usize) -> Cow<'_, [f32]> {
        if id < self.disk_len {
            let mut out = Vec::with_capacity(self.dim);
            self.raw_vector_into(id, &mut out);
            Cow::Owned(out)
        } else {
            let start = (id - self.disk_len) * self.dim;
            Cow::Borrowed(&self.fallback[start..start + self.dim])
        }
    }

    fn dot_raw(&self, id: usize, rhs: &[f32]) -> f32 {
        if self.dim == 0 {
            return 0.0;
        }
        let upto = self.dim.min(rhs.len());
        if id < self.disk_len {
            let bytes = self.disk_bytes(id);
            let n = self.disk_norm(bytes);
            if !(n > 1e-12) {
                return 0.0;
            }
            let mut s = 0.0f32;
            for d in 0..upto {
                s += (Self::f16_at(bytes, d * 2) / n) * rhs[d];
            }
            s
        } else {
            let start = (id - self.disk_len) * self.dim;
            let mut s = 0.0f32;
            for d in 0..upto {
                s += self.fallback[start + d] * rhs[d];
            }
            s
        }
    }

    fn dot_raw_pair(&self, a: usize, b: usize) -> f32 {
        if self.dim == 0 {
            return 0.0;
        }
        let a_disk = a < self.disk_len;
        let b_disk = b < self.disk_len;
        let bytes_a = if a_disk { Some(self.disk_bytes(a)) } else { None };
        let bytes_b = if b_disk { Some(self.disk_bytes(b)) } else { None };
        let norm_a = bytes_a.map(|bytes| self.disk_norm(bytes));
        let norm_b = bytes_b.map(|bytes| self.disk_norm(bytes));
        if norm_a.map(|n| !(n > 1e-12)).unwrap_or(false)
            || norm_b.map(|n| !(n > 1e-12)).unwrap_or(false)
        {
            return 0.0;
        }
        let start_a = if a_disk { 0 } else { (a - self.disk_len) * self.dim };
        let start_b = if b_disk { 0 } else { (b - self.disk_len) * self.dim };
        let mut s = 0.0f32;
        for d in 0..self.dim {
            let va = match bytes_a {
                Some(bytes) => Self::f16_at(bytes, d * 2) / norm_a.unwrap_or(1.0),
                None => self.fallback[start_a + d],
            };
            let vb = match bytes_b {
                Some(bytes) => Self::f16_at(bytes, d * 2) / norm_b.unwrap_or(1.0),
                None => self.fallback[start_b + d],
            };
            s += va * vb;
        }
        s
    }
}

#[derive(Clone, Debug)]
pub struct Bead {
    pub id: usize,
    pub doc_key: String,
    pub title: String,
    pub section: String,
    pub year: Option<i32>,
    pub source_url: String,
    pub snippet: String,
    pub model: String,
    pub dim: usize,
}

impl Bead {
    pub fn heading(&self) -> String {
        if self.section.is_empty() {
            self.title.clone()
        } else {
            format!("{} — {}", self.title, self.section)
        }
    }
}

#[derive(Clone, Debug)]
pub struct NewBead {
    pub doc_key: String,
    pub title: String,
    pub section: String,
    pub year: Option<i32>,
    pub source_url: String,
    pub snippet: String,
    pub full_text: String,
    pub model: String,
    pub vector: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct Link {
    pub from_id: usize,
    pub to_id: usize,
    pub kind: String,
}

#[derive(Clone, Debug)]
pub struct NewLink {
    pub from_id: usize,
    pub to_id: usize,
    pub kind: String,
}

#[derive(Clone, Debug)]
pub struct DocCentroid {
    pub doc_key: String,
    pub vector: Vec<f32>,
    pub bead_ids: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct CartridgeData {
    pub dim: usize,
    pub beads: Vec<Bead>,
    raw_vectors: RawVectorStore,
    pub centroids: HashMap<String, DocCentroid>,
    pub centroid_order: Vec<String>,
    pub outgoing: HashMap<usize, Vec<Link>>,
    pub incoming: HashMap<usize, Vec<Link>>,
    pub corpus_mean: Vec<f32>,
    pub centered_vectors: Vec<f32>,
    pub model: String,
    transient_full_text: HashMap<usize, String>,
}

impl CartridgeData {
    pub fn len(&self) -> usize {
        self.beads.len()
    }

    pub fn is_empty(&self) -> bool {
        self.beads.is_empty()
    }

    pub fn raw_vector(&self, id: usize) -> Cow<'_, [f32]> {
        assert!(id < self.beads.len(), "bead id {} out of range", id);
        self.raw_vectors.raw_vector(id)
    }

    pub fn raw_vector_into(&self, id: usize, out: &mut Vec<f32>) {
        assert!(id < self.beads.len(), "bead id {} out of range", id);
        self.raw_vectors.raw_vector_into(id, out);
    }

    pub fn dot_raw(&self, id: usize, rhs: &[f32]) -> f32 {
        assert!(id < self.beads.len(), "bead id {} out of range", id);
        self.raw_vectors.dot_raw(id, rhs)
    }

    pub fn dot_raw_pair(&self, a: usize, b: usize) -> f32 {
        assert!(a < self.beads.len(), "bead id {} out of range", a);
        assert!(b < self.beads.len(), "bead id {} out of range", b);
        self.raw_vectors.dot_raw_pair(a, b)
    }

    pub fn transient_full_text(&self, id: usize) -> Option<&str> {
        self.transient_full_text.get(&id).map(String::as_str)
    }

    pub fn centered_vector(&self, id: usize) -> &[f32] {
        let d = self.dim;
        &self.centered_vectors[id * d..(id + 1) * d]
    }

    pub fn bead(&self, id: usize) -> &Bead {
        &self.beads[id]
    }

    pub fn doc_bead_ids(&self, doc_key: &str) -> Vec<usize> {
        self.centroids
            .get(doc_key)
            .map(|c| c.bead_ids.clone())
            .unwrap_or_default()
    }

    pub fn out_links(&self, bead_id: usize) -> &[Link] {
        self.outgoing
            .get(&bead_id)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn in_links(&self, bead_id: usize) -> &[Link] {
        self.incoming
            .get(&bead_id)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    /// Normalize a lookup query for title/doc_key comparison without touching
    /// passage text. Collapse whitespace and lowercase; punctuation stays
    /// significant so missing titles cannot silently match unrelated works.
    fn normalize_lookup(query: &str) -> String {
        query
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase()
    }

    /// Exact title or doc_key lookup only. Used for bare identifiers so an
    /// unknown name such as `Socrates` never silently binds to the first
    /// passage that happens to mention it in snippet/full_text.
    pub fn resolve_title(&self, query: &str) -> Option<String> {
        let norm = Self::normalize_lookup(query);
        if norm.is_empty() {
            return None;
        }
        for b in &self.beads {
            if Self::normalize_lookup(&b.doc_key) == norm
                || Self::normalize_lookup(&b.title) == norm
            {
                return Some(b.doc_key.clone());
            }
        }
        None
    }

    /// Explicit document lookup for `@"..."` (and cultivation helpers):
    /// exact title/doc_key first, then deterministic title/doc_key prefix
    /// match (handles a missing closing parenthesis). Never searches snippets
    /// or full_text.
    pub fn resolve_doc_title(&self, query: &str) -> Option<String> {
        if let Some(dk) = self.resolve_title(query) {
            return Some(dk);
        }
        let norm = Self::normalize_lookup(query);
        if norm.is_empty() {
            return None;
        }
        let mut best: Option<(usize, String, String)> = None;
        for b in &self.beads {
            let title = Self::normalize_lookup(&b.title);
            let dk_norm = Self::normalize_lookup(&b.doc_key);
            let title_match = title.starts_with(&norm);
            let dk_match = dk_norm.starts_with(&norm);
            if !(title_match || dk_match) {
                continue;
            }
            let diff = if title_match {
                title.len().saturating_sub(norm.len())
            } else {
                dk_norm.len().saturating_sub(norm.len())
            };
            let title_cand = b.title.clone();
            let dk_cand = b.doc_key.clone();
            let better = match &best {
                None => true,
                Some((bd, bt, bdk)) => {
                    diff < *bd || (diff == *bd && (&title_cand, &dk_cand) < (bt, bdk))
                }
            };
            if better {
                best = Some((diff, title_cand, dk_cand));
            }
        }
        best.map(|(_, _, dk)| dk)
    }

    /// Append a note bead to an in-memory overlay without writing SQLite or
    /// vectors.f16. Recomputes corpus mean/centered vectors and the note's
    /// document centroid so algebra can use it immediately.
    pub fn append_bead_in_memory(&mut self, item: NewBead) -> Result<usize> {
        if item.vector.len() != self.dim {
            return Err(GlasError::msg(format!(
                "bead dim {} does not match cartridge dim {}",
                item.vector.len(),
                self.dim
            )));
        }
        let id = self.beads.len();
        let NewBead {
            doc_key,
            title,
            section,
            year,
            source_url,
            snippet,
            full_text,
            model,
            vector: item_vector,
        } = item;
        let vector = normalize(&item_vector);
        self.beads.push(Bead {
            id,
            doc_key: doc_key.clone(),
            title,
            section,
            year,
            source_url,
            snippet,
            model: model.clone(),
            dim: self.dim,
        });
        self.raw_vectors.push_normalized(&vector);
        self.transient_full_text.insert(id, full_text);
        if self.model.is_empty() {
            self.model = model;
        }
        let entry = self
            .centroids
            .entry(doc_key.clone())
            .or_insert_with(|| DocCentroid {
                doc_key: doc_key.clone(),
                vector: vec![0.0f32; self.dim],
                bead_ids: Vec::new(),
            });
        if !self.centroid_order.contains(&doc_key) {
            self.centroid_order.push(doc_key.clone());
        }
        entry.bead_ids.push(id);
        let mut buf = Vec::with_capacity(self.dim);
        let mut sum = vec![0.0f32; self.dim];
        for bid in &entry.bead_ids {
            self.raw_vectors.raw_vector_into(*bid, &mut buf);
            for d in 0..self.dim {
                sum[d] += buf[d];
            }
        }
        entry.vector = normalize(&sum);

        let n = self.beads.len();
        let inv = 1.0 / n as f32;
        let mut mean = vec![0.0f32; self.dim];
        for i in 0..n {
            self.raw_vectors.raw_vector_into(i, &mut buf);
            for d in 0..self.dim {
                mean[d] += buf[d];
            }
        }
        for x in mean.iter_mut() {
            *x *= inv;
        }
        let mut centered = Vec::with_capacity(n * self.dim);
        for i in 0..n {
            self.raw_vectors.raw_vector_into(i, &mut buf);
            let mut c = vec![0.0f32; self.dim];
            for d in 0..self.dim {
                c[d] = buf[d] - mean[d];
            }
            centered.extend_from_slice(&normalize(&c));
        }
        self.corpus_mean = mean;
        self.centered_vectors = centered;
        Ok(id)
    }
}

#[derive(Clone, Debug)]
pub struct SymbolRow {
    pub name: String,
    pub created_at: i64,
    pub updated_at: i64,
    pub expr_source: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PoleRow {
    pub symbol: String,
    pub bead_id: usize,
    pub polarity: i8,
    pub weight: f32,
}

#[derive(Clone, Debug)]
pub struct JevLensRow {
    pub name: String,
    pub rubric: String,
    pub model: String,
    pub created_at: i64,
}

#[derive(Clone, Debug)]
pub struct PreservedBead {
    pub old_id: usize,
    pub bead: NewBead,
}

#[derive(Clone, Debug, Default)]
pub struct PersonalSnapshot {
    pub symbols: Vec<SymbolRow>,
    pub poles: Vec<PoleRow>,
    pub lenses: Vec<JevLensRow>,
    pub lens_scores: Vec<(String, usize, f32)>,
    pub beads: Vec<PreservedBead>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BeadIdentity {
    doc_key: String,
    title: String,
    section: String,
    year: Option<i32>,
    source_url: String,
    snippet: String,
    full_text: String,
    model: String,
    dim: usize,
}

fn bead_identity(bead: &NewBead) -> BeadIdentity {
    BeadIdentity {
        doc_key: bead.doc_key.clone(),
        title: bead.title.clone(),
        section: bead.section.clone(),
        year: bead.year,
        source_url: bead.source_url.clone(),
        snippet: bead.snippet.clone(),
        full_text: bead.full_text.clone(),
        model: bead.model.clone(),
        dim: bead.vector.len(),
    }
}

pub struct Cartridge {
    pub dir: PathBuf,
    pub data: Arc<CartridgeData>,
    conn: Mutex<Connection>,
}

fn init_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS beads(
            id INTEGER PRIMARY KEY,
            doc_key TEXT,
            title TEXT,
            section TEXT,
            year INTEGER NULL,
            source_url TEXT,
            snippet TEXT,
            full_text TEXT,
            model TEXT,
            dim INTEGER
        );
        CREATE INDEX IF NOT EXISTS idx_beads_doc_key ON beads(doc_key);
        CREATE TABLE IF NOT EXISTS links(
            from_id INTEGER,
            to_id INTEGER,
            kind TEXT,
            PRIMARY KEY(from_id, to_id, kind)
        );
        CREATE INDEX IF NOT EXISTS idx_links_from ON links(from_id);
        CREATE INDEX IF NOT EXISTS idx_links_to ON links(to_id);
        CREATE TABLE IF NOT EXISTS symbols(
            name TEXT PRIMARY KEY,
            created_at INTEGER,
            updated_at INTEGER,
            expr_source TEXT NULL
        );
        CREATE TABLE IF NOT EXISTS symbol_poles(
            symbol TEXT,
            bead_id INTEGER,
            polarity INTEGER CHECK(polarity IN (1, -1)),
            weight REAL,
            PRIMARY KEY(symbol, bead_id)
        );
        CREATE TABLE IF NOT EXISTS jev_lenses(
            name TEXT PRIMARY KEY,
            rubric TEXT,
            model TEXT,
            created_at INTEGER
        );
        CREATE TABLE IF NOT EXISTS jev_scores(
            lens TEXT,
            bead_id INTEGER,
            prob REAL,
            PRIMARY KEY(lens, bead_id)
        );
        CREATE INDEX IF NOT EXISTS idx_jev_scores_lens ON jev_scores(lens);",
    )?;
    Ok(())
}

impl Cartridge {
    /// Read-only worker view sharing the already-loaded `CartridgeData` and mmap
    /// buffers. Used by background grid evaluation so heavy expressions never
    /// block the TUI and can never write to `meta.sqlite`.
    pub fn fork_read_only(&self) -> Result<Self> {
        let meta_path = self.dir.join("meta.sqlite");
        let conn = Connection::open_with_flags(
            &meta_path,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )?;
        conn.busy_timeout(std::time::Duration::from_millis(200))?;
        Ok(Cartridge {
            dir: self.dir.clone(),
            data: Arc::clone(&self.data),
            conn: Mutex::new(conn),
        })
    }

    pub fn open(dir: &Path) -> Result<Self> {
        recover_interrupted_switch(dir);
        let meta_path = dir.join("meta.sqlite");
        if !meta_path.exists() {
            return Err(GlasError::msg(format!(
                "cartridge not found at {} (missing meta.sqlite). Run `glas seed` or `glas ingest` first.",
                dir.display()
            )));
        }
        let conn = Connection::open(&meta_path)?;
        conn.busy_timeout(std::time::Duration::from_millis(5000))?;
        init_schema(&conn)?;

        let mut beads = Vec::new();
        {
            let mut stmt = conn.prepare(
                "SELECT id, doc_key, title, section, year, source_url, snippet, model, dim FROM beads ORDER BY id",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok(Bead {
                    id: r.get::<_, i64>(0)? as usize,
                    doc_key: r.get::<_, Option<String>>(1)?.unwrap_or_default(),
                    title: r.get::<_, Option<String>>(2)?.unwrap_or_default(),
                    section: r.get::<_, Option<String>>(3)?.unwrap_or_default(),
                    year: r.get::<_, Option<i64>>(4)?.map(|v| v as i32),
                    source_url: r.get::<_, Option<String>>(5)?.unwrap_or_default(),
                    snippet: r.get::<_, Option<String>>(6)?.unwrap_or_default(),
                    model: r.get::<_, Option<String>>(7)?.unwrap_or_default(),
                    dim: r.get::<_, Option<i64>>(8)?.unwrap_or(0) as usize,
                })
            })?;
            for row in rows {
                beads.push(row?);
            }
        }
        for (i, b) in beads.iter().enumerate() {
            if b.id != i {
                return Err(GlasError::msg(format!(
                    "cartridge bead ids are not contiguous: row {} has id {}",
                    i, b.id
                )));
            }
        }
        let n = beads.len();
        let dim = if n > 0 { beads[0].dim } else { 0 };
        let raw_vectors = if n > 0 && dim > 0 {
            let vec_path = dir.join("vectors.f16");
            let file = fs::File::open(&vec_path).map_err(|e| {
                GlasError::msg(format!(
                    "failed to read {}: {}",
                    vec_path.display(),
                    e
                ))
            })?;
            let mut actual = file
                .metadata()
                .map_err(|e| {
                    GlasError::msg(format!(
                        "failed to read {}: {}",
                        vec_path.display(),
                        e
                    ))
                })?
                .len() as usize;
            let expected = n * dim * 2;
            if actual > expected {
                // A crash between vector persistence and SQLite commit can
                // leave an uncommitted trailing vector tail. The SQLite rows
                // are authoritative, so trim the tail and recover cleanly.
                if let Ok(rw) = OpenOptions::new().write(true).open(&vec_path) {
                    if rw.set_len(expected as u64).is_ok() {
                        let _ = rw.sync_data();
                    }
                }
                // Even if a read-only cartridge cannot be truncated, read only
                // the committed prefix so the cartridge remains reloadable.
                actual = expected;
            }
            if actual != expected {
                return Err(GlasError::msg(format!(
                    "vectors.f16 has {} bytes, expected {} ({} beads × {} dims × 2)",
                    actual, expected, n, dim
                )));
            }
            let mmap = if actual > 0 {
                Some(Arc::new(MmapFile::from_file(&file, actual)?))
            } else {
                None
            };
            RawVectorStore::from_mmap(dim, n, mmap)
        } else {
            RawVectorStore::empty(dim)
        };

        let mut links = Vec::new();
        {
            let mut stmt =
                conn.prepare("SELECT from_id, to_id, kind FROM links ORDER BY from_id, to_id, kind")?;
            let rows = stmt.query_map([], |r| {
                Ok(Link {
                    from_id: r.get::<_, i64>(0)? as usize,
                    to_id: r.get::<_, i64>(1)? as usize,
                    kind: r.get::<_, Option<String>>(2)?.unwrap_or_default(),
                })
            })?;
            for row in rows {
                links.push(row?);
            }
        }
        let mut outgoing: HashMap<usize, Vec<Link>> = HashMap::new();
        let mut incoming: HashMap<usize, Vec<Link>> = HashMap::new();
        for l in links {
            if l.from_id < n && l.to_id < n {
                outgoing.entry(l.from_id).or_default().push(l.clone());
                incoming.entry(l.to_id).or_default().push(l);
            }
        }

        // Corpus mean and per-doc centroids, streamed from vectors.f16.
        let mut mean = vec![0.0f32; dim];
        let mut acc: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        let mut buf = Vec::with_capacity(dim);
        for b in &beads {
            raw_vectors.raw_vector_into(b.id, &mut buf);
            for d in 0..dim {
                mean[d] += buf[d];
            }
            let entry = acc
                .entry(b.doc_key.clone())
                .or_insert_with(|| (vec![0.0f32; dim], Vec::new()));
            for d in 0..dim {
                entry.0[d] += buf[d];
            }
            entry.1.push(b.id);
        }
        if n > 0 && dim > 0 {
            for x in mean.iter_mut() {
                *x /= n as f32;
            }
        }
        let mut centroids = HashMap::new();
        let mut centroid_order = Vec::with_capacity(acc.len());
        for (doc_key, (sum, ids)) in acc {
            let centroid = normalize(&sum);
            centroid_order.push(doc_key.clone());
            centroids.insert(
                doc_key.clone(),
                DocCentroid {
                    doc_key,
                    vector: centroid,
                    bead_ids: ids,
                },
            );
        }

        // Centered vectors (relative to the global corpus mean).
        let mut centered_vectors = Vec::with_capacity(n * dim);
        for i in 0..n {
            raw_vectors.raw_vector_into(i, &mut buf);
            let mut c = vec![0.0f32; dim];
            for d in 0..dim {
                c[d] = buf[d] - mean[d];
            }
            centered_vectors.extend_from_slice(&normalize(&c));
        }

        let model = beads
            .first()
            .map(|b| b.model.clone())
            .unwrap_or_default();

        let data = Arc::new(CartridgeData {
            dim,
            beads,
            raw_vectors,
            centroids,
            centroid_order,
            outgoing,
            incoming,
            corpus_mean: mean,
            centered_vectors,
            model,
            transient_full_text: HashMap::new(),
        });

        Ok(Cartridge {
            dir: dir.to_path_buf(),
            data,
            conn: Mutex::new(conn),
        })
    }

    pub fn create(dir: &Path, items: &[NewBead], links: &[NewLink]) -> Result<Self> {
        fs::create_dir_all(dir)?;
        let meta_path = dir.join("meta.sqlite");
        let vec_path = dir.join("vectors.f16");
        if meta_path.exists() {
            let _ = fs::remove_file(&meta_path);
        }
        if vec_path.exists() {
            let _ = fs::remove_file(&vec_path);
        }
        let conn = Connection::open(&meta_path)?;
        init_schema(&conn)?;
        let n = items.len();
        let dim = items.first().map(|b| b.vector.len()).unwrap_or(0);
        for (i, item) in items.iter().enumerate() {
            if item.vector.len() != dim {
                return Err(GlasError::msg(format!(
                    "bead {} has dim {}, expected {}",
                    i,
                    item.vector.len(),
                    dim
                )));
            }
        }
        {
            let tx = conn.unchecked_transaction()?;
            let mut stmt = tx.prepare(
                "INSERT INTO beads(id, doc_key, title, section, year, source_url, snippet, full_text, model, dim)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            )?;
            for (i, item) in items.iter().enumerate() {
                stmt.execute(params![
                    i as i64,
                    item.doc_key,
                    item.title,
                    item.section,
                    item.year.map(|y| y as i64),
                    item.source_url,
                    item.snippet,
                    item.full_text,
                    item.model,
                    dim as i64
                ])?;
            }
            drop(stmt);
            let mut lstmt =
                tx.prepare("INSERT OR IGNORE INTO links(from_id, to_id, kind) VALUES (?1, ?2, ?3)")?;
            for l in links {
                if l.from_id < n && l.to_id < n {
                    lstmt.execute(params![l.from_id as i64, l.to_id as i64, l.kind])?;
                }
            }
            drop(lstmt);
            tx.commit()?;
        }
        drop(conn);

        {
            let file = fs::File::create(&vec_path)?;
            let mut writer = BufWriter::new(file);
            for item in items {
                let v = normalize(&item.vector);
                for x in &v {
                    writer.write_all(&f16::from_f32(*x).to_le_bytes())?;
                }
            }
            writer.flush()?;
        }
        Cartridge::open(dir)
    }

    pub fn append_beads(&self, items: &[NewBead], links: &[NewLink]) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let data = &self.data;
        let dim = data.dim;
        for item in items {
            if item.vector.len() != dim {
                return Err(GlasError::msg(format!(
                    "bead dim {} does not match cartridge dim {}",
                    item.vector.len(),
                    dim
                )));
            }
        }
        let base = data.beads.len();
        let n = items.len();
        let conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        let vec_path = self.dir.join("vectors.f16");
        let expected_bytes = base * dim * 2;
        let existing_len = match fs::metadata(&vec_path) {
            Ok(meta) => meta.len() as usize,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && base == 0 => 0,
            Err(e) => {
                return Err(GlasError::msg(format!(
                    "failed to read {}: {}",
                    vec_path.display(),
                    e
                )))
            }
        };
        if existing_len != expected_bytes {
            return Err(GlasError::msg(format!(
                "vectors.f16 has {} bytes, expected {} before append ({} beads × {} dims × 2)",
                existing_len, expected_bytes, base, dim
            )));
        }
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&vec_path)
            .map_err(|e| {
                GlasError::msg(format!(
                    "failed to open {} for append: {}",
                    vec_path.display(),
                    e
                ))
            })?;
        let orig_len = existing_len;
        let mut payload = Vec::with_capacity(n * dim * 2);
        for item in items {
            let v = normalize(&item.vector);
            for x in &v {
                payload.extend_from_slice(&f16::from_f32(*x).to_le_bytes());
            }
        }
        // Persist vectors first; if anything fails, trim back to the last
        // committed vector prefix so meta.sqlite and vectors.f16 never diverge.
        let append_result = (|| -> std::io::Result<()> {
            file.seek(SeekFrom::End(0))?;
            file.write_all(&payload)?;
            file.flush()?;
            file.sync_data()?;
            Ok(())
        })();
        if let Err(e) = append_result {
            let _ = file.set_len(orig_len as u64);
            let _ = file.sync_data();
            return Err(GlasError::msg(format!(
                "failed to persist vectors.f16: {}",
                e
            )));
        }
        let tx_result = (|| -> Result<()> {
            let tx = conn.unchecked_transaction()?;
            let mut stmt = tx.prepare(
                "INSERT INTO beads(id, doc_key, title, section, year, source_url, snippet, full_text, model, dim)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            )?;
            for (j, item) in items.iter().enumerate() {
                stmt.execute(params![
                    (base + j) as i64,
                    item.doc_key,
                    item.title,
                    item.section,
                    item.year.map(|y| y as i64),
                    item.source_url,
                    item.snippet,
                    item.full_text,
                    item.model,
                    dim as i64
                ])?;
            }
            drop(stmt);
            let mut lstmt =
                tx.prepare("INSERT OR IGNORE INTO links(from_id, to_id, kind) VALUES (?1, ?2, ?3)")?;
            for l in links {
                lstmt.execute(params![l.from_id as i64, l.to_id as i64, l.kind])?;
            }
            drop(lstmt);
            tx.commit()?;
            Ok(())
        })();
        if let Err(e) = tx_result {
            let _ = file.set_len(orig_len as u64);
            let _ = file.sync_data();
            return Err(GlasError::msg(format!(
                "failed to commit bead metadata after vector append: {}",
                e
            )));
        }
        drop(conn);
        let _ = n;
        Ok(())
    }

    pub fn reload(&self) -> Result<Self> {
        Cartridge::open(&self.dir)
    }

    pub fn bead_full_text(&self, id: usize) -> Result<String> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        let text: Option<String> = conn.query_row(
            "SELECT full_text FROM beads WHERE id = ?1",
            params![id as i64],
            |r| r.get(0),
        )?;
        Ok(text.unwrap_or_default())
    }

    pub fn bead_full_texts(&self, ids: &[usize]) -> Result<Vec<String>> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        let mut stmt = conn.prepare("SELECT full_text FROM beads WHERE id = ?1")?;
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            let text: Option<String> = stmt.query_row(
                params![*id as i64],
                |r| r.get(0),
            )?;
            out.push(text.unwrap_or_default());
        }
        Ok(out)
    }

    // ---------- symbols / poles ----------

    pub fn load_symbols(&self) -> Result<Vec<SymbolRow>> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        let mut stmt =
            conn.prepare("SELECT name, created_at, updated_at, expr_source FROM symbols ORDER BY name")?;
        let rows = stmt.query_map([], |r| {
            Ok(SymbolRow {
                name: r.get(0)?,
                created_at: r.get(1)?,
                updated_at: r.get(2)?,
                expr_source: r.get(3)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn load_poles(&self) -> Result<HashMap<String, Vec<PoleRow>>> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        let mut stmt = conn.prepare(
            "SELECT symbol, bead_id, polarity, weight FROM symbol_poles ORDER BY symbol, bead_id",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(PoleRow {
                symbol: r.get(0)?,
                bead_id: r.get::<_, i64>(1)? as usize,
                polarity: r.get::<_, i64>(2)? as i8,
                weight: r.get(3)?,
            })
        })?;
        let mut out: HashMap<String, Vec<PoleRow>> = HashMap::new();
        for row in rows {
            let p = row?;
            out.entry(p.symbol.clone()).or_default().push(p);
        }
        Ok(out)
    }

    pub fn upsert_symbol(
        &self,
        name: &str,
        expr_source: Option<&str>,
        now: i64,
    ) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        conn.execute(
            "INSERT INTO symbols(name, created_at, updated_at, expr_source) VALUES (?1, ?2, ?2, ?3)
             ON CONFLICT(name) DO UPDATE SET updated_at=excluded.updated_at, expr_source=excluded.expr_source",
            params![name, now, expr_source],
        )?;
        Ok(())
    }

    pub fn ensure_symbol(&self, name: &str, now: i64) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        conn.execute(
            "INSERT INTO symbols(name, created_at, updated_at, expr_source) VALUES (?1, ?2, ?2, NULL)
             ON CONFLICT(name) DO UPDATE SET updated_at=excluded.updated_at",
            params![name, now],
        )?;
        Ok(())
    }

    pub fn set_pole(
        &self,
        symbol: &str,
        bead_id: usize,
        polarity: i8,
        weight: f32,
        now: i64,
    ) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        conn.execute(
            "INSERT INTO symbols(name, created_at, updated_at, expr_source) VALUES (?1, ?2, ?2, NULL)
             ON CONFLICT(name) DO UPDATE SET updated_at=excluded.updated_at",
            params![symbol, now],
        )?;
        conn.execute(
            "INSERT INTO symbol_poles(symbol, bead_id, polarity, weight) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(symbol, bead_id) DO UPDATE SET polarity=excluded.polarity, weight=excluded.weight",
            params![symbol, bead_id as i64, polarity as i64, weight],
        )?;
        Ok(())
    }

    pub fn delete_pole(&self, symbol: &str, bead_id: usize) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        conn.execute(
            "DELETE FROM symbol_poles WHERE symbol=?1 AND bead_id=?2",
            params![symbol, bead_id as i64],
        )?;
        Ok(())
    }

    pub fn clear_poles(&self, symbol: &str) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        conn.execute("DELETE FROM symbol_poles WHERE symbol=?1", params![symbol])?;
        Ok(())
    }

    pub fn delete_symbol(&self, symbol: &str) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        conn.execute("DELETE FROM symbol_poles WHERE symbol=?1", params![symbol])?;
        conn.execute("DELETE FROM symbols WHERE name=?1", params![symbol])?;
        Ok(())
    }

    // ---------- calibrated Jev lenses ----------

    pub fn upsert_jev_lens(
        &self,
        name: &str,
        rubric: &str,
        model: &str,
        now: i64,
    ) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        conn.execute(
            "INSERT INTO jev_lenses(name, rubric, model, created_at) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(name) DO UPDATE SET rubric=excluded.rubric, model=excluded.model",
            params![name, rubric, model, now],
        )?;
        Ok(())
    }
    pub fn delete_jev_scores(&self, lens: &str) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        conn.execute("DELETE FROM jev_scores WHERE lens=?1", params![lens])?;
        Ok(())
    }

    /// Remove a compiled Jev lens together with all of its cached scores.
    pub fn delete_jev_lens(&self, lens: &str) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        conn.execute("DELETE FROM jev_scores WHERE lens=?1", params![lens])?;
        conn.execute("DELETE FROM jev_lenses WHERE name=?1", params![lens])?;
        Ok(())
    }

    /// Atomically replace every cached score for a lens after a rubric/model
    /// change or complete recompile.
    pub fn replace_jev_scores(
        &self,
        name: &str,
        rubric: &str,
        model: &str,
        now: i64,
        rows: &[(usize, f32)],
    ) -> Result<()> {
        let mut conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM jev_scores WHERE lens=?1", params![name])?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO jev_scores(lens, bead_id, prob) VALUES (?1, ?2, ?3)",
            )?;
            for (bead_id, prob) in rows {
                stmt.execute(params![name, *bead_id as i64, *prob as f64])?;
            }
        }
        tx.execute(
            "INSERT INTO jev_lenses(name, rubric, model, created_at) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(name) DO UPDATE SET rubric=excluded.rubric, model=excluded.model",
            params![name, rubric, model, now],
        )?;
        tx.commit()?;
        Ok(())
    }

    pub fn load_jev_lenses(&self) -> Result<Vec<JevLensRow>> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        let mut stmt = conn.prepare(
            "SELECT name, rubric, model, created_at FROM jev_lenses ORDER BY name",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(JevLensRow {
                name: r.get(0)?,
                rubric: r.get::<_, Option<String>>(1)?.unwrap_or_default(),
                model: r.get::<_, Option<String>>(2)?.unwrap_or_default(),
                created_at: r.get::<_, Option<i64>>(3)?.unwrap_or(0),
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn load_all_jev_scores(&self) -> Result<Vec<(String, usize, f32)>> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        let mut stmt =
            conn.prepare("SELECT lens, bead_id, prob FROM jev_scores ORDER BY lens, bead_id")?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)? as usize,
                r.get::<_, f64>(2)? as f32,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn capture_personal_snapshot(&self) -> Result<PersonalSnapshot> {
        let symbols = self.load_symbols()?;
        let mut poles: Vec<PoleRow> = self
            .load_poles()?
            .into_values()
            .flatten()
            .collect();
        poles.sort_by(|a, b| {
            a.symbol
                .cmp(&b.symbol)
                .then_with(|| a.bead_id.cmp(&b.bead_id))
        });
        let lenses = self.load_jev_lenses()?;
        let lens_scores = self.load_all_jev_scores()?;
        let mut needed: BTreeSet<usize> = BTreeSet::new();
        for p in &poles {
            needed.insert(p.bead_id);
        }
        for (_, id, _) in &lens_scores {
            needed.insert(*id);
        }
        for b in &self.data.beads {
            if b.doc_key.starts_with("note:") {
                needed.insert(b.id);
            }
        }
        let mut beads = Vec::with_capacity(needed.len());
        for id in needed {
            if id >= self.data.len() {
                return Err(GlasError::msg(format!(
                    "cannot preserve cartridge: referenced bead {} is outside {} bead(s)",
                    id,
                    self.data.len()
                )));
            }
            let b = self.data.bead(id);
            beads.push(PreservedBead {
                old_id: id,
                bead: NewBead {
                    doc_key: b.doc_key.clone(),
                    title: b.title.clone(),
                    section: b.section.clone(),
                    year: b.year,
                    source_url: b.source_url.clone(),
                    snippet: b.snippet.clone(),
                    full_text: self.bead_full_text(id)?,
                    model: b.model.clone(),
                    vector: self.data.raw_vector(id).into_owned(),
                },
            });
        }
        Ok(PersonalSnapshot {
            symbols,
            poles,
            lenses,
            lens_scores,
            beads,
        })
    }

    pub fn apply_personal_snapshot(
        &self,
        snapshot: &PersonalSnapshot,
        old_to_new: &HashMap<usize, usize>,
    ) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        let tx = conn.unchecked_transaction()?;
        for sym in &snapshot.symbols {
            tx.execute(
                "INSERT INTO symbols(name, created_at, updated_at, expr_source)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(name) DO UPDATE SET
                    created_at=excluded.created_at,
                    updated_at=excluded.updated_at,
                    expr_source=excluded.expr_source",
                params![sym.name, sym.created_at, sym.updated_at, sym.expr_source],
            )?;
        }
        for pole in &snapshot.poles {
            let new_id = *old_to_new.get(&pole.bead_id).ok_or_else(|| {
                GlasError::msg(format!(
                    "cannot preserve pole {}: old bead {} has no stable target",
                    pole.symbol, pole.bead_id
                ))
            })?;
            tx.execute(
                "INSERT OR IGNORE INTO symbols(name, created_at, updated_at, expr_source)
                 VALUES (?1, 0, 0, NULL)",
                params![pole.symbol],
            )?;
            tx.execute(
                "INSERT INTO symbol_poles(symbol, bead_id, polarity, weight)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(symbol, bead_id) DO UPDATE SET
                    polarity=excluded.polarity, weight=excluded.weight",
                params![
                    pole.symbol,
                    new_id as i64,
                    pole.polarity as i64,
                    pole.weight as f64
                ],
            )?;
        }
        for lens in &snapshot.lenses {
            tx.execute(
                "INSERT INTO jev_lenses(name, rubric, model, created_at)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(name) DO UPDATE SET
                    rubric=excluded.rubric,
                    model=excluded.model,
                    created_at=excluded.created_at",
                params![lens.name, lens.rubric, lens.model, lens.created_at],
            )?;
        }
        for (lens, old_id, prob) in &snapshot.lens_scores {
            let new_id = old_to_new.get(old_id).copied().ok_or_else(|| {
                GlasError::msg(format!(
                    "cannot preserve lens {} score: old bead {} has no stable target",
                    lens, old_id
                ))
            })?;
            tx.execute(
                "INSERT INTO jev_scores(lens, bead_id, prob)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(lens, bead_id) DO UPDATE SET prob=excluded.prob",
                params![lens, new_id as i64, *prob as f64],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn load_jev_scores(&self, lens: &str) -> Result<HashMap<usize, f32>> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        let mut stmt = conn.prepare("SELECT bead_id, prob FROM jev_scores WHERE lens=?1")?;
        let rows = stmt.query_map(params![lens], |r| {
            Ok((r.get::<_, i64>(0)? as usize, r.get::<_, f64>(1)? as f32))
        })?;
        let mut out = HashMap::new();
        for row in rows {
            let (id, prob) = row?;
            out.insert(id, prob);
        }
        Ok(out)
    }

    pub fn get_jev_score(&self, lens: &str, bead_id: usize) -> Result<Option<f32>> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        let mut stmt = conn.prepare(
            "SELECT prob FROM jev_scores WHERE lens=?1 AND bead_id=?2",
        )?;
        let mut rows = stmt.query(params![lens, bead_id as i64])?;
        if let Some(row) = rows.next()? {
            Ok(Some(row.get::<_, f64>(0)? as f32))
        } else {
            Ok(None)
        }
    }

    pub fn set_jev_score(&self, lens: &str, bead_id: usize, prob: f32) -> Result<()> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| GlasError::msg("cartridge connection lock poisoned"))?;
        conn.execute(
            "INSERT INTO jev_scores(lens, bead_id, prob) VALUES (?1, ?2, ?3)
             ON CONFLICT(lens, bead_id) DO UPDATE SET prob=excluded.prob",
            params![lens, bead_id as i64, prob],
        )?;
        Ok(())
    }

    // ---------- resolution ----------

    pub fn resolve_title(&self, query: &str) -> Option<String> {
        self.data.resolve_title(query)
    }

    pub fn resolve_doc_title(&self, query: &str) -> Option<String> {
        self.data.resolve_doc_title(query)
    }
}

fn replace_file_atomically(src: &Path, dst: &Path) -> Result<()> {
    let parent = dst.parent().unwrap_or(Path::new("."));
    let name = dst
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = parent.join(format!(
        ".{}.restore-{}-{}",
        name,
        std::process::id(),
        stamp
    ));
    if let Err(e) = fs::copy(src, &tmp) {
        let _ = fs::remove_file(&tmp);
        return Err(e.into());
    }
    if let Err(e) = fs::rename(&tmp, dst) {
        let _ = fs::remove_file(&tmp);
        return Err(e.into());
    }
    Ok(())
}

fn recover_interrupted_switch(dir: &Path) {
    let marker = dir.join(".seed_switch");
    if !marker.exists() {
        return;
    }
    if let Ok(text) = fs::read_to_string(&marker) {
        let backup = PathBuf::from(text.trim());
        let backup_meta = backup.join("meta.sqlite");
        let backup_vec = backup.join("vectors.f16");
        if backup_meta.exists() {
            let _ = replace_file_atomically(&backup_meta, &dir.join("meta.sqlite"));
            if backup_vec.exists() {
                let _ = replace_file_atomically(&backup_vec, &dir.join("vectors.f16"));
            }
        }
    }
    let _ = fs::remove_file(&marker);
    let _ = fs::remove_file(dir.join(".meta.sqlite.new"));
    let _ = fs::remove_file(dir.join(".vectors.f16.new"));
}

fn validate_personal_snapshot(
    check: &Cartridge,
    snapshot: &PersonalSnapshot,
    old_to_new: &HashMap<usize, usize>,
) -> Result<()> {
    let symbols: HashMap<String, SymbolRow> = check
        .load_symbols()?
        .into_iter()
        .map(|s| (s.name.clone(), s))
        .collect();
    for expected in &snapshot.symbols {
        let got = symbols.get(&expected.name).ok_or_else(|| {
            GlasError::msg(format!(
                "preservation validation failed: symbol {} missing",
                expected.name
            ))
        })?;
        if got.created_at != expected.created_at
            || got.updated_at != expected.updated_at
            || got.expr_source != expected.expr_source
        {
            return Err(GlasError::msg(format!(
                "preservation validation failed: symbol {} definition differs",
                expected.name
            )));
        }
    }
    let poles = check.load_poles()?;
    for expected in &snapshot.poles {
        let new_id = *old_to_new.get(&expected.bead_id).ok_or_else(|| {
            GlasError::msg(format!(
                "preservation validation failed: pole {} bead {} unmapped",
                expected.symbol, expected.bead_id
            ))
        })?;
        let got = poles
            .get(&expected.symbol)
            .and_then(|rows| rows.iter().find(|p| p.bead_id == new_id))
            .ok_or_else(|| {
                GlasError::msg(format!(
                    "preservation validation failed: pole {} -> bead {} missing",
                    expected.symbol, new_id
                ))
            })?;
        if got.polarity != expected.polarity
            || (got.weight - expected.weight).abs() > 1e-6
        {
            return Err(GlasError::msg(format!(
                "preservation validation failed: pole {} polarity/weight differs",
                expected.symbol
            )));
        }
    }
    let lenses: HashMap<String, JevLensRow> = check
        .load_jev_lenses()?
        .into_iter()
        .map(|l| (l.name.clone(), l))
        .collect();
    for expected in &snapshot.lenses {
        let got = lenses.get(&expected.name).ok_or_else(|| {
            GlasError::msg(format!(
                "preservation validation failed: lens {} missing",
                expected.name
            ))
        })?;
        if got.rubric != expected.rubric
            || got.model != expected.model
            || got.created_at != expected.created_at
        {
            return Err(GlasError::msg(format!(
                "preservation validation failed: lens {} definition differs",
                expected.name
            )));
        }
    }
    let scores: HashMap<(String, usize), f32> = check
        .load_all_jev_scores()?
        .into_iter()
        .map(|(lens, id, p)| ((lens, id), p))
        .collect();
    for (lens, old_id, prob) in &snapshot.lens_scores {
        let new_id = old_to_new.get(old_id).copied().ok_or_else(|| {
            GlasError::msg(format!(
                "preservation validation failed: lens {} score bead {} unmapped",
                lens, old_id
            ))
        })?;
        let got = scores.get(&(lens.clone(), new_id)).copied().ok_or_else(|| {
            GlasError::msg(format!(
                "preservation validation failed: lens {} score for bead {} missing",
                lens, new_id
            ))
        })?;
        if (got - *prob).abs() > 1e-7 {
            return Err(GlasError::msg(format!(
                "preservation validation failed: lens {} score differs",
                lens
            )));
        }
    }
    for pb in &snapshot.beads {
        let new_id = old_to_new.get(&pb.old_id).copied().ok_or_else(|| {
            GlasError::msg(format!(
                "preservation validation failed: bead {} unmapped",
                pb.old_id
            ))
        })?;
        let got = check.data.bead(new_id);
        let exp = &pb.bead;
        let got_full_text = check.bead_full_text(new_id)?;
        if got.doc_key != exp.doc_key
            || got.title != exp.title
            || got.section != exp.section
            || got.year != exp.year
            || got.source_url != exp.source_url
            || got.snippet != exp.snippet
            || got_full_text != exp.full_text
            || got.model != exp.model
            || got.dim != exp.vector.len()
        {
            return Err(GlasError::msg(format!(
                "preservation validation failed: bead {} material differs",
                pb.old_id
            )));
        }
        let got_vec = check.data.raw_vector(new_id);
        if got_vec.len() != exp.vector.len() || dot(got_vec.as_ref(), &exp.vector) < 0.999 {
            return Err(GlasError::msg(format!(
                "preservation validation failed: bead {} vector differs",
                pb.old_id
            )));
        }
    }
    Ok(())
}

/// Rebuild a cartridge from freshly seeded items without destroying personal
/// data. The replacement is built and validated in a sibling staging
/// directory; the live cartridge is only switched after a backup exists.
pub fn rebuild_cartridge_preserving(
    dir: &Path,
    items: &[NewBead],
    links: &[NewLink],
) -> Result<Cartridge> {
    let existing_snapshot = if dir.join("meta.sqlite").exists() {
        let old = Cartridge::open(dir)?;
        Some(old.capture_personal_snapshot()?)
    } else {
        None
    };

    let mut final_items = items.to_vec();
    let mut new_dim = final_items.first().map(|b| b.vector.len()).unwrap_or(0);
    for (i, item) in final_items.iter().enumerate() {
        if item.vector.len() != new_dim {
            return Err(GlasError::msg(format!(
                "bead {} has dim {}, expected {}",
                i,
                item.vector.len(),
                new_dim
            )));
        }
    }

    let mut old_to_new: HashMap<usize, usize> = HashMap::new();
    if let Some(snapshot) = &existing_snapshot {
        if new_dim == 0 && !snapshot.beads.is_empty() {
            new_dim = snapshot.beads[0].bead.vector.len();
        }
        for pb in &snapshot.beads {
            if pb.bead.vector.len() != new_dim {
                return Err(GlasError::msg(format!(
                    "cannot preserve personal bead {}: dim {} does not match new cartridge dim {}; stopping before any destructive change",
                    pb.old_id,
                    pb.bead.vector.len(),
                    new_dim
                )));
            }
        }
        let mut by_identity: HashMap<BeadIdentity, VecDeque<usize>> = HashMap::new();
        for (idx, item) in final_items.iter().enumerate() {
            by_identity
                .entry(bead_identity(item))
                .or_default()
                .push_back(idx);
        }
        for pb in &snapshot.beads {
            let ident = bead_identity(&pb.bead);
            if let Some(queue) = by_identity.get_mut(&ident) {
                if let Some(new_id) = queue.pop_front() {
                    old_to_new.insert(pb.old_id, new_id);
                    continue;
                }
            }
            let new_id = final_items.len();
            final_items.push(pb.bead.clone());
            old_to_new.insert(pb.old_id, new_id);
        }
    }

    let parent = dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let base = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("cartridge");
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let staging = parent.join(format!(
        ".{}.seed-stage-{}-{}",
        base,
        std::process::id(),
        stamp
    ));
    if staging.exists() {
        let _ = fs::remove_dir_all(&staging);
    }
    let build_result = (|| -> Result<()> {
        let staged = Cartridge::create(&staging, &final_items, links)?;
        if let Some(snapshot) = &existing_snapshot {
            staged.apply_personal_snapshot(snapshot, &old_to_new)?;
        }
        drop(staged);
        let check = Cartridge::open(&staging)?;
        if check.data.len() != final_items.len() {
            return Err(GlasError::msg(
                "preservation validation failed: staged bead count differs",
            ));
        }
        if let Some(snapshot) = &existing_snapshot {
            validate_personal_snapshot(&check, snapshot, &old_to_new)?;
        }
        Ok(())
    })();
    if let Err(e) = build_result {
        let _ = fs::remove_dir_all(&staging);
        return Err(e);
    }

    if crate::interrupt::is_interrupted() {
        let _ = fs::remove_dir_all(&staging);
        return Err(GlasError::msg("interrupted"));
    }

    let live_meta = dir.join("meta.sqlite");
    let live_vec = dir.join("vectors.f16");
    let had_existing = live_meta.exists();
    let backup_dir = if had_existing {
        let backups = dir.join("seed_backups");
        fs::create_dir_all(&backups)?;
        let backup = backups.join(format!("backup-{}-{}", stamp, std::process::id()));
        fs::create_dir_all(&backup)?;
        fs::copy(&live_meta, backup.join("meta.sqlite"))?;
        if live_vec.exists() {
            fs::copy(&live_vec, backup.join("vectors.f16"))?;
        }
        Some(backup)
    } else {
        None
    };
    let marker = dir.join(".seed_switch");
    if let Some(backup) = &backup_dir {
        fs::write(&marker, backup.to_string_lossy().as_bytes())?;
    }
    let switch_result = (|| -> Result<()> {
        let staged_meta = staging.join("meta.sqlite");
        let staged_vec = staging.join("vectors.f16");
        let new_live_meta = dir.join(".meta.sqlite.new");
        let new_live_vec = dir.join(".vectors.f16.new");
        fs::rename(&staged_meta, &new_live_meta)?;
        fs::rename(&staged_vec, &new_live_vec)?;
        fs::rename(&new_live_meta, &live_meta)?;
        if let Err(e) = fs::rename(&new_live_vec, &live_vec) {
            if let Some(backup) = &backup_dir {
                let _ = replace_file_atomically(&backup.join("meta.sqlite"), &live_meta);
                if backup.join("vectors.f16").exists() {
                    let _ = replace_file_atomically(
                        &backup.join("vectors.f16"),
                        &live_vec,
                    );
                }
            } else {
                let _ = fs::remove_file(&live_meta);
            }
            return Err(e.into());
        }
        Ok(())
    })();
    if let Err(e) = switch_result {
        let _ = fs::remove_file(dir.join(".meta.sqlite.new"));
        let _ = fs::remove_file(dir.join(".vectors.f16.new"));
        if let Some(backup) = &backup_dir {
            let _ = replace_file_atomically(&backup.join("meta.sqlite"), &live_meta);
            if backup.join("vectors.f16").exists() {
                let _ = replace_file_atomically(&backup.join("vectors.f16"), &live_vec);
            }
        }
        let _ = fs::remove_file(&marker);
        let _ = fs::remove_dir_all(&staging);
        return Err(e);
    }
    if had_existing {
        let _ = fs::remove_file(&marker);
    }
    let _ = fs::remove_dir_all(&staging);
    Cartridge::open(dir)
}
