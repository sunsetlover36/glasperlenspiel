pub mod algebra;
pub mod app;
pub mod ast;
pub mod cartridge;
pub mod config;
pub mod crawl;
pub mod engine;
pub mod frontier;
pub mod grid;
pub mod ingest;
pub mod interrupt;
pub mod jev;
pub mod parser;
pub mod pdf;
pub mod prepare;
pub mod reader;
pub mod repl;

use std::fmt;

#[derive(Debug, Clone)]
pub struct GlasError(pub String);

impl GlasError {
    pub fn msg(s: impl Into<String>) -> Self {
        GlasError(s.into())
    }
}

impl fmt::Display for GlasError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GlasError {}

impl From<std::io::Error> for GlasError {
    fn from(e: std::io::Error) -> Self {
        GlasError(e.to_string())
    }
}

impl From<rusqlite::Error> for GlasError {
    fn from(e: rusqlite::Error) -> Self {
        GlasError(e.to_string())
    }
}

impl From<serde_json::Error> for GlasError {
    fn from(e: serde_json::Error) -> Self {
        GlasError(e.to_string())
    }
}

impl From<reqwest::Error> for GlasError {
    fn from(e: reqwest::Error) -> Self {
        GlasError(e.to_string())
    }
}

pub type Result<T, E = GlasError> = std::result::Result<T, E>;
