use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::prepare::DEFAULT_PREPARE_MODEL;
use crate::{GlasError, Result};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GlasConfig {
    pub openrouter_api_key: Option<String>,
    pub openai_api_key: Option<String>,
    pub jev_api_key: Option<String>,
    pub openrouter_embedding_model: Option<String>,
    pub prepare_model: Option<String>,
    pub jev_model: Option<String>,
    #[serde(default)]
    pub openrouter_explain_model: Option<String>,
    #[serde(default)]
    pub explain_language: Option<String>,
    pub default_cartridge: Option<PathBuf>,
}

fn nonempty(v: Option<String>) -> Option<String> {
    v.and_then(|s| {
        let t = s.trim().to_string();
        if t.is_empty() { None } else { Some(t) }
    })
}

fn env_nonempty(name: &str) -> Option<String> {
    env::var(name).ok().and_then(|v| {
        let t = v.trim().to_string();
        if t.is_empty() { None } else { Some(t) }
    })
}

pub fn config_path() -> Result<PathBuf> {
    if let Some(p) = env_nonempty("GLAS_CONFIG_PATH") {
        return Ok(PathBuf::from(p));
    }
    if let Some(xdg) = env_nonempty("XDG_CONFIG_HOME") {
        return Ok(PathBuf::from(xdg).join("glas").join("config.toml"));
    }
    if let Some(home) = env_nonempty("HOME") {
        return Ok(PathBuf::from(home).join(".config").join("glas").join("config.toml"));
    }
    Err(GlasError::msg("cannot determine config path: set GLAS_CONFIG_PATH or HOME"))
}

impl GlasConfig {
    pub fn load() -> Result<Self> {
        let path = config_path()?;
        Self::load_from(&path)
    }

    pub fn load_from(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let text = fs::read_to_string(path).map_err(|e| {
            GlasError::msg(format!("failed to read config {}: {}", path.display(), e))
        })?;
        toml::from_str(&text).map_err(|e| {
            GlasError::msg(format!("invalid config {}: {}", path.display(), e))
        })
    }

    pub fn save(&self) -> Result<()> {
        let path = config_path()?;
        self.save_to(&path)
    }

    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let text = toml::to_string(self)
            .map_err(|e| GlasError::msg(format!("failed to serialize config: {}", e)))?;
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| GlasError::msg(format!("invalid config path {}", path.display())))?;
        let tmp = path.with_file_name(format!(".{}.{}.tmp", file_name, std::process::id()));
        {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(text.as_bytes())?;
            f.write_all(b"\n")?;
            f.sync_all()?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(&tmp)?.permissions();
            perms.set_mode(0o600);
            fs::set_permissions(&tmp, perms)?;
        }
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn masked(&self) -> Vec<String> {
        let path = config_path()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|e| format!("<{}>", e));
        vec![
            format!("config: {}", path),
            format!("openrouter_api_key: {}", mask_opt(self.openrouter_api_key.as_deref())),
            format!("openai_api_key: {}", mask_opt(self.openai_api_key.as_deref())),
            format!("jev_api_key: {}", mask_opt(self.jev_api_key.as_deref())),
            format!(
                "openrouter_embedding_model: {}",
                self.openrouter_embedding_model.as_deref().unwrap_or("(default)")
            ),
            format!("prepare_model: {}", self.prepare_model.as_deref().unwrap_or(DEFAULT_PREPARE_MODEL)),
            format!("jev_model: {}", self.jev_model.as_deref().unwrap_or("jev-latest")),
            format!(
                "openrouter_explain_model: {}",
                self.openrouter_explain_model.as_deref().unwrap_or("(default)")
            ),
            format!(
                "explain_language: {}",
                self.explain_language.as_deref().unwrap_or("(match source)")
            ),
            format!(
                "default_cartridge: {}",
                self.default_cartridge
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "./cartridges/canon".to_string())
            ),
        ]
    }

    pub fn prompt_setup(&mut self) -> Result<()> {
        println!("glas setup — Enter keeps existing, '-' clears");
        let fields: [(&str, Option<String>); 3] = [
            (
                &format!("OpenRouter API key [{}]: ", mask_opt(self.openrouter_api_key.as_deref())),
                self.openrouter_api_key.clone(),
            ),
            (
                &format!("Jev API key [{}]: ", mask_opt(self.jev_api_key.as_deref())),
                self.jev_api_key.clone(),
            ),
            (
                &format!(
                    "Default cartridge [{}]: ",
                    self.default_cartridge
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "./cartridges/canon".to_string())
                ),
                self.default_cartridge
                    .as_ref()
                    .map(|p| p.display().to_string()),
            ),
        ];
        let mut answers = Vec::new();
        for (prompt, _) in fields {
            print!("{}", prompt);
            let _ = io::stdout().flush();
            let mut line = String::new();
            io::stdin().read_line(&mut line)?;
            answers.push(line.trim().to_string());
        }
        if !answers[0].is_empty() {
            self.openrouter_api_key = if answers[0] == "-" {
                None
            } else {
                Some(answers[0].clone())
            };
        }
        if !answers[1].is_empty() {
            self.jev_api_key = if answers[1] == "-" {
                None
            } else {
                Some(answers[1].clone())
            };
        }
        if !answers[2].is_empty() {
            self.default_cartridge = if answers[2] == "-" {
                None
            } else {
                Some(PathBuf::from(&answers[2]))
            };
        }
        self.save()?;
        println!("✓ config saved to {}", config_path()?.display());
        Ok(())
    }
}

pub fn mask_key(key: &str) -> String {
    let chars: Vec<char> = key.trim().chars().collect();
    if chars.is_empty() {
        return "(unset)".to_string();
    }
    let prefix: String = chars.iter().take(chars.len().min(6)).collect();
    let suffix: String = if chars.len() > 10 {
        chars.iter().rev().take(4).collect::<Vec<_>>().into_iter().rev().collect()
    } else if chars.len() > 6 {
        chars.iter().rev().take(2).collect::<Vec<_>>().into_iter().rev().collect()
    } else {
        String::new()
    };
    if suffix.is_empty() {
        format!("{}…", prefix)
    } else {
        format!("{}…{}", prefix, suffix)
    }
}

fn mask_opt(v: Option<&str>) -> String {
    match v.and_then(|s| {
        let t = s.trim();
        if t.is_empty() { None } else { Some(t) }
    }) {
        Some(k) => mask_key(k),
        None => "(unset)".to_string(),
    }
}

impl GlasConfig {
    fn load_or_default() -> Self {
        Self::load().unwrap_or_default()
    }

    pub fn openrouter_api_key(&self) -> Option<String> {
        nonempty(self.openrouter_api_key.clone())
    }
    pub fn openai_api_key(&self) -> Option<String> {
        nonempty(self.openai_api_key.clone())
    }
    pub fn jev_api_key(&self) -> Option<String> {
        nonempty(self.jev_api_key.clone())
    }
    pub fn openrouter_embedding_model(&self) -> Option<String> {
        nonempty(self.openrouter_embedding_model.clone())
    }
    pub fn prepare_model(&self) -> Option<String> {
        nonempty(self.prepare_model.clone())
    }
    pub fn jev_model(&self) -> Option<String> {
        nonempty(self.jev_model.clone())
    }
    pub fn openrouter_explain_model(&self) -> Option<String> {
        nonempty(self.openrouter_explain_model.clone())
    }
    pub fn explain_language(&self) -> Option<String> {
        nonempty(self.explain_language.clone())
    }
}

pub fn openrouter_api_key() -> Option<String> {
    env_nonempty("OPENROUTER_API_KEY")
        .or_else(|| GlasConfig::load_or_default().openrouter_api_key())
}

pub fn openai_api_key() -> Option<String> {
    env_nonempty("OPENAI_API_KEY")
        .or_else(|| GlasConfig::load_or_default().openai_api_key())
}

pub fn jev_api_key() -> Option<String> {
    env_nonempty("JEV_API_KEY")
        .or_else(|| env_nonempty("TYPESAFE_API_KEY"))
        .or_else(|| GlasConfig::load_or_default().jev_api_key())
}

pub fn openrouter_embedding_model() -> Option<String> {
    env_nonempty("OPENROUTER_EMBEDDING_MODEL")
        .or_else(|| GlasConfig::load_or_default().openrouter_embedding_model())
}

pub fn prepare_model() -> String {
    env_nonempty("GLAS_PREPARE_MODEL")
        .or_else(|| GlasConfig::load_or_default().prepare_model())
        .unwrap_or_else(|| DEFAULT_PREPARE_MODEL.to_string())
}

pub fn jev_model() -> String {
    let raw = env_nonempty("JEV_MODEL")
        .or_else(|| GlasConfig::load_or_default().jev_model())
        .unwrap_or_else(|| crate::jev::JEV_DEFAULT_MODEL.to_string());
    crate::jev::normalize_jev_model(&raw)
}

pub fn run_setup_cli(show: bool) -> Result<()> {
    let mut cfg = GlasConfig::load()?;
    if show {
        for line in cfg.masked() {
            println!("{}", line);
        }
        return Ok(());
    }
    cfg.prompt_setup()
}
