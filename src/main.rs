use std::path::PathBuf;

use clap::{Parser, Subcommand};

use glas::algebra::Value;
use glas::engine::Engine;
use glas::ingest;
use glas::repl;

#[derive(Parser, Debug)]
#[command(
    name = "glas",
    version,
    about = "Glasperlenspiel — offline algebraic engine & console REPL for playing with knowledge",
    after_help = "Embeddings: OPENROUTER_API_KEY=... glas seed --out ./cartridges/canon\nLenses:     JEV_API_KEY=... glas lens <name> --rubric \"...\" [--top 300 --seed-expr \"...\"]"
)]
struct Cli {
    /// Cartridge directory (meta.sqlite + vectors.f16)
    #[arg(long, global = true, default_value = "./cartridges/canon")]
    cartridge: PathBuf,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Open the interactive blackboard console
    Repl {
        /// Interpret plain "..." strings as legacy corpus document references
        #[arg(long, default_value_t = false)]
        legacy_strings: bool,
    },
    /// Seed a cartridge from Wikipedia + embed with OpenRouter (OpenAI fallback)
    Seed {
        /// Output cartridge directory
        #[arg(long)]
        out: PathBuf,
        /// Maximum number of beads (chunks) to write
        #[arg(long, default_value_t = 1800)]
        limit: usize,
        /// Deterministic sampling seed for per-article link shuffling
        #[arg(long, default_value_t = glas::ingest::DEFAULT_SAMPLING_SEED)]
        sampling_seed: u64,
    },
    /// Import local .md/.txt directories or .jsonl files into a cartridge
    Ingest {
        /// File or directory to ingest
        path: PathBuf,
        /// Optional maximum number of new beads
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Deterministically replay a .glas file
    Play {
        /// Script file to replay
        file: PathBuf,
        /// Force ANSI styling even when stdout is not a terminal
        #[arg(long, default_value_t = false)]
        color: bool,
        /// Interpret plain "..." strings as legacy corpus document references
        #[arg(long, default_value_t = false)]
        legacy_strings: bool,
    },
    /// Compile a calibrated Typesafe Jev lens and cache its scores in meta.sqlite
    Lens {
        /// Lens name (usable as an offline first-class Crystal afterwards)
        name: String,
        /// Quality rubric, e.g. "lived personal craft vs secondhand summary"
        #[arg(long)]
        rubric: String,
        /// Maximum candidate beads to score (top diverse or ranked by seed expr)
        #[arg(long, default_value_t = 300)]
        top: usize,
        /// Rank candidates by this expression instead of top diverse beads
        #[arg(long)]
        seed_expr: Option<String>,
        /// Alias for --top (maximum candidate beads)
        #[arg(long)]
        limit: Option<usize>,
    },
}

fn main() {
    let cli = Cli::parse();
    let result = match cli.command {
        Some(Commands::Seed {
            out,
            limit,
            sampling_seed,
        }) => ingest::seed_wikipedia_with_seed(&out, limit, sampling_seed).map(|n| {
            eprintln!(
                "seeded {} bead(s) into {}",
                n,
                out.display()
            );
        }),
        Some(Commands::Ingest { path, limit }) => {
            ingest::ingest_path(&path, &cli.cartridge, limit).map(|n| {
                eprintln!(
                    "ingested {} bead(s) into {}",
                    n,
                    cli.cartridge.display()
                );
            })
        }
        Some(Commands::Play {
            file,
            color,
            legacy_strings,
        }) => Engine::open(&cli.cartridge).and_then(|mut engine| {
            engine.set_legacy_strings(legacy_strings);
            repl::run_play(&file, engine, color)
        }),
        Some(Commands::Lens {
            name,
            rubric,
            top,
            seed_expr,
            limit,
        }) => {
            let limit = limit.unwrap_or(top);
            Engine::open(&cli.cartridge).and_then(|mut engine| {
                let report =
                    engine.compile_lens(&name, &rubric, seed_expr.as_deref(), limit, false)?;
                eprintln!(
                    "[lens] {}: {} evaluated ({} cached, {} fetched, coverage {}/{}, model {})",
                    report.name,
                    report.evaluated,
                    report.cached,
                    report.fetched,
                    report.scored_count,
                    report.total_count,
                    report.model
                );
                let lines = repl::render_value_lines(
                    &Value::Crystal(report.crystal.clone()),
                    engine.data(),
                    engine.law,
                    false,
                );
                for l in lines {
                    println!("{}", l);
                }
                Ok(())
            })
        }
        Some(Commands::Repl { legacy_strings }) => {
            Engine::open(&cli.cartridge).and_then(|mut engine| {
                engine.set_legacy_strings(legacy_strings);
                repl::run_repl(engine)
            })
        }
        None => Engine::open(&cli.cartridge).and_then(repl::run_repl),
    };
    if let Err(e) = result {
        eprintln!("glas: {}", e);
        std::process::exit(1);
    }
}
