use std::path::PathBuf;

use clap::{Parser, Subcommand};

use glas::algebra::Value;
use glas::engine::Engine;
use glas::ingest;
use glas::prepare;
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
    /// Stage 1: structurally annotate raw text with an LLM, optionally Jev-gate, and emit clean .jsonl
    Prepare {
        /// Raw .txt/.md file, directory of files, or .jsonl
        path: PathBuf,
        /// Clean .jsonl output ready for `glas ingest`
        #[arg(long)]
        out: PathBuf,
        /// Rejected records JSONL (defaults to <out>.rejected.jsonl)
        #[arg(long)]
        rejected_out: Option<PathBuf>,
        /// Skip documents whose doc_key already exists in the target cartridge
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        skip_existing: bool,
        /// Run Typesafe Jev quality gate once per document
        #[arg(long, default_value_t = false)]
        jev_gate: bool,
        /// Jev gate rubric
        #[arg(long, default_value = glas::prepare::DEFAULT_JEV_RUBRIC)]
        rubric: String,
        /// Minimum Jev score to keep a document
        #[arg(long, default_value_t = 0.35)]
        min_score: f32,
    },
    /// Import local .md/.txt directories or .jsonl files into a cartridge
    Ingest {
        /// File or directory to ingest
        path: PathBuf,
        /// Optional maximum number of new beads
        #[arg(long)]
        limit: Option<usize>,
        /// Ingest chunks even when their doc_key already exists in the cartridge
        #[arg(long, default_value_t = false)]
        allow_duplicates: bool,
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
        Some(Commands::Prepare {
            path,
            out,
            rejected_out,
            skip_existing,
            jev_gate,
            rubric,
            min_score,
        }) => {
            let opts = prepare::PrepareOptions {
                out,
                rejected_out,
                cartridge: Some(cli.cartridge.clone()),
                skip_existing,
                jev_gate,
                rubric,
                min_score,
            };
            prepare::prepare_path(&path, &opts).map(|summary| {
                eprintln!(
                    "[prepare] done: {} doc(s), {} chunk(s), {} rejected, {} link(s)",
                    summary.kept_docs,
                    summary.kept_chunks,
                    summary.rejected,
                    summary.links_resolved
                );
            })
        }
        Some(Commands::Ingest {
            path,
            limit,
            allow_duplicates,
        }) => {
            ingest::ingest_path_with_options(
                &path,
                &cli.cartridge,
                limit,
                allow_duplicates,
            )
            .map(|n| {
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
