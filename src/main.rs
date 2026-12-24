use std::path::PathBuf;

use clap::{Parser, Subcommand};

use glas::algebra::Value;
use glas::config;
use glas::crawl;
use glas::engine::Engine;
use glas::ingest;
use glas::jev::JevClient;
use glas::prepare;
use glas::repl;

#[derive(Parser, Debug)]
#[command(
    name = "glas",
    version,
    about = "Glasperlenspiel — offline algebraic engine & console REPL for playing with knowledge",
    after_help = "Setup:      glas setup            (saves keys/default cartridge in ~/.config/glas/config.toml)\nEmbeddings: OPENROUTER_API_KEY=... glas seed --out ./cartridges/canon\nPrepare:    OPENROUTER_API_KEY=... JEV_API_KEY=... glas prepare essays.txt --out clean.jsonl --jev-gate\nCrawl:      JEV_API_KEY=... glas crawl https://example.com/essay --out crawl.jsonl [--by \"me - \\\"crypto casino\\\"\"]\nLenses:     JEV_API_KEY=... glas lens <name> --rubric \"...\" [--top 300 --seed-expr \"...\"]"
)]
struct Cli {
    /// Cartridge directory (meta.sqlite + vectors.f16); defaults to config or ./cartridges/canon
    #[arg(long, global = true)]
    cartridge: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Configure API keys and default cartridge in ~/.config/glas/config.toml
    Setup {
        /// Show current configuration with masked keys
        #[arg(long, default_value_t = false)]
        show: bool,
    },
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
    /// Crawl a web seed (no LLM) and emit clean .jsonl ready for `glas ingest`
    Crawl {
        /// Starting URL (e.g. https://yesterweb.org/no-to-web3/)
        url: String,
        /// Clean .jsonl output ready for `glas ingest`
        #[arg(long)]
        out: PathBuf,
        /// Rejected records JSONL (defaults to <out>.rejected.jsonl)
        #[arg(long)]
        rejected_out: Option<PathBuf>,
        /// Following depth (1 = seed page + 1 hop of its content links)
        #[arg(long, default_value_t = 1)]
        depth: usize,
        /// Maximum total pages fetched including the seed
        #[arg(long, default_value_t = 30)]
        max_pages: usize,
        /// Stay on the seed host instead of following cross-domain essay links
        #[arg(long, default_value_t = false)]
        same_domain: bool,
        /// Skip pages whose doc_key or source_url already exists in the cartridge
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        skip_existing: bool,
        /// Require Jev page filtering (enabled automatically when a Jev key is set)
        #[arg(long, default_value_t = false)]
        jev_gate: bool,
        /// Disable Jev page filtering even when a Jev key is set
        #[arg(long, default_value_t = false)]
        no_jev_gate: bool,
        /// Jev quality gate rubric
        #[arg(long, default_value = glas::prepare::DEFAULT_JEV_RUBRIC)]
        rubric: String,
        /// Minimum Jev score to keep a page / focus link
        #[arg(long, default_value_t = 0.35)]
        min_score: f32,
        /// Optional topic rubric; ranks/filters outgoing links when page budget is tight
        #[arg(long)]
        focus: Option<String>,
        /// Algebra steering expression (Crystal) ranking outgoing links
        #[arg(long = "by", alias = "steer")]
        steer_expr: Option<String>,
        /// Automatically run `glas ingest` on the crawl output
        #[arg(long, default_value_t = false)]
        ingest: bool,
        /// Only print the final crawl summary (no live progress)
        #[arg(short = 'q', long, default_value_t = false)]
        quiet: bool,
        /// Print detailed per-page and link-steering trace
        #[arg(short = 'v', long, default_value_t = false)]
        verbose: bool,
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
    let loaded_config = match config::GlasConfig::load() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("glas: {}", e);
            std::process::exit(1);
        }
    };
    let cartridge = cli
        .cartridge
        .clone()
        .or_else(|| loaded_config.default_cartridge.clone())
        .unwrap_or_else(|| PathBuf::from("./cartridges/canon"));
    let result = match cli.command {
        Some(Commands::Setup { show }) => config::run_setup_cli(show),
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
                cartridge: Some(cartridge.clone()),
                skip_existing,
                jev_gate,
                rubric,
                min_score,
                cache_dir: None,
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
        Some(Commands::Crawl {
            url,
            out,
            rejected_out,
            depth,
            max_pages,
            same_domain,
            skip_existing,
            jev_gate,
            no_jev_gate,
            rubric,
            min_score,
            focus,
            steer_expr,
            ingest,
            quiet,
            verbose,
        }) => {
            let jev_client = if jev_gate || focus.is_some() || !no_jev_gate {
                JevClient::from_env().ok()
            } else {
                None
            };
            if jev_gate && no_jev_gate {
                Err(glas::GlasError::msg(
                    "--jev-gate and --no-jev-gate cannot be used together",
                ))
            } else if jev_gate && jev_client.is_none() {
                Err(glas::GlasError::msg(
                    "JEV_API_KEY (or TYPESAFE_API_KEY) is required for --jev-gate",
                ))
            } else if focus.is_some() && jev_client.is_none() {
                Err(glas::GlasError::msg(
                    "JEV_API_KEY (or TYPESAFE_API_KEY) is required for --focus",
                ))
            } else if focus.is_some() && steer_expr.is_some() {
                Err(glas::GlasError::msg(
                    "use either --focus or --by/--steer, not both",
                ))
            } else {
                let steer_res: glas::Result<Option<crawl::SteerTarget>> =
                    if let Some(expr) = steer_expr.as_deref() {
                        Engine::open(&cartridge).and_then(|mut engine| {
                            let crystal = engine.eval_steer_crystal(expr)?;
                            Ok(Some(crawl::SteerTarget {
                                crystal,
                                data: engine.cartridge.data.clone(),
                                mode: engine.law,
                                cartridge_dir: cartridge.clone(),
                            }))
                        })
                    } else {
                        Ok(None)
                    };
                steer_res.and_then(|steer| {
                    let opts = crawl::CrawlOptions {
                        out: out.clone(),
                        rejected_out,
                        cartridge: Some(cartridge.clone()),
                        depth,
                        max_pages,
                        same_domain,
                        skip_existing,
                        jev_gate: !no_jev_gate && jev_client.is_some(),
                        rubric,
                        min_score,
                        focus,
                        steer,
                        cache_dir: None,
                        quiet,
                        verbose,
                    };
                    let scorer = jev_client.as_ref().map(|c| c as &dyn prepare::JevScorer);
                    crawl::crawl_url(&url, &opts, scorer).and_then(|_| {
                        if ingest {
                            ingest::ingest_path_with_options(&out, &cartridge, None, false)
                                .map(|n| {
                                    eprintln!(
                                        "ingested {} bead(s) into {}",
                                        n,
                                        cartridge.display()
                                    );
                                })
                        } else {
                            eprintln!(
                                "[crawl] ready to ingest: glas ingest {} --cartridge {}",
                                out.display(),
                                cartridge.display()
                            );
                            Ok(())
                        }
                    })
                })
            }
        }
        Some(Commands::Ingest {
            path,
            limit,
            allow_duplicates,
        }) => {
            ingest::ingest_path_with_options(
                &path,
                &cartridge,
                limit,
                allow_duplicates,
            )
            .map(|n| {
                eprintln!(
                    "ingested {} bead(s) into {}",
                    n,
                    cartridge.display()
                );
            })
        }
        Some(Commands::Play {
            file,
            color,
            legacy_strings,
        }) => Engine::open(&cartridge).and_then(|mut engine| {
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
            Engine::open(&cartridge).and_then(|mut engine| {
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
            Engine::open(&cartridge).and_then(|mut engine| {
                engine.set_legacy_strings(legacy_strings);
                repl::run_repl(engine)
            })
        }
        None => Engine::open(&cartridge).and_then(repl::run_repl),
    };
    if let Err(e) = result {
        eprintln!("glas: {}", e);
        std::process::exit(1);
    }
}
