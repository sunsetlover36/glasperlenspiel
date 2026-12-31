use std::io::{self, IsTerminal};
use std::path::PathBuf;

use clap::{Parser, Subcommand};

use glas::algebra::Value;
use glas::app;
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
    /// Open the interactive browser / blackboard console
    Repl {
        /// Force the classic line-oriented REPL instead of the TUI browser
        #[arg(long, default_value_t = false)]
        plain: bool,
    },
    /// Open the minimalist Orca-style 2D spatial glas grid
    Grid {
        /// Optional saved board name under <cartridge>/boards/<name>.json
        board_name: Option<String>,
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
    /// Crawl one or more web seeds (no LLM) and emit clean .jsonl ready for `glas ingest`
    Crawl {
        /// Starting URL(s) (e.g. https://yesterweb.org/no-to-web3/)
        #[arg(value_name = "URL")]
        urls: Vec<String>,
        /// Read additional seed URLs from a file (one URL per line; # comments allowed)
        #[arg(long = "from-file")]
        from_file: Option<PathBuf>,
        /// Clean .jsonl output ready for `glas ingest`
        #[arg(long)]
        out: PathBuf,
        /// Rejected records JSONL (defaults to <out>.rejected.jsonl)
        #[arg(long)]
        rejected_out: Option<PathBuf>,
        /// Following depth (0 = seed pages only; 1 = seed page + 1 hop of its content links)
        #[arg(long)]
        depth: Option<usize>,
        /// Maximum total pages fetched across all seeds
        #[arg(long)]
        max_pages: Option<usize>,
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
            urls,
            from_file,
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
                let seed_res: glas::Result<(Vec<String>, usize, usize)> = (|| {
                    let mut seeds = urls;
                    if let Some(file) = from_file.as_deref() {
                        seeds.extend(crawl::read_url_list_file(file)?);
                    }
                    if seeds.is_empty() {
                        return Err(glas::GlasError::msg(
                            "glas crawl: provide at least one URL or --from-file <path>",
                        ));
                    }
                    let depth = depth.unwrap_or(0);
                    if let Some(m) = max_pages {
                        if m < seeds.len() {
                            return Err(glas::GlasError::msg(format!(
                                "--max-pages {} is smaller than {} seed URL(s)",
                                m,
                                seeds.len()
                            )));
                        }
                    }
                    let max_pages = max_pages.unwrap_or_else(|| {
                        if depth == 0 {
                            seeds.len()
                        } else {
                            seeds.len().max(30)
                        }
                    });
                    Ok((seeds, depth, max_pages))
                })();
                seed_res.and_then(|(seeds, depth, max_pages)| {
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
                        };
                        let scorer = jev_client.as_ref().map(|c| c as &dyn prepare::JevScorer);
                        crawl::crawl_urls(&seeds, &opts, scorer).and_then(|_| {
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
        Some(Commands::Play { file, color }) => {
            Engine::open(&cartridge).and_then(|engine| repl::run_play(&file, engine, color))
        }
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
        Some(Commands::Grid { board_name }) => {
            Engine::open(&cartridge).and_then(|mut engine| {
                glas::grid::run_grid(&mut engine, board_name.as_deref())
            })
        }
        Some(Commands::Repl { plain }) => Engine::open(&cartridge).and_then(|mut engine| {
            let tty = io::stdin().is_terminal() && io::stdout().is_terminal();
            if plain || !tty {
                repl::run_repl(engine)
            } else {
                app::run_browser(&mut engine).map(|_| ())
            }
        }),
        None => Engine::open(&cartridge).and_then(|mut engine| {
            let tty = io::stdin().is_terminal() && io::stdout().is_terminal();
            if tty {
                app::run_browser(&mut engine).map(|_| ())
            } else {
                repl::run_repl(engine)
            }
        }),
    };
    if let Err(e) = result {
        eprintln!("glas: {}", e);
        std::process::exit(1);
    }
}
