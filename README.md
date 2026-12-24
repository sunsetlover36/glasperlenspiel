# glas — Glasperlenspiel

Offline algebraic engine and chess-sheet console for playing with knowledge. A cartridge is embedded once at ingest time and then sealed on disk; during play `glas` makes zero model calls and runs deterministic moves in RAM in milliseconds.

## Build & test

```sh
cargo build --release
cargo test
```

The binary is `target/release/glas`.

## Setup (zero-env-hassle)

```sh
glas setup                 # prompts for OpenRouter key, Jev key, default cartridge
glas setup --show          # shows config path + masked keys
# inside the REPL:
:setup                     # interactive prompt
:setup show                # inspect config
```

Config lives at `~/.config/glas/config.toml` (override with `GLAS_CONFIG_PATH`, or `$XDG_CONFIG_HOME/glas/config.toml`).
Keys are saved atomically with mode `0600` on Unix and always masked in output (`sk-or-…a1b2`).
Non-empty environment variables always win over `config.toml`:

```toml
openrouter_api_key = "..."
openai_api_key = "..."
jev_api_key = "..."
openrouter_embedding_model = "openai/text-embedding-3-large"
prepare_model = "deepseek/deepseek-v4.1-flash-1214"
jev_model = "jev-latest"
default_cartridge = "./cartridges/canon"
```

If `--cartridge` is omitted, `glas` uses `default_cartridge` from config, then falls back to `./cartridges/canon`.

## Quick start

Seed the canonical cartridge (Wikipedia + OpenRouter embeddings; `--limit 1800` caps chunks):

```sh
OPENROUTER_API_KEY=... glas seed --out ./cartridges/canon --limit 1800  # add --sampling-seed <u64> for reproducible link sampling
# Optional: OPENROUTER_EMBEDDING_MODEL=openai/text-embedding-3-large
# Fallback: OPENAI_API_KEY=... (uses api.openai.com text-embedding-3-large)
```

OpenRouter is checked first; OpenAI is used only when `OPENROUTER_API_KEY` is unset.
Seed progress (requests, cache hits, retries, waits, articles, chunks, embedding batches) prints to `stderr`.
Wikipedia responses are cached under `<out>/wiki_cache/` (override with `GLAS_WIKI_CACHE_DIR`), so restarts resume
from cached responses and pagination checkpoints. Configure ingestion with:

```sh
GLAS_WIKI_CONTACT=you@example.com        # included in the identifiable User-Agent
GLAS_WIKI_MIN_INTERVAL_MS=1000           # serialized request rate limit
GLAS_WIKI_MAX_RETRIES=7                  # transient errors / HTTP 429/503
GLAS_WIKI_BACKOFF_MS=5000                # exponential backoff base (+ jitter)
GLAS_WIKI_BACKOFF_MAX_MS=120000
GLAS_WIKI_TIMEOUT_SECS=30
```

Or build a cartridge from local Markdown / text / JSONL in two stages:

```sh
# Stage 1 — structural LLM annotation only (never rewrites prose) + optional Jev gate
OPENROUTER_API_KEY=... JEV_API_KEY=... glas prepare ./raw-notes \
  --out ./prepared/clean.jsonl \
  --cartridge ./cartridges/canon \
  --jev-gate \
  --rubric "Substantive essay or primary cultural artifact, not boilerplate" \
  --min-score 0.35
# Model defaults to deepseek/deepseek-v4.1-flash-1214; override with GLAS_PREPARE_MODEL.
# Rejected junk/boilerplate/existing/Jev-gated items go to <out>.rejected.jsonl
# (override with --rejected-out). Mentions resolve to batch + cartridge links.
# Jev scores are cached in prepare_cache.sqlite next to --out.

# Stage 2 — deterministic embedding + import (no generative LLM calls)
OPENROUTER_API_KEY=... glas ingest ./prepared/clean.jsonl --cartridge ./cartridges/canon
# Existing doc_keys are skipped unless --allow-duplicates is passed.
# JSONL links/mentions resolve inside the batch and against existing meta.sqlite.
# Without embedding credentials local ingest uses deterministic hashed fallback.
```

Or crawl web essays deterministically (no generative LLM; optional Jev page/link filter):

```sh
JEV_API_KEY=... glas crawl https://yesterweb.org/no-to-web3/ \
  --out ./prepared/crawl.jsonl \
  --cartridge ./cartridges/canon \
  --depth 1 \
  --max-pages 30 \
  --jev-gate \
  --focus "critique of web3 and decentralization"
# Algebra steering from the cartridge (a non-empty Crystal):
#   --by 'me - "crypto casino"'   (alias: --steer '...')
# The steer expression ranks outgoing links; Jev page-gating still filters fetched pages.
# Jev gate is enabled automatically when JEV_API_KEY / TYPESAFE_API_KEY is set;
# disable with --no-jev-gate, or force --jev-gate (errors if the key is missing).
# --same-domain stays on the seed host; default follows cross-domain essay links.
# --skip-existing true (default) skips doc_keys/source_urls already in meta.sqlite.
# Responses and Jev verdicts are cached in crawl_cache.sqlite next to --out.
# Rejected pages (too-short/JS stubs, binaries, Jev misses) go to <out>.rejected.jsonl.

# Then ingest the crawl output (or pass --ingest to run it automatically):
OPENROUTER_API_KEY=... glas ingest ./prepared/crawl.jsonl --cartridge ./cartridges/canon
# or: JEV_API_KEY=... OPENROUTER_API_KEY=... glas crawl <url> --out crawl.jsonl --ingest
```

Compile a calibrated Typesafe Jev lens (`jev-latest`) once; its probabilities are cached in `meta.sqlite` and then work offline as a first-class crystal:

```sh
JEV_API_KEY=... glas lens craft --rubric "lived personal craft vs secondhand summary" \
  --top 300 [--seed-expr "Castalia"]
# Also accepts TYPESAFE_API_KEY and JEV_MODEL (default jev-latest).
# `:lens <name> [@ <seed expr>] = "<rubric>"` evaluates 120 distinct documents by
# rubric affinity (or explicit seed); output shows coverage (scored/total beads).
# Unscored beads are reported as unknown in `A in lens`, never silently treated
# as matches. Changing a lens's rubric or model invalidates its old cached `jev_scores`.
```

Play an example deterministically:

```sh
glas play examples/0000_invention.glas --cartridge ./cartridges/canon
```

Open the interactive console (`glas` alone also opens the REPL with `--cartridge ./cartridges/canon`):

```sh
glas repl --cartridge ./cartridges/canon
```

Prompt is `01> `, switching to `03b> ` on variations.

## Console

Each move prints a compact Position Card:

- `● Title  [fit 0.81 · coh 0.74 · glas]` — named crystal; up to four distinct-source witnesses
- `◇ [unnamed crystal · fit 0.67 · coh 0.69]` — ≥2 distinct-source witnesses, awaiting a name
- `∅ [silence · max 0.08 < 0.14]` — honest epistemic silence (centered space)

Meta-commands (they do not consume moves):

| Command | Effect |
|---|---|
| `:open <1..4>` | Full passage, source, year, links/~links, poles of a current witness |
| `:peek` | Show the top 3 scored candidates (including sub-threshold ones) for the last move |
| `:unfold <name>` | Symbol / document / witness detail |
| `:law [glas\|naive]` | Inspect or hot-swap the algebra law |
| `:tree`, `:goto <n>`, `:back` | Inspect and branch the move tree chess-style |
| `:symbols` | List cultivated personal symbols and Jev lenses |
| `:lens <name> [@ <seed expr>] = "<rubric>"` | Score 120 distinct documents (rubric-guided or seeded) via Jev, cache `jev_scores`, print coverage and Position Card |
| `:setup [show]` | Configure API keys/default cartridge or show masked config |
| `:add <path> [-y]` | Prepare a local file/dir, preview kept/rejected, then ingest and hot-reload the live cartridge |
| `:add <url>` / `:crawl <url>` | Crawl a URL (no LLM), optional `by <expr>` link steering, `--rubric "..."`, `--min-score N`, preview `[Y/n/inspect]`, then hot-reload |
| `:save <file.glas>`, `:load <file.glas>` | Save/load the current line |
| `:solve full` | Scan the full candidate pool instead of the coarse top-400 |
| `:why [<expr>] ["question"]` | Dry read-only explainer: send up to 4 witnesses (full passages) to OpenRouter for concise evidence-grounded bullets or a direct answer; `:why _ "question"` asks about the last result |
| `:map [<expr>] [thr]` | Deterministically cluster a crystal's positive sources (average-linkage cosine; default threshold 0.26) and expose clusters as ephemeral `^1..^K` operands |
| `:clear` / `:cls` | Clear the terminal screen and scrollback |

## Moves

```text
Solaris                  # bare identifier: symbols, lenses, then exact title/doc_key only
@"Solaris (1972 film)"   # explicit corpus document reference (exact/prefix title/doc_key)
"Solaris"                # arbitrary natural-language text literal

"Personal craft"         # plain quotes are always arbitrary text
() | ∅                   # keyboard / Unicode empty crystal (silence)
@"New Atlantis" | Bensalem | _ | $2 | %2 | %2#3
%N             # result of move N on the active branch (matches 01>, 02>, ...)
%N#K           # witness K (1-based) of move N on the active branch
^N             # ephemeral cluster N from the last :map (not persisted in meta.sqlite)
A + B          # constellation sum
A - B          # orthogonal rejection
A & B          # harmonic resonance
A >> B         # non-commutative refraction through B's horizon
A >> links     # outgoing wikilinks/citations (source doc excluded)
A >> ~links    # incoming backlinks (source doc excluded)
A : B          # rotor (directed structural transition)
C >> (A : B)   # rotor transport; A : B :: C : ? desugars to this
A @ 1960..1975 # time slice (also @"Douglas Engelbart" @ 1960..1975)
?A             # boundary probe for active refinement
A >> ?         # distant search outside A's top-80 neighbors and links
A in B         # first-class membership audit: A's own evidence supports B?
A !in B        # negated membership audit (works at prompt, solve, every)

let a = expr               # static snapshot symbol
let a                      # empty PolesOnly symbol (keeps existing poles)
let live() = expr          # 0-arg live symbol, re-evaluated on every use
let f(x) = expr            # function
a += #1                    # witness reference from current card
a -= $42                   # exact bead id
a += "Vintage perfume"     # append/reuse personal note bead + attach (+ pole)
a -= "An unwanted echo"    # negative pole; duplicate text reuses the same bead
a += @"Solaris (1972 film)" # explicit corpus document cultivation
a += @"Solaris" * 2.5      # explicit pole weight (also 0.5 * X); `* 1` resets
a -= _                     # evaluate any expression and attach top witnesses
X * 2.5 | 0.5 * X          # scale weight (cultivation) or operand influence (algebra)

bridge A @ 1960..1990, B @ 1960..1990   # structural midpoint maximizing min(s(x,A), s(x,B))
solve lhs(x) = rhs(x)      # parallel execution-based equation solve
solve lhs(x) != ∅          # existence study (also != () / = ())
solve A ?op B = C          # operator search over + - & >> :

# Systems of constraints with optional unknown and horizon domain
solve { (atmosphere >> x) = (ars >> x); x != atmosphere; x & ars = () }
solve r { @"Francis Bacon" >> r = @"New Atlantis" }
solve x: Religion { x & "personal deity" = () }
solve x: (ars - me) {
    (x >> chaos) = (x >> order)
    x != @"Umberto Eco"
}

# Universal claim across a horizon (∀): reports holds/refuted and ranks
# Socratic counterexamples by horizon membership × violation severity.
every x: Religion { x in "Creator God" }
every x: me { spark(x) != () }
every x: SubGroup { x - SuperTheme = () }
every x: Religion { x !in "RDBMS" }
```

Inside `{ ... }`, constraints may be separated by newlines and/or `;`; the REPL uses a
continuation prompt `..> ` until braces balance, and `:load` / `glas play` / `:save`
round-trip multi-line blocks. A horizon (`x: H`) evaluates `H` once, scores all
eligible symbols and documents against it (without excluding `H`'s own constituent
documents), and restricts the parallel solver to the qualifying horizon members.
`every x: H { ... }` is the universal counterpart: it keeps the core horizon
(explicit positive-pole constituents plus strong semantic members, using lead + top-2
chunk horizon scoring, excluding self-named category/index meta-pages when `H` names
a category, cap 300, outlier-resistant cutoff), checks each member in parallel, and
ranks counterexamples by `sqrt(h_score) * (0.35 + 0.65 * violation_severity)`. On
`✗ refuted`, `_` and `:open 1` point at the chief Socratic counterexample; on `✓ holds`,
they point at the chief supporting witness.

Bare identifiers never search passage `snippet`/`full_text`; an unknown name such as
`Socrates` errors honestly instead of silently resolving to a passage that mentions it.
Prefer `@"Title"` for explicit documents and `"text"` for arbitrary text.

Move references `%N` and `%N#K` resolve against the active branch's move history
(matching the `01>`, `02>`, ... prompt numbers), not global history: after `:goto` or
`:back` the history is rebuilt for that branch, and `:tree` shows each move number.
Move references are valid in top-level moves, `let x = %N` snapshots, and `:why`, but
are rejected inside `let f(x) = ...` / `let live() = ...` function bodies.

`:map` clusters a crystal's positive sources by average-linkage cosine similarity
(default threshold `0.26`, optional trailing numeric threshold):
```text
:map                           # cluster current _
:map me                        # cluster symbol me read-only
:map me + ars 0.35             # explicit threshold after any complete expression
:map ^1 >> ^2                  # works on cluster operands too
let saved = ^1                 # freeze a cluster into a normal snapshot symbol
```
It prints `^k  [S src · P% · coh C]` per cluster (or `singleton`), source titles, and
up to two outward `→ pulls`. Cluster references `^N` are ephemeral session operands:
they are never written to `meta.sqlite`, cleared on a fresh engine, and rejected inside
function bodies, but usable in any algebra, `bridge`, `solve`, `every`, `:why`,
cultivation, and `:crawl ... by ^N`.

`A in B` / `A !in B` are first-class membership relations meaning the same thing at
the prompt, in `solve`, and in `every`: unlike corpus-wide harmonic `A & B`, membership
audits `A`'s own constituent evidence against `B` (`tau_in` = 0.18 Glas / 0.28 Naive),
with explicit constituent inclusion (`TempleOS in me` → support 1.00), explicit
exclusion, and Jev lens probability tiers. Top-level `A in B` prints a compact
`✓ true` / `✗ false` verdict with support and threshold; `solve x { x in team; x !in P }`
uses the same semantics. `:peek` is available only after a crystal move (not after
`solve`, `every`, or membership checks).

### `:map` ephemeral cluster map

`:map [<expr>] [threshold]` evaluates the expression read-only (without consuming a
move or changing `_`), groups its positive sources by `doc_key` (anonymous notes by
vector identity, Jev lenses by their scored positive territory), and runs deterministic
average-linkage agglomerative clustering in corpus-centered cosine space. Clusters are
sorted by source count, weight, then first label; each cluster crystal retains the
parent's negative poles/guards and reports its internal coherence plus up to two
external pulls outside the parent's source set. `^1..^K` immediately become ephemeral
operands for the next move.

### `:why` dry explainer

`:why` is read-only: it does not consume a move, does not change `_`, and does not
modify the cartridge. Forms:

```text
:why                         # explain current `_`
:why <expr>                  # evaluate expression dry and explain its witnesses
:why <expr> "question"       # answer a question grounded strictly in those passages
:why _ "question"            # ask about the current `_` result
```

A trailing quoted string is treated as the question only when an expression precedes
it; `?A` and `A >> ?` remain ordinary algebra expressions. Up to 4 witnesses are sent
with their title/year/section/score/doc_key and `full_text` truncated to ~300 words.
`GLAS_WHY_MODEL` overrides the OpenRouter chat model (default: prepare model).

### Cultivation weights and idempotence

Unweighted `sym += X` / `sym -= X` starts new membership at weight `1.0`. Repeating it with the same polarity
is a no-op, including when an explicit non-unit weight is already set. Explicit `sym += X * 2.5` assigns `2.5`
to the selected beads (documents attach every chunk; polarity switches flip the whole document); `* 1` resets to
unit weight. Existing historical weights (for example `2.0` from old replays) are never rewritten automatically:
inspect with `:unfold <symbol>` and correct explicitly with `sym += X * 1`.

Scoring is bounded in `[0, 1]`. Within each operand, positive weights normalize by max positive weight and negative
penalties by max(max positive, max negative); sources are balanced by `doc_key` (anonymous notes by vector identity)
so repeated chunks of one source do not multiply its influence. `A + B` combines source-balanced operand support as
`(max + 0.25 * min) / 1.25`, with relative outer factors applied first and common rescaling ignored. Nested sums
compose as a binary tree. `solve` compares centered source-balanced core summaries (0.50), score-weighted centered
witness centroids (0.35), and distinct-witness doc-key Jaccard (0.15), so differing cores can distinguish candidates
even when visible witnesses coincide. Exact whole-document aliases are deduplicated in the solver (user symbol kept,
underlying `doc_key` reported) while near-identical documents and differently weighted/filtered symbols remain distinct.

### Replay scope (`:load` and `glas play`)

Replaying a script runs in a session-only overlay: definitions, cultivation, personal notes and lenses are visible
and usable in the loaded tree, but never overwrite persistent personal data in `meta.sqlite`. Each `:load` starts
from the current persistent baseline, so repeated replays do not feed prior mutations back in; partial progress is
kept on a failed or interrupted load, and `:save` records the game for later. Ordinary interactive declarations and
cultivation (outside replay) persist normally. `let a` never clears an existing symbol or its poles.

### Live `:add` / `:crawl` and hot reload

Inside the REPL (outside `:load` replay overlays):

```text
:add essays.txt -y
:add https://example.com/essay --max-pages 20 -y
:crawl https://example.com/essay --max-pages 20 -y by me - "crypto casino"
```

`by <expr>` (and CLI `glas crawl --by` / `--steer`) evaluates any `glas` expression in the current
state — `_`, user symbols, lenses, text literals, functions — to a non-empty `Crystal`, batch-embeds
outgoing link texts (anchor + surrounding context) into the cartridge's embedding space, and ranks
which links to follow. Jev page-gating remains active when a Jev key exists in env/config (unless
`--no-jev`); `--rubric "..."` sets the gate rubric and `--min-score N` sets the 0..1 threshold
(default rubric with 0.35). `--focus` and `by <expr>` cannot be mixed in the same REPL call.

Staging outputs and shared caches live under `<cartridge>/staging/` (`staged.jsonl`,
`rejected.jsonl`, `crawl_cache.sqlite`, `prepare_cache.sqlite`). Without `-y`, `:add`/`:crawl`
prints a preview and asks `Ingest N chunk(s) from M doc(s) into <cartridge>? [Y/n/inspect]`.
Type `inspect` to see numbered `K1..` kept documents and `R1..` rejected items with source URLs;
while inspecting, `open K1` / `open R2` launches the URL in the system browser and `show K1` / `show R2`
prints the full staged metadata and excerpt without opening a browser. `y`/`n` completes or cancels.
On acceptance the new beads are ingested and the active cartridge is hot-reloaded in place:
the move tree, symbols, `_`, and law mode stay intact, and loaded lens score vectors extend with
`NaN` for the new beads so `scored/total` coverage remains honest. `:load` replays remain a
read-only session overlay; `:add` inside an overlay is refused.

### Text literals and caching

- `"..."` is arbitrary text; it participates in the full existing algebra (+, -, &, >>, :, time slices, functions, solve).
- Text vectors are cached in `embed_cache.sqlite` keyed by `(model, dim, text)` with the original text preserved.
- Ephemeral text literals do **not** enter corpus `beads` / centroids / solve candidates. Only `sym += "..."` / `sym -= "..."` creates a persisted `note:` bead and symbol pole.
- Repeated identical text reuses the cached vector and note bead; no duplicate rows, beads, or API requests.
- Cached text replays offline with no credentials. Uncached semantic text requires `OPENROUTER_API_KEY` (or `OPENAI_API_KEY`); hashed embeddings are only used for synthetic/local-hash cartridges, never real semantic cartridges.
- Escaped quotes (`\"`), newlines and Unicode are preserved verbatim.

### Legacy saved games

Plain-quoted corpus titles from before the literal/reference split are not reinterpreted by default. Use one of:

```sh
glas play old.glas --legacy-strings
# inside the REPL / file:
:legacy on
#! legacy-strings
```

In legacy mode `"Title"` resolves corpus titles and `"text: ..."` keeps its old note-prefix behavior. `:save` records the `#! legacy-strings` pragma in legacy mode. Persisted old `fn:` symbol sources migrate to explicit `@"..."` document references automatically.

Law modes:

- `:law glas` (default) — subspace & horizon physics: top-2 positive witness score with negative antipode guard-rails, harmonic resonance, orthonormal rejection, rotor transport, corpus-mean-centered horizons.
- `:law naive` — baseline centroid arithmetic (`norm(a+b)`, `norm(a-b)`, classic 3-vector rotor transport) for side-by-side comparison.

## Cartridge layout

```text
<cartridge_dir>/
  meta.sqlite     # beads, links, symbols, symbol_poles, jev_lenses, jev_scores
  vectors.f16     # little-endian f16 [N, dim], L2-normalized on write
  embed_cache.sqlite  # resumable embedding cache (ingest/seed only)
  wiki_cache/         # persisted MediaWiki responses + pagination checkpoints (seed)
```

On startup vectors are expanded once into a contiguous `f32` matrix in RAM with per-`doc_key` centroids and the global corpus mean precomputed. Witnesses are deduplicated by `doc_key` and diversified with MMR (λ = 0.78); coherence is computed only across distinct-source witnesses.

## Verification

`cargo test` runs deterministic offline tests over synthetic fixtures covering bit-identical determinism, `doc_key` deduplication and distinct-source coherence, Glas vs Naive orthogonal rejection, honest ∅ on orthogonal `&`, non-commutativity and non-starvation of `>>`, live vs frozen symbol bindings, real execution-based `solve`, OpenRouter-first config selection, MediaWiki `excontinue` multi-page extract preservation, Jev `probabilities.match` parsing, offline cached lens evaluation, `let a`, flexible cultivation, and `text:` note bead append persistence.

