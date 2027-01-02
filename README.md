# `glas` — Glasperlenspiel

An offline algebraic engine and chess-sheet console for playing with knowledge.

Instead of chatting with an LLM or scrolling a feed, you load a local library of cultural artifacts ("beads") once and play deterministic algebraic moves over them in RAM in milliseconds:

- **Combine & subtract concepts** (`A + B`, `A - B`, `A & B`)
- **Refract one idea through another** (`A >> B`, non-commutative)
- **Follow citations & analogies** (`A >> links`, `A : B :: C : ?`)
- **Travel in time** (`(A @ 1960..1978) - (A @ 2005..2025)`)
- **Cultivate personal taste** (`let me`, `me += ...`, `me -= ...`), inspect your taste map (`:map me`), and steer a web crawler with it (`:crawl <url> by me`; use `pick K1 K3` in the staging preview to ingest only chosen documents, or `exclude K3 K7` to ingest everything except them)
- **Solve equations & test universal claims** (`solve`, `every`)

Once a cartridge is embedded on disk, **all play is 100% offline with zero generative LLM calls** (only the CLI `prepare` command and optional Jev `:lens` scoring call external services).

```text
01> @"Francis Bacon" : @"New Atlantis" :: @"Douglas Engelbart" : ?
● The Mother of All Demos  [fit 0.77 · coh 0.66]
  #1  The Mother of All Demos (1960)   0.77  "Engelbart had assembled a team of computer engineers and progra…"
  #2  NLS (computer system) (1959)   0.70  "Douglas Engelbart developed his concepts while supported by the…"
  #3  Augmentation Research Center (1960)   0.70  "SRI International's Augmentation Research Center (ARC) was foun…"
  #4  Memex (1945)   0.63  "Bush said of his "As We May Think" memex device that "technical…"
```

---

## 5-Minute Quick Start

### 1. Build

Requires Rust (`cargo`).

```sh
git clone https://github.com/sunsetlover36/glasperlenspiel.git
cd glasperlenspiel
cargo build --release
```

Run `./target/release/glas` (or install onto your `PATH` with `cargo install --path .` so you can run `glas` directly).

### 2. Configure keys (one-time)

To seed Wikipedia embeddings or embed new text phrases `"..."`, you need an OpenRouter (or OpenAI) key. For calibrated Jev lenses / crawl quality gates, you can optionally add a Typesafe Jev key (`JEV_API_KEY`).

```sh
./target/release/glas setup
```

Keys are stored in `~/.config/glas/config.toml` (`0600` on Unix) and masked in display. You can also use environment variables (`OPENROUTER_API_KEY`, `OPENAI_API_KEY`, `JEV_API_KEY`) — non-empty env vars always take precedence.

### 3. Build a starter cartridge

Seed ~1,800 Wikipedia chunks around ~65 foundational articles (science, computing, literature, philosophy, hypertext) in a couple of minutes:

```sh
./target/release/glas seed --out ./cartridges/canon --limit 1800
```

*(Want to play offline immediately with zero API keys? Put some `.md`/`.txt` notes in `./notes` and run `./target/release/glas ingest ./notes --cartridge ./cartridges/canon` — local ingest falls back to hashed embeddings when no key is configured.)*

### 4. Play

```sh
./target/release/glas --cartridge ./cartridges/canon
```

`glas` launches the minimalist **Orca Grid** directly when stdin/stdout are a TTY. `glas grid [board_name]` opens a named board directly; `glas repl` always runs the classic plain line REPL (the old `--plain` flag is accepted as a no-op for compatibility):

```sh
./target/release/glas --cartridge ./cartridges/canon
./target/release/glas repl --cartridge ./cartridges/canon
```

Piped/non-TTY invocations automatically use the plain line REPL.

Or replay the bundled example game:

```sh
./target/release/glas play examples/0000_invention.glas --cartridge ./cartridges/canon
```

First moves to try inside the REPL:

```text
@"New Atlantis"
@"Francis Bacon" + @"New Atlantis"
(@"The Glass Bead Game" >> @"Douglas Engelbart") - @"Douglas Engelbart"
@"Francis Bacon" : @"New Atlantis" :: @"Douglas Engelbart" : ?
("Personal computing" @ 1960..1978) - ("Personal computing" @ 2005..2025)
bridge(@"Solaris (novel)", @"TempleOS")
```

Use `:open 1` to read the full passage and links of witness `#1`, `:help` for commands, and `Tab` to autocomplete `:meta` commands plus your `let` symbols and lenses (including inside `:delete`, `:unfold`, `:map`, `:links`, `:crawl ... by`, `:solve crawl`, and `:lens ... @ ...`). ANSI styling is automatic on terminals; set `NO_COLOR=1` or use `:color off` to disable it.

---

## How to Read a Position Card

Prompt is `01> `, switching to `03b> ` on chess-style branches (`..> ` for multi-line `{ ... }` blocks).

- `● Title  [fit 0.81 · coh 0.74 · glas]` — named crystal; up to 4 distinct-source witnesses (`doc_key`-deduplicated + MMR diversified)
- `◇ [unnamed crystal · fit 0.67 · coh 0.69]` — ≥2 distinct-source witnesses forming a cluster, ready to name (`let x = _`)
- `∅ [silence · max 0.08 < 0.14]` — honest epistemic silence when nothing clears the floor (never forces noise onto the board)

---

## Language & Moves

### Operands

| Syntax | Meaning |
|---|---|
| `TempleOS` | Bare identifier: checks user symbols → Jev lenses → exact corpus title/`doc_key` (never searches passage text) |
| `@"Solaris (1972 film)"` | Explicit corpus document reference (exact/prefix title or `doc_key`) |
| `"Personal craft"` | Arbitrary natural-language text literal (embedded on demand & cached in `embed_cache.sqlite`) |
| `()` \| `∅` | Empty crystal (silence) |
| `_` | Result of the last move |
| `#1` .. `#4` | Witness `K` from the current Position Card |
| `$42` | Exact bead ID `42` |
| `%2` \| `%2#3` | Result (or witness `#3`) of move `02>` on the active branch |
| `^1` | Ephemeral cluster `#1` from the last `:map` |

### Algebra

| Expression | Effect |
|---|---|
| `A + B` | Constellation sum (merges directional poles without collapsing into a blurry average) |
| `A - B` | Orthogonal rejection (removes `B`'s subspace in corpus-centered space) |
| `A & B` | Harmonic resonance (vanishes cleanly to `∅` when orthogonal) |
| `A >> B` | Non-commutative refraction: spirit `A` viewed through `B`'s horizon (`A >> B != B >> A`) |
| `A >> links` / `A >> ~links` | Outgoing citations/wikilinks or incoming backlinks (source docs excluded) |
| `A : B` | Directed rotor transition from `A` to `B` |
| `A : B :: C : ?` | Analogy transport (desugars to `C >> (A : B)`) |
| `A @ 1960..1975` | Time slice (re-anchors witnesses in that year range) |
| `?A` | Boundary probe: highest-uncertainty bead near decision threshold |
| `A >> ?` | Distant search outside `A`'s immediate neighborhood |
| `A in B` / `A !in B` | First-class membership audit (works at prompt, in `solve`, and in `every`) |
| `A in [B, C]` / `A !in [B, C]` | List membership: true if in **any** / **none** of the listed crystals (logical OR / NOR) |
| `X * 2.5` / `0.5 * X` | Scale cultivation weight or operand influence |

### Symbols, Functions & Cultivation

```text
let a = @"Solaris" + @"New Atlantis"   # static snapshot symbol
let a                                  # empty symbol (or keep existing poles)
let live() = canon & @"Castalia"       # 0-arg reactive symbol, re-evaluated on use
let spark(x) = (x >> me) - me          # parameterized function

me += #1                               # attach witness #1 from current card (+ pole)
me -= $42                              # attach exact bead #42 (- pole)
me += @"Douglas Engelbart"             # attach all chunks of a document (source-balanced)
me += "handmade software"              # persist personal note bead and attach
me += @"Solaris" * 2.5                 # explicit pole weight (`* 1` resets)
```

### Equations, Bridges & Universal Claims (`solve`, `bridge`, `every`)

```text
bridge(@"Lenin" @ 1960..1990, @"Communism" @ 1960..1990)
solve (Solaris >> x) >> TempleOS != ∅
solve x - @"Francis Bacon" + @"Hermann Hesse" = @"Castalia"
solve A ?op B = C                      # operator search over + - & >> :
solve f(x) = x                         # fixed-point search

# Systems of constraints with optional unknown and horizon domain
solve { (atmosphere >> x) = (ars >> x); x != atmosphere; x & ars = () }
solve r { @"Francis Bacon" >> r = @"New Atlantis" }
solve x: Religion { x & "personal deity" = () }
solve x: (ars - me) {
    (x >> chaos) = (x >> order)
    x != @"Umberto Eco"
}
solve x: [craft, indep] { (x >> me) = (me >> x) }  # union of true horizon members
solve x { (x >> ^1) = (x >> ^3); x !in [me, me24, ars] }

# bridge(A, B) is a first-class expression, composable like any crystal:
let mid = bridge(@"Lenin", @"Communism")
bridge(^1, ^7) @ 1960..1990

# Universal claim across a horizon (∀): reports holds/refuted and ranks
# Socratic counterexamples by horizon membership × violation severity.
every x: Religion { x in "Creator God" }
every x: me { spark(x) != () }
every x: Religion { x !in "RDBMS" }
every x: ^1 { x in ["hypertext", "community", "craft"] }
every x: [craft, indep] { x != () }        # union horizon; members of either

# Chaordic solver: solve an equation from its local seeds into the open web
:solve crawl x { (x >> ^1) = (x >> ^3); x !in me }
:solve crawl --max-pages 12 --no-jev --rubric "substantive essay" x: Religion {
    x = @"Target"
}
```

---

## Console Meta-Commands

Meta-commands do not increment the move counter.

| Command | Effect |
|---|---|
| `:open <1..4>` | Full passage, source, year, links/`~links`, poles of a current witness |
| `:peek` | Top 3 scored candidates (including sub-threshold ones) for the last crystal move |
| `:unfold <name>` | Symbol / lens / document / witness detail |
| `:map [<expr>] [thr]` | Deterministically cluster positive sources into ephemeral `^1..^K` operands + outward `→ pulls` |
| `:tree`, `:goto <n>`, `:back` | Inspect and branch the move tree chess-style |
| `:symbols` | List cultivated personal symbols and Jev lenses |
| `:delete <name> [name...]` | Remove personal symbol(s) and/or Jev lens(es) from `meta.sqlite` (aliases: `:del`, `:forget`, `:rm`; disabled inside `:load` overlay) |
| `:lens <name> [@ <seed>] = "<rubric>"` | Score 120 distinct docs via Typesafe Jev, cache `jev_scores`, show coverage & card |
| `:add <local-path> [-y]` | Local files only: stage `.md`/`.txt`/`.jsonl`/`.pdf` (file or dir), preview kept/rejected, ingest & hot-reload. Text-layer PDFs keep page sections `p. N` and `#page=N` URLs; scanned/empty PDFs reject as `scanned_or_unreadable_pdf`. Supports `--rubric`, `--min-score`, `--no-jev`, `-y` |
| `:crawl <url...\|expr> [flags]` | Web only: crawl one or more URLs (`:crawl url1 url2 ...`, or `--from-file urls.txt`) or resolve `http(s)` source URLs from `#1`, `_`, `%4#2`, `^1`, `@"Title"`, or any symbol/expression. `--depth` defaults to `0` (seed pages only); optional `by <expr>` steering, `--max-pages`, `--focus`, `--rubric`, `--min-score`, `--no-jev`, `-y`, staging `pick`/`exclude`/`show`, hot-reload. Explicit `.pdf` seeds are extracted page-by-page; `.pdf` links found inside HTML stay skipped by default |
| `:links <expr> [by <steer_expr>]` | Preview uncrawled outbound links from a crystal's stored `source_url`s (read-only; top 15, ranked by `by` if given) |
| `:help` | Static syntax and command reference |
| `:setup [show]` | Configure API keys / default cartridge or inspect masked config |
| `:save <file.glas>`, `:load <file.glas>` | Save/replay a script (replay runs in an isolated session overlay) |
| `:solve full` / `:solve default` | Scan all candidates instead of the coarse top-400 |
| `:solve crawl [flags] <solve-body>` | Offline solve → steered crawl of its seed URLs → re-solve with ephemeral `[web]` candidates; `[Y/n/pick]` ingests winners and hot-reloads. Flags: `--max-pages N`, `--depth D`, `--no-jev`, `--rubric "..."`, `--min-score F`, `-y`, `-n` |
| `:clear` / `:cls` | Clear terminal screen and scrollback |
| `:color [auto\|on\|off]` | Toggle ANSI styling (also honors `NO_COLOR` and `GLAS_COLOR=always\|never`) |

---

## Expanding Your Cartridge (CLI & Live REPL)

### 1. Setup & Config (`~/.config/glas/config.toml`)

```toml
openrouter_api_key = "..."
openai_api_key = "..."
jev_api_key = "..."
openrouter_embedding_model = "openai/text-embedding-3-large"
prepare_model = "deepseek/deepseek-v4.1-flash-1214"
jev_model = "jev-latest"
openrouter_explain_model = "google/gemini-2.5-flash"
explain_language = "ru" # optional; omit to match source language
default_cartridge = "./cartridges/canon"
```

Override config location with `GLAS_CONFIG_PATH` or `$XDG_CONFIG_HOME/glas/config.toml`. If `--cartridge` is omitted, `glas` uses `default_cartridge` from config, then falls back to `./cartridges/canon`.

### 2. Wikipedia Seeding (`glas seed`)

```sh
OPENROUTER_API_KEY=... glas seed --out ./cartridges/canon --limit 1800
# Optional: --sampling-seed <u64>, OPENROUTER_EMBEDDING_MODEL=..., or OPENAI_API_KEY=...
```

Wikipedia responses are cached under `<out>/wiki_cache/` (`GLAS_WIKI_CACHE_DIR`), so restarts resume cleanly. Available tuning env vars: `GLAS_WIKI_CONTACT`, `GLAS_WIKI_MIN_INTERVAL_MS` (default `1000`), `GLAS_WIKI_MAX_RETRIES` (`7`), `GLAS_WIKI_BACKOFF_MS` (`5000`), `GLAS_WIKI_BACKOFF_MAX_MS` (`120000`), `GLAS_WIKI_TIMEOUT_SECS` (`30`).

### 3. Two-Stage Local Prepare & Ingest (`glas prepare` + `glas ingest`)

```sh
# Stage 1 — structural LLM annotation only (never rewrites prose) + optional Jev gate
OPENROUTER_API_KEY=... JEV_API_KEY=... glas prepare ./raw-notes \
  --out ./prepared/clean.jsonl \
  --cartridge ./cartridges/canon \
  --jev-gate \
  --rubric "Substantive essay or primary cultural artifact, not boilerplate" \
  --min-score 0.35

# Stage 2 — deterministic embedding + import (skips existing doc_keys unless --allow-duplicates)
OPENROUTER_API_KEY=... glas ingest ./prepared/clean.jsonl --cartridge ./cartridges/canon
```

Local `.pdf` files are accepted by `:add`, `glas ingest`, and `glas prepare`. Only text-layer PDFs are supported: each valid page is chunked under one shared `doc_key` with `section = "p. <N>"` and `source_url = "<base>#page=<N>"`; empty/scanned/garbled PDFs are rejected as `scanned_or_unreadable_pdf`.

For a PDF that needs OCR or has two-column / two-page-spread layouts, use the helper:

```sh
python3 scripts/pdf2txt.py ./book.pdf --author "Author" --year 1991
python3 scripts/pdf2txt.py https://example.com/book.pdf --layout auto
# force a left/right column split or raw content order:
python3 scripts/pdf2txt.py ./spread.pdf --layout columns
python3 scripts/pdf2txt.py ./book.pdf --layout raw --skip-first-pages 2
```

It downloads URLs, detects a missing/garbled text layer and runs `ocrmypdf` when needed, extracts in reading order (`auto` detects two-column pages, `columns` forces left-then-right, `raw` uses content-stream order), prompts for a title when neither `--title` nor PDF metadata provides one, and writes a glas-ready `.txt` beginning with `# Title`.

### 4. Algebra-Steered Web Crawling (`glas crawl` & `:crawl`)

Crawl web essays deterministically (no generative LLM; optional Jev page/link gate; caches responses & verdicts in `crawl_cache.sqlite` next to `--out`):

```sh
JEV_API_KEY=... glas crawl https://yesterweb.org/no-to-web3/ \
  --out ./prepared/crawl.jsonl \
  --cartridge ./cartridges/canon \
  --depth 1 \
  --max-pages 30 \
  --by 'me - "crypto casino"' \
  --ingest
```

Or live inside the REPL without leaving your game (`:crawl` is the single web entry point — `:add` is strictly local files):

```text
:crawl https://example.com/essay --max-pages 20 by me - "crypto casino"
:crawl https://a.example/one https://b.example/two --no-jev -y
:crawl --from-file urls.txt --depth 0 --max-pages 50
```

`:crawl` defaults to `--depth 0` (fetch only the supplied seed pages; add `--depth 1` to follow outgoing links). `--from-file <path>` reads one URL per line (blank lines and `# comments` ignored). Explicit URLs can be combined in one call: `:crawl url1 url2 ...`.

You can also crawl directly from the current board — `#1`, `_`, `%4#2`, `^1`, `@"Title"`, or any crystal expression resolves its stored `source_url`s into up to 4 seeds:

```text
TempleOS >> "Socrates"
:links #1 by me                         # preview uncrawled outbound links first
:links [^1, ^3, @"The WELL"] by me      # multi-seed preview across several crystals
:crawl #1 --max-pages 15 by me          # launch from the surfaced document(s)
:crawl ^1 --max-pages 25 by me          # launch from a whole :map cluster
:crawl [^2, ^4] --max-pages 15 by ^1    # multi-seed crawl (round-robin seed URLs)
:crawl (#1 + #2) --max-pages 15 by ^1   # quoted/parenthesized expressions work too
```

`:crawl [^2, ^4]` does not crawl the full text of those clusters: it resolves the stored `source_url`s from their members/witnesses into seed URLs (up to 4 seeds) and round-robins them. Raw URLs (including `--from-file`) are not limited to 4 seeds, and `--max-pages` must be at least the number of seed URLs unless omitted (defaults to the seed count at depth 0).

`:links` does not write to the cartridge, staging output, or move counter. Existing seed pages are traversed (not re-ingested) when `--depth > 0`, so hubs already in your cartridge remain launch points for new material.

When `--no-jev` is omitted and a Jev key is present, Jev gates pages (`--rubric "..."`, `--min-score N`, default `0.35`) while still traversing outgoing links from hub/index pages (including existing skipped pages when `--depth > 0`; Wikipedia articles also pull their wikilinks through the MediaWiki API). Crawl output stays quiet (no spinner or per-page traces). On completion, preview `[Y/n/inspect/pick/exclude/show/open]` lets you inspect `K1..` (kept by default; `inspect rejected` / `inspect all` show rejected lists), view details with `show K1` / `show K1-K3` or `open K1`, select a subset with `pick K1 K3` or `pick K1-K3`, exclude a subset from the current selection with `exclude K3 K7` or `exclude K3-K6` (rejected `R*` are never ingestible), then `y` to ingest the selection and hot-reload the live cartridge in place without losing your move tree, `_`, or symbols.

### 5. Calibrated Jev Lenses (`glas lens` & `:lens`)

```sh
JEV_API_KEY=... glas lens craft --rubric "lived personal craft vs secondhand summary" \
  --top 300 [--seed-expr "Castalia"]
```

Scores are cached in `meta.sqlite` (`jev_scores`) and work offline thereafter. Unscored beads are reported as `? unscored` in `A in lens` (never silently treated as matches), and changing a lens's rubric or model invalidates old cached scores.

---

## Design Notes & Internals

<details>
<summary>Physics modes, cultivation weighting, cluster maps, replay scope, cartridge layout & verification</summary>

### Cartridge Layout

```text
<cartridge_dir>/
  meta.sqlite         # beads, links, symbols, symbol_poles, jev_lenses, jev_scores
  vectors.f16         # little-endian f16 [N, dim], L2-normalized on write
  embed_cache.sqlite  # resumable embedding cache (text literals / ingest / seed)
  wiki_cache/         # persisted MediaWiki responses + pagination checkpoints
  staging/            # live :add/:crawl staged.jsonl, rejected.jsonl, crawl/prepare caches
```

On startup vectors expand once into a contiguous `f32` matrix in RAM with per-`doc_key` centroids and the global corpus mean precomputed. Witnesses are deduplicated by `doc_key` and diversified with MMR ($\lambda = 0.78$); coherence is computed only across distinct-source witnesses.

### Sharp Frontier (`?L`)

`?L` computes a deterministic Sharp Frontier when `L` decomposes into at least two distant constituent sources: corpus-centered document centroids in the accessible open-periphery band (`0.24 <= s1 < 0.45`) that resonate with a second independent pole (`s2 >= 0.20`, pairwise pole similarity `< 0.22`), with a third-pole boost. `?L` cards keep `#1..#4` and `_` intact and show pole provenance; single-pole or same-cluster lenses fall back to the ordinary boundary probe. Fast lens evaluation scores the symbol core directly without materializing all 114k bead witnesses.

### Spatial Grid (`glas grid`) — default interactive shell

```sh
./glas --cartridge ./cartridges/canon grid [board_name]
```

The default minimalist Orca-style 2D spatial shell over the same sandboxed `Engine` and existing glas semantics (no new algebra, zero LLM calls). Cell vocabulary: Source `S` (symbol, `@"Title"`, `$bead`, text literal, URL, or inline expression), Operator (`+ - & > a ? b` for `+ - & >> : ? bridge`), Wire (`─ │ ┌ ┐ └ ┘ ┼`, auto-glyphed), Stepper `»`, Sink `◉`, Crawler Dispenser `C`, and Accumulator Valve `⊕`/`⊖` (`+=`/`-=`).

- **Port convention:** operators consume Left from West and Right from North; default output exits East (and South if wired), rotated with `r`. Wires route the same crystal without copying vectors; ambiguous multi-driver wires and cycles are marked `!` safely. Sink `◉` is pass-through: it forwards its evaluated input to East/South, so it can sit inline before a Valve, Crawler, or operator as an inspection window.
- **Non-blocking evaluation:** dirty-cell DAG recomputation runs on a generation-tagged background worker sharing the already-loaded cartridge/mmap data through a read-only SQLite connection. Heavy expressions never freeze cursor movement, scrolling, undo, or exit; evaluating Sinks and the statusline show a quiet braille spinner (`◉ ⠋`) until the latest generation result arrives, and stale jobs are discarded.
- **Stepper modes (`m`):** `witnesses` (crystal witnesses / Sharp Frontier hits), `poles` (constituent pole docs of a symbol), `neighbors` (corpus-centered nearest documents), `beads` (sequential beads of a document). `Space` steps the cursor/most recent stepper; `[`/`]`/`Backspace` step back/forward; `Shift+Space` or `t` ticks all steppers. `i` on a stepper inspects its full mode-appropriate list (`stepper · mode (k/n)`); `Enter` opens a compact Step Picker (`j/k/arrows`, `PgUp/PgDn`, `g/G`) to jump the index directly to any item with one downstream recompute (`Esc`/`q` cancels without changes) and never opens Read view.
- **Latch `R` (1-tick delay register):** `R` places a synchronous register whose input port (`West`/`North`, rotated with `r`) is ignored by DAG evaluation, breaking feedback loops cleanly; `Space` samples the already-evaluated input neighbor into `R.value`, logs its `doc_key`/title in a transient 64-entry orbit history, and recomputes downstream. `t` / `Shift+Space` clocks all latches and steppers synchronously from a pre-clock cache snapshot. `Enter` seeds/edits `R.value` via the bottom prompt (with `@"..."` autocomplete), `0`/`Backspace` resets to the stored seed and clears history. Fixed points (`=1`) and limit cycles (`⟲k`) appear in the statusline and `i` inspect trail; board JSON stores `seed`/`value`/`rot`, never transient orbit history.
- **Controls:** `h/j/k/l`/arrows move (`H/J/K/L` by 5) · `p` fuzzy picker (symbols/documents/beads) · `:` edit source or run `save <name>`, `load <name>`, `boards`, `commit`, `reset`, `help` · `+ - & > a ? b` place operators · `s` stepper · `o` sink · `w` wire · `W` wire-draw mode · `R` latch · `r` rotate · `m` stepper mode · `d/y/v` delete/yank/paste · `#` inert freeform note cell (dim gray `# text`, `Enter` edits, `d`/`y`/`v`/undo work; no ports or DAG recompute) · `u`/`Ctrl-r` undo/redo · `i` inspect cell (compiled expression + top witnesses, `1..4` jump) · `F1` help · `q` exit.
- **Inline read view:** `Enter` on a Source/Sink (and `C` via its settings overlay) opens the exact top witness/bead in a minimal centered book view inside the same TUI loop (no separate terminal screen, no horizon/behind/ahead/provenance clutter): wrapped to `<= 78` columns, one quiet title line, quiet bead position line, a dim gray `[` marks the active line cursor (`j/k/Up/Down/PgUp/PgDn/g/G` move it with edge-only scrolling; `]`/`[` jump cursor to next/previous bead start), `Space` marks the bead under cursor (`◆` + quiet `N marked` count), `y` yanks marked beads as one composite Source (`$id1 + $id2 + ...`; single active bead when none marked) for grid `v` paste, `:` inline `glas` command, `q`/`Esc` returns instantly to the same grid cursor. Press `s` to toggle a compressed whole-document plain-prose explanation (15-25% of source length, truncated to ~12k chars, natural prose without bullets or meta-framing), `r` to regenerate while in Explained view; explanations run in a background thread with a quiet spinner, cache in `<cartridge>/explanations_cache.sqlite` keyed by prompt version/scope/model/lang/content hash, and use `GLAS_EXPLAIN_MODEL` / `openrouter_explain_model` (default `google/gemini-2.5-flash`) and `GLAS_EXPLAIN_LANG` / `explain_language`. In Original view on wide terminals (`width >= 96`), lens-driven flow highlighting selects up to 4 independent poles (`LightRed`/`LightBlue`/`Green`/`Yellow`) and centers an 18-column right-aligned gutter + colored `│`/`││` bar + `<=78`-col text block; a quiet indexed legend `1● Pole 1  2● Pole 2  3● Pole 3  4● Pole 4` is pinned directly under the title and stays visible while scrolling, anonymous text poles display as `~NearestTitle` resolved from `0.7*P + 0.3*D` against the current document, pole labels appear in the left gutter on the first line(s) of beads crossing `>= 0.24`, while beads with no crossing pole keep a blank gutter/bar (Δ); concept mentions from the 4-pole title-derived orbit lexicon are highlighted (`w`/`W` focus next/previous concept mention, `Enter` jumps into the referenced document, `1`–`4` jumps directly to the legend pole document, `Backspace` returns preserving scroll/mention, `h` toggles flow). Narrow terminals fall back to plain centered wrapping, and Explained view is always clean monochrome prose.
- **Crawler Dispenser `[C]` (`c`):** West seed accepts a URL literal or any witness/bead/document with a `source_url`; optional North lens steers link priority. `Space` triggers a bounded 1-hop crawl in a background thread (default 6 pages; `m` cycles 4/6/8/12; `f` or `Shift+Space` forces a fresh hop), showing `C …` while fetching and `C 1/6` when staged. Empty/failed fetches surface the concrete rejection reason from `rejected.jsonl` (`HTTP 403 (access blocked / bot protection)`, `already in cartridge`, `fetch failed: …`, etc.) both on the `C !` cell and as a `! crawler: …` notice in the bottom statusline. `[`/`]` browse the queue, `Enter` reads the staged document in the minimal Read view before ingest, `k` keeps/ingests only the current staged candidate and hot-reloads, `x` rejects it (while `d` always deletes a grid cell). Transient staged HTML/data is never stored in board JSON.
- **Accumulator Valve `[+=]` / `[-=]` (`A` / `D`):** West input any evaluated bead/crystal/document; East adjacent Source names the target symbol (or set target with `:` on the valve). `m` toggles `+=`/`-=`. `Space` attaches the West bead to the target symbol in the sandbox, records an engine+board undo entry (`u`/`Ctrl-r`), and immediately recomputes every board cell referencing that symbol for live feedback circuits. `+`/`-` on any Sink prompts for a target symbol (default last used, e.g. `me`) and applies `sym +=/-= $bead` in the sandbox; Read view itself is read-only and no longer opens quick-accumulate prompts.
- **Inline `: ` prompt:** in Grid `:` sets the cursor's Source expression for plain expressions, executes sandboxed statements (`let`, `+=`, `-=`, `solve`, `every`, `?expr`) with compact results / dismissible overlay, configures a Valve target, or runs `save/load/boards/commit/reset/help`. Typing an unclosed `@"..."` document reference shows a quiet one-line suggestion strip above the prompt; `Tab` / `Shift+Tab` (`BackTab`) cycle through case-insensitive prefix / word-boundary / substring title matches and complete `@"Title"` with a closing quote (plain `"..."` literals never trigger it).
- **Persistence:** boards are clean JSON at `<cartridge>/boards/<name>.json`; `meta.sqlite` symbols are untouched until explicit `:commit`. The terminal is restored on exit or panic.

### Cultivation Weights & Idempotence

Unweighted `sym += X` / `sym -= X` starts new membership at weight `1.0` and is idempotent under repeated same-polarity additions. Explicit `sym += X * 2.5` assigns `2.5` (`* 1` resets). Within each operand, sources are balanced by `doc_key` (anonymous notes by vector identity) so extra chunks of one article do not multiply its influence. `A + B` combines source-balanced support as `(max + 0.25 * min) / 1.25`.

### Ephemeral `:map` & `^N`

`:map [<expr>] [thr]` groups positive sources by `doc_key` (or scored Jev territory `>= 0.50` for lenses) and runs deterministic average-linkage agglomerative clustering in corpus-centered cosine space (default threshold `0.26`). Each cluster `^k` keeps parent negative guard-rails, computes internal coherence, and finds up to 2 external `→ pulls` outside the parent's sources. `^1..^K` are session-only operands (never persisted to `meta.sqlite` and disallowed inside `fn` definitions).

### Replay Scope

`:load` and `glas play` execute in a session-only overlay that never overwrites persistent `meta.sqlite` personal symbols or notes. Plain `"..."` strings are always arbitrary text; corpus documents are referenced explicitly as `@"Title"`.

### Verification

```sh
cargo test
```

Runs deterministic offline tests over synthetic fixtures (no network or API keys required), covering bit-identical determinism, `doc_key` deduplication, orthogonal rejection, honest `∅`, non-commutativity and non-starvation of `>>`, live vs frozen bindings, execution-based `solve` / `every`, `3CosMul` rotor analogies, time-slice re-anchoring, `:map`/`^N`, PDF page extraction/rejection, `crawl`, and `prepare`.

</details>
