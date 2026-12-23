# Task: Build `glas` (Glasperlenspiel) — Offline Algebraic Engine & Console REPL for Playing with Knowledge

Build a standalone, local-first native CLI & interactive console environment in **Rust** named `glas` (`Glasperlenspiel`).

`glas` is NOT a chatbot, RAG wrapper, or note-taking app. Zero generative LLM calls are ever made during play. Once a cartridge is embedded and sealed on disk, `glas` runs **100% offline**, executing deterministic algebraic, relational, and equation-solving moves over cultural artifacts ("beads") and personal bipolar concepts ("symbols") in milliseconds in RAM.

Keep the implementation tight, idiomatic, and focused on making **Game 0000** immediately playable tonight. Do NOT overengineer custom bytecode VMs or user-defined vector DSLs.

---

## 1. Project Structure & Cartridge Storage

Single Cargo binary crate `glas` (`rusqlite` with `bundled`, `half`, `rayon`, `rustyline`, `reqwest` blocking/async for seeding, `serde`/`serde_json`, `clap`):
- `src/cartridge.rs` — SQLite metadata/links/symbols + in-memory normalized embedding matrix.
- `src/algebra.rs` — physics engine supporting two switchable built-in laws (`LawMode::Glas` default + `LawMode::Naive` baseline for side-by-side experimentation).
- `src/ast.rs` & `src/parser.rs` — clean hand-written Pratt / recursive-descent parser.
- `src/engine.rs` — evaluator, functions (0+ args), real execution-based `solve`, chess-like move tree (`goto`, variations).
- `src/ingest.rs` — Wikipedia seed crawler + local Markdown/JSONL importer + resumable batched OpenAI `text-embedding-3-large` embedder.
- `src/repl.rs` — monochrome high-contrast console "blackboard" rendering compact Position Cards.

### Cartridge Layout (`<cartridge_dir>/`)
1. `meta.sqlite`:
   - `beads(id INTEGER PRIMARY KEY, doc_key TEXT, title TEXT, section TEXT, year INTEGER NULL, source_url TEXT, snippet TEXT, full_text TEXT, model TEXT, dim INTEGER)`
     *Important:* `id` is contiguous `0..N-1` matching row `id` in `vectors.f16`. `doc_key` identifies the parent work/article (used to prevent multiple chunks of the same article from flooding a Position Card).
   - `links(from_id INTEGER, to_id INTEGER, kind TEXT, PRIMARY KEY(from_id, to_id, kind))` indexed on both `from_id` and `to_id`.
   - `symbols(name TEXT PRIMARY KEY, created_at INTEGER, updated_at INTEGER, expr_source TEXT NULL)`
   - `symbol_poles(symbol TEXT, bead_id INTEGER, polarity INTEGER CHECK(polarity IN (1, -1)), weight REAL, PRIMARY KEY(symbol, bead_id))`
2. `vectors.f16`:
   - Flat little-endian `f16` array `[N, dim]`, L2-normalized (`||v||_2 = 1.0`) on write; expanded once into contiguous `Vec<f32>` in RAM on startup for fast SIMD dot products, plus precomputed per-`doc_key` normalized article centroids for fast candidate scanning in `solve`.

---

## 2. First-Class Values & Position Outcomes

Every expression evaluates to a closed first-class `Value`:
1. **`Crystal`**:
   - `pos: Vec<WeightedVec>` (positive witness vectors) and `neg: Vec<WeightedVec>` (negative antipode guard-rails).
   - `witnesses: Vec<ScoredBead>` — top witnesses grounded in the cartridge, **strictly deduplicated by `doc_key`** (at most 1 witness per parent article/book on the board!) and diversified via MMR ($\lambda = 0.78$).
   - `outcome`:
     - `Named { title, fit, coherence }` (`●`) — strong match clearing $\tau_{\text{named}}$ with distinct-source agreement.
     - `Unnamed { fit, coherence }` (`◇`) — $\ge 2$ distinct-source witnesses form a coherent cluster above $\tau_{\text{floor}}$, awaiting naming (`let x = _`).
     - `Empty { max_score }` (`∅`) — honest epistemic silence when nothing clears $\tau_{\text{floor}}$. NEVER force low-score noise onto the board.
   - `coherence` is computed ONLY across witnesses from **distinct `doc_key`s** (mean pairwise cosine among top distinct-source witnesses), avoiding trivial single-article self-similarity.
2. **`Rotor`** (produced by `A : B`):
   - Directed structural transition from `A` to `B`.

---

## 3. Algebraic Physics & Switchable Law Modes (`:law glas | naive`)

Implement a runtime toggle (`LawMode::Glas` default, `LawMode::Naive` baseline) so the player can compare naive vector arithmetic against subspace physics on the exact same move:

### Mode A: `LawMode::Naive` (Baseline for experimentation)
- Each `Crystal` collapses to its normalized centroid $\text{norm}(\bar{p} - \bar{n})$.
- `A + B = norm(a + b)`, `A - B = norm(a - b)`, `A & B = norm(a + b)` with min-cosine threshold, `A >> B` ranks `B`'s neighborhood by cosine to `a`, and `C >> (A : B)` computes classic `norm(b - a + c)`.

### Mode B: `LawMode::Glas` (Default Subspace & Horizon Physics)
1. **Bead Scoring against Crystal $X$:**
   $$s(u, X) = \text{top2\_mean}_{p \in X.\text{pos}} \max(0, u \cdot p) - 0.85 \max_{n \in X.\text{neg}} \max(0, u \cdot n)$$
2. **Constellation Sum (`A + B`):** merges `pos` and `neg` witness sets without collapsing distinct poles into a muddy average; re-materializes witnesses.
3. **Orthogonal Rejection (`A - B`):**
   - Orthonormalize `B.pos` into basis $Q_B$ ($m \le 6$) via modified Gram–Schmidt.
   - Project every $p \in A.\text{pos}$ onto $Q_B^\perp$: $p_\perp = \text{norm}(p - \sum_{j}(p \cdot q_j)q_j)$.
   - Append `B.pos` to negative guard-rails and exclude `B`'s `doc_key`s.
4. **Harmonic Resonance (`A & B`):**
   - For each bead $u$: if $r_A = s(u, A) > \tau_{\text{min}}$ and $r_B = s(u, B) > \tau_{\text{min}}$, score is $\frac{2 r_A r_B}{r_A + r_B}$, else `0`. Vanishes cleanly to `∅` when orthogonal.
5. **Non-Commutative Refraction (`A >> B` — Spirit `A` through Matter `B`):**
   - Special graph targets: `A >> links` (outgoing citations/wikilinks in SQLite) and `A >> ~links` (incoming backlinks), ranked by resonance with `A`.
   - Rotor target `C >> (A : B)`: strip `A`'s subspace from $C$, transport along $\hat{\delta}_{A\to B} = \text{norm}(\hat{b} - (\hat{b}\cdot\hat{a})\hat{a})$, and score candidates via `3CosMul` ($\frac{\cos'(u,B)\cos'(u,C)}{\cos'(u,A)+10^{-3}} \cdot \cos'(u, \text{norm}(\hat{c}_\perp + \hat{\delta}))$) excluding input `doc_key`s.
   - Crystal target `A >> B`: construct **`B`'s Horizon** $\mathcal{H}(B)$ = top-250 beads in `B`'s cone $\cup$ 1-hop SQLite `links`/`~links` of `B`'s witnesses (excluding `A`'s `doc_key`s), then score $u \in \mathcal{H}(B)$ by harmonic coupling of `B`-affinity and `A`-alignment (after subtracting global corpus mean vector). Because each step opens `B`'s fresh horizon, `A >> B != B >> A` and 10+ move games never starve to `∅`.
6. **Time Slice (`@`) & Probes (`?`):**
   - `X @ 1626` or `X @ 1960..1980` filters candidate beads to that year/interval.
   - `?A` returns the highest-uncertainty boundary bead for symbol `A` (near decision threshold / high disagreement across `A.pos`) for active-learning refinement (`A += #1` / `A -= #1`).
   - `A >> ?` searches outside `A`'s immediate top-80 neighbors and direct links for an unexpected distant cluster resonating with `A`'s secondary components.

---

## 4. Real Execution-Based `solve` & `bridge` (`src/engine.rs`)

Do NOT fake `solve` with a static heuristic! Implement **both**:

1. `bridge A, B` — fast structural midpoint finder maximizing $\min(s(x, A), s(x, B))$ where direct `A & B` is weak.
2. `solve <equation>` — **true algebraic equation solver via parallel candidate execution (`rayon`)**:
   Support single-line forms and brace-delimited systems of constraints:
   - `solve <lhs(x)> = <rhs(x)>` (including `solve (Bensalem >> x) >> Internet = @"The WELL"`, `solve x - Bacon + Hesse = Castalia`, and fixed-point `solve f(x) = x`!)
   - `solve <lhs(x)> != ∅` / `!= ()` (existence study; `= ∅`/`= ()` is the silence / orthogonality gate)
   - `solve A ?op B = C` (unknown operator search across `+`, `-`, `&`, `>>`, `:`)
   - `solve [var][: Horizon] { constraints... }` — implicit `x` or explicit variable, optional horizon domain, constraints separated by newlines and/or `;`; constraint forms include `expr = ()` (silence), `expr != ()` (existence), `lhs = rhs` (similarity), `lhs != rhs` (non-identity/period-cycle gate). Multiple positive constraints combine by conjunction (`0.65*min + 0.35*geometric_mean`), with horizon affinity blended at `0.15`; pure-exclusion horizon queries score `h * (0.75 + 0.25*mean_margin)`.
   - `()` is ASCII notation for the empty crystal `∅` in prefix expressions and constraints; zero-arg `let live() = ...` and `live()` remain unchanged.
   - `lhs in rhs` / `lhs !in rhs` are first-class membership constraints and top-level propositions (`Stmt::CheckMember`). They audit `lhs`'s own constituent evidence against `rhs` with `tau_in` 0.18 (Glas) / 0.28 (Naive), explicit constituent inclusion/exclusion tiers, and Jev lens tiers; `algebra::harmonic` (`A & B`) remains unchanged corpus-wide resonance everywhere.
   - `every <var>: <H> { constraints... }` — universal claim over the core horizon of `H`. Horizon membership = explicit positive-pole constituent documents (effective score floored at 0.85) plus strong semantic members `h_score >= max(tau_named, 0.55*max_h_score)` (cap 100; fallback cap 40 when `max_h_score` lies between floor and named threshold). Constraints hold with universal thresholds: `lhs = rhs` requires similarity `>= tau_named` (Glas 0.26 / Naive 0.45), `expr = ()` requires silence, `expr != ()` requires non-silence, `lhs != rhs` requires distinct cores and similarity `< 0.78`. Counterexamples rank by `h_score * (0.60 + 0.40 * violation_severity)` and holding witnesses by `0.50*h_score + 0.50*satisfaction`. Refuted binds `_` and `:open 1` to the chief counterexample; holds binds them to the chief witness.

   **How `solve` executes:**
   - Candidate pool $\mathcal{C}$: all saved personal `symbols` $\cup$ distinct `doc_key` article crystals in the cartridge (if $|\mathcal{C}| > 400$, rank top-400 diverse `doc_key` centroids by coarse affinity to constants mentioned in the equation, or scan all with `:solve full`). With a horizon `x: H`, score every candidate against evaluated `H` (prepared centered scoring in Glas; centroid in Naive), keep members at or above the floor plus explicit positive-pole source docs of `H`, and take top 400 by horizon score (all with `:solve full`).
   - Using `rayon`, **actually evaluate `<lhs(x)>` and `<rhs(x)>` through the engine** for each candidate $x \in \mathcal{C}$!
   - For `lhs(x) = rhs(x)`: require both sides `!= ∅`, and rank $x$ by symmetric crystal similarity (cosine of top-witness subspaces + witness `doc_key` overlap Jaccard).
   - For `lhs(x) != ∅`: rank $x$ by resulting `fit * coherence` of `lhs(x)` while penalizing trivial identity.
   - Return a Position Card listing the top solutions `x = #1 ...`, binding `_` to the winning `x` so the player can immediately continue the game from the solved unknown.

---

## 5. Syntax Summary (`Rand` / `.glas`)

```text
# Core expressions and literal syntax
Solaris                    # identifier: symbol -> Jev lens -> corpus title
@"Solaris (1972 film)"     # explicit corpus document reference
"Solaris"                  # arbitrary natural-language text literal
Bensalem | @"New Atlantis" | _ | $2
A + B   |   A - B   |   A & B   |   A >> B   |   A >> links   |   A >> ~links
A : B   |   A : B :: C : ?      # (desugars to C >> (A : B))
A @ 1960..1975   |   @"Douglas Engelbart" @ 1960..1975   |   ?A   |   A >> ?
()   |   ∅                       # empty crystal (keyboard ASCII or Unicode)

# Arbitrary text is a first-class operand in the same algebra
"Knowledge" - "Information"
("Programming" - "Employment") & "Play"
"Building software for pleasure" >> Philosophy
let b = "Knowledge" - "Information"
let discovery(x) = (x >> me) - me
discovery("The computer as an intellectual instrument")

# Bindings & Functions (0 or more parameters: 0-arg = live dynamic symbol!)
let a = @"Solaris" + @"New Atlantis" - @"Interstellar"
let live_a() = Bensalem & Castalia
let f(x) = (x >> Bensalem) - x
let soul_lost(x, m) = x - ((x >> m) >> x)

# Silent Bipolar Cultivation
a += #1
a -= #3
a += @"Solaris (1972 film)"
a += "Vintage perfume"
a -= "An abandoned personal website from 2004"

# Equations & Bridges
bridge "Personal computing", "Medieval monasticism"
solve (Solaris >> x) >> TempleOS != ∅
solve x - @"Francis Bacon" + @"Hermann Hesse" = @"Castalia"
solve ("Voluntary isolation" >> x) >> @"TempleOS" != ∅
solve f(x) = x

# Constraint systems and horizon domains (multi-line blocks supported)
solve {
    (atmosphere >> x) = (ars >> x)
    x != atmosphere
    x & ars = ()
}
solve r { @"Francis Bacon" >> r = @"New Atlantis" }
solve x: Religion { x & "personal deity" = () }
solve x: (ars - me) { (x >> chaos) = (x >> order); x != @"Umberto Eco" }
solve x { f(f(x)) = x; f(x) != x }   # period-2 cycle, rejecting fixed points
solve x in team                      # single-line membership constraint
solve x !in team                     # negated single-line membership

# Universal claims / Socratic elenchus (horizon required; multi-line blocks ok)
every x: Religion { x in "Creator God" }
every x: Religion { x !in "RDBMS" }
every x: me { spark(x) != () }
every x: (ars & Computing) { x >> Philosophy = @"Gottfried Wilhelm Leibniz" }
every x: SubGroup { x - SuperTheme = () }
```

### Literal semantics and migration

- Bare identifiers resolve in order: user symbols → Jev lenses → corpus titles.
- `@"..."` always resolves an existing corpus document; `"..."` is always arbitrary text and never silently resolves a title.
- Arbitrary text literals are materialized before evaluation (including recursively through referenced `Function` bodies before parallel `solve`), cached in `embed_cache.sqlite` keyed by model + dimension + text, and evaluated through the existing algebra.
- Ephemeral text literals do not pollute corpus `beads`, centroids, or solve candidates. Only `+=` / `-=` cultivation persists a `note:` bead (never dominating unrelated discovery unless referenced).
- Legacy saved games using plain strings for corpus titles run explicitly with `--legacy-strings`, `:legacy on`, or a `#! legacy-strings` pragma; old persisted `fn:` sources migrate to explicit document references.

6. Console Blackboard UX & Subcommands

Interactive Board (glas / glas repl)

• Clean monochrome / subtle-dimmed ANSI chess-sheet aesthetic. Prompt: 01>  (or 03b>  on variations).
• Each move prints at most 7–8 lines:
  ◦ Header: ● Title  [fit 0.81 · coh 0.74 · glas] or ◇ [unnamed crystal · fit 0.67 · coh 0.69] or ∅ [silence · max 0.19 < 0.28]
  ◦ Up to 4 distinct-source witnesses: #1  Title (1943)   0.83  "one-line excerpt..."
• Meta-commands (do not increment move counter):
  ◦ :open <1..4> / :unfold <name> — full passage, source, year, links/~links, and +/- poles.
  ◦ :law / :law glas / :law naive — inspect or hot-swap mathematical law mode mid-game!
  ◦ :tree / :goto <n> / :back — inspect move tree and branch chess-style variations.
  ◦ :symbols — list cultivated personal symbols.
  ◦ :save <path.glas> / :load <path.glas>.

CLI Subcommands

1. glas seed --out ./cartridges/canon [--limit 1800]:
   ◦ Fetches ~65 foundational Wikipedia articles + 1-hop wikilinks via MediaWiki API (with proper User-Agent, year extraction, lead + key section chunking ~150–320 words, doc_key = article slug, recording exact links between articles in the cartridge):
     Francis Bacon, New Atlantis, Salomon's House, Hermann Hesse, The Glass Bead Game, Castalia, Journey to the East, Douglas Engelbart, Augmenting Human Intellect, Mother of All Demos, The WELL, Howard Rheingold, Ted Nelson, Project Xanadu, Memex, Vannevar Bush, Gottfried Wilhelm Leibniz, Characteristica universalis, Ramon Llull, Aby Warburg, Mnemosyne Atlas, Niklas Luhmann, Zettelkasten, TempleOS, Terry A. Davis, Stanisław Lem, Solaris (novel), Solaris (1972 film), Andrei Tarkovsky, Interstellar (film), Alfred North Whitehead, Kenneth E. Iverson, APL (programming language), Marshall McLuhan, George Kelly (psychologist), Personal construct theory, Michael Polanyi, Tacit knowledge, Christopher Alexander, Jorge Luis Borges, The Library of Babel, Umberto Eco, Foucault's Pendulum, Hermeticism, Rosicrucianism, Freemasonry, Christian monasticism, Scriptorium, Stylite, Pythagoreanism, Platonic Academy, Bauhaus, Nicolas Bourbaki, Homebrew Computer Club, Smalltalk, Oberon (operating system), Plan 9 from Bell Labs, HyperCard, Cybernetics, Gordon Pask, Norbert Wiener, Cellular automaton, Tuple space, Samizdat, Duende, Flâneur, Chess, Johann Sebastian Bach, The Art of Fugue.
   ◦ Embeds via OPENAI_API_KEY (text-embedding-3-large, batched, resumable SQLite cache) and writes meta.sqlite + vectors.f16.
2. glas ingest <path> --cartridge ./cartridges/canon: imports local .md/.txt directories or .jsonl files.
3. glas play <file.glas> [--cartridge ...]: deterministic batch replay.


7. Verification Suite (cargo test)

Include deterministic offline unit/integration tests (using a synthetic multi-cluster + multi-doc_key fixture, zero network/API keys required) proving:

1. Bit-identical determinism across repeated runs.
2. doc_key deduplication on Position Cards and distinct-source coherence.
3. LawMode::Glas orthogonal rejection ((A - B) has < 1e-5 projection onto B) vs LawMode::Naive comparison.
4. Honest ∅ on orthogonal A & B, non-commutativity A >> B != B >> A, and non-starvation over a 6-move >> chain.
5. let live() = ... 0-arg dynamic re-evaluation when symbol poles change (a += ...) vs static snapshot let snap = ....
6. Real execution-based solve:
   ◦ solve (A >> x) >> C = D finds planted intermediate crystal B by actually evaluating (A >> x) >> C,
   ◦ solve f(x) = x finds a planted fixed-point cluster.
7. Ship examples/0000_invention.glas and a concise README.md.
