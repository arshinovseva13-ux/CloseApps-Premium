# CCE — Close Chess Engine

CCE is the chess-engine project hosted inside CloseApps-Premium. The current playing core is the official Stockfish engine. CCE-specific work is kept separate from upstream source.

## Current status

- [x] Reproducible upstream Stockfish build entry point.
- [x] CCE-prefixed UCI adapter and automated protocol smoke test.
- [x] Paired-color match runner with PGN output.
- [x] Same-opening, color-reversed match pairs.
- [x] Score-based Elo estimate with paired bootstrap 95% interval.
- [x] Unit tests for benchmark statistics in CI.
- [ ] Run a long baseline match on fixed hardware and archive its PGN and settings.
- [ ] Develop and test independent search/evaluation changes.
- [ ] Train or develop a CCE-specific evaluation network (NNUE) and validate it against the unchanged baseline.

**Important:** CCE is not currently stronger than Stockfish. The adapter and benchmark infrastructure do not alter chess search or evaluation. An Elo estimate from a small match is exploratory and is not a verified engine rating.

## Build (Linux)

Requirements: Git, GNU Make, and a C++17-capable compiler.

```bash
cd CCE
STOCKFISH_REF=<tag-or-commit> bash ./build.sh
```

Optional environment variables:

- `STOCKFISH_REF`: upstream tag, branch, or commit (default: `master`).
- `ARCH`: Stockfish build architecture (default: `x86-64`).
- `JOBS`: parallel build jobs (default: 2).
- `BUILD_DIR`: temporary source/build directory (default: `CCE/.build`).

The executable is copied to `CCE/dist/stockfish`. Start the CCE UCI adapter with `python3 CCE/cce.py` or set `CCE_ENGINE_PATH`.

## Strength benchmark

Install dependencies:

```bash
python3 -m pip install -r CCE/requirements-bench.txt
```

Run 200 games with a fixed opening suite:

```bash
python3 CCE/bench/match.py \
  --reference CCE/dist/stockfish \
  --games 200 \
  --move-time 0.2 \
  --threads 1 \
  --hash 64 \
  --openings-file CCE/bench/openings.txt \
  --pgn CCE/bench/results.pgn
```

The opening file contains one line per opening, expressed as space-separated UCI moves from the standard initial position. Blank lines and lines beginning with `#` are ignored. Every opening is played twice: once with CCE as White and once with CCE as Black. This reduces color and opening bias.

The runner reports W-D-L, score, a score-based Elo estimate, and a paired bootstrap 95% interval. The bootstrap resamples complete color-reversed pairs, not individual games. The interval is still an approximation: it does not replace a properly designed SPRT, and very small samples are not evidence of a strength gain. For serious testing, use hundreds or thousands of games, fixed hardware, identical time controls and settings, multiple opening positions, and a validated SPRT workflow.

## Benchmark methodology

- Keep the exact Stockfish commit, compiler, architecture, hardware, hash, threads, and time control with every run.
- Compare against the unchanged baseline binary built from the same pinned upstream revision.
- Use paired color reversals and a diverse, fixed opening suite.
- Never infer strength from depth, nodes, one game, or a tiny match.
- Do not claim an improvement unless repeated tests show a statistically credible result.

## Upstream and licensing

- Upstream source: https://github.com/official-stockfish/Stockfish
- Upstream license: GNU General Public License v3.0 (GPL-3.0).

CCE must preserve Stockfish copyright notices and license terms. If a Stockfish binary or modified Stockfish source is distributed, provide the corresponding complete source code and GPLv3 license as required. Do not describe upstream Stockfish code as original CCE code. Review the legal and distribution model before bundling it into any CloseApps-Premium product.
