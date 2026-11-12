# CCE — Close Chess Engine

CCE is the chess-engine project hosted inside CloseApps-Premium. The first implementation phase uses the official Stockfish engine as its playing/search core, as explicitly selected for this project.

## Current status

- [x] Create an isolated CCE workspace in the repository.
- [x] Add a reproducible build entry point that checks out upstream Stockfish and builds it.
- [x] Add a CCE-prefixed UCI adapter and automated protocol smoke test.
- [x] Add a paired-color UCI match runner that records PGN and benchmark settings.
- [ ] Run a sufficiently large baseline match and establish confidence intervals.
- [ ] Evaluate proposed engine changes with repeatable self-play tests before adopting them.

**Important:** this first milestone is an integration scaffold, not a new chess algorithm or a claim that CCE is stronger than Stockfish. Until CCE has independently tested changes, its playing strength is the strength of the exact upstream Stockfish revision built by the script.

## Build (Linux)

Requirements: Git, GNU Make, and a C++17-capable compiler.

```bash
cd CCE
STOCKFISH_REF=<tag-or-commit> bash ./build.sh
```

If `STOCKFISH_REF` is omitted, the script uses the upstream default branch. For reproducible builds, pass an explicit release tag or commit SHA and retain the resulting revision in the build log.

Optional environment variables:

- `STOCKFISH_REF`: upstream tag, branch, or commit (default: `master`).
- `ARCH`: Stockfish build architecture (default: `x86-64`).
- `JOBS`: parallel build jobs (default: 2).
- `BUILD_DIR`: temporary source/build directory (default: `CCE/.build`).

The executable is copied to `CCE/dist/stockfish`. Start the CCE UCI adapter with `python3 CCE/cce.py` (or set `CCE_ENGINE_PATH` to another Stockfish-compatible executable).

## CCE UCI adapter

`cce.py` launches the Stockfish backend and exposes it through UCI as `CCE (Stockfish backend)`. It maps `CCE Threads`, `CCE Hash`, and `CCE Skill Level` to the corresponding backend options. The adapter does not change Stockfish search or evaluation strength; it is an integration layer, not a new engine core.

## Strength testing

Install the optional benchmark dependency with `python3 -m pip install -r CCE/requirements-bench.txt`. Example: `python3 CCE/bench/match.py --reference CCE/dist/stockfish --games 20 --move-time 0.2`. The default candidate is the CCE adapter; the reference is the direct Stockfish executable. Games are paired by color and saved as PGN. Increase the game count and use SPRT or confidence intervals before accepting any claimed strength change. Tiny matches are smoke tests, not evidence of superiority.

## Upstream and licensing

- Upstream source: https://github.com/official-stockfish/Stockfish
- Upstream license: GNU General Public License v3.0 (GPL-3.0).

CCE must preserve Stockfish copyright notices and license terms. If a Stockfish binary or modified Stockfish source is distributed, provide the corresponding complete source code and GPLv3 license in the manner required by GPLv3. Do not describe upstream Stockfish code as original CCE code. Review the legal and distribution model before bundling it into any CloseApps-Premium product.

## Development policy

1. Pin exact upstream revisions for release builds.
2. Keep CCE-specific integration code clearly separated from upstream source.
3. Do not claim strength improvements from search depth, node count, or a single game.
4. Test every playing-strength change with reproducible self-play/SPRT testing against the unchanged baseline.
5. Keep benchmark hardware, compiler, architecture, network, time control, and test results with each candidate change.
