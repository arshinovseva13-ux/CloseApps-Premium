#!/usr/bin/env python3
"""Paired-color UCI match runner with reproducible openings and Elo uncertainty.

Requires: python -m pip install -r CCE/requirements-bench.txt
"""
from __future__ import annotations

import argparse
import platform
import random
import sys
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn

from statistics import paired_bootstrap_elo

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "cce.py"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", nargs="+", default=[sys.executable, str(ADAPTER)])
    parser.add_argument("--reference", nargs="+", required=True)
    parser.add_argument("--games", type=int, default=20, help="Must be even; each opening is played with both colors.")
    parser.add_argument("--move-time", type=float, default=0.15, help="Seconds per move per engine.")
    parser.add_argument("--hash", type=int, default=64, help="Hash size in MiB per engine.")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-plies", type=int, default=160)
    parser.add_argument("--opening-uci", default="", help="One UCI opening move sequence, used for every pair.")
    parser.add_argument("--openings-file", default="", help="Text file: one UCI move sequence per line; blank lines and # comments ignored.")
    parser.add_argument("--seed", type=int, default=20261112, help="Bootstrap reproducibility seed.")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--pgn", default="CCE/bench/results.pgn")
    return parser.parse_args()


def load_openings(args):
    if args.opening_uci.strip() and args.openings_file:
        raise SystemExit("Use either --opening-uci or --openings-file, not both.")
    if args.openings_file:
        path = Path(args.openings_file)
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
        openings = [line for line in lines if line and not line.startswith("#")]
        if not openings:
            raise SystemExit(f"No openings found in {path}.")
        return openings
    return [args.opening_uci.strip()]


def configure(engine, cce: bool, args):
    options = engine.options
    thread_option = "CCE Threads" if cce else "Threads"
    hash_option = "CCE Hash" if cce else "Hash"
    settings = {}
    if thread_option in options:
        settings[thread_option] = args.threads
    if hash_option in options:
        settings[hash_option] = args.hash
    if settings:
        engine.configure(settings)


def play_game(candidate, reference, candidate_white: bool, args, game_no: int, opening_uci: str):
    white_engine = candidate if candidate_white else reference
    black_engine = reference if candidate_white else candidate
    board = chess.Board()
    game = chess.pgn.Game()
    game.headers["Event"] = "CCE paired baseline match"
    game.headers["Round"] = str(game_no)
    game.headers["White"] = "CCE candidate" if candidate_white else "Stockfish reference"
    game.headers["Black"] = "Stockfish reference" if candidate_white else "CCE candidate"
    game.headers["TimeControl"] = f"{args.move_time}+0"
    game.headers["CCEOpening"] = opening_uci or "startpos"
    node = game

    if opening_uci:
        for token in opening_uci.split():
            try:
                move = chess.Move.from_uci(token)
            except ValueError as exc:
                raise ValueError(f"Invalid UCI opening move {token!r}: {exc}") from exc
            if move not in board.legal_moves:
                raise ValueError(f"Illegal opening move: {token}")
            board.push(move)
            node = node.add_variation(move)

    for _ in range(args.max_plies):
        if board.is_game_over(claim_draw=True):
            break
        engine = white_engine if board.turn == chess.WHITE else black_engine
        result = engine.play(board, chess.engine.Limit(time=args.move_time))
        if result.move is None:
            break
        board.push(result.move)
        node = node.add_variation(result.move)

    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        game.headers["Result"] = "1/2-1/2"
        game.headers["Termination"] = "Move limit"
    else:
        game.headers["Result"] = outcome.result()
        game.headers["Termination"] = outcome.termination.name
    game.end().comment = f"Final FEN: {board.fen()}"
    return game


def candidate_points(result: str, candidate_white: bool) -> float:
    if result == "1/2-1/2":
        return 0.5
    candidate_won = (result == "1-0") == candidate_white
    return 1.0 if candidate_won else 0.0


def main():
    args = parse_args()
    if args.games < 2 or args.games % 2:
        raise SystemExit("--games must be an even number (at least 2).")
    if args.move_time <= 0 or args.threads < 1 or args.hash < 1:
        raise SystemExit("--move-time, --threads and --hash must be positive.")
    if args.max_plies < 2 or args.bootstrap_samples < 100:
        raise SystemExit("--max-plies must be >= 2 and --bootstrap-samples >= 100.")

    openings = load_openings(args)
    candidate_cmd = args.candidate
    reference_cmd = args.reference
    candidate = chess.engine.SimpleEngine.popen_uci(candidate_cmd)
    reference = chess.engine.SimpleEngine.popen_uci(reference_cmd)
    scores = {"win": 0, "draw": 0, "loss": 0}
    pair_scores = []
    output = Path(args.pgn)
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()

    try:
        configure(candidate, cce=(Path(candidate_cmd[-1]).name == "cce.py"), args=args)
        configure(reference, cce=False, args=args)
        print(f"Candidate: {candidate.id}")
        print(f"Reference: {reference.id}")
        print(f"Host: {platform.platform()}")
        print(f"Settings: games={args.games}, move_time={args.move_time}s, "
              f"threads={args.threads}, hash={args.hash} MiB, max_plies={args.max_plies}")
        print(f"Opening suite: {len(openings)} position(s); each pair uses the same opening with colors reversed.")

        with output.open("w", encoding="utf-8") as pgn_file:
            for pair_index in range(args.games // 2):
                opening = openings[pair_index % len(openings)]
                pair_points = 0.0
                for color_index in range(2):
                    index = pair_index * 2 + color_index
                    candidate_white = color_index == 0
                    game = play_game(candidate, reference, candidate_white, args, index + 1, opening)
                    result = game.headers["Result"]
                    points = candidate_points(result, candidate_white)
                    pair_points += points
                    if points == 1.0:
                        scores["win"] += 1
                    elif points == 0.0:
                        scores["loss"] += 1
                    else:
                        scores["draw"] += 1
                    print(f"Game {index + 1}/{args.games}: {result} "
                          f"({'CCE white' if candidate_white else 'CCE black'}), "
                          f"candidate score={points:.1f}")
                    print(game, file=pgn_file, end="\n\n")
                pair_scores.append(pair_points)
                print(f"Pair {pair_index + 1}/{args.games // 2}: "
                      f"{pair_points:.1f}/2 candidate points")

    finally:
        candidate.quit()
        reference.quit()

    points = scores["win"] + 0.5 * scores["draw"]
    total = args.games
    elo, low, high = paired_bootstrap_elo(
        pair_scores, samples=args.bootstrap_samples, seed=args.seed
    )
    print(f"CCE score: {points:.1f}/{total} ({100.0 * points / total:.1f}%)")
    print(f"W-D-L: {scores['win']}-{scores['draw']}-{scores['loss']}")
    print(f"Score-based Elo estimate: {elo:+.1f} (paired bootstrap 95% interval: {low:+.1f} to {high:+.1f})")
    print(f"Elapsed: {time.time() - started:.1f}s")
    print(f"PGN: {output}")
    if total < 200:
        print("WARNING: fewer than 200 games; treat the Elo interval as exploratory, not proof of a strength change.")
    print("Elo is inferred from match score, not a published rating. Compare identical hardware, time controls, openings and engine settings.")


if __name__ == "__main__":
    main()
