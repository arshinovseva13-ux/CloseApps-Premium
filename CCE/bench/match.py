#!/usr/bin/env python3
"""Paired-color UCI match runner for CCE strength experiments.

Requires: python -m pip install -r CCE/requirements-bench.txt
The candidate and reference must be independent UCI engine commands.
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "cce.py"

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", nargs="+", default=[sys.executable, str(ADAPTER)])
    parser.add_argument("--reference", nargs="+", required=True)
    parser.add_argument("--games", type=int, default=10, help="Must be even for color balance.")
    parser.add_argument("--move-time", type=float, default=0.15, help="Seconds per move per engine.")
    parser.add_argument("--hash", type=int, default=64, help="Hash size in MiB per engine.")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--max-plies", type=int, default=160)
    parser.add_argument("--opening-uci", default="", help="Optional space-separated UCI opening moves.")
    parser.add_argument("--pgn", default="CCE/bench/results.pgn")
    return parser.parse_args()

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

def play_game(candidate, reference, candidate_white: bool, args, game_no: int):
    white_engine = candidate if candidate_white else reference
    black_engine = reference if candidate_white else candidate
    board = chess.Board()
    game = chess.pgn.Game()
    game.headers["Event"] = "CCE paired baseline match"
    game.headers["Round"] = str(game_no)
    game.headers["White"] = "CCE candidate" if candidate_white else "Stockfish reference"
    game.headers["Black"] = "Stockfish reference" if candidate_white else "CCE candidate"
    game.headers["TimeControl"] = f"{args.move_time}+0"
    node = game

    if args.opening_uci.strip():
        for token in args.opening_uci.split():
            move = chess.Move.from_uci(token)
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

def main():
    args = parse_args()
    if args.games < 2 or args.games % 2:
        raise SystemExit("--games must be an even number (at least 2).")
    if args.move_time <= 0 or args.threads < 1 or args.hash < 1:
        raise SystemExit("--move-time, --threads and --hash must be positive.")
    if args.max_plies < 2:
        raise SystemExit("--max-plies must be at least 2.")

    candidate_cmd = args.candidate
    reference_cmd = args.reference
    candidate = chess.engine.SimpleEngine.popen_uci(candidate_cmd)
    reference = chess.engine.SimpleEngine.popen_uci(reference_cmd)
    scores = {"win": 0, "draw": 0, "loss": 0}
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

        with output.open("w", encoding="utf-8") as pgn_file:
            for index in range(args.games):
                candidate_white = index % 2 == 0
                game = play_game(candidate, reference, candidate_white, args, index + 1)
                result = game.headers["Result"]
                candidate_result = result if candidate_white else (
                    "0-1" if result == "1-0" else "1-0" if result == "0-1" else result
                )
                if candidate_result == "1-0":
                    scores["win"] += 1
                elif candidate_result == "0-1":
                    scores["loss"] += 1
                else:
                    scores["draw"] += 1
                print(f"Game {index + 1}/{args.games}: {result} "
                      f"({'CCE white' if candidate_white else 'CCE black'})")
                print(game, file=pgn_file, end="\n\n")

    finally:
        candidate.quit()
        reference.quit()

    points = scores["win"] + 0.5 * scores["draw"]
    total = args.games
    print(f"CCE score: {points:.1f}/{total} ({100.0 * points / total:.1f}%)")
    print(f"W-D-L: {scores['win']}-{scores['draw']}-{scores['loss']}")
    print(f"Elapsed: {time.time() - started:.1f}s")
    print(f"PGN: {output}")
    print("Note: this is a small match report, not statistically sufficient proof of a strength gain.")

if __name__ == "__main__":
    main()
