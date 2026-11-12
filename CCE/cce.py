#!/usr/bin/env python3
"""CCE UCI adapter for the upstream Stockfish search backend.

The adapter keeps the backend's actual identity transparent while exposing
stable CCE-prefixed configuration options to chess GUIs.
"""
from __future__ import annotations

import os
import queue
import re
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_ENGINE = ROOT / "dist" / ("stockfish.exe" if os.name == "nt" else "stockfish")
ENGINE_PATH = Path(os.environ.get("CCE_ENGINE_PATH", str(DEFAULT_ENGINE))).expanduser()

OPTION_MAP = {
    "CCE Threads": "Threads",
    "CCE Hash": "Hash",
    "CCE Skill Level": "Skill Level",
}
HIDDEN_BACKEND_OPTIONS = {"Threads", "Hash", "Skill Level"}

def emit(line: str) -> None:
    print(line, flush=True)

def main() -> int:
    if not ENGINE_PATH.is_file():
        print(
            f"CCE: Stockfish backend not found at {ENGINE_PATH}. "
            "Build it with CCE/build.sh or set CCE_ENGINE_PATH.",
            file=sys.stderr,
        )
        return 2

    try:
        backend = subprocess.Popen(
            [str(ENGINE_PATH)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
        )
    except OSError as exc:
        print(f"CCE: unable to start Stockfish backend: {exc}", file=sys.stderr)
        return 2

    assert backend.stdin is not None
    assert backend.stdout is not None
    output_queue: queue.Queue[str | None] = queue.Queue()

    def read_backend() -> None:
        try:
            for raw in backend.stdout:
                output_queue.put(raw.rstrip("\r\n"))
        finally:
            output_queue.put(None)

    reader = threading.Thread(target=read_backend, daemon=True)
    reader.start()

    def send_backend(command: str) -> None:
        if backend.poll() is not None:
            return
        backend.stdin.write(command + "\n")
        backend.stdin.flush()

    def relay_backend() -> bool:
        """Relay queued backend output; return False after backend EOF."""
        while True:
            try:
                line = output_queue.get_nowait()
            except queue.Empty:
                return True
            if line is None:
                return False
            if line.startswith("id "):
                continue
            if line.startswith("option name "):
                match = re.match(r"option name (.+?) type ", line)
                if match and match.group(1) in HIDDEN_BACKEND_OPTIONS:
                    continue
            if line == "uciok":
                emit("id name CCE (Stockfish backend)")
                emit("id author CloseApps")
                emit("option name CCE Threads type spin default 1 min 1 max 512")
                emit("option name CCE Hash type spin default 16 min 1 max 33554432")
                emit("option name CCE Skill Level type spin default 20 min 0 max 20")
                emit("uciok")
            else:
                emit(line)

    try:
        while True:
            relay_backend()
            command = sys.stdin.readline()
            if command == "":
                break
            command = command.strip()
            if not command:
                continue

            if command == "quit":
                send_backend("quit")
                break
            if command == "uci":
                send_backend("uci")
                continue

            if command.startswith("setoption name "):
                match = re.match(r"setoption name (.+?) value (.+)$", command)
                if match:
                    name, value = match.groups()
                    backend_name = OPTION_MAP.get(name)
                    if backend_name:
                        send_backend(f"setoption name {backend_name} value {value}")
                        continue
            send_backend(command)

        try:
            backend.wait(timeout=5)
        except subprocess.TimeoutExpired:
            backend.terminate()
            try:
                backend.wait(timeout=2)
            except subprocess.TimeoutExpired:
                backend.kill()
                backend.wait()
    finally:
        if backend.poll() is None:
            backend.terminate()
            backend.wait(timeout=2)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
