#!/usr/bin/env python3
"""Exercise the CCE UCI adapter against the built Stockfish backend."""
import os
import re
import subprocess
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: uci_smoke.py PATH_TO_STOCKFISH_BACKEND")

backend = Path(sys.argv[1]).resolve()
adapter = Path(__file__).resolve().parents[1] / "cce.py"
env = os.environ.copy()
env["CCE_ENGINE_PATH"] = str(backend)

proc = subprocess.Popen(
    [sys.executable, str(adapter)],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
    env=env,
)

def send(command):
    proc.stdin.write(command + "\n")
    proc.stdin.flush()

def wait_for(pattern, label):
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"CCE exited before {label}; return code={proc.poll()}")
        line = line.rstrip()
        print(line)
        if pattern.search(line):
            return line

try:
    send("uci")
    wait_for(re.compile(r"^id name CCE \(Stockfish backend\)$"), "CCE engine identity")
    wait_for(re.compile(r"^option name CCE Threads type spin"), "CCE Threads option")
    wait_for(re.compile(r"^option name CCE Hash type spin"), "CCE Hash option")
    wait_for(re.compile(r"^uciok$"), "uciok")
    send("setoption name CCE Threads value 2")
    send("setoption name CCE Hash value 64")
    send("isready")
    wait_for(re.compile(r"^readyok$"), "readyok")
    send("position startpos")
    send("go depth 8")
    wait_for(re.compile(r"^bestmove\s+[a-h][1-8][a-h][1-8][qrbn]?"), "bestmove")
finally:
    if proc.poll() is None:
        send("quit")
        proc.wait(timeout=10)

print("CCE UCI adapter smoke test passed.")
