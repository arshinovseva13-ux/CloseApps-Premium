#!/usr/bin/env python3
"""Small UCI protocol smoke test for a built CCE engine binary."""
import re
import subprocess
import sys

if len(sys.argv) != 2:
    raise SystemExit("usage: uci_smoke.py PATH_TO_ENGINE")

engine = sys.argv[1]
proc = subprocess.Popen(
    [engine],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)

def send(command):
    proc.stdin.write(command + "\\n")
    proc.stdin.flush()

def wait_for(pattern, label):
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Engine exited before {label}; return code={proc.poll()}")
        line = line.rstrip()
        print(line)
        if pattern.search(line):
            return line

try:
    send("uci")
    wait_for(re.compile(r"^uciok$"), "uciok")
    send("isready")
    wait_for(re.compile(r"^readyok$"), "readyok")
    send("position startpos")
    send("go depth 8")
    bestmove = wait_for(re.compile(r"^bestmove\\s+[a-h][1-8][a-h][1-8][qrbn]?"), "bestmove")
    if not re.match(r"^bestmove\\s+[a-h][1-8][a-h][1-8][qrbn]?(?:\\s|$)", bestmove):
        raise RuntimeError(f"Malformed bestmove response: {bestmove}")
finally:
    if proc.poll() is None:
        send("quit")
        proc.wait(timeout=10)

print("UCI smoke test passed.")
