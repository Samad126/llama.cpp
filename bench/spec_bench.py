#!/usr/bin/env python3
"""Benchmark llama-server generation speed for a given flag set.
usage: spec_bench.py <label> <build_dir> <model> [server flags...]
"""
import json, os, subprocess, sys, time, urllib.request, zlib

label, build, model, *flags = sys.argv[1:]
PORT = 8099
CODE = "Write a Python class implementing an LRU cache with get and put methods, with docstrings and type hints.\n\n```python\n"
PROSE = "Explain in detail how a transformer language model generates text, step by step, for a beginner.\n\n"
TEXT = ("def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n\ndef mul(a, b):\n    return a * b\n\n")
EDIT = "Rewrite this code adding a type hint and a docstring to every function. Output the full code.\n\n" + TEXT + "Rewritten code:\n\n```python\n"
PROMPTS = {"code": CODE, "prose": PROSE, "edit": EDIT}

env = dict(os.environ, LD_LIBRARY_PATH=build)

def post(prompt):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion",
        json.dumps({"prompt": prompt, "n_predict": 256, "temperature": 0, "top_k": 1,
                    "seed": 1, "cache_prompt": False}).encode(),
        {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))

def run_one(prompt):
    # fresh server per prompt: ngram pools persist across requests and would
    # otherwise draft from a memorized copy of the previous identical answer
    srv = subprocess.Popen([f"{build}/llama-server", "-m", model, "--port", str(PORT), "-ngl", "99",
                            "--no-webui", "--parallel", "1", *flags],
                           env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
            except Exception:
                if srv.poll() is not None: sys.exit(f"{label}: server exited early")
                time.sleep(1)
        post("Hi")  # warmup (short, unrelated to the test prompts)
        return post(prompt)
    finally:
        srv.terminate(); srv.wait()

out = {}
for name, p in PROMPTS.items():
    r = run_one(p); t = r["timings"]
    n = t.get("draft_n", 0); a = t.get("draft_n_accepted", 0)
    out[name] = (t["predicted_per_second"], (a / n) if n else None, zlib.crc32(r["content"].encode()))
acc = [v[1] for v in out.values() if v[1] is not None]
print(f"{label:26s} " + "  ".join(f"{k}={v[0]:6.1f}" for k, v in out.items()) +
      (f"  accept={sum(acc)/len(acc):.0%}" if acc else "") +
      "  crc=" + ",".join(f"{v[2]:08x}"[:6] for v in out.values()))
