#!/usr/bin/env python3
"""Crash/VRAM stress test for a launch preset: short greedy, sampled, then 3k/10k-token prompts.
usage: stress.py <port>   (server must already be up). Prints one line per case; exit 1 if the server died."""
import json, subprocess, sys, urllib.request
port = sys.argv[1]
def req(p, n, t):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
        json.dumps({"prompt": p, "n_predict": n, "temperature": t, "cache_prompt": False}).encode(), {"Content-Type": "application/json"})
    try: return json.load(urllib.request.urlopen(r, timeout=600))["timings"]
    except Exception as e: return repr(e)[:60]
def vram(): return subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
ok = True
for name, p, n, t in [("short greedy", "Explain CPU caches.\n", 100, 0), ("short sampled", "Write a poem.\n", 100, 0.8),
                      ("3k-token prompt", "word " * 3000 + "\nSummarize:\n", 60, 0.7), ("10k-token prompt", "lorem ipsum " * 5000 + "\nSummarize:\n", 60, 0.7)]:
    r = req(p, n, t)
    if isinstance(r, str) and "400" in r: print(f"  {name:18s} skipped (prompt exceeds the server context, rejected cleanly)"); continue
    good = not isinstance(r, str); ok &= good
    print(f"  {name:18s} vram={vram():>5s} MiB  " + (f"tg={r['predicted_per_second']:.1f} pp={r['prompt_per_second']:.0f}" if good else "FAILED " + r), flush=True)
    if not good: break
sys.exit(0 if ok else 1)
