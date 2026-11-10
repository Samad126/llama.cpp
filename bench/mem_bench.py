#!/usr/bin/env python3
"""Measure steady-state VRAM (nvidia-smi, per-process) and RSS of llama-server after a real request.
usage: mem_bench.py <label> <build_dir> <model> [server flags...]"""
import os, subprocess, sys, time, urllib.request, json
label, build, model, *flags = sys.argv[1:]
s = subprocess.Popen([f"{build}/llama-server", "-m", model, "--port", "8096", "-ngl", "99", "--no-webui", "--parallel", "1", *flags],
                     env=dict(os.environ, LD_LIBRARY_PATH=build), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(180):
        try: urllib.request.urlopen("http://127.0.0.1:8096/health", timeout=2); break
        except Exception:
            if s.poll() is not None: sys.exit(f"{label:34s} FAILED TO START")
            time.sleep(1)
    r = urllib.request.Request("http://127.0.0.1:8096/completion", json.dumps({"prompt": "Hi " * 200, "n_predict": 16, "temperature": 0}).encode(), {"Content-Type": "application/json"})
    urllib.request.urlopen(r, timeout=120).read(); time.sleep(1)
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    vram = next((int(l.split(",")[1]) for l in q.splitlines() if int(l.split(",")[0]) == s.pid), -1)
    rss = int(next(l for l in open(f"/proc/{s.pid}/status") if l.startswith("VmRSS")).split()[1]) // 1024
    print(f"{label:34s} VRAM={vram:5d} MiB  RSS={rss:5d} MiB")
finally:
    s.terminate(); s.wait()
