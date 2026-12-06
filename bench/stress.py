#!/usr/bin/env python3
"""Crash/VRAM stress test for a launch preset.

usage: stress.py <port>                                    (server already up)
       stress.py --launch <label> <model> -- <server flags>  (start the server, stress it, stop it)
       stress.py --preset <label> <model>                    (same, launched with scripts/run-tuned.sh)

Cases: short greedy and sampled, 3k/10k/24k-token prompts, three back-to-back requests that reuse the prompt cache,
and a 1024-token sampled generation. A prompt longer than the server context is skipped (HTTP 400).
Prints one line per case and a summary with the peak VRAM; exit 1 if the server died or a request failed."""
import json, os, signal, subprocess, sys, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def req(port, prompt, n, t, cache_prompt=False):
    body = {"prompt": prompt, "n_predict": n, "temperature": t, "seed": 7, "cache_prompt": cache_prompt}
    r = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(r, timeout=900))["timings"]
    except urllib.error.HTTPError as e:
        return f"HTTP {e.code}"
    except Exception as e:
        return repr(e)[:60]


def tokens(port, n_max):
    corpus = ""
    for f in ("src/llama-model.cpp", "common/arg.cpp", "tools/server/README.md", "docs/build.md"):
        corpus += open(os.path.join(ROOT, f), errors="ignore").read()
        if len(corpus) > n_max * 5:
            break
    r = urllib.request.Request(f"http://127.0.0.1:{port}/tokenize", json.dumps({"content": corpus}).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=120))["tokens"]


def run(port, mon=None, alive=lambda: True):
    ids = tokens(port, 24000)
    ok = True
    cases = [("short greedy", "Explain CPU caches.\n", 100, 0, False), ("short sampled", "Write a poem.\n", 100, 0.8, False),
             ("3k-token prompt", ids[:3000], 60, 0.7, False), ("10k-token prompt", ids[3000:13000], 60, 0.7, False),
             ("24k-token prompt", ids[:24000], 60, 0.7, False)]
    base = ids[13000:14000]
    for i in range(3):
        cases.append((f"back-to-back {i + 1}", base + ids[14000 + 200 * i:14200 + 200 * i], 40, 0.5, True))
    cases.append(("1024 sampled", "Write a long story about a lighthouse keeper.\n", 1024, 0.8, False))
    for name, p, n, t, cp in cases:
        r = req(port, p, n, t, cp)
        if isinstance(r, str) and r == "HTTP 400":
            print(f"  {name:18s} skipped (prompt exceeds the server context, rejected cleanly)", flush=True)
            continue
        good = not isinstance(r, str) and alive()
        ok &= good
        vram = guard.gpu_sample()[0]
        print(f"  {name:18s} vram={vram:5.0f} MiB  " + (f"tg={r['predicted_per_second']:.1f} pp={r['prompt_per_second']:.0f}" if good else f"FAILED {r}"), flush=True)
        if not good or (mon and mon.abort):
            ok = False
            break
    return ok


def main():
    if sys.argv[1] not in ("--launch", "--preset"):
        sys.exit(0 if run(sys.argv[1]) else 1)
    preset = sys.argv[1] == "--preset"
    label, model = sys.argv[2], os.path.expanduser(sys.argv[3])
    flags = sys.argv[5:] if sys.argv[4:5] == ["--"] else sys.argv[4:]
    err = guard.preflight()
    if err:
        sys.exit(f"{label}: preflight failed: {err}")
    build = os.path.join(ROOT, "build", "bin")
    port = 8098
    os.makedirs(os.path.join(ROOT, "bench", "results", "logs"), exist_ok=True)
    log = open(os.path.join(ROOT, "bench", "results", "logs", f"stress_{label}.log"), "w")
    vram0 = guard.gpu_sample()[0]
    free0 = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])
    cmd = [os.path.join(ROOT, "scripts", "run-tuned.sh"), model] if preset else [f"{build}/llama-server", "-m", model]
    srv = subprocess.Popen([*cmd, "--port", str(port), "--no-webui", *flags],
                           env=dict(os.environ, LD_LIBRARY_PATH=build), stdout=log, stderr=subprocess.STDOUT)
    mon = guard.Monitor(srv.pid)
    ok = False
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except Exception:
                if srv.poll() is not None:
                    print(f"{label}: LOAD_FAIL")
                    return 1
                time.sleep(1)
        ok = run(port, mon, alive=lambda: srv.poll() is None)
    finally:
        srv.send_signal(signal.SIGINT)
        try:
            srv.wait(timeout=60)
        except subprocess.TimeoutExpired:
            srv.kill()
        mon.stop()
    s = mon.summary()
    print(f"{label}: {'PASS' if ok else 'FAIL'} server_peak_vram={s['peak_vram_mib'] - vram0:.0f} MiB gpu_peak={s['peak_vram_mib']} MiB free_at_launch={free0} MiB"
          f" gpuC={s['peak_gpu_c']:.0f} cpuC={s['peak_cpu_c']:.0f}" + (f" ABORT {mon.abort}" if mon.abort else ""), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
