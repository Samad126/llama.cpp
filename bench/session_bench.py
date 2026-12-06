#!/usr/bin/env python3
"""Benchmark one llama-server config the way it is used: one server, several requests in a row.

usage: session_bench.py --label L --model M [--suite quick|full] [--csv F] [--env K=V ...] -- <llama-server flags>

quick: warm-up + 6 different prompts (256 new tokens each, greedy)
full:  quick + a 3-turn coding session on a ~5k-token file (prompt cache on) + prompt processing at 2k/8k/16k tokens
Prints one summary line, appends a CSV row (--csv) and writes the server log and per-request JSON lines to bench/results/logs/.
"""
import argparse, csv, json, os, re, signal, subprocess, sys, time, urllib.request, zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CODE = "Write a Python class implementing an LRU cache with get and put methods, with docstrings and type hints.\n\n```python\n"
PROSE = "Explain in detail how a transformer language model generates text, step by step, for a beginner.\n\n"
TEXT = "def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a - b\n\ndef mul(a, b):\n    return a * b\n\n"
EDIT = "Rewrite this code adding a type hint and a docstring to every function. Output the full code.\n\n" + TEXT + "Rewritten code:\n\n```python\n"
CODE_C = ("Write a C function `int parse_kv(const char *line, char *key, size_t key_len, char *val, size_t val_len)` that parses "
          "one `key = value` line of a config file, trims spaces, skips comments starting with # and returns 0 on success. "
          "Add short comments.\n\n```c\n")
REASON = ("A tank holds 1200 liters. Pipe A fills it in 6 hours, pipe B fills it in 4 hours and drain C empties it in 12 hours. "
          "All three start together on an empty tank. How long until the tank is full? Think step by step and give the answer in hours and minutes.\n\n")
REFACTOR_SRC = '''class Inventory:
    def __init__(self):
        self.items = {}

    def add(self, name, qty, price):
        if name in self.items:
            self.items[name]["qty"] += qty
            self.items[name]["price"] = price
        else:
            self.items[name] = {"qty": qty, "price": price}

    def remove(self, name, qty):
        if name not in self.items:
            raise KeyError(name)
        if self.items[name]["qty"] < qty:
            raise ValueError("not enough stock")
        self.items[name]["qty"] -= qty
        if self.items[name]["qty"] == 0:
            del self.items[name]

    def total_value(self):
        total = 0
        for name in self.items:
            total += self.items[name]["qty"] * self.items[name]["price"]
        return total

    def report(self):
        lines = []
        for name in sorted(self.items):
            item = self.items[name]
            lines.append(f"{name}: {item['qty']} x {item['price']:.2f}")
        return "\\n".join(lines)
'''
REFACTOR = ("Refactor this class to use a dataclass `Item` for the entries and add type hints. Keep the behavior identical. "
            "Output the full refactored code.\n\n```python\n" + REFACTOR_SRC + "```\n\nRefactored code:\n\n```python\n")
PROMPTS = [("code", CODE), ("prose", PROSE), ("edit", EDIT), ("code_c", CODE_C), ("reason", REASON), ("refactor", REFACTOR)]

SESSION_FILE = os.path.join(ROOT, "src", "llama-moe-cache.cpp")
SESSION_TURNS = ["Explain briefly what moe_cache_lru::plan() does.",
                 "Now write a short C++ unit test for moe_cache_lru::victim().",
                 "List three possible bugs or edge cases in this file."]


def post(port, path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def completion(port, prompt, n, cache_prompt=False, temperature=0.0):
    t0 = time.time()
    r = post(port, "/completion", {"prompt": prompt, "n_predict": n, "temperature": temperature, "top_k": 1, "seed": 1,
                                   "cache_prompt": cache_prompt})
    t = r["timings"]
    return {"tg": t.get("predicted_per_second", 0.0), "pp": t.get("prompt_per_second", 0.0), "prompt_n": t.get("prompt_n", 0),
            "prompt_ms": t.get("prompt_ms", 0.0), "gen_n": t.get("predicted_n", 0), "draft_n": t.get("draft_n", 0),
            "draft_acc": t.get("draft_n_accepted", 0), "wall_s": round(time.time() - t0, 2),
            "crc": f"{zlib.crc32(r['content'].encode()):08x}", "content": r["content"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--build", default=os.path.join(ROOT, "build", "bin"))
    ap.add_argument("--suite", default="quick", choices=["quick", "full"])
    ap.add_argument("--csv", default=None)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--pp", default="2048,8192,16384", help="prompt lengths for the pp test (full suite)")
    ap.add_argument("--preset", action="store_true", help="launch scripts/run-tuned.sh <model> (env MODE etc. apply) instead of llama-server <flags>")
    ap.add_argument("flags", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    flags = a.flags[1:] if a.flags[:1] == ["--"] else a.flags

    err = guard.preflight()
    if err:
        sys.exit(f"{a.label}: preflight failed: {err}")

    os.makedirs(os.path.join(ROOT, "bench", "results", "logs"), exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", a.label)
    log_path = os.path.join(ROOT, "bench", "results", "logs", f"{slug}.log")
    jsonl_path = os.path.join(ROOT, "bench", "results", "logs", f"{slug}.jsonl")
    env = dict(os.environ, LD_LIBRARY_PATH=a.build)
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v

    vram_before = guard.gpu_sample()[0]
    swap0, avail0 = guard.swap_used_mib()
    if a.preset:
        cmd = [os.path.join(ROOT, "scripts", "run-tuned.sh"), a.model, "--port", str(a.port), "--no-webui", *flags]
    else:
        cmd = [f"{a.build}/llama-server", "-m", a.model, "--port", str(a.port), "--no-webui", *flags]
    logf = open(log_path, "w")
    logf.write("# " + " ".join(cmd) + "\n# env: " + " ".join(a.env) + "\n")
    logf.flush()
    t_start = time.time()
    srv = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    mon = guard.Monitor(srv.pid, trace_path=log_path[:-4] + ".temps.csv")
    row = {"label": a.label, "model": os.path.basename(a.model), "suite": a.suite, "flags": " ".join(flags), "env": " ".join(a.env),
           "status": "ok"}
    reqs = []
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2)
                break
            except Exception:
                if srv.poll() is not None:
                    raise RuntimeError("LOAD_FAIL")
                if mon.abort:
                    raise RuntimeError("THERMAL_ABORT " + mon.abort)
                time.sleep(1)
        else:
            raise RuntimeError("LOAD_TIMEOUT")
        row["load_s"] = round(time.time() - t_start, 1)
        row["rss_loaded_mib"] = guard.rss_mib(srv.pid)

        completion(a.port, "Hi", 16)
        completion(a.port, "Write a short note about the weather in spring.\n\n", 64)
        flt0 = guard.majflt(srv.pid)
        for name, p in PROMPTS:
            r = completion(a.port, p, 256)
            r["name"] = name
            reqs.append(r)
            if mon.abort:
                raise RuntimeError("THERMAL_ABORT " + mon.abort)
        n_gen = sum(r["gen_n"] for r in reqs)
        row["majflt_per_tok"] = round((guard.majflt(srv.pid) - flt0) / max(1, n_gen), 2)

        if a.suite == "full":
            doc = open(SESSION_FILE).read()[:15000]
            prompt = "You are a senior C++ engineer. Here is a source file:\n\n```cpp\n" + doc + "\n```\n\n"
            for i, q in enumerate(SESSION_TURNS):
                prompt += q + "\n\n"
                r = completion(a.port, prompt, 128, cache_prompt=True)
                r["name"] = f"turn{i + 1}"
                reqs.append(r)
                prompt += r["content"] + "\n\n"
                if mon.abort:
                    raise RuntimeError("THERMAL_ABORT " + mon.abort)
            # long prompts from token ids, each from a different part of the corpus so nothing is reused
            corpus = ""
            for f in ("docs/build.md", "tools/server/README.md", "src/llama-context.cpp", "src/llama-model-loader.cpp", "common/arg.cpp"):
                corpus += open(os.path.join(ROOT, f), errors="ignore").read()
            ids = post(a.port, "/tokenize", {"content": corpus})["tokens"]
            off = 0
            for n in [int(x) for x in a.pp.split(",") if x]:
                if off + n > len(ids):
                    break
                try:
                    r = completion(a.port, ids[off:off + n], 8)
                    r["name"] = f"pp{n}"
                    reqs.append(r)
                except urllib.error.HTTPError as e:
                    reqs.append({"name": f"pp{n}", "skipped": f"HTTP {e.code}"})
                off += n
                if mon.abort:
                    raise RuntimeError("THERMAL_ABORT " + mon.abort)
    except Exception as e:
        row["status"] = str(e)[:80] if isinstance(e, RuntimeError) else f"ERROR {type(e).__name__}: {str(e)[:60]}"
        if srv.poll() is not None and row["status"].startswith("ERROR"):
            row["status"] = "CRASH " + row["status"]
    finally:
        row["rss_end_mib"] = guard.rss_mib(srv.pid)
        srv.send_signal(signal.SIGINT)
        try:
            srv.wait(timeout=60)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait()
        mon.stop()
        logf.close()

    swap1, avail1 = guard.swap_used_mib()
    row.update(mon.summary())
    row["server_peak_vram_mib"] = round(row["peak_vram_mib"] - vram_before)
    row["swap_delta_mib"] = swap1 - swap0
    gen = [r for r in reqs if r.get("name") in dict(PROMPTS)]
    if gen:
        tgs = [r["tg"] for r in gen]
        row["tg_mean"] = round(sum(tgs) / len(tgs), 2)
        row["tg_warm"] = round(sum(tgs[1:]) / max(1, len(tgs) - 1), 2)
        for r in gen:
            row[f"tg_{r['name']}"] = round(r["tg"], 1)
        dn = sum(r["draft_n"] for r in gen)
        row["accept"] = round(sum(r["draft_acc"] for r in gen) / dn, 3) if dn else ""
        row["crc"] = ",".join(r["crc"][:6] for r in gen)
    for r in reqs:
        if r.get("name", "").startswith("turn"):
            row[f"{r['name']}_prompt_n"] = r["prompt_n"]
            row[f"{r['name']}_prompt_ms"] = round(r["prompt_ms"])
            row[f"{r['name']}_tg"] = round(r["tg"], 1)
        if r.get("name", "").startswith("pp") and "pp" in r:
            row[f"{r['name']}_tps"] = round(r["pp"])
    with open(log_path, errors="ignore") as f:
        log = f.read()
    m = re.findall(r"llama_moe_cache: ubatch <= 8: hits = (\d+), misses = (\d+) \((\d+) on the CPU\), hit rate = ([\d.]+)%", log)
    if m:
        row["moe_hit_rate"] = float(m[-1][3])
    with open(jsonl_path, "w") as f:
        for r in reqs:
            r = {k: v for k, v in r.items() if k != "content"}
            f.write(json.dumps(r) + "\n")
    if a.csv:
        new = not os.path.exists(a.csv)
        old_rows, fields = [], list(row.keys())
        if not new:
            with open(a.csv) as f:
                rd = csv.DictReader(f)
                old_rows = list(rd)
                fields = rd.fieldnames + [k for k in row if k not in rd.fieldnames]
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in old_rows:
                w.writerow(r)
            w.writerow(row)
    s = f"{a.label:34s} {row['status'][:30]:6s} tg={row.get('tg_mean', 0):6.2f} warm={row.get('tg_warm', 0):6.2f} acc={row.get('accept', '')}"
    s += f" vram={row['server_peak_vram_mib']} swapD={row['swap_delta_mib']} gpuC={row['peak_gpu_c']:.0f} cpuC={row['peak_cpu_c']:.0f}/{row['avg_cpu_c']:.0f} hot={row['cpu_hot_s']}s"
    if "moe_hit_rate" in row:
        s += f" hit={row['moe_hit_rate']}%"
    if "majflt_per_tok" in row:
        s += f" majflt/tok={row['majflt_per_tok']}"
    if a.suite == "full":
        s += " turns=" + "/".join(f"{row.get(f'turn{i}_prompt_n', '-')}:{row.get(f'turn{i}_prompt_ms', '-')}ms" for i in (1, 2, 3))
        s += " pp=" + "/".join(str(row.get(f"pp{n}_tps", "-")) for n in a.pp.split(","))
    print(s, flush=True)
    sys.exit(0 if row["status"] == "ok" else 1)


if __name__ == "__main__":
    main()
