#!/usr/bin/env python3
"""Thermal/AC guard and GPU/CPU monitor shared by the bench scripts.

Monitor streams nvidia-smi samples (every 200 ms) and the CPU package temperature, keeps peaks and sets .abort when:
- the GPU reaches GPU_MAX_C, or
- the CPU package stays at CPU_HARD_C (TjMax) for CPU_HARD_S seconds, or at CPU_SUSTAIN_C or more for CPU_SUSTAIN_S seconds.
Short CPU turbo spikes to the high 90s are normal for this CPU (TjMax 100 C, it throttles itself there),
so only sustained heat aborts. All limits can be lowered with GUARD_* environment variables.
"""
import glob, os, subprocess, threading, time

GPU_MAX_C = float(os.environ.get("GUARD_GPU_MAX_C", 87))
CPU_HARD_C = float(os.environ.get("GUARD_CPU_HARD_C", 100))
CPU_HARD_S = float(os.environ.get("GUARD_CPU_HARD_S", 2))
CPU_SUSTAIN_C = float(os.environ.get("GUARD_CPU_SUSTAIN_C", 97))
CPU_SUSTAIN_S = float(os.environ.get("GUARD_CPU_SUSTAIN_S", 10))

_pkg_zone = None


def cpu_pkg_temp():
    global _pkg_zone
    if _pkg_zone is None:
        for z in glob.glob("/sys/class/thermal/thermal_zone*"):
            try:
                if open(f"{z}/type").read().strip() == "x86_pkg_temp":
                    _pkg_zone = f"{z}/temp"
            except OSError:
                pass
    try:
        return int(open(_pkg_zone).read()) / 1000.0
    except (OSError, TypeError):
        return -1.0


def gpu_sample():
    q = "memory.used,temperature.gpu,power.draw,clocks.sm,enforced.power.limit"
    out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().split(",")
    return [float(x) if x.strip() not in ("[N/A]", "N/A", "") else -1.0 for x in out]


def on_ac():
    for p in ("/sys/class/power_supply/ACAD/online", "/sys/class/power_supply/AC/online"):
        if os.path.exists(p):
            return open(p).read().strip() == "1"
    return True


def preflight(max_wait=900, gpu_cool=float(os.environ.get("GUARD_COOL_GPU_C", 58)), cpu_cool=float(os.environ.get("GUARD_COOL_CPU_C", 70))):
    """Refuse to run on battery and wait until GPU/CPU are cool. Returns an error string or None."""
    if not on_ac():
        return "on battery (benchmarks need AC power)"
    t0 = time.time()
    while True:
        g = gpu_sample()[1]
        c = cpu_pkg_temp()
        if g < gpu_cool and c < cpu_cool:
            return None
        if time.time() - t0 > max_wait:
            return f"did not cool down in {max_wait}s (gpu {g} C, cpu {c} C)"
        time.sleep(5)


class Monitor:
    def __init__(self, pid=None, trace_path=None):
        self.pid = pid
        self.peak_vram = 0.0
        self.peak_gpu_c = 0.0
        self.peak_cpu_c = 0.0
        self.peak_power = 0.0
        self.max_limit = 0.0
        self.power_sum = 0.0
        self.cpu_sum = 0.0
        self.n = 0
        self.n_all = 0
        self.cpu_hot_s = 0.0  # time at >= 95 C
        self.abort = None
        self._stop = False
        self._trace = open(trace_path, "w") if trace_path else None
        q = "memory.used,temperature.gpu,power.draw,enforced.power.limit,clocks.sm"
        self._p = subprocess.Popen(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits", "-lms", "200"],
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        t0 = time.time()
        t_last = t0
        hot_since = None
        max_since = None
        for line in self._p.stdout:
            if self._stop:
                break
            try:
                v = [float(x) if x.strip() not in ("[N/A]", "N/A") else -1.0 for x in line.split(",")]
            except ValueError:
                continue
            now = time.time()
            dt = now - t_last
            t_last = now
            c = cpu_pkg_temp()
            self.peak_vram = max(self.peak_vram, v[0])
            self.peak_gpu_c = max(self.peak_gpu_c, v[1])
            self.peak_power = max(self.peak_power, v[2])
            self.max_limit = max(self.max_limit, v[3])
            self.peak_cpu_c = max(self.peak_cpu_c, c)
            self.cpu_sum += c
            self.n_all += 1
            if c >= 95:
                self.cpu_hot_s += dt
            if v[2] > 5:
                self.power_sum += v[2]
                self.n += 1
            if self._trace:
                self._trace.write(f"{now - t0:.1f},{v[0]:.0f},{v[1]:.0f},{v[2]:.1f},{v[4]:.0f},{c:.0f}\n")
            if v[1] >= GPU_MAX_C:
                self.abort = f"GPU {v[1]:.0f} C >= {GPU_MAX_C:.0f} C"
            if c >= CPU_HARD_C:
                max_since = max_since or now
                if now - max_since >= CPU_HARD_S:
                    self.abort = f"CPU package at {CPU_HARD_C:.0f} C for {CPU_HARD_S:.0f} s"
            else:
                max_since = None
            if c >= CPU_SUSTAIN_C:
                hot_since = hot_since or now
                if now - hot_since >= CPU_SUSTAIN_S:
                    self.abort = f"CPU package >= {CPU_SUSTAIN_C:.0f} C for {CPU_SUSTAIN_S:.0f} s"
            else:
                hot_since = None

    def stop(self):
        self._stop = True
        self._p.terminate()
        try:
            self._p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._p.kill()
        if self._trace:
            self._trace.close()

    def summary(self):
        return {"peak_vram_mib": round(self.peak_vram), "peak_gpu_c": self.peak_gpu_c, "peak_cpu_c": self.peak_cpu_c,
                "avg_cpu_c": round(self.cpu_sum / self.n_all, 1) if self.n_all else 0, "cpu_hot_s": round(self.cpu_hot_s, 1),
                "peak_power_w": self.peak_power, "avg_power_w": round(self.power_sum / self.n, 1) if self.n else 0,
                "power_limit_w": self.max_limit}


def swap_used_mib():
    m = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo") if l.split()[0][:-1] in ("SwapTotal", "SwapFree", "MemAvailable")}
    return (m["SwapTotal"] - m["SwapFree"]) // 1024, m["MemAvailable"] // 1024


def majflt(pid):
    """Major page faults of a process (pages read from disk)."""
    try:
        return int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[9])
    except (OSError, IndexError, ValueError):
        return 0


def rss_mib(pid):
    try:
        for l in open(f"/proc/{pid}/status"):
            if l.startswith("VmRSS"):
                return int(l.split()[1]) // 1024
    except OSError:
        pass
    return -1


if __name__ == "__main__":
    print("AC:", on_ac(), "cpu C:", cpu_pkg_temp(), "gpu [mem, C, W, MHz, limit]:", gpu_sample(), "swap/avail MiB:", swap_used_mib())
