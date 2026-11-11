#!/usr/bin/env python3
"""Offline simulator for the MoE expert cache, driven by a LLAMA_MOE_CACHE_TRACE file.
usage: moe_cache_sim.py <trace.mct> <cache_MiB>
Counts hit rate of generation-sized lookups (<= 8*n_expert_used ids) for LRU, LFU-with-decay and the Belady oracle (upper bound)."""
import struct, sys, collections, heapq
f = open(sys.argv[1], "rb").read(); cache_mib = float(sys.argv[2]); o = 0
def u32():
    global o; v = struct.unpack_from("<I", f, o)[0]; o += 4; return v
def u64():
    global o; v = struct.unpack_from("<Q", f, o)[0]; o += 8; return v
def f64():
    global o; v = struct.unpack_from("<d", f, o)[0]; o += 8; return v
assert f[:4] == b"MCT1"; o = 4
n_layer, n_used, n_group = u32(), u32(), u32()
expert_bytes = 0; n_expert = 0
for _ in range(n_group):
    u32(); n_expert = u32(); nl = u32(); [u32() for _ in range(nl)]; f64(); f64(); u64(); u64(); u64()
    nt = u32(); expert_bytes = sum(u64() for _ in range(nt))
slots = int(cache_mib * 1048576 // expert_bytes)
print(f"layers={n_layer} experts/layer={n_expert} used/token={n_used} expert={expert_bytes/1048576:.2f} MiB slots={slots} ({slots/(n_layer*n_expert):.1%} of all experts)")
seq = []  # per generation lookup: list of (layer, expert)
while o < len(f):
    il = struct.unpack_from("<i", f, o)[0]; used = struct.unpack_from("<i", f, o + 4)[0]; n = struct.unpack_from("<i", f, o + 8)[0]; o += 12
    ids = struct.unpack_from(f"<{n}i", f, o); o += 4 * n
    if n <= 8 * n_used: seq.append([(il, e) for e in sorted(set(ids))])
acc = sum(len(s) for s in seq); print(f"generation lookups={len(seq)} expert accesses={acc}")
def run(policy):
    hits = 0; tick = 0; cache = {}; freq = collections.Counter()
    for s in seq:
        for k in s:
            tick += 1
            if policy == "lfu": freq[k] = freq[k] * 0.9995 + 1
            if k in cache: hits += 1; cache[k] = tick; continue
            if len(cache) >= slots:
                if policy == "lru": victim = min(cache, key=cache.get)
                else: victim = min(cache, key=lambda x: freq[x])
                if policy == "lfu" and freq[k] <= freq[victim]: continue   # admission: do not evict a hotter expert
                del cache[victim]
            cache[k] = tick
    return hits / acc
def belady():
    flat = [k for s in seq for k in s]; nxt = {}; nxt_at = [0] * len(flat)
    for i in range(len(flat) - 1, -1, -1): nxt_at[i] = nxt.get(flat[i], 1 << 60); nxt[flat[i]] = i
    cache = {}; heap = []; hits = 0
    for i, k in enumerate(flat):
        if k in cache: hits += 1
        elif len(cache) >= slots:
            while True:
                n, kk = heapq.heappop(heap)
                if kk in cache and cache[kk] == -n: break
            del cache[kk]
        cache[k] = nxt_at[i]; heapq.heappush(heap, (-nxt_at[i], k))
    return hits / len(flat)
def slru(frac):
    # segmented LRU: new entries go to a probation segment, a second hit promotes them to a protected segment (frac of the slots)
    prot_max = int(slots * frac); prob = collections.OrderedDict(); prot = collections.OrderedDict(); hits = 0
    for s in seq:
        for k in s:
            if k in prot: hits += 1; prot.move_to_end(k); continue
            if k in prob:
                hits += 1; del prob[k]; prot[k] = 1
                if len(prot) > prot_max: old, _ = prot.popitem(last=False); prob[old] = 1
                continue
            if len(prob) + len(prot) >= slots:
                (prob if prob else prot).popitem(last=False)
            prob[k] = 1
    return hits / acc
def lruk():
    # LRU-2: evict the entry whose second-most-recent access is oldest (never-twice-accessed entries go first)
    cache = {}; tick = 0; hits = 0; hist = {}
    for s in seq:
        for k in s:
            tick += 1; h = hist.setdefault(k, [-1, -1]); h[0], h[1] = tick, h[0]
            if k in cache: hits += 1; continue
            if len(cache) >= slots: del cache[min(cache, key=lambda x: (hist[x][1], hist[x][0]))]
            cache[k] = 1
    return hits / acc
for p in ("lru", "lfu"): print(f"{p:7s} hit rate {run(p):.1%}")
for fr in (0.5, 0.8): print(f"slru{fr:<4} hit rate {slru(fr):.1%}")
print(f"lru-2   hit rate {lruk():.1%}")
print(f"belady  hit rate {belady():.1%}  (oracle upper bound)")
