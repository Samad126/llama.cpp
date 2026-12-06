#!/usr/bin/env python3
"""Build an MTP-only draft GGUF with a trimmed draft vocabulary (d2t) from a model that has an MTP (NextN) block.

usage:
  make-mtp-d2t.py count  <model.gguf> <out_counts.tsv> <text files...>      count token ids (runs llama-tokenize)
  make-mtp-d2t.py build  <model.gguf> <counts.tsv> <K> <out.gguf>           write the MTP-only GGUF
  make-mtp-d2t.py cover  <model.gguf> <counts.tsv> <K> <text files...>      share of the tokens of the texts in the top-K set

The output holds the MTP block, token_embd, output_norm (if any), a trimmed output.weight with the rows of the K
selected tokens (from token_embd when the embeddings are tied) and d2t (I32, draft row -> target token id).
Run it as the draft model: llama-server -m <model.gguf> -md <out.gguf> --spec-type draft-mtp
The target still verifies every token, so the output does not change; only tokens outside the K set cannot be drafted.
Pure Python (no numpy): the KV metadata is copied byte for byte and the tensor data is streamed.
"""
import os, struct, subprocess, sys
from collections import Counter

GGML_TYPE_I32 = 26
# type id -> (block size, bytes per block) for the types that may hold an lm_head
TYPE_SIZE = {0: (1, 4), 1: (1, 2), 30: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
             10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 16: (256, 66), 17: (256, 74),
             18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136), 29: (256, 56)}
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class Gguf:
    def __init__(self, path):
        self.path = path
        f = self.f = open(path, "rb")
        assert f.read(4) == b"GGUF", path
        self.version, n_t, n_kv = struct.unpack("<IQQ", f.read(20))
        self.kv = {}       # key -> value (arrays longer than 64 items are not decoded)
        self.kv_raw = []   # (key, raw bytes of the whole entry)
        for _ in range(n_kv):
            start = f.tell()
            key = self._str()
            (t,) = struct.unpack("<I", f.read(4))
            self.kv[key] = self._val(t)
            end = f.tell()
            f.seek(start)
            self.kv_raw.append((key, f.read(end - start)))
        self.align = self.kv.get("general.alignment", 32)
        self.tensors = {}  # name -> (dims, type, offset relative to data start)
        self.order = []
        for _ in range(n_t):
            name = self._str()
            (nd,) = struct.unpack("<I", f.read(4))
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            typ, off = struct.unpack("<IQ", f.read(12))
            self.tensors[name] = (dims, typ, off)
            self.order.append(name)
        self.data_start = (f.tell() + self.align - 1) // self.align * self.align

    def _str(self):
        (n,) = struct.unpack("<Q", self.f.read(8))
        return self.f.read(n).decode("utf-8", "replace")

    def _val(self, t):
        f = self.f
        if t == 8:
            return self._str()
        if t == 9:
            at, n = struct.unpack("<IQ", f.read(12))
            if at in SCALAR:
                sz = struct.calcsize(SCALAR[at])
                if n > 64:
                    f.seek(sz * n, 1)
                    return None
                return list(struct.unpack(f"<{n}{SCALAR[at][1]}", f.read(sz * n)))
            vals = [self._val(at) for _ in range(n)]
            return vals if n <= 64 else None
        return struct.unpack(SCALAR[t], f.read(struct.calcsize(SCALAR[t])))[0]

    def nbytes(self, name):
        dims, typ, _ = self.tensors[name]
        if typ == GGML_TYPE_I32:
            bs, ts = 1, 4
        else:
            bs, ts = TYPE_SIZE[typ]
        n = 1
        for d in dims:
            n *= d
        return n // bs * ts

    def read(self, name, off=0, size=None):
        _, _, base = self.tensors[name]
        self.f.seek(self.data_start + base + off)
        return self.f.read(self.nbytes(name) if size is None else size)

    def array_u32(self, key):
        """Decode a long scalar array KV entry (e.g. tokenizer.ggml.token_type)."""
        raw = dict(self.kv_raw)[key]
        (klen,) = struct.unpack_from("<Q", raw, 0)
        p = 8 + klen + 4
        at, n = struct.unpack_from("<IQ", raw, p)
        p += 12
        return list(struct.unpack_from(f"<{n}{SCALAR[at][1]}", raw, p))


def tokenize_counts(model, files):
    build = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "bin")
    cnt = Counter()
    for fn in files:
        out = subprocess.run([f"{build}/llama-tokenize", "-m", model, "-f", fn, "--ids", "--log-disable", "--no-bos"],
                             capture_output=True, text=True, env=dict(os.environ, LD_LIBRARY_PATH=build))
        if out.returncode != 0:
            sys.exit(f"llama-tokenize failed on {fn}: {out.stderr[-300:]}")
        line = out.stdout.strip().splitlines()[-1]
        ids = [int(x) for x in line.strip("[]").split(",") if x.strip()]
        cnt.update(ids)
        print(f"  {fn}: {len(ids)} tokens", file=sys.stderr)
    return cnt


def select(g, counts, k):
    """Control/user-defined tokens first, then the most frequent ones, up to k ids, sorted."""
    n_vocab = g.tensors["token_embd.weight"][0][1]
    keep = set()
    try:
        types = g.array_u32("tokenizer.ggml.token_type")
        keep = {i for i, t in enumerate(types) if t in (3, 4)}  # control, user-defined
    except KeyError:
        pass
    for tid, _ in counts.most_common():
        if len(keep) >= k:
            break
        if tid < n_vocab:
            keep.add(tid)
    return sorted(keep)[:max(k, len(keep))]


def read_counts(path):
    c = Counter()
    for line in open(path):
        tid, n = line.split()
        c[int(tid)] = int(n)
    return c


def build(model, counts, k, out):
    if os.path.abspath(out) == os.path.abspath(model):
        sys.exit("the output must be a new file")
    g = Gguf(model)
    arch = g.kv["general.architecture"]
    n_all = g.kv[f"{arch}.block_count"]
    n_nextn = g.kv.get(f"{arch}.nextn_predict_layers", 0)
    assert n_nextn == 1, f"expected one NextN layer, found {n_nextn}"
    il = n_all - 1
    mtp = [n for n in g.order if n.startswith(f"blk.{il}.")]
    assert any("nextn" in n for n in mtp), f"blk.{il} has no nextn tensors"
    head_src = "output.weight" if "output.weight" in g.tensors else "token_embd.weight"
    ids = select(g, counts, k)
    dims, typ, _ = g.tensors[head_src]
    n_embd, n_vocab = dims[0], dims[1]
    row = g.nbytes(head_src) // n_vocab
    print(f"arch={arch} mtp layer={il} ({len(mtp)} tensors) head={head_src} type={typ} n_embd={n_embd} vocab {n_vocab} -> {len(ids)}")

    names = ["token_embd.weight"] + (["output_norm.weight"] if "output_norm.weight" in g.tensors else []) + mtp
    plan = [(n, g.tensors[n][0], g.tensors[n][1], g.nbytes(n), ("copy", n)) for n in names]
    plan.append(("output.weight", [n_embd, len(ids)], typ, row * len(ids), ("rows", head_src)))
    plan.append(("d2t", [len(ids)], GGML_TYPE_I32, 4 * len(ids), ("d2t", None)))

    align = g.align
    # the MTP block does not use the per-layer embeddings, and a file without their table must not declare them
    drop = ("split.", f"{arch}.ple.", f"{arch}.embedding_length_per_layer_input")
    kv = [(key, raw) for key, raw in g.kv_raw if not key.startswith(drop)]

    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    tmp = out + ".tmp"
    with open(tmp, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(plan), len(kv)))
        for _, raw in kv:
            f.write(raw)
        off = 0
        offs = []
        for name, dims, typ, nb, _ in plan:
            offs.append(off)
            f.write(s(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", typ, off))
            off += (nb + align - 1) // align * align
        f.write(b"\0" * ((-f.tell()) % align))
        for (name, dims, typ, nb, (kind, src)), o in zip(plan, offs):
            start = f.tell()
            if kind == "copy":
                done = 0
                while done < nb:
                    chunk = g.read(src, done, min(64 << 20, nb - done))
                    f.write(chunk)
                    done += len(chunk)
            elif kind == "rows":
                for tid in ids:
                    f.write(g.read(src, tid * row, row))
            else:
                f.write(struct.pack(f"<{len(ids)}i", *ids))
            assert f.tell() - start == nb, name
            f.write(b"\0" * ((-f.tell()) % align))
    os.replace(tmp, out)
    print(f"wrote {out} ({os.path.getsize(out) / 2**20:.1f} MiB)")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "count":
        model, out, files = sys.argv[2], sys.argv[3], sys.argv[4:]
        c = tokenize_counts(model, files)
        with open(out, "w") as f:
            for tid, n in c.most_common():
                f.write(f"{tid}\t{n}\n")
        print(f"{len(c)} distinct tokens, {sum(c.values())} total")
    elif cmd == "build":
        build(sys.argv[2], read_counts(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    elif cmd == "cover":
        g = Gguf(sys.argv[2])
        ids = set(select(g, read_counts(sys.argv[3]), int(sys.argv[4])))
        c = tokenize_counts(sys.argv[2], sys.argv[5:])
        tot = sum(c.values())
        print(f"K={len(ids)} coverage {sum(n for t, n in c.items() if t in ids) / tot:.4%} of {tot} tokens")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
