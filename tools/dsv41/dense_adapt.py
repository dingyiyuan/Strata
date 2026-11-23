#!/usr/bin/env python3
"""dense_adapt.py - re-encode a pack's dense matrices whose ggml type the engine's dense path does not load.

`strata-dsv41` loads a dense matrix (attention, shared experts, compressor, indexer, the Engram's wkv, the head) only
when the pack's type is one of BF16 / Q8_0 / Q4_K / Q5_K / Q6_K - see `Model::Impl::mat` in
`sycl/src/dsv41/ds4_model.dp.cpp` (the guard that answers "not an EXL3 matrix in the pack" for anything else).  A GGUF
whose attention is Q2_K / Q3_K (unsloth's plain Q2_K, most 2-bit quants of other tools) therefore packs, reports
`--pack-info` fine and then stops at `layers.0.attn.wq_a: not an EXL3 matrix in the pack`.

This tool re-encodes exactly those tensors to a type the engine takes (Q8_0 by default: the dense matrices are a few
GB, and Q8_0 is what the engine's GEMV reads natively), through ggml's own `dequantize_row_*` and
`ggml_quantize_chunk`, and writes them as the `dense.bin` / `dense.json` override folder that
`pack_gguf.py --dense-override` reads back by name (the same format dense_requant.py writes):

    python3 tools/dsv41/dense_adapt.py --pack PACK --out DIR            # then rebuild the pack with --dense-override DIR
    python3 tools/dsv41/dense_adapt.py --pack PACK --out DIR --dry-run  # only say what would be converted

Or let pack_gguf.py do it in one go: `pack_gguf.py --model DIR --out PACK --adapt-dense ADAPT_DIR`.

Which tensors: the ones `mat()` loads (`see MAT_NAMES`), 2-D, whose type is not in WHITELIST.  Everything else - the
routed experts (their own lane, i-quant / MXFP4), the Engram *table* (`engram.embed`, read row by row on the host), the
embedding table (the host path decodes any ggml type), the norms / gates / biases (F32) - is left alone.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import multiprocessing as mp
import os
import pathlib
import re
import sys
import time

import numpy as np

# The types Model::Impl::mat -> mat_bf16 / mat_gg take as they are (ds4_model.dp.cpp, the mat() guard).
WHITELIST = ("BF16", "Q8_0", "Q4_K", "Q5_K", "Q6_K")
# The target types this tool can write, and ggml's (type id, values a block, bytes a block) for each.
TARGETS = {"Q8_0": (8, 32, 34), "Q6_K": (14, 256, 210), "Q5_K": (13, 256, 176), "Q4_K": (12, 256, 144),
           "F32": (0, 1, 4)}   # (F32 is written as its own bytes: no quantizer to run)
# The tensors the engine's dense path loads through mat() (pack names, after pack_gguf.py's rename).
MAT_NAMES = re.compile(
    r"(?x)^(?:"
    r"layers\.\d+\.attn\.(?:wq_a|wq_b|wkv|wo_b|compressor\.wkv|compressor\.wgate|indexer\.wq_b|indexer\.wk)\.weight"
    r"|layers\.\d+\.attn\.wo_a\.slice\.\d+\.weight"
    r"|layers\.\d+\.ffn\.shared_experts\.w[123]\.weight"
    r"|layers\.\d+\.engram\.wkv\.weight"
    r"|mtp\.\d+\.(?:attn\.(?:wq_a|wq_b|wkv|wo_b)|ffn\.shared_experts\.w[123]|main_proj)\.weight"
    r"|head\.weight"
    r")$")

_lib = None
TT = {"src": {}}


def _init(libpath):
    global _lib
    try:
        os.nice(10)
    except OSError:
        pass
    _lib = ctypes.CDLL(libpath)
    _lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    _lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                                         ctypes.c_int64, ctypes.c_void_p]
    TT.setdefault("src", {})


def symbol(t: str):
    """libggml's dequantize_row_* name for a pack type (Q2_K -> dequantize_row_q2_K, Q8_0 -> ..._q8_0)."""
    low = t.lower()
    for cand in ("dequantize_row_" + low.replace("_k", "_K"), "dequantize_row_" + low,
                 "dequantize_row_" + t.replace("Q", "q")):
        if hasattr(_lib, cand):
            return cand
    return None


def dequantizer(t: str):
    """libggml's dequantize_row_* for a pack type name, or None (a type ggml cannot decode)."""
    fn = TT["src"].get(t)
    if fn is not None:
        return fn or None
    cand = symbol(t)
    if cand is None:
        TT["src"][t] = False
        return None
    f = getattr(_lib, cand)
    f.restype = None
    f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    TT["src"][t] = f
    return f


def plan(tensors):
    """The tensors to re-encode: [(name, type, file, off, bytes, shape)] out of a pack's tensor list."""
    out = []
    for t in tensors:
        name, typ, fi, off, nb, shape = t
        if typ in WHITELIST or len(shape) != 2:
            continue
        if _lib is not None and dequantizer(typ) is None:
            continue
        if not MAT_NAMES.match(name):
            continue
        out.append(t)
    return out


# The tensors the engine reads through f32() / f16raw() (they take F32 / F16 / BF16 / Q8_0): the hyper-connection
# weights, the router and its biases, the norms, the sinks, the indexer's projection, the Engram gate.  Anything else
# on the dense side that is quantized in another type is not read by any path, so the tool leaves it alone.
FLOAT_OK = ("F32", "F16", "BF16", "Q8_0")
SKIP_NAMES = re.compile(r"(?:\.ffn\.experts\.|\.engram\.embed\.|^embed\.weight$)")

_KNOWN_TYPES = ()   # filled by set_known_types()


def plan_float(tensors):
    """The float-side tensors in a type f32()/f16raw() do not take: [(name, type, file, off, bytes, shape)]."""
    out = []
    for t in tensors:
        name, typ, fi, off, nb, shape = t
        if typ in FLOAT_OK or typ in WHITELIST or SKIP_NAMES.search(name):
            continue
        if MAT_NAMES.match(name):
            continue
        if _lib is not None and dequantizer(typ) is None:
            continue
        out.append(t)
    return out


def set_known_types(types):
    """The source types libggml can decode (the pack's type names, e.g. Q2_K / Q3_K / MXFP4)."""
    global _KNOWN_TYPES
    _KNOWN_TYPES = tuple(sorted(types))


def _job(j):
    name, path, off, nbytes, rows, cols, tid, per, bpb, out_path, out_off, src, dst_type = j
    raw = np.empty(nbytes, dtype=np.uint8)
    fd = os.open(path, os.O_RDONLY)
    try:
        got = os.preadv(fd, [raw], off)
    finally:
        os.close(fd)
    if got != nbytes:
        raise RuntimeError("%s: read %d of %d bytes" % (name, got, nbytes))
    x = np.empty(rows * cols, dtype=np.float32)
    dequantizer(src)(raw.ctypes.data, x.ctypes.data, rows * cols)
    if tid == 0:                                  # F32: the values as they are
        out = x.view(np.uint8).reshape(-1)
    else:
        out = np.empty(rows * (cols // per * bpb), dtype=np.uint8)
        got = _lib.ggml_quantize_chunk(tid, x.ctypes.data, out.ctypes.data, 0, rows, cols, None)
        if got != out.size:
            raise RuntimeError("%s: ggml_quantize_chunk wrote %d of %d bytes" % (name, got, out.size))
    fd = os.open(out_path, os.O_WRONLY)
    try:
        os.pwrite(fd, out.tobytes(), out_off)
    finally:
        os.close(fd)
    # the round trip's error on the whole tensor: what the re-encode costs (Q8_0: a few 0.1% of |x|)
    cand = symbol(dst_type)
    if cand is not None:
        dfn = getattr(_lib, cand)
        dfn.restype = None
        dfn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        back = np.empty(rows * cols, dtype=np.float32)
        dfn(out.ctypes.data, back.ctypes.data, rows * cols)
        err = float(np.abs(back - x).mean() / max(1e-9, float(np.abs(x).mean())))
    else:
        err = float("nan")
    return name, out.size, err


def convert(sel, files, model_dir, out, to="Q8_0", lib=None, jobs=8, log=print, to_float="F32"):
    """Write `out`/dense.bin + dense.json for the tensors `sel` (the list plan() returns).  Returns the json dict."""
    set_known_types({t[1] for t in sel})
    lib = lib or DEFAULT_LIB
    if not sel:
        log("dense_adapt: nothing to convert (every dense matrix is already %s)" % "/".join(WHITELIST))
        return {}
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    bin_path = out / "dense.bin"
    work, idx, off = [], {}, 0
    per_type = {}
    for name, typ, fi, o, nb, shape in sel:
        rows, cols = shape
        tgt = to if MAT_NAMES.match(name) else to_float
        tid, per, bpb = TARGETS[tgt]
        if cols % per:
            raise SystemExit("%s: rows of %d values are not whole %s blocks" % (name, cols, tgt))
        qrb = cols // per * bpb
        work.append((name, str(pathlib.Path(model_dir) / files[fi]), o, nb, rows, cols, tid, per, bpb, str(bin_path),
                     off, typ, tgt))
        idx[name] = [tgt, "dense.bin", off, rows * qrb, shape]
        key = (typ, tgt)
        a = per_type.setdefault(key, [0, 0, 0])
        a[0] += 1
        a[1] += nb
        a[2] += rows * qrb
        off += (rows * qrb + 4095) // 4096 * 4096
    with bin_path.open("wb") as f:
        f.truncate(off)
    t0 = time.time()
    kinds = {}
    for w in work:
        kinds[w[0]] = (w[11], w[12], w[3])
    log("dense_adapt: %d tensors -> %s (dense matrices) / %s (float side), %.2f GB in, %.2f GB out, %s"
        % (len(sel), to, to_float, sum(t[4] for t in sel) / 1e9, off / 1e9, out))
    shown = 0
    errs = []
    with mp.get_context("fork").Pool(max(1, jobs), initializer=_init, initargs=(lib,)) as pool:
        for i, (name, nb2, err) in enumerate(pool.imap_unordered(_job, work)):
            errs.append(err)
            if shown < 200:
                frm, tgt, nbin = kinds[name]
                log("  %-46s %s -> %-5s %7.2f -> %7.2f MB" % (name, frm, tgt, nbin / 1e6, nb2 / 1e6))
                shown += 1
            if i % 100 == 0 and i:
                log("  ... %d/%d, %.0f s" % (i, len(work), time.time() - t0))
    (out / "dense.json").write_text(json.dumps(idx))
    for (frm, too), (n, bi, bo) in sorted(per_type.items()):
        log("dense_adapt: %4d tensors %-7s -> %-5s %8.2f -> %8.2f GB" % (n, frm, too, bi / 1e9, bo / 1e9))
    if errs:
        ok = [e for e in errs if e == e]
        if ok:
            log("dense_adapt: round-trip error %.3f%% mean, %.3f%% worst (of mean |x|), %.0f s"
                % (100 * float(np.mean(ok)), 100 * float(np.max(ok)), time.time() - t0))
    log("dense_adapt: wrote %s" % (out / "dense.bin"))
    return idx


DEFAULT_LIB = "/data/llama-main/build-icpx/bin/libggml-base.so"


def read_pack(pack):
    files, tensors = {}, []
    pack = pathlib.Path(pack)
    for line in (pack / "tensors.txt").read_text(encoding="utf-8").splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "file":
            files[int(p[1])] = p[2]
        elif p[0] == "t":
            tensors.append((p[1], p[2], int(p[3]), int(p[4]), int(p[5]), [int(x) for x in p[6:]]))
    cfg = {}
    for line in (pack / "ds4.txt").read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) >= 2:
            cfg[p[0]] = " ".join(p[1:])
    return files, tensors, cfg["model_dir"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True, help="the dense-override folder to write (dense.bin + dense.json)")
    ap.add_argument("--to", default="Q8_0", choices=["Q8_0", "Q6_K", "Q5_K", "Q4_K"],
                    help="the type the dense matrices (mat()) become")
    ap.add_argument("--to-float", default="F32", choices=["F32", "Q8_0"],
                    help="the type the float-side tensors (f32()/f16raw(): hc_*, the router, norms, sinks) become")
    ap.add_argument("--lib", default=DEFAULT_LIB, help="libggml-base.so (the ggml reference codecs)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="only say what would be converted")
    a = ap.parse_args()
    _init(a.lib)
    files, tensors, model_dir = read_pack(a.pack)
    sel = plan(tensors) + plan_float(tensors)
    if not sel:
        print("dense_adapt: no dense matrix in a type outside %s" % "/".join(WHITELIST))
        return 0
    if a.dry_run:
        by = {}
        for t in sel:
            tgt = a.to if MAT_NAMES.match(t[0]) else a.to_float
            k = (t[1], tgt)
            by.setdefault(k, [0, 0])
            by[k][0] += 1
            by[k][1] += t[4]
        for (typ, tgt), (n, b) in sorted(by.items()):
            print("  %-8s %4d tensors %8.3f GB -> %s" % (typ, n, b / 1e9, tgt))
        print("dense_adapt: %d tensors, %.2f GB would become %s" % (len(sel), sum(t[4] for t in sel) / 1e9, a.to))
        return 0
    conv = convert(sel, files, model_dir, a.out, a.to, a.lib, a.jobs, to_float=a.to_float)
    print("dense_adapt: %d tensors -> %s; now: pack_gguf.py --model %s --out <pack> --dense-override %s"
          % (len(conv), a.out, model_dir, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
