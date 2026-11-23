#!/usr/bin/env python3
"""requant_mxfp4_iq4nl.py - requantize a pack's MXFP4 experts to IQ4_NL into a dense.bin / dense.json override.

Why: `strata-dsv41` refuses a layer whose routed experts mix types (`ds4_model` "MXFP4 does not mix with the others"):
an unsloth UD-Q2_K_XL GGUF keeps some layers' `ffn_down_exps` in MXFP4 and their gate/up in an i-quant, so the pack
loads `--pack-info` and then stops at the first such layer.  MXFP4 (4.5 bpw) -> IQ4_NL (4.5 bpw) keeps the bit rate (and
IQ4_NL is one of the i-quants the device kernels take) at +6% bytes for the converted tensors only; the rest of the model
is read in place, nothing big is copied.

    python3 tools/dsv41/requant_mxfp4_iq4nl.py --pack PACK --out DIR --layers 0-1,15-19
    python3 tools/dsv41/pack_gguf.py --model GGUF_DIR --out PACK2 --dense-override DIR

Decoding and encoding both go through ggml's own code (libggml-base: dequantize_row_mxfp4, ggml_quantize_chunk), so the
bytes are the reference types and not a private approximation.  DIR/dense.bin holds the tensors 4096-aligned,
DIR/dense.json {pack tensor name: [type, "dense.bin", offset, bytes, shape]} - the layout dense_requant.py writes, which
`pack_gguf.py --dense-override` reads back by name.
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

MXFP4_BLOCK_VALUES, MXFP4_BLOCK_BYTES = 32, 17
IQ4NL_BLOCK_VALUES, IQ4NL_BLOCK_BYTES = 32, 18
GGML_TYPE_IQ4_NL = 20

_lib = None


def _init(libpath, src_fds):
    global _lib
    try:
        os.nice(10)
    except OSError:
        pass
    _lib = ctypes.CDLL(libpath)
    _lib.dequantize_row_mxfp4.restype = None
    _lib.dequantize_row_mxfp4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    _lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    _lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                                         ctypes.c_int64, ctypes.c_void_p]
    # the sources stay open across jobs: a fresh open per tensor took as long as the conversion
    _init.paths = {p: os.open(p, os.O_RDONLY) for p in src_fds}


def _read(path, off, n):
    buf = np.empty(n, dtype=np.uint8)
    fd = _init.paths[path]
    got = os.preadv(fd, [buf], off)
    if got != n:
        raise RuntimeError("%s: read %d of %d bytes at %d" % (path, got, n, off))
    return buf


def _job(j):
    name, path, off, nbytes, rows, cols, out_path, out_off = j
    raw = _read(path, off, nbytes)
    x = np.empty(rows * cols, dtype=np.float32)
    _lib.dequantize_row_mxfp4(raw.ctypes.data, x.ctypes.data, rows * cols)
    qrb = cols // IQ4NL_BLOCK_VALUES * IQ4NL_BLOCK_BYTES
    dst = np.empty(rows * qrb, dtype=np.uint8)
    got = _lib.ggml_quantize_chunk(GGML_TYPE_IQ4_NL, x.ctypes.data, dst.ctypes.data, 0, rows, cols, None)
    if got != rows * qrb:
        raise RuntimeError("%s: ggml_quantize_chunk wrote %d of %d bytes" % (name, got, rows * qrb))
    fd = os.open(out_path, os.O_WRONLY)
    try:
        os.pwrite(fd, dst.tobytes(), out_off)
    finally:
        os.close(fd)
    return name, rows * qrb


def layers_of(spec):
    out = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True, help="the pack whose tensors.txt names the tensors")
    ap.add_argument("--out", required=True, help="the override folder (dense.bin + dense.json)")
    ap.add_argument("--layers", required=True, help="layer numbers, e.g. 0-1,15-19")
    ap.add_argument("--role", default="down", choices=["gate", "up", "down"], help="which expert matrix to convert")
    ap.add_argument("--from-type", default="MXFP4", help="only tensors of this pack type (default MXFP4)")
    ap.add_argument("--lib", default="/data/llama-main/build-icpx/bin/libggml-base.so")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    role = {"gate": "w1", "up": "w3", "down": "w2"}[a.role]
    pack = pathlib.Path(a.pack).expanduser().resolve()
    cfg = {}
    for line in (pack / "ds4.txt").read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) >= 2:
            cfg[p[0]] = " ".join(p[1:])
    model_dir = pathlib.Path(cfg["model_dir"]).resolve()
    files, tensors = {}, []
    for line in (pack / "tensors.txt").read_text(encoding="utf-8").splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "file":
            files[int(p[1])] = p[2]
        elif p[0] == "t":
            tensors.append((p[1], p[2], int(p[3]), int(p[4]), int(p[5]), [int(x) for x in p[6:]]))
    want = layers_of(a.layers)
    pat = re.compile(r"^layers\.(\d+)\.ffn\.experts\.\d+\.%s\.weight$" % role)
    sel = [t for t in tensors
           if t[1] == a.from_type and (m := pat.match(t[0])) and int(m.group(1)) in want]
    if not sel:
        raise SystemExit("%s: no %s %s tensors of layers %s" % (pack, a.from_type, a.role, a.layers))
    out = pathlib.Path(a.out).expanduser().resolve()
    if a.dry_run:
        n = sum(t[5][0] * (t[5][1] // IQ4NL_BLOCK_VALUES * IQ4NL_BLOCK_BYTES) for t in sel)
        print("%d tensors, %.2f GB in, %.2f GB out -> %s" % (len(sel), sum(t[4] for t in sel) / 1e9, n / 1e9, out))
        return 0
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / "dense.bin"
    jobs, idx, off = [], {}, 0
    for name, dt, fi, o, nb, shape in sel:
        rows, cols = shape
        if cols % IQ4NL_BLOCK_VALUES:
            raise SystemExit("%s: rows of %d values are not whole IQ4_NL blocks" % (name, cols))
        qrb = cols // IQ4NL_BLOCK_VALUES * IQ4NL_BLOCK_BYTES
        jobs.append((name, str(model_dir / files[fi]), o, nb, rows, cols, str(out_path), off))
        idx[name] = ["IQ4_NL", "dense.bin", off, rows * qrb, shape]
        off += (rows * qrb + 4095) // 4096 * 4096
    with out_path.open("wb") as f:
        f.truncate(off)
    t0 = time.time()
    with mp.get_context("fork").Pool(a.jobs, initializer=_init,
                                     initargs=(a.lib, sorted({j[1] for j in jobs}))) as pool:
        for i, (_name, _n) in enumerate(pool.imap_unordered(_job, jobs)):
            if i % 200 == 0:
                print("%d/%d %.0f s" % (i, len(jobs), time.time() - t0), flush=True)
    (out / "dense.json").write_text(json.dumps(idx))
    print("%s: %d MXFP4 %s tensors -> IQ4_NL, %.2f GB -> %.2f GB, %.0f s"
          % (out, len(sel), a.role, sum(t[4] for t in sel) / 1e9, off / 1e9, time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
