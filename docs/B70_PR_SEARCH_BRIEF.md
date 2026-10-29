# PR search brief — Strata DeepSeek-V4.1 engine on Intel Arc Pro B70 (Xe2 / BMG-G31), SYCL port

Paste this into a fresh conversation. Goal: **find existing public work to reuse** (PRs, patches, kernels, samples,
upstream docs) for the six problems below. Do not propose writing anything from scratch unless no public
implementation exists. Do not propose CUDA-only or AMD-only code as the final answer; a CUDA/ROCm PR is only useful
as a *source of an algorithm* to re-express in SYCL.

## 0. What we run, and the numbers we have (so you don't re-derive them)

- Hardware: Intel Arc Pro B70 32 GB (Xe2, BMG-G31, `level_zero:0`), i9-13900K (no AVX-512), 188 GB RAM, oneAPI 2026.2,
  dpct/SYCLomatic 2025.3, driver `26.35.39758.10`, Linux, `xe` driver.
- Engine: Strata 0.1.53 (github `Niko1221/Strata`), the DeepSeek-V4.1 family lives in `src/dsv41/` (derived from
  Project Maya's `maya-ds4`). It has a `sycl/` directory, but that covers **only the Qwen engine** ("DeepSeek V4.1-Flash
  does not run on Intel" in its docs). We ported `src/dsv41` ourselves: 115 CUDA kernels migrated with dpct, built as
  `strata-dsv41`. It runs and answers correctly through the pack's chat template.
- Model pack: IQ2_XXS / IQ2_XS / IQ1_M mixed, 1.94 bpw, 544 G params, 15,360 routed experts (~8.6 MB each),
  132.1 GB of expert weights, 6 experts per token.
- Measured (our port, on the B70):
  - 8K-token prompt prefill: **264–270 tok/s (29.8 s)**; 4K: 201 tok/s; 2K: 156 tok/s. Decode 21–25 tok/s.
  - Upstream's own docs: 244–248 tok/s prefill (8K) on an RTX 4090, 214–229 tok/s on Strix Halo. So we are near their
    numbers; we believe 500+ is reachable on this card.
  - Split of the 8K prompt (measured): **attention ≈ 12 s**, **routed experts ≈ 16 s** (of which ~7.9 s is reading the
    132 GB expert set once per chunk, ~8 s is the compute), **dense GEMM ≈ 0.8 s**.
  - PCIe (measured, pinned): **37.77 GB/s host→device, 51.11 GB/s device→host** (63 GB/s per direction is PCIe 5.0 x16
    theoretical; the `2.5 GT/s x1` in sysfs/lspci is a known lie on this hardware, see intel/compute-runtime#980).
    Pageable host memory: 28.15 GB/s.
  - oneMKL fp16 GEMM at the engine's own call shape (`C[7981×2304] = A[5120×2304]ᵀ · B[7981×5120]`): **94.9 TFLOPS**
    (fp32 readout) / 95.8 (pre-transposed). So the matrix engines are reachable — through oneMKL, not through dpct's
    migrated WMMA.

## 1. Attention is scalar on SYCL (~12 s of the 30 s at 8K)

**Where** `src/dsv41/ds4_kernels.cu` / our `sycl/src/dsv41/ds4_kernels.dp.cpp`:
`sparse_attn_packed_kernel` (scalar FMA + online softmax; FP4-packed KV rows unpacked to BF16 tiles in local memory,
64-row tiles, `d = 512`) and `sparse_attn_wmma_kernel` — the fast one — which sits under `#if defined(STRATA_USE_HIP)`
and uses RDNA3 WMMA intrinsics (`__builtin_amdgcn_wmma_*`). On SYCL only the scalar kernel exists.

**What the model needs**: DeepSeek MLA with a sparse indexer: per query, top-512 selected keys + a 128-token sliding
window; 512-dim latent; KV stored FP4/FP8. `ds4_model.cu` already packs the selected KV rows (`unpack_sel_kernel`,
`sparse_attn_packed_kernel`'s `sel`/`win`/`ckv` arguments).

**Want**: a public SYCL implementation of this shape (MLA sparse attention, prefill) for Xe2, using
`sycl::ext::oneapi::experimental::matrix` (joint_matrix/DPAS) or oneMKL batched GEMM + a softmax kernel, with
reported throughput. Candidates to search: `intel/llvm` joint_matrix samples and docs, `oneapi-src/oneMKL` batched
GEMM examples, IPEX (`intel-extension-for-pytorch`) XPU attention/MLA kernels, vLLM XPU, SGLang XPU, llama.cpp
`ggml/src/ggml-sycl` flash-attn (`ggml_sycl_flash_attn`), intel/intel-xpu-backend-for-triton MLA kernels.
Also: any public SYCL port of DeepSeek V3.x/V4 (MLA + MoE) with prefill numbers on Arc.

**Effort if we must write it**: L. **If something exists to port**: M.

## 2. dpct's joint_matrix (XMX) output is rejected by the Xe2 backend

**Where**: our `sycl/src/dsv41/ds4_gguf.dp.cpp` (dpct-migrated expert kernels), currently compiled out with
`STRATA_DSV41_NO_TC=1`. We added a build option to keep it (`-DSTRATA_SYCL_DSV41_TC=ON`); the binary links, then the
device backend refuses at JIT:

```
error: in function '__builtin_spriv_OpJointMatrixLoadINTEL_PackedA_RowMajor_SG16_16x16_i16_8_generic_v8i8_pi32_i32'
       called by kernel 'typeinfo name for ...': backend compiler failed build.
```

**What dpct emits that does compile** (so the wrapper API is fine, the *combination* is not):
`dpct::experimental::matrix::joint_matrix<dpct::experimental::matrix::a, 16,16,16, sycl::half, row_major>` +
`...<b, 16,16,16, sycl::half, col_major>` + `...<accumulator, 16,16,16, float>`, loaded with
`sycl::ext::oneapi::experimental::matrix::joint_matrix_load(sg, m.get(), ptr, ld)` and multiplied with
`joint_matrix_mad(sg, acc.get(), a.get(), b.get(), acc.get())` (see `ds4_gguf.dp.cpp` around line 1465).
Our own standalone probe of that form still fails to typecheck (`address_space_cast` overloads / `joint_matrix_load`
overloads on icpx 2026.2 with `sycl::half*` from `sycl::malloc_shared`), so we would take a **minimal working example
for this toolchain**.

**Want**: (a) a canonical minimal `joint_matrix` fp16 example that compiles and runs on BMG-G31 with icpx 2026.2
(16x16x16 and, if available, larger tiles / `precision::bfloat16` / int8), (b) documentation of the supported
combinations on Xe2, (c) any PR/issue that maps CUDA `__dp4a`-style packed-int MMA (what dpct emits for IQ2/Q4_K
expert GEMVs) to something the Xe2 backend accepts, (d) confirmation whether the recommended route is instead
"dequantize to fp16 + oneMKL GEMM" (which we measured at 95 TFLOPS).

## 3. 95 % of the routed experts are computed on 24 CPU threads (~18.9 s per 8K chunk)

**Where**: `src/dsv41/ds4_model.cu` — the placement always puts `n_exp - n_vram` experts on the "CPU lane"
(24 AVX2 threads here; `docs/DEEPSEEK41.md`: "as many as fit in graphics memory; the rest are computed on the CPU,
read in place from the model files"). With 32 GB VRAM only 620–2,500 of 15,360 experts get a slot. Measured: forcing
the lane to 1 thread takes the same 8K prompt from 30 s to >8 min, i.e. the lane is ~95 % of the expert phase.

**What we want instead**: stream the experts a chunk needs into a **VRAM ring** and compute them on the GPU with
dequantize + oneMKL FP16 GEMM, overlapping the copy with the compute. The engine already has the machinery
(`flow_pump` + `copy_ahead` + `stream_expert` + `c.ring`, and an env `DS4_RING_DEVICE` we added to put the ring in
VRAM) but the planner still hands the work to the lane. Strata's own docs describe a "staging ring" and, for AMD,
"the arena as USM host in three pieces, every arena copy one direct async DMA" (staged copies 3,544 -> 0).

**Want**: prior art for that overlap in SYCL — llama.cpp's SYCL MoE/MMQ path (how it streams experts),
`ggml-org/llama.cpp#22116` and neighbours, vLLM XPU MoE, and any Strata PR/branch that changes the expert cache,
the arena or the DMA path.

**Budget we measured**: reading 132 GB per chunk at 37.8 GB/s = 3.5 s; the GEMM itself is ~1.1 TFLOP for an 8K chunk
(= 11 ms at 95 TFLOPS). So the target for the expert phase is 3.5–5 s instead of 18.9 s.

## 4. Experts are mmap'd (pageable) so device reads bounce

Pinned host → device measured **37.77 GB/s**, pageable → device **28.15 GB/s** on this machine (1 GiB, median of 5).
The engine runs with `--mmap-experts auto` and the GPU dereferences the mmap'd (pageable) pages through the driver's
staging, and 3.6 GB of host memory shows up as GTT in the process. **Want**: prior art for pinning / `sycl::malloc_host`
loading of mmap'd model weights, or a copy-in path that keeps the DMA overlapped (llama.cpp SYCL, intel/compute-runtime
issues about SVM over pageable memory).

## 5. Chunk-size cliff in the chunked prompt path

- `--prefill-chunk 8192` = 264–270 tok/s (the best we have).
- `--prefill-chunk 16384` **stalls**: GPU pinned at max clocks, host idle, no kernel-log timeout; gdb shows the main
  thread in `forward_chunks`'s poll loop and a driver `ioctl` waiting on a fence. We bounded one wait
  (`DS4_RING_WAIT_MS`, the expert ring slot) which fixed the 4K case, but 16384 still stalls in a different one
  (`stage_ev`/`filled`, the staging copy's last-use waits).
- `--prefill-chunk 1024` is 20–30× **slower** (each chunk re-reads the whole expert set: 8 chunks × 132 GB).

**Want**: how upstream avoids this (the same `flow_pump` exists in CUDA), any PR about the flow's ring depth
(`DS4_RING_MB`), the staging barriers (`c.filled`/`c.stage_ev`) or the layer-major prompt path, and the intended
relationship between `--prefill-chunk`, `g.win`, and `DS4_YOCO` (the encoder/decoder skip: V4.1's first 20 layers take
the whole prompt, the rest only the last `keep = (nl-yl)(win-1)+win` rows).

## 6. The engine's own speed model picks the wrong path for our box (diagnostic, may be an upstream knob we missed)

`--verbose` prints, from a startup probe:

```
prompts through the flow or windows by this PC's speeds: DMA 38.2 GB/s, RAM to staging 21.8 GB/s, the disk not
measured; the CPU lane 43.8 GB/s in RAM, not measured from the disk
```
The lane's 43.8 GB/s was measured on experts that were in RAM; ours are mmap'd from NVMe, where the lane really runs at
~7 GB/s. That is why the planner keeps choosing the lane. **Want**: the upstream way to feed the real rates
(`--expert-profile`/`--profile-readonly`? `DS4_FLOW=1`? `STRATA_DS4_*` env?) so the flow/GPU path is chosen, or a PR
that measures `cpu_cold` (the lane's rate from disk, printed as "not measured" here).

## 7. Constraints for any suggestion

- llma.cpp is **not** an acceptable final path for this project (the owner forbids it); it is fine as *reference code*
  for an algorithm.
- The card is used for other work: only one GPU process at a time, no SIGKILL of a GPU-busy process (it wedges the
  card and needs a reboot).
- Everything we change must be revertible: we work in a git branch (`b70-sycl-dsv41-perf`) and keep upstream files
  untouched (the port's copies shadow them through include order; `sycl/tools/port_dsv41_fixes.py` re-applies the
  hand edits after each dpct run).
