# DSV41 vision tower on Arc (SYCL): the pack loads and encodes; two forwarding bugs (2026-11-29)

## What works (verified)

- `mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf` (ISTA-DASLab, 972,208,096 B, projector
  `deepseek41v`) packs in cleanly:
  `pack_gguf.py --model <dir> --dense-override <dir> --mmproj <file>` -> "vision tower from
  mmproj-...: 32 blocks, image token 129264", pack-info shows `vision 0.97 GB`, files: 8.
- `--encode-image test.rgb --size 448x448`: **655 ms, exit 0** (B70, the SYCL port encodes
  fine; a second run 60 ms warm).
- Windows-path prompts carrying picture rows **pass end to end** with `DS4_FUSE_FINISH=0`
  (mixed text+span prompt of 209 tokens, span mid-text, --vram-experts 1.5,
  STRATA_DS4_CACHE_ROUTE=0.2,0.3: exit 0).

## Bug 1 (confirmed): finish_pair corrupts picture window rows (DS4_FUSE_FINISH)

`--images` with 16 image tokens + span, FUSE_FINISH on (default):
`[router] layer 0 token 2: gate logits ... non-finite=384 | hidden x: mean|.|=0 non-finite=5120`
-> `router picked expert 2147483647` -> engine exits / UR GT fault. `DS4_FUSE_FINISH=0`
makes the same case pass. The fusion (commit 878055f0, "the q and kv finishes share one
launch") mis-writes a window whose rows are picture rows (d.ext window rows vs d.qr/d.kvr).
Repro: 448x448 DSI1 picture, ids = 129264 x 16.

## Bug 2 (confirmed): the chunked/flow path hangs on layer 1 with picture rows

Same prompt (209 tokens, span mid-text) but `--prefill-chunk 65536` (>= PICK_MIN default 96,
so the flow path):
`[prompt] 120 s without a layer boundary: 0 (a chunk through the layers, chunk 0, layer 1)`
-> `device worker(s) made no progress for 180000 ms`. The device stalls at layer 1 of chunk 0
and never recovers. Repro: DSI1 672x462 picture at start=10, ids = 1000 x10 + 129264 x189 +
2000 x10, `--prefill-chunk 65536 --vision on --images ... --n 64`.

## Serving impact and current setting

Through the server the same faults showed as: UR_RESULT_ERROR_DEVICE_LOST at
ds4_model.dp.cpp:13520 (carrots), 304 s silences ended by the server (corn), a 1536 B device
alloc storm from cache_route_refresh, and one GT fault ENOENT. Production keeps
`--vision off` + `DS4_FUSE_FINISH=0` until both are fixed; the pack (with the tower) is ready
and needs only `--vision on` once the forward works.

## Fixes wanted

1. finish_pair: skip the fused path (or split the pair) when any window row is a picture row
   (the engine already computes wp.vl / VlBits bitmaps before the launch).
2. flow path: layer 1 stall with picture rows - diff the chunk loop's picture-row handling
   (emb_row copies at ds4_model.dp.cpp:11643/11926) against the step path (13203) that works.
