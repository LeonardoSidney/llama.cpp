## Fork Performance Optimizations

This fork optimizes Vulkan on AMD RDNA3, speculative decoding and model loading.

**Qwen4-35B-A3B UD-Q6_K_XL on RX 7900 XTX** is the current Qwen4 benchmark preset. With a 409600-token window, 11264 MiB of MoE cache and MTP, [Phase 11](#qwen4-benchmarks---phase-11) measured **1469.14 t/s prefill** and **74.91 t/s generation** on a 32571-token prompt.

**Vulkan MoE cache lookup within the graph** ([Phase 15](#qwen4-benchmarks---phase-15)) needs `load-mode = none`. With the Q6 preset, MTP and a 16450-token prompt, generation went from 70.94 to **96.18 t/s (+35.6%)** with identical output.

**Using MTP on Vulkan?** Keep the default replay settings for the two-token preset. If your verification batches often switch between sizes, see [when to enable graph variants](#vulkan-graph-variants-with-mtp).

**Qwen4-35B-A3B UD-Q5_K_XL on RX 7900 XTX**. With MTP, a 32571-token prompt and 8192 MiB of MoE cache, parallel uploads increased prefill from 1369.62 to **1500.51 t/s (+9.6%)** and generation from 63.76 to **66.60 t/s (+4.5%)**. See the [Phase 5 results](#qwen4-benchmarks---phase-5) and earlier benchmarks for the [indexer](#qwen4-benchmarks---phase-3) and [batched uploads](#qwen4-benchmarks---phase-4).

### Test setup
- **GPU**: PowerColor Hellhound RX 7900 XTX at stock settings, core clock locked at 1980 MHz (the card's stock clock). RADV (Mesa 26.3.1), Linux 7.3.
- **Build**: `cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_HIP=ON -DGPU_TARGETS=gfx1100 -DGGML_LTO=ON -DGGML_HIP_GRAPHS=ON`, then `cmake --build build --parallel $(nproc)`. The before and after builds of each comparison use the same configuration.
- **Model**: Qwen3.8 27B UD-Q4_K_XL unless an entry names another model.
- **`llama-bench`** (used for the `pp` / `tg` numbers):

  ```sh
  llama-bench -m Qwen3.8-27B-UD-Q4_K_XL.gguf -dev Vulkan0 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -ub 512 -r 5 -p 512 -n 0 -d 32768
  ```

  `ppN` is `-p N -n 0`, `tgN` is `-p 0 -n N`, `@ dD` is `-d D`, and the KV type named in an entry goes into `-ctk` / `-ctv`. Run each test in its own invocation: combining `-p` and `-n` at large depths re-creates the context near the VRAM limit and gives wrong `tg` numbers. Before and after runs are interleaved.
- **`llama-server`** with MTP speculative decoding, the Qwen3.8 test setup (~99 t/s on coding prompts):

  ```sh
  llama-server -m Qwen3.8-27B-UD-Q4_K_XL.gguf -dev Vulkan0 -ngl all -fa on -np 1 -c 163840 -ctk q8_0 -ctv q8_0 \
    --spec-type draft-mtp -devd Vulkan0 -ngld all -ctkd q5_1 -ctvd q5_1 \
    --spec-draft-n-max 4 --spec-draft-p-min 0.4 --spec-draft-sampling probabilistic --spec-draft-vocab 98304
  ```

  The `--spec-draft-vocab` numbers below were measured with `--spec-draft-n-max 3`.

### Runtime settings

Set these variables in the shell that starts `llama-server`. Restart the server after changing them. No rebuild is needed.

| Environment variable | Default | When to set it |
| --- | --- | --- |
| `LLAMA_ARG_SPEC_DRAFT_VOCAB` | `0` (full vocabulary) | Set to `98304` to limit the MTP draft vocabulary. This is equivalent to `--spec-draft-vocab 98304` or `spec-draft-vocab = 98304` in the model preset. Use only one of these settings. |
| `GGML_VK_DISABLE_FA_DECODE_VEC` | Unset (automatic kernel selection) | Set to `1` to benchmark without the RDNA3 split-KV decode kernel. Any value, including `0`, disables it. Run `unset GGML_VK_DISABLE_FA_DECODE_VEC` to restore automatic selection. |
| `GGML_VK_INDEXER_TOPK` | Enabled on compatible RDNA3 devices | Set to `0` to run the range-masked indexer and Top-K separately. This switch is independent of the adaptive MoE cache. |
| `GGML_VK_Q6_K_MOE` | Enabled on compatible RDNA3 devices | Set to `0` to use the generic Q6_K expert matrix-vector shader. |
| `GGML_VK_GRAPH_VARIANTS` | Disabled on all GPUs | Only `1` enables up to eight Vulkan command buffer captures per first node for [recurring MTP batch shapes](#vulkan-graph-variants-with-mtp). All other values keep one capture per first node. The backend limit stays at 256 graphs. |
| `GGML_VK_TOP_K_ROWS_FUSION` | Enabled on compatible RDNA3 devices | Set to `0` to build the Top-K Rows index list and F16 attention mask separately. |
| `LLAMA_MOE_CACHE_VK_STAGING` | Enabled when supported | Set to `0` to disable the Vulkan MoE upload buffer. Unset it and restart the server to restore automatic selection. |
| `LLAMA_MOE_CACHE_VK_PIPELINE` | Enabled when Vulkan MoE staging is active | Set to `0` to use Phase 4 staging without the parallel upload queue. Disabling `LLAMA_MOE_CACHE_VK_STAGING` also disables the queue. |
| `LLAMA_MOE_CACHE_VK_BATCH` | Enabled with the Vulkan mmap upload pipeline | Set to `0` to record one completion event per piece during host cache lookups. |
| `LLAMA_MOE_CACHE_VK_OVERLAP` | Enabled with Vulkan mmap event batching | Set to `0` to use Phase 10 scheduling. Disabling `LLAMA_MOE_CACHE_VK_BATCH` also disables early submission. |
| `LLAMA_MOE_CACHE_VK_PROFILE` | Unset | Set to `1` to log cumulative host timings for Vulkan mmap lookups of up to eight tokens. Any value enables profiling. Unset it for throughput measurements. |
| `LLAMA_MOE_CACHE_ADAPTIVE` | Disabled | Set to `1` to enable experimental adaptive warmup for Qwen4 Vulkan host lookups with zero CPU share. All other values keep the original ClassLRU policy. |
| `LLAMA_MOE_CACHE_IN_GRAPH` | Enabled when supported | Set to `0` to look up the MoE cache on the host for every ubatch. The Vulkan lookup within the graph needs experts in the Vulkan host buffer (`load-mode = none`) and no CPU share. |
| `LLAMA_MOE_CACHE_LAYER_STATS` | Disabled | Set to `1` to log hits, misses, CPU misses, hit rate and uploaded MiB per layer at shutdown for host lookups of up to eight tokens. |
| `LLAMA_QWEN4_SPLIT_KPOOL` | Enabled when supported | Set to `0` to disable indexer cache compaction. Leave unset or set to `1` to enable it. Requires `qwen4exp`, one sequence (`--parallel 1`), `q8_0` keys, 128 values per indexer head and four tokens per pool. Other configurations keep the standard layout. |

Compatible Qwen4 presets use the compact layout automatically. To restore a slot saved with the previous standard layout, start the server with compaction disabled.

```sh
LLAMA_QWEN4_SPLIT_KPOOL=0 ./build/bin/llama-server --models-preset ../llama-cpp-models-presets.ini
```

Keep separate `--slot-save-path` directories for standard and compact slots. If you exported the variable, run `unset LLAMA_QWEN4_SPLIT_KPOOL` and restart the server to restore the default.

### Vulkan graph variants with MTP

**For the two-token preset, leave `GGML_VK_GRAPH_VARIANTS` unset.** Vulkan still replays command buffers by default. With `p_min=0`, verification batches usually had the same size, so extra captures used more memory without a consistent speedup. Two draft tokens with variants off gave the highest generation speed in this test.

**Try variants if your workload repeatedly switches between batch sizes and CPU overhead matters.** With greedy drafting, a probability threshold can stop a draft early. When a previous batch size returns, Vulkan can replay its saved commands and spare the CPU the work of recording them again. This example enables variants for one server launch.

```sh
GGML_VK_GRAPH_VARIANTS=1 ./build/bin/llama-server --models-preset ../llama-cpp-models-presets.ini
```

The switch leaves your MTP settings unchanged. We measured a benefit on the RX 7900 XTX with these draft options.

```sh
--spec-type draft-mtp --spec-draft-sampling greedy --spec-draft-n-max 3 --spec-draft-p-min 0.5
```

For an INI preset, replace the corresponding lines in the model section. Remove the old `draft-p-min` alias if present.

```ini
spec-type = draft-mtp
spec-draft-sampling = greedy
spec-draft-n-max = 3
spec-draft-p-min = 0.5
```

To compare on your own prompts, restart the server with the same draft settings and omit the `GGML_VK_GRAPH_VARIANTS=1` prefix. If you exported the variable, run `unset GGML_VK_GRAPH_VARIANTS` first. Discard the first request in each run and compare median generation speed. Leave `GGML_VK_DISABLE_GRAPH_REPLAY` and `GGML_VK_PERF_LOGGER` unset because both can prevent replay.

| Max draft tokens | Minimum probability | Variants off | Variants on | Change |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0 | 122.43 t/s | 121.69 t/s | -0.6% |
| 3 | 0.5 | 107.70 t/s | 112.21 t/s | +4.2% |

With three draft tokens and `p_min=0.5`, enabling variants increased generation speed by 4.2% and reduced CPU time per request by 16% (625 to 525 ms) at a cost of about 53 MiB more resident RAM. Switching from two to three draft tokens solely to use variants would have reduced throughput on this prompt.

These are medians of 12 warm requests per setting on Qwen4-35B-A3B UD-Q6_K_XL, RX 7900 XTX, Ryzen 7 5800X3D, 8192 tokens of context and 8192 MiB of MoE cache. The test used a short Python prompt, 96 generated tokens, temperature 0 and greedy drafting. The [Phase 15 preset](#qwen4-benchmarks---phase-15) uses probabilistic drafting and a longer context.

### Requirements for the split-KV decode and quantized flip prefill kernels
- Enable Flash Attention (`-fa on`) and use the same type for K and V (`-ctk` = `-ctv`).
- Both kernels require attention without `kv_rows`. For the Qwen3.8 setup above, pass `--parallel 1` and leave `--kv-unified` unset. With a unified cache, `LLAMA_KV_ROWS_DISABLE=1` disables row lists.
- **Qwen4 QSA** can use row lists even with a single sequence and a non-unified cache. Leave `LLAMA_KV_ROWS_DISABLE` unset to allow the Vulkan row-list path below.

### Vulkan - Qwen4 sparse attention and indexer
- **RDNA3 decode** specializes the Lightning Indexer for small batches and fuses `GET_ROWS` with `LIGHTNING_INDEXER` for compatible `q8_0` pooled keys at 1-4 tokens.
  - **Phase 1** with MTP and 8192 MiB of MoE cache improved generation from 31.15 -> 32.70 t/s (+5.0%) and prefill from 508.90 -> 514.41 t/s (+1.1%) on a 32571-token prompt with 256 generated tokens.
- **Top-K row lists** let Flash Attention read selected KV cells directly. The Vulkan op comes from upstream ([llama.cpp PR #34421](https://github.com/ggml-org/llama.cpp/pull/34421)). This fork adds the range masks, split pooled keys and fusions below. Look for `Flash Attention over K/V rows enabled` in the startup log.
- **Compact causal masks** store the visible pool range as two integers per token for batches larger than four tokens on supported single-sequence configurations. Look for `indexer pool ranges enabled` in the startup log. Both row lists and range masks are selected automatically.
  - **Phase 2** combined row lists, range masks and split pooled keys. With 6144 MiB of MoE cache, prefill went from 519.19 -> 1373.95 t/s (+164.6%) and MTP generation from 27.64 -> 37.70 t/s (+36.4%). These compare one Phase 1 run with the mean of two Phase 2 runs. The output changed and draft acceptance rose from 133/243 to 146/216, so the generation difference includes the change in acceptance.
- **Chunked indexer scores** split large prefill batches into at most eight query chunks. Each query still scores all pools. With Qwen4-35B-A3B UD-Q5_K_XL, a 524288-token context, `-ub 4096`, one sequence and `q8_0` KV, the Vulkan compute buffer reservation fell from 2969 to 1322 MiB for the main model and from 2830 to 1230 MiB for MTP. These are startup reservations. Actual VRAM use varies as the scheduler reallocates buffers.
- **Top-K ranking during decode** shares comparisons across the four lanes that process a pool. On the RX 7900 XTX, `test-backend-ops perf -b Vulkan0 -o ggml_internal_top_k_rows` measured 13.29-13.63 us before and 6.00-6.17 us after per operation for 512 picks, 32768 cells and batches of one or three tokens (about 55% lower latency).
  - **Phase 3** combined chunking and faster ranking. With MTP and 8192 MiB of MoE cache, prefill went from 1336.32 -> 1365.62 t/s (+2.2%) and generation from 43.98 -> 45.02 t/s (+2.4%). Peak VRAM dropped by 1448-1588 MiB. These compare a fresh Phase 2 run with the mean throughput of two Phase 3 runs.
  - **Without MTP** at 8192 MiB, prefill went from 1459.74 -> 1431.64 t/s (-1.9%) and generation from 33.39 -> 33.42 t/s (+0.1%).
- **Split pooled keys** store one 32-value `q8_0` block per pool member. On Qwen4-35B-A3B UD-Q5_K_XL with a 524288-token context and `q8_0` keys for both models, the main indexer cache shrank from 1360 to 850 MiB and the MTP indexer cache from 136 to 85 MiB, saving **561 MiB** total.

#### Qwen4 benchmarks - Phase 3

These Qwen4 server tests used an RX 7900 XTX with RADV, Qwen4-35B-A3B UD-Q5_K_XL, one slot, 524288 tokens of context, Flash Attention, `q8_0` KV, `-b 4096 -ub 4096` and `--n-cpu-moe 40`. MTP used probabilistic sampling, up to two draft tokens, a minimum draft probability of zero and `--spec-draft-vocab 98304`.

After warmup, each run processed the same 32571-token prompt and generated 256 tokens with seed 42 and prompt reuse disabled. Peak VRAM is total device usage sampled every 100 ms. The Phase 2 baseline was rerun alongside Phase 3. Each row is an individual run.

| Run | MoE cache (MiB) | MTP | Prefill (t/s) | Generation (t/s) | Peak VRAM (MiB) |
| --- | ---: | --- | ---: | ---: | ---: |
| Phase 2 | 8192 | Off | 1459.74 | 33.39 | 21026 |
| Phase 3 | 8192 | Off | 1431.64 | 33.42 | 19374 |
| Phase 2 | 8192 | On | 1336.32 | 43.98 | 23597 |
| Phase 3 | 8192 | On | 1363.46 | 45.64 | 22149 |
| Phase 3 repeat | 8192 | On | 1367.79 | 44.40 | 22009 |
| Phase 3 | 6144 | On | 1378.48 | 37.84 | 19995 |

**Longer prompts** used 8192 MiB of MoE cache and 64 generated tokens. The 66638-token run tested chunking before the ranking change. The longest measured prompt used 98441 tokens of the configured 524288.

| Build | Prompt tokens | Prefill (t/s) | Generation (t/s) | Drafts accepted | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chunking only | 66638 | 1269.59 | 30.39 | 24/76 | 22909 |
| Phase 3 | 98441 | 1259.08 | 37.58 | 34/57 | 22092 |

### Vulkan (RDNA3) - Flash Attention
- **Quantized KV in 64-row coopmat1 flip prefill**: Dequantizes legacy quantized K/V (`q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0`) to `f16` while staging tiles in LDS, with dedicated 8-value `q5_1` and packed-math `q8_0` decode paths (`pp2048 @ d32768`: 436 -> 571 t/s on RX 7900 XTX, Qwen3.5 27B Q4_K_M, `q5_1` KV). On RDNA3 this path also replaces upstream's separate dequant-to-`f16` pass (Qwen3.8 27B UD-Q4_K_XL, `q8_0` KV: `pp512 @ d32768` 540.75 -> 596.66 t/s, `@ d65536` 405.72 -> 471.40 t/s). After the rebase onto b13382, where upstream also converts `q5_1`, `q5_0`, `q4_1` and `iq4_nl` and uses a faster conversion shader, the flip path still measured `pp512 @ d32768` 605.4 vs 512.7-546.0 t/s for `q8_0` and 603.8 vs 510.7-546.9 t/s for `q5_1` (`-r 3`, two interleaved runs each).
- **Split-KV decode FA kernel (`q5_1` and `q8_0`)**: Adds `flash_attn_decode_vec.comp` for head size 256 and up to 8 tokens using online softmax over 4 KV positions per step, `int8` Q `dot4` for K, `v_dot2_f32_f16` for V, packed `f16` V dequantization for `q8_0`, and token x GQA head row packing (disable with `GGML_VK_DISABLE_FA_DECODE_VEC=1`). It only runs when KV length x KV heads is at least 16384 (e.g. 4096 cells with 4 KV heads): the shared upstream kernels are faster below that.
  - `q5_1` KV (Qwen3.8 27B UD-Q4_K_XL): `tg64 @ d65536` 30.76 -> 34.30 t/s, `tg32 @ d131072` 25.96 -> 31.24 t/s, `pp8 @ d65536` 79.97 -> 117.93 t/s.
  - `q8_0` KV (Qwen3.8 27B UD-Q4_K_XL): `tg64 @ d131072` 26.59 -> 30.09 t/s, `pp4 @ d131072` 46.12 -> 65.84 t/s.
- **Packed softmax weights in the split-KV decode kernel**: Each lane packs its softmax weight with the one 8 lanes away as an `f16` pair once per step, so the P*V loop needs one broadcast per position pair and no per-row `f32` -> `f16` conversions. Speeds up the MTP / speculative verify batches (2-8 tokens) by 8-10% per FA call (`FLASH_ATTN_EXT` hsk 256, GQA 6, kv 131072, us per layer):
  - `q8_0` KV: 2 tokens 561.0 -> 511.4, 4 tokens 984.2 -> 897.6, 8 tokens 1910.9 -> 1724.2 (1 token 411.9 -> 407.0).
  - `q5_1` KV: 2 tokens 574.1 -> 531.4, 4 tokens 987.1 -> 901.8, 8 tokens 1925.9 -> 1757.5 (1 token 326.6 -> 319.1).
  - In the model (Qwen3.8 27B UD-Q4_K_XL, `q8_0` KV) this is about 1.4 ms per verify batch at 131k context: `pp4 @ d65536` 83.09 -> 85.74 t/s, `pp4 @ d131072` 71.38 -> 72.01 t/s (within run noise).
- **Sparse FA handoff**: Skips the split-KV decode kernel when `n_kv_max` is at least 16x smaller than the KV length so the sparse gather path handles it. It is also skipped when the FA op reads `kv_rows`, which it does not support.

### Vulkan (RDNA3) - Matrix Multiplication (MMQ)
- **128x256 wide-N MMQ tile**: Enabled for `iq4_xs`, `q4_K`, `q5_K`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0`, `iq4_nl`, `mxfp4`, `q3_K`, and `q6_K`. For `d/m` types (`q4_1`, `q5_1`, `q4_K`, `q5_K`), stages 2 K steps per barrier to keep LDS at 37 KB within the 64 KB limit (`pp512`: 784.39 -> 814.46 t/s, `pp2048`: 777.66 -> 806.52 t/s on Qwen3.8 27B UD-Q4_K_XL; `MUL_MAT n=512` up to +10.5% on `q3_K`).

### Vulkan - MoE cache uploads
- **Batched uploads (Phase 4)** use a reusable 32 MiB host buffer per Vulkan device with an active MoE cache when expert weights are memory-mapped and pageable. The backend can queue expert weights, scales and slot maps together. The next layer waits for its expert IDs before reusing the buffer. This keeps the same expert selection and eviction policy.
  - **MTP, 8192 MiB** with staging disabled vs. enabled in the same binary, generation 46.25 -> 61.37 t/s (**+32.7%**), prefill 1354.65 -> 1341.03 t/s (-1.0%). The enabled figures average two runs.
  - **MTP, 6144 MiB** from Phase 3 to Phase 4, generation 37.84 -> 51.01 t/s (**+34.8%**), prefill 1378.48 -> 1368.67 t/s (-0.7%).
  - **Without MTP, 8192 MiB** from Phase 3 to Phase 4, generation 33.42 -> 42.54 t/s (**+27.3%**), prefill 1431.64 -> 1444.66 t/s (+0.9%).
- The server logs `Vulkan_Host MoE upload buffer = 32.00 MiB` when active. Direct I/O, `--no-host`, failed host buffer allocation and transfers that do not fit use the existing upload paths.

#### Qwen4 benchmarks - Phase 4

These runs used the [Phase 3 server setup](#qwen4-benchmarks---phase-3) and the same 32571-token prompt. The last three rows compare the same Phase 4 binary with `LLAMA_MOE_CACHE_VK_STAGING=0` and with the variable unset.

| Run | MoE cache (MiB) | MTP | Prefill (t/s) | Generation (t/s) | Peak VRAM (MiB) |
| --- | ---: | --- | ---: | ---: | ---: |
| Phase 3 | 8192 | Off | 1431.64 | 33.42 | 19374 |
| Phase 4 | 8192 | Off | 1444.66 | 42.54 | 19318 |
| Phase 3 | 6144 | On | 1378.48 | 37.84 | 19995 |
| Phase 4 | 6144 | On | 1368.67 | 51.01 | 19997 |
| Phase 4 disabled | 8192 | On | 1354.65 | 46.25 | 22039 |
| Phase 4 enabled | 8192 | On | 1348.29 | 60.24 | 22049 |
| Phase 4 enabled, repeat | 8192 | On | 1333.78 | 62.50 | 22652 |

With 8192 MiB and MTP, all three runs produced identical output and accepted 146 of 216 draft tokens. The cache reported the same 86.79% hit rate and 23187.48 MiB uploaded for batches of up to eight tokens in each run.

#### Qwen4 benchmarks - Phase 5

**Parallel MoE uploads** overlap CPU copies from memory-mapped expert weights with Vulkan transfers during prefill and generation. Four workers share the existing 32 MiB host buffer per device. Fifteen 2 MiB slots hold weights and the remaining 2 MiB holds scales and slot maps. A worker can reuse a slot after the GPU finishes its transfer. The server logs `MoE upload pipeline, 4 workers, 15 slots of 2 MiB` when active.

The same server binary ran with `LLAMA_MOE_CACHE_VK_PIPELINE=0` (off) and with the variable unset (on). Both used Phase 4 staging, `--moe-cache-mib 8192` and the [Phase 3 server setup](#qwen4-benchmarks---phase-3). Each run processed 32571 prompt tokens and generated 256 tokens with a 524288-token context window.

- **With MTP** (mean of two runs per setting), prefill increased from 1369.62 to 1500.51 t/s (**+9.6%**) and generation from 63.76 to 66.60 t/s (**+4.5%**).
- **Without MTP** (one run per setting), prefill increased from 1450.10 to 1590.11 t/s (**+9.7%**) and generation from 43.06 to 45.75 t/s (**+6.2%**).

| Pipeline | MTP | Run | Prefill (t/s) | Generation (t/s) | Peak VRAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Off | On | 1 | 1375.32 | 64.41 | 22332 |
| Off | On | 2 | 1363.93 | 63.10 | 22384 |
| On | On | 1 | 1497.03 | 66.26 | 22362 |
| On | On | 2 | 1503.99 | 66.95 | 22308 |
| Off | Off | 1 | 1450.10 | 43.06 | 19624 |
| On | Off | 1 | 1590.11 | 45.75 | 19631 |

Output hashes matched within each MTP setting. All four MTP runs accepted 146 of 216 draft tokens and reported an 86.79% MoE cache hit rate for batches of up to eight tokens. Peak device VRAM showed no consistent reduction.

#### Qwen4 benchmarks - Phase 6

Upstream also has a MoE cache warmup, on by default (`LLAMA_MOE_CACHE_WARMUP=0` disables it): it fills the empty slots when the context is created. The adaptive warmup below is a separate, opt-in eviction policy, and both can be used together.

**Adaptive MoE cache warmup** changes how the host ranks experts for eviction while each layer builds a history of reuse. It keeps the existing shared slots and VRAM budget. Each layer switches back to the standard policy after accumulating ten cache hits per expert on average (2560 total hits for a layer with 256 experts). This happens once per cache lifetime, across requests.

During warmup, the frequency half-life is 256 tokens instead of 128. Repeated experts move to higher priority classes sooner (`floor(log2(CRF) + 0.75)`). The eviction score uses `age / 2^(class/2)` so a high count early in generation has less influence as the expert ages. The server logs `adaptive MoE cache warmup` for each eligible group. Device-side lookups, CPU sharing and other architectures retain the original policy. The cache tuning script also uses the original policy to match its simulator.

These runs used the same binary before the default changed. To reproduce the comparison now, leave `LLAMA_MOE_CACHE_ADAPTIVE` unset (off) or set it to `1` (on). Each run started a fresh server with the [Phase 3 setup](#qwen4-benchmarks---phase-3), an 8192 MiB cache, a 524288-token context window and `LLAMA_MOE_CACHE_LAYER_STATS=1`. Throughput excludes warmup. Cache counters include warmup and cover host lookups of up to eight tokens. Peak VRAM covers the whole device.

| Prompt | Generated | MTP | Adaptive | Prefill (t/s) | Generation (t/s) | Misses | Hit rate | Uploaded (MiB) | Peak VRAM (MiB) |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32571 | 256 | On | Off | 1495.13 | 67.38 | 10321 | 86.79% | 23187.48 | 22370 |
| 32571 | 256 | On | Off | 1495.81 | 67.18 | 10321 | 86.79% | 23187.48 | 22025 |
| 32571 | 256 | On | On | 1497.67 | 65.32 | 10240 | 86.89% | 23006.47 | 22363 |
| 32571 | 256 | On | On | 1501.97 | 65.28 | 10240 | 86.89% | 23006.47 | 23085 |
| 2221 | 768 | On | Off | 1039.12 | 60.50 | 25640 | 89.57% | 57177.39 | 22017 |
| 2221 | 768 | On | On | 1081.59 | 61.01 | 25273 | 89.71% | 56368.52 | 21993 |
| 32571 | 256 | Off | Off | 1580.34 | 45.37 | 10752 | 87.93% | 24091.42 | 19358 |
| 32571 | 256 | Off | On | 1577.35 | 44.99 | 10669 | 88.02% | 23912.93 | 19723 |

- **MTP, coding prompt (mean of two runs per setting)**. Generation 67.28 -> 65.30 t/s (-2.95%), prefill 1495.47 -> 1499.82 t/s (+0.29%). The cache avoided 81 misses (0.78%) and 181.01 MiB of uploads.
- **No MTP, coding prompt (one run per setting)**. Generation 45.37 -> 44.99 t/s (-0.84%), prefill 1580.34 -> 1577.35 t/s (-0.19%). The cache avoided 83 misses (0.77%) and 178.49 MiB of uploads.
- **MTP, Portuguese analysis (one run per setting)**. Generation 60.50 -> 61.01 t/s (+0.85%), prefill 1039.12 -> 1081.59 t/s (+4.09%). The cache avoided 367 misses (1.43%) and 808.87 MiB of uploads.

Output hashes matched within each workload. Draft acceptance also matched with MTP.

#### Qwen4 benchmarks - Phase 7

**Indexer mask and Top-K fusion** moves the causal mask into the first Top-K pass on RDNA3 for four indexer heads, at least 1024 pools and 512 picks. The Lightning Indexer skips tiles outside every query's visible range. A block with up to 512 visible scores can emit candidates directly, with masked ties in input order. The regular search handles fully visible final blocks and visible ranges with NaNs or negative infinity. The dot products and candidate merges stay unchanged. Top-K Rows still reads the masked score tensor.

The profiler reports `INDEXER_TOPK` for this path. The graph keeps both outputs and their inputs live through selection. With the 512K preset the initial Vulkan compute buffer reservations fell from 1322.17 to 1175.78 MiB for the main model and from 1229.75 to 953.50 MiB for MTP (**422.64 MiB combined**). The scheduler can resize buffers during inference.

The same server binary ran with `GGML_VK_INDEXER_TOPK=0` (off) and the variable unset (on). Both used `LLAMA_MOE_CACHE_ADAPTIVE=0`, the [Phase 3 setup](#qwen4-benchmarks---phase-3), 8192 MiB of MoE cache, a 32571-token coding prompt and 256 generated tokens. The 524288-token window was only partially filled.

| Fusion | MTP | Run | Prefill (t/s) | Generation (t/s) | Peak device VRAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Off | On | 1 | 1457.69 | 63.84 | 22247 |
| Off | On | 2 | 1498.47 | 66.53 | 22265 |
| Off | On | 3 | 1481.84 | 66.97 | 22377 |
| On | On | 1 | 1449.69 | 56.23 | 21817 |
| On | On | 2 | 1497.20 | 65.26 | 21777 |
| On | On | 3 | 1492.95 | 67.33 | 21804 |
| Off | Off | 1 | 1546.16 | 45.03 | 19550 |
| On | Off | 1 | 1552.78 | 44.24 | 19556 |

- **With MTP** (median of three runs per setting), prefill 1481.84 -> 1492.95 t/s (+0.75%), generation 66.53 -> 65.26 t/s (-1.91%).
- **Without MTP** (one run per setting), prefill 1546.16 -> 1552.78 t/s (+0.43%), generation 45.03 -> 44.24 t/s (-1.75%).

Median peak device VRAM with MTP fell from 22265 to 21804 MiB (**461 MiB less**). Without MTP the peak rose by 6 MiB. Output hashes matched within each mode. Each MTP run accepted 146 of 216 drafts. The fusion targets prefill. The small decode batches use the existing path. Generation varied across runs, so these timings do not establish a decode speedup.

**Isolated Vulkan timings** cover the range indexer and Top-K together. Each entry is the median of three runs of eight graph evaluations after warmup. Synthetic causal ranges grow by one pool per four queries. Score and index hashes matched across all runs.

| Pools | Queries | Off (us) | On (us) | Latency change |
| ---: | ---: | ---: | ---: | ---: |
| 1088 | 4096 | 1527.28 | 696.52 | -54.39% |
| 2112 | 4096 | 2717.95 | 1932.76 | -28.89% |
| 4160 | 4096 | 4483.02 | 3929.05 | -12.36% |
| 8192 | 4096 | 5576.31 | 5332.23 | -4.38% |
| 32768 | 128 | 912.20 | 909.93 | -0.25% |
| 131072 | 128 | 3385.94 | 3405.03 | +0.56% |

#### Qwen4 benchmarks - Phase 8

**Top-K Rows fusion** writes the I32 cell list and the F16 attention mask in one Vulkan dispatch. Decode ranks the picks once. Grouped prefill builds the visibility bits once per group. The Vulkan profiler reports `TOP_K_ROWS_MASK` when two adjacent operations share inputs, KV length, group size and output width, with a contiguous F16 mask. Other cases use the separate shaders.

The RX 7900 XTX ran Qwen4-35B-A3B UD-Q6_K_XL with a 409600-token window, Q8_0 K/V, Flash Attention, one slot, batch and microbatch 4096, 40 CPU MoE layers and 9216 MiB of MoE cache. Phase 6 was off and Phase 7 was on. Each run started the same server binary with `GGML_VK_TOP_K_ROWS_FUSION=0` (off) or the variable unset (on). After warmup the server processed a 32571-token coding prompt without cache reuse and generated 256 tokens with seed 42. The full 400K window was not tested. MTP used probabilistic sampling with up to two drafts and a 98304-token draft vocabulary.

| Fusion | MTP | Run | Prefill (t/s) | Generation (t/s) | Peak device VRAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Off | On | 1 | 1466.55 | 65.78 | 21748 |
| Off | On | 2 | 1467.21 | 65.30 | 21742 |
| Off | On | 3 | 1463.13 | 65.33 | 21182 |
| On | On | 1 | 1464.69 | 63.91 | 21754 |
| On | On | 2 | 1466.25 | 65.95 | 21754 |
| On | On | 3 | 1463.66 | 65.31 | 21197 |
| Off | Off | 1 | 1557.75 | 45.23 | 18694 |
| On | Off | 1 | 1563.12 | 45.20 | 18680 |

- **With MTP (median of three runs per setting)** prefill 1466.55 -> 1464.69 t/s (-0.13%), generation 65.33 -> 65.31 t/s (-0.04%), peak VRAM 21742 -> 21754 MiB (+12 MiB).
- **Without MTP (one run per setting)** prefill 1557.75 -> 1563.12 t/s (+0.34%), generation 45.23 -> 45.20 t/s (-0.08%), peak VRAM 18694 -> 18680 MiB (-14 MiB).

Output hashes matched within each mode. Each MTP run accepted 151 of 208 drafts. The initial Vulkan compute buffers with MTP stayed at 1119.78 MiB for the main model and 912.87 MiB for MTP. Peak VRAM includes all device users, sampled every 100 ms after startup. The isolated operation ran faster, especially for grouped prefill. The server measurements show no clear throughput or VRAM improvement at this prompt length.

**Isolated Vulkan timings** measure the pair of outputs together, including graph submission. Synthetic inputs used 8192 pools of four cells, 512 picks per query and three extra cells. Each entry is the median of three runs after four warmup evaluations, with 1000 evaluations per run for single-row groups and 32 for groups of eight. Both output hashes matched across settings.

| Queries | Group size | Off (us) | On (us) | Latency change |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 47.97 | 47.06 | -1.90% |
| 3 | 1 | 47.82 | 47.05 | -1.60% |
| 512 | 8 | 352.02 | 224.52 | -36.22% |
| 4096 | 8 | 1216.39 | 869.93 | -28.48% |

#### Qwen4 benchmarks - Phase 9

**Q6_K expert projections** use fixed inner dimensions for Vulkan `MUL_MAT_ID` with F32 activations, eight selected experts and small batches. The 512-column down projection uses 32 lanes and four output rows per workgroup. The two 256-value blocks fill the wave. The 2048-column gate and up projections use 64 lanes and eight rows for batches of two to eight tokens. Single-token gate and up projections keep the generic shader. Expert placement, cache policy and activation precision stay unchanged.

After the rebase onto b13449, only the 512-column kernel remains. Upstream now gives idle thread groups other rows for small-K K-quant mat-vec, and the generic shader matched or beat the 2048-column kernel (128 experts, 8 used: 2 tokens 9.58 vs 9.97 us, 3 tokens 13.8 vs 14.1 us, 4 tokens 17.5 vs 17.2 us). The 512-column kernel stayed faster than the new generic shader: 1 token 6.5 -> 5.5 us, 2 tokens 12.2 -> 9.7 us, 4 tokens 22.9 -> 18.6 us. The tables below were measured before the rebase.

The RX 7900 XTX ran Qwen4-35B-A3B UD-Q6_K_XL with the [Phase 8](#qwen4-benchmarks---phase-8) settings except for the MoE cache budget, which increased from 9216 to 11264 MiB. Both sides of this comparison used 11264 MiB and a 409600-token window. Phase 6 stayed off and Phases 7 and 8 stayed on. Each run used a fresh server with the same binary, `GGML_VK_Q6_K_MOE=0` (off) or the variable unset (on). After warmup, each request processed 32571 tokens without prompt reuse and generated 256 tokens with seed 42. Peak VRAM covers the whole device, sampled every 100 ms.

| Specialization | MTP | Run | Prefill (t/s) | Generation (t/s) | Peak device VRAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Off | On | 1 | 1464.81 | 70.30 | 23411 |
| Off | On | 2 | 1470.93 | 72.03 | 23447 |
| Off | On | 3 | 1474.86 | 72.12 | 23917 |
| On | On | 1 | 1470.65 | 71.68 | 23405 |
| On | On | 2 | 1465.49 | 72.02 | 23493 |
| On | On | 3 | 1471.82 | 72.37 | 23361 |
| Off | Off | 1 | 1561.61 | 48.09 | 20906 |
| On | Off | 1 | 1564.00 | 47.45 | 20867 |

- **With MTP (median of three runs per setting)** prefill 1470.93 -> 1470.65 t/s (-0.02%), generation 72.03 -> 72.02 t/s (-0.02%), peak VRAM 23447 -> 23405 MiB (-42 MiB).
- **Without MTP (one run per setting)** prefill 1561.61 -> 1564.00 t/s (+0.15%), generation 48.09 -> 47.45 t/s (-1.32%), peak VRAM 20906 -> 20867 MiB (-39 MiB).

Output hashes matched within each mode. Each MTP run accepted 151 of 208 drafts. The specialization targets decode. Large prefill batches use the existing matrix-matrix path. The server measurements show no clear MTP throughput or VRAM gain. Across all six MTP runs, the MoE cache recorded an 88.47% hit rate and 21538.12 MiB of uploads for batches of up to eight tokens, including warmup.

**Isolated Vulkan timings** use 12 independent Q6_K projections per graph with eight of 16 experts selected per token. Each entry is the median time per projection over three runs of 150 graph evaluations after six warmups. The first projection's output hash matched across settings for each shape. The single-token 2048-column row is a control using the same shader in both runs.

| Input columns | Tokens | Off (us) | On (us) | Latency change |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 1 | 14.584 | 11.567 | -20.69% |
| 512 | 2 | 24.896 | 20.08 | -19.34% |
| 512 | 3 | 33.704 | 27.712 | -17.78% |
| 512 | 4 | 40.726 | 32.808 | -19.44% |
| 2048 | 1 | 10.962 | 10.557 | -3.69% |
| 2048 | 2 | 18.823 | 16.939 | -10.01% |
| 2048 | 3 | 25.006 | 22.485 | -10.08% |
| 2048 | 4 | 29.882 | 26.523 | -11.24% |

#### Qwen4 benchmarks - Phase 10

**Vulkan MoE upload events** now cover multiple pieces. The host lookup already waits for the backend to deliver the selected expert IDs, so it can reuse the previous layer's staging slots. When all pieces fit in the ring, a single event protects the upload. Larger requests submit up to three pieces per event so workers can refill earlier slots while later transfers run. FIFO reuse checks the event on the first slot of each group. Direct I/O and uploads outside the synchronized lookup keep per-piece events.

The RX 7900 XTX used the [Phase 9 Q6 preset](#qwen4-benchmarks---phase-9), a 409600-token window and 11264 MiB of MoE cache. Phase 6 stayed off and Phases 7-9 stayed on. Each run started the same server binary with `LLAMA_MOE_CACHE_VK_BATCH=0` (off) or the variable unset (on). With profiling disabled, the server processed 32571 tokens after warmup and generated 256 tokens with seed 42 and no prompt reuse. Peak VRAM covers the whole device, sampled every 100 ms.

| Batching | MTP | Run | Prefill (t/s) | Generation (t/s) | Peak device VRAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Off | On | 1 | 1470.13 | 70.93 | 23416 |
| Off | On | 2 | 1470.28 | 72.48 | 24078 |
| Off | On | 3 | 1474.85 | 72.08 | 23911 |
| On | On | 1 | 1474.97 | 73.66 | 23316 |
| On | On | 2 | 1466.55 | 72.37 | 23417 |
| On | On | 3 | 1471.62 | 73.69 | 23996 |
| Off | Off | 1 | 1561.13 | 48.07 | 20838 |
| On | Off | 1 | 1563.80 | 48.37 | 20831 |

- **With MTP (median of three runs per setting)** prefill 1470.28 -> 1471.62 t/s (+0.09%), generation 72.08 -> 73.66 t/s (+2.19%), peak VRAM 23911 -> 23417 MiB (-494 MiB).
- **Without MTP (one run per setting)** prefill 1561.13 -> 1563.80 t/s (+0.17%), generation 48.07 -> 48.37 t/s (+0.61%), peak VRAM 20838 -> 20831 MiB (-7 MiB).

Output hashes matched within each mode. Each MTP run accepted 151 of 208 drafts.

The MTP runs had the same cache hit rate (88.47%) and small-batch upload volume (21538.12 MiB). Generation was faster in two of three pairs. The peak VRAM ranges overlap, and the cache and initial compute buffer reservations stayed unchanged. These runs do not establish a VRAM saving.

**Host timing breakdown.** A separate pair of runs with `LLAMA_MOE_CACHE_VK_PROFILE=1` used a 3829-token prompt and 256 generated tokens with MTP. These totals include warmup and all host lookups of up to eight tokens. Both runs made 3674 upload calls for 25872 pieces.

| Batching | Events | ID read and sync (ms) | Staging and submission (ms) | Worker wait within staging (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 25872 | 270.598 | 1210.714 | 248.747 |
| On | 5487 | 271.713 | 843.344 | 441.316 |

Batching reduced event count by 78.79% and host time in the upload routine by 30.34%. Worker wait includes acquiring the queue lock and waiting for staged data. The host timer stops before asynchronous transfers necessarily finish. GPU idle time cannot be inferred from these values.

#### Qwen4 benchmarks - Phase 11

**Early Vulkan MoE submission** lets transfers start while workers prepare later pieces. After the host reads the expert IDs, the mmap reader publishes the whole layer to the four workers under one lock if the upload has more pieces than workers and fits in the staging ring. With the standard 15 slots, this covers 5-15 pieces. The first three pieces share one completion event and the rest share a second. Each event protects its group in FIFO order. Smaller uploads, requests larger than the ring, direct I/O and unsynchronized uploads retain Phase 10 scheduling.

The RX 7900 XTX ran the [Phase 10 Q6 preset](#qwen4-benchmarks---phase-10) with a 409600-token window and 11264 MiB of MoE cache. Phase 6 was off and Phases 7-10 were on. Each run started the same binary with `LLAMA_MOE_CACHE_VK_OVERLAP=0` (off) or the variable unset (on). After warmup, the server processed 32571 tokens without prompt reuse and generated 256 tokens with seed 42. Profiling was off. Peak VRAM covers the whole device, sampled every 100 ms.

| Overlap | MTP | Run | Prefill (t/s) | Generation (t/s) | Peak device VRAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Off | On | 1 | 1469.44 | 72.60 | 23454 |
| Off | On | 2 | 1466.00 | 72.96 | 23514 |
| Off | On | 3 | 1455.41 | 72.73 | 23622 |
| On | On | 1 | 1470.18 | 74.91 | 23330 |
| On | On | 2 | 1469.14 | 75.01 | 23384 |
| On | On | 3 | 1461.10 | 73.69 | 23607 |
| Off | Off | 1 | 1551.56 | 47.99 | 21187 |
| On | Off | 1 | 1527.40 | 48.94 | 21149 |

- **With MTP (median of three runs per setting)** prefill 1466.00 -> 1469.14 t/s (+0.21%), generation 72.73 -> 74.91 t/s (+3.00%), peak VRAM 23514 -> 23384 MiB (-130 MiB).
- **Without MTP (one run per setting)** prefill 1551.56 -> 1527.40 t/s (-1.56%), generation 47.99 -> 48.94 t/s (+1.97%), peak VRAM 21187 -> 21149 MiB (-38 MiB).

Output hashes matched within each mode. Each MTP run accepted 151 of 208 drafts. Generation improved in all three MTP pairs with the same 88.47% cache hit rate and 21538.12 MiB of small-batch uploads. The staging buffer size stayed unchanged. The VRAM peaks overlap, so these measurements do not establish a memory saving.

**Separate host profile.** Three runs per setting used `LLAMA_MOE_CACHE_VK_PROFILE=1`, a 3829-token prompt and 256 generated tokens with MTP. Each run made 3674 upload calls for 25872 pieces. The table shows medians. Timings include warmup and cover synchronized host lookups of up to eight tokens.

| Overlap | Events | ID read and sync (ms) | Staging and submission (ms) | Worker wait within staging (ms) | Generation (t/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 5487 | 269.186 | 830.790 | 431.164 | 66.60 |
| On | 7333 | 271.703 | 874.012 | 399.268 | 67.47 |

Worker wait fell 7.40%. This includes the queue lock and the wait for staged data. More frequent submissions increased total host time in the upload routine by 5.20%. Generation rose 1.31% in these shorter profiled runs. Host timings cannot establish GPU idle time or the duration of concurrent transfers.

#### Qwen4 benchmarks - Phase 12

**MoE worker investigation.** The RX 7900 XTX and Ryzen 7 5800X3D ran the [Phase 11 Q6 preset](#qwen4-benchmarks---phase-11) with a 409600-token window and 11264 MiB of MoE cache. Each diagnostic run used a fresh server, a 3829-token prompt after warmup, 256 generated tokens with MTP and seed 42. Host timers include warmup and cover lookups of up to eight tokens. Compare variants within each series because instrumentation and system load varied. These single-run trials screen candidates for further testing.

| Workers | Worker wait (ms) | Upload routine (ms) | Generation (t/s) |
| ---: | ---: | ---: | ---: |
| 3 | 411.18 | 877.53 | 67.75 |
| 4 | 385.37 | 854.20 | 68.46 |
| 5 | 399.73 | 869.58 | 67.78 |
| 6 | 609.11 | 1173.48 | 56.03 |
| 8 | 474.84 | 968.49 | 65.74 |

The early submission threshold stayed at five pieces throughout the worker sweep. With four workers, individual threads copied 5.57-5.70 GB each. Across the four threads, total copy time was 1956.86 ms and reacquiring the mutex after copies took 15.62 ms. These times overlap across threads. They exclude the initial queue wait. Three-piece and six-piece uploads accounted for 2634 of 3674 calls (71.7%) and 199.15 ms of the 385.37 ms caller wait.

| Four-worker experiment | Worker wait (ms) | Upload routine (ms) | Generation (t/s) |
| --- | ---: | ---: | ---: |
| Reference, first run | 394.91 | 862.85 | 68.24 |
| Caller copies the first piece for 3-15 pieces | 124.87 | 887.39 | 67.18 |
| Caller helps only for three pieces | 302.13 | 864.81 | 67.85 |
| Split large pieces in three- and six-range uploads | 365.07 | 921.20 | 67.32 |
| Submit after the first piece instead of the third, including three-piece uploads | 388.79 | 957.84 | 66.25 |
| Reference, last run | 391.56 | 859.24 | 68.47 |

Caller copies move work outside the worker wait timer. The full upload routine includes that work. In a separate series, non-temporal stores with SSE2, AVX2 and AVX2 with prefetch yielded 63.42, 62.64 and 63.53 t/s, respectively. The two standard copy runs measured 66.45 and 66.28 t/s.

**Selective wakeups.** A prototype notified the upload thread only when a worker completed the piece it was waiting for. Three additional profiled runs per setting showed median worker wait of 392.14 -> 400.46 ms (+2.12%), upload routine time of 866.06 -> 872.47 ms (+0.74%) and generation of 67.88 -> 67.94 t/s (+0.09%). The initial single-run improvement did not repeat.

The following runs used a 32571-token prompt without cache reuse, 256 generated tokens and the same prototype binary with profiling disabled. Peak VRAM covers the whole device, sampled every 100 ms.

| Selective wakeups | MTP | Run | Prefill (t/s) | Generation (t/s) | Peak device VRAM (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Off | On | 1 | 1467.62 | 74.39 | 23495 |
| Off | On | 2 | 1469.87 | 75.09 | 23381 |
| Off | On | 3 | 1467.60 | 74.38 | 23512 |
| Off | On | 4 | 1468.93 | 72.55 | 23508 |
| Off | On | 5 | 1468.41 | 74.75 | 23479 |
| On | On | 1 | 1463.42 | 73.62 | 23583 |
| On | On | 2 | 1466.95 | 75.49 | 23550 |
| On | On | 3 | 1474.95 | 75.33 | 23379 |
| On | On | 4 | 1460.63 | 75.16 | 23550 |
| On | On | 5 | 1472.03 | 73.03 | 23354 |
| Off | Off | 1 | 1556.36 | 49.19 | 21068 |
| On | Off | 1 | 1557.47 | 49.40 | 20940 |

- **With MTP (median of five runs per setting)** prefill 1468.41 -> 1466.95 t/s (-0.10%), generation 74.39 -> 75.16 t/s (+1.03%), peak VRAM 23495 -> 23550 MiB (+55 MiB).
- **Without MTP (one run per setting)** prefill 1556.36 -> 1557.47 t/s (+0.07%), generation 49.19 -> 49.40 t/s (+0.43%), peak VRAM 21068 -> 20940 MiB (-128 MiB).

Response hashes matched within each mode. Each MTP run accepted 151 of 208 drafts. With MTP, the prototype was faster in three of five pairs. Mean generation was 74.23 -> 74.53 t/s (+0.39%), with paired differences from -1.72 to +2.60 t/s. The cache hit rate stayed at 88.47% in all ten MTP runs. The results do not establish a repeatable throughput or VRAM improvement. Phase 11 remains the default. All Phase 12 variants were temporary experiments.

#### Qwen4 benchmarks - Phase 13

**Offline MoE cache replay.** The current ClassLRU policy remains enabled. The best configuration on the five tuning traces reduced uploads by 1.13% there and by only 0.076% on three independent validation traces. These are simulated transfer counts. The experiment made no changes to server scheduling or generation speed.

The RX 7900 XTX ran Qwen4-35B-A3B UD-Q6_K_XL with the [Phase 11 settings](#qwen4-benchmarks---phase-11), a 409600-token window, 11264 MiB of cache, zero CPU share and Phase 6 off. Each trace started with a fresh server, a 262-token warmup prompt and 16 generated tokens, followed by one request with seed 42 and no prompt reuse. The cache held 4576 of 10240 host experts. Each miss uploaded 2.461 MiB. The two Python runs used the same coding prompt, with MTP disabled only for the second one.

The simulator reproduced the logged hit and miss counts for all eight traces, including warmup and both batch counters. Each row counts a distinct expert once per layer lookup. Cold misses count the first use of each layer and expert pair. The oracle uses future requests to evict the expert needed farthest in the future, keeping the entire current batch resident. Its miss count is a lower bound for these traces and slot budgets.

| Set | Task | Prompt / generated | ClassLRU misses | Cold misses | Tuned misses | Oracle misses | Tuned savings (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tune | Python with MTP | 32571 / 256 | 8752 | 6854 | 8702 | 6854 | +123.05 |
| Tune | Rust | 21 / 1024 | 17313 | 7955 | 16995 | 10877 | +782.58 |
| Tune | SQL | 27 / 1024 | 23898 | 8822 | 23739 | 13494 | +391.29 |
| Tune | TypeScript | 21 / 1024 | 22357 | 8712 | 22020 | 12435 | +829.34 |
| Tune | Python without MTP | 32571 / 256 | 8068 | 6678 | 8023 | 6678 | +110.74 |
| Validate | C++ | 29 / 1536 | 26284 | 8672 | 26206 | 14264 | +191.95 |
| Validate | Go | 25 / 1536 | 31660 | 9036 | 31918 | 16673 | -634.92 |
| Validate | pytest | 31 / 1536 | 28676 | 8645 | 28430 | 16061 | +605.39 |

The sweep tested 12 frequency half-lives, eight age exponents and four class biases. For a decayed use count `crf`, the class is `min(7, floor(log2(crf) + bias))`. Eviction maximizes `age * 2^(-exponent * class)` among the oldest eligible slots in each class. Of 384 combinations, 15 reduced uploads on every tuning trace. The winner maximized the smallest percentage saving, breaking ties by total MiB saved. It used a half-life of 1024 tokens, exponent 0.75 and bias 0.75, compared with 128, 1 and 0 for ClassLRU.

| Policy | Tuning misses | Validation misses | Validation upload change |
| --- | ---: | ---: | ---: |
| ClassLRU | 80388 | 86620 | Reference |
| Plain LRU | 83121 | 92554 | +6.851% |
| Phase 6 adaptive warmup | 80970 | 87566 | +1.092% |
| Tuned ClassLRU | 79479 | 86554 | -0.076% |
| Oracle | 50338 | 46998 | -45.742% |

**Reproduction.** Use a distinct `LLAMA_MOE_CACHE_TRACE` path for each server run, for example `LLAMA_MOE_CACHE_TRACE=coding.mct`. This records expert IDs and forces host lookups. Stop the server cleanly before replay. Save its output in a matching file such as `coding.log` for `--check-logs`. Use traces with zero CPU share and the same cache budget. Only recorded cache lookups are simulated. Bulk transfers outside the cache are excluded.

```sh
python3 scripts/moe-cache-replay.py --mib 11264 --check-logs --jobs 8 \
    --sweep grid.csv --train 5 --out policies.csv \
    coding.mct rust.mct sql.mct typescript.mct plain.mct cpp.mct go.mct pytest.mct
```

The first five traces select the candidate. Replay any new trace with `--candidate 1024 0.75 0.75` in place of `--sweep grid.csv --train 5` to keep the parameters fixed. The simulator starts each trace with an empty cache. Positive `saved_mib` means fewer uploads than the baseline.

#### Qwen4 benchmarks - Phase 14

**Next-layer expert prefetch, offline only.** Keep ClassLRU and the Phase 11 runtime settings. With a 90% historical frequency threshold and a 32-visit window, at most 0.133% of demand misses could be hidden after accounting for the reserved slot. This estimate assumes that every useful transfer finishes in time. The traces contain no copy timing, so the experiment yields no tokens/s estimate.

The simulator reproduced the server counters on all eight Phase 13 traces and five new Q6 runs with MTP. The new requests covered C, fiction, planning, math and text editing with 26, 40, 37, 38 and 768 prompt tokens respectively and 1024 generated tokens each. The 409600-token context was configured but never filled. Each trace starts with empty histories. All tasks and expert IDs use the same rules. Routing stays unchanged.

One of 4576 slots holds at most one speculative upload for the next layer. A correct prediction exchanges that slot with the normal eviction victim. A wrong prediction discards the copy. Reserving the slot raised ClassLRU misses from 259456 to 259539. The table sums all 13 traces for a 32-visit window. Net hidden misses equal useful predictions minus the 83 additional misses. Extra upload volume counts wasted predictions and the 83 misses, at 2.461 MiB each.

| Predictor | Threshold | Issued | Useful | Precision | Net hidden misses (best case) | Extra expert uploads (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Last visit | None | 0 | 0 | n/a | -83 | 0.20 |
| Recent visits | None | 148051 | 3025 | 2.04% | 2942 | 348.74 |
| Cross-layer | None | 183662 | 8508 | 4.63% | 8425 | 421.14 |
| Cross-layer | 25% | 50855 | 4698 | 9.24% | 4615 | 111.13 |
| Cross-layer | 50% | 11423 | 2184 | 19.12% | 2101 | 22.40 |
| Cross-layer | 75% | 2572 | 918 | 35.69% | 835 | 4.17 |
| Cross-layer | 90% | 763 | 428 | 56.09% | 345 | 1.00 |
| Cross-layer | 100% | 646 | 368 | 56.97% | 285 | 0.87 |

All experts from the previous visit were still resident. The recent predictor ranks absent experts by how often they appeared in the target layer. The cross-layer predictor keeps separate histories keyed by each distinct first routed ID across tokens in the preceding layer. It selects the highest frequency across those histories. Both frequency predictors require four prior visits per history. The threshold measures past frequency, not a calibrated probability. Predictions stop at the last cached layer.

At 90%, the 8-, 32- and 64-visit windows could hide at most 337, 345 and 344 net misses respectively. In all three cases the two long Python prompts issued no predictions and lost cache capacity. With no threshold, the 32-visit cross-layer predictor could hide at most 3.25% of misses while increasing expert upload volume by 67.54%.

Use the Phase 13 capture procedure with one group of consecutive cached layers. Run the following in the repository root with the traces and matching logs in the current directory.

```sh
for window in 8 32 64; do
    python3 scripts/moe-cache-prefetch.py --mib 11264 --check-logs --window "$window" --out "w$window.csv" *.mct
done
```

#### Qwen4 benchmarks - Phase 15

This benchmark keeps the original two-token MTP preset. For current RDNA3 runs, see [Vulkan graph variants with MTP](#vulkan-graph-variants-with-mtp) to compare replay settings before changing the draft length.

**MoE cache lookup within the graph on Vulkan.** Batches of up to eight tokens pick the cache slots, copy the missing experts and update the cache state on the GPU, with no round trip to the host per layer. Three shaders port the CUDA ops `ggml_internal_cache_assign`, `ggml_internal_cache_book` and `ggml_internal_cache_fill`. The fill shader reads the experts from the Vulkan host buffer over PCIe. The fills of a layer run next to the matmuls of the cached experts. Only the matmuls of the copied experts wait for them. The CPU share of the misses is not supported.

RADV cannot import memory-mapped model files (`VK_EXT_external_memory_host` rejects file-backed pages), so the shader can read the experts only from the pinned Vulkan host buffer. Use `load-mode = none`. The lazy `per_layer_token_embd` stays memory-mapped and read from disk on demand. With `load-mode = mmap` the cache keeps the host lookup. The server logs `ubatches of up to 8 tokens look up and fill the cache within the graph` when active.

The startup log of this preset shows these buffers. Minimum available RAM during loading and inference was about 17 GB of 62 GB.

```
load_tensors:      Vulkan0 model buffer size =  3314.53 MiB
load_tensors:  Vulkan_Host model buffer size = 25715.31 MiB
load_tensors:   CPU_Mapped model buffer size = 20752.42 MiB
```

The RX 7900 XTX ran the server through the router with the preset below. Each setting started a fresh server from the same binary, with `LLAMA_MOE_CACHE_IN_GRAPH=0` (host) or the variable unset (graph). Each server processed the same 16450-token prompt three times without prompt reuse and generated 256 tokens with seed 42 and `reasoning_effort` `low`. The first request of each server includes warmup.

| Lookup | Run | Prefill (t/s) | Generation (t/s) | Drafts accepted | Output hash |
| --- | ---: | ---: | ---: | ---: | --- |
| Host | 1 | 1638.4 | 63.39 | 142/225 | a6637009 |
| Host | 2 | 1887.6 | 70.80 | 143/222 | a0427860 |
| Host | 3 | 1909.3 | 70.94 | 143/222 | a0427860 |
| Graph | 1 | 1672.0 | 84.14 | 142/225 | a6637009 |
| Graph | 2 | 1903.1 | 95.58 | 143/222 | a0427860 |
| Graph | 3 | 1908.0 | 96.18 | 143/222 | a0427860 |

- **Warm runs (2 and 3)** generation 70.80-70.94 -> 95.58-96.18 t/s (about +35%), prefill unchanged at 1888-1909 t/s. Large batches do not use the lookup.
- Output hashes and draft acceptance matched run by run, so the cache policy and the results stay the same.
- Sessions of several hours were not tested.

With the same prompt and `load-mode = mmap`, a direct `llama-server` command without mmproj, `cache-ram` or the preset sampling settings measured 1199.8 and 1352.7 t/s prefill and 71.38 and 78.87 t/s generation. With `load-mode = none` and the host lookup the same command measured 1681.6 and 1888.9 t/s prefill and 73.77 and 81.13 t/s generation. The pinned experts upload faster during prefill even without this phase.

<details>
<summary>Preset</summary>

```ini
[*]
jinja = true
offline = true
prio = 0
slot-save-path = /mnt/nvme_xpg/models/llama-cpp-slots-save
flash-attn = on
log-verbosity = 4
parallel = 1
threads = 8
threads-batch = 16
metrics = true
slots = true
sleep-idle-seconds = -1

[Qwen4-35B-A3B-UD-Q6_K_XL]
reasoning-preserve = on
chat-template-kwargs = {"reasoning_effort":"xhigh"}
min-p = 0.00
presence-penalty = 0.0
repeat-penalty = 1.0
temperature = 1
top-k = 20
top-p = 0.95
cache-prompt = true
cache-ram = 16384
ctx-size = 409600
cache-type-k = q8_0
cache-type-v = q8_0
device-draft = Vulkan0
spec-draft-n-max = 2
n-gpu-layers-draft = all
draft-p-min = 0
spec-type = draft-mtp
spec-draft-type-v = q8_0
spec-draft-type-k = q8_0
spec-draft-vocab = 98304
spec-draft-sampling = probabilistic
batch-size = 4096
ubatch-size = 4096
n-gpu-layers = all
n-cpu-moe = 40
fit = off
ot = per_layer_token_embd=CPU,blk\.40\.ffn_\w+=Vulkan0
moe-cache-mib = 10240
model = /mnt/nvme_xpg/models/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
device = Vulkan0
load-mode = none
lazy-mode = on
mmproj-offload = false
mmproj = /mnt/nvme_xpg/models/Qwen4-mmproj-F32.gguf
```

</details>

<details>
<summary>Reproduction</summary>

Check the ops against the host reference first. All Vulkan cases must pass. The Q8_0 fill and the CPU share cases are reported as not supported.

```sh
cmake --build build --target test-moe-cache-ops llama-server -j
./build/bin/test-moe-cache-ops
```

Build the request: a 16450-token prompt of generated Python functions.

```sh
python3 - <<'PY' > req.json
import json
txt = "\n".join(f"def func_{i}(x):\n    return x * {i} + {i*7} % 13" for i in range(600))
print(json.dumps({"model": "Qwen4-35B-A3B-UD-Q6_K_XL",
                  "messages": [{"role": "user", "content": "Explain briefly what this code does:\n" + txt}],
                  "max_tokens": 256, "seed": 42, "cache_prompt": False,
                  "chat_template_kwargs": {"reasoning_effort": "low"}}))
PY
```

Run each setting with a fresh server. Use `LLAMA_MOE_CACHE_IN_GRAPH=0` for the host lookup and leave it unset for the lookup within the graph.

```sh
bench() {
    env "$@" ./build/bin/llama-server --models-preset preset.ini --port 18099 > server.log 2>&1 &
    sleep 2
    for r in 1 2 3; do
        curl -s -m 300 localhost:18099/v1/chat/completions -H 'Content-Type: application/json' -d @req.json > r$r.json
        python3 -c "import json,hashlib; d=json.load(open('r$r.json')); t=d['timings']; print(round(t['prompt_per_second'],1), round(t['predicted_per_second'],2), t['draft_n_accepted'], t['draft_n'], hashlib.md5(d['choices'][0]['message']['content'].encode()).hexdigest()[:8])"
    done
    pkill -f "port 18099"; sleep 3
}
bench LLAMA_MOE_CACHE_IN_GRAPH=0
bench
grep "within the graph" server.log
```

</details>

### Speculative Decoding & Model Loading
- **`--spec-draft-vocab N`**: Scores only vocab prefix `[0, N)` plus trailing special tokens in `qwen35` and `qwen4exp` MTP draft steps using views of the existing LM head weight (zero extra memory; ~+8% t/s with `98304` on Qwen3.8 27B UD-Q4_K_XL, 77.2-79.3 -> 84.5-85.6 t/s).
- **Direct I/O bounce buffer**: Probes `O_DIRECT` `pread` into pinned upload buffers and stages through an aligned host bounce buffer + `memcpy` when needed.

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT license
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
