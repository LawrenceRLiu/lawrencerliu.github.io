---
layout: post
title: "[Engine Name]: A Custom Inference Engine for Inkling 2 Mini"
subtitle: "70+ tok/s, 256K context on an RTX 3080 — nearly lossless"
date: 2026-12-01 23:00:00-0800
description: "70+ tok/s, 256K context on an RTX 3080 — nearly lossless. How we built a custom batch-size-1 inference engine for Inkling 2 Mini using a dynamic 2-slab expert cache, ringed DSpark speculative decoding, and position-invariant ClusterKV."
tags: [inference, cuda, systems, llm]
categories: []
giscus_comments: false
related_posts: false
toc:
  sidebar: left
_styles: |
  .post-header .post-description {
    font-size: 1.25rem;
    font-weight: 400;
    color: var(--global-text-color-light);
    margin-top: -0.35rem;
    margin-bottom: 0.9rem;
  }
  .post-content figure {
    margin: 1.75rem 0;
  }
  .post-content figure img {
    background: #ffffff;
    border-radius: 10px;
    border: 1px solid rgba(148, 163, 184, 0.28);
    padding: 6px;
  }
  .post-content figcaption.caption {
    font-size: 0.88rem;
    color: var(--global-text-color-light);
    margin-top: 0.55rem;
    line-height: 1.45;
  }
  .post-content table {
    font-size: 0.9rem;
    margin: 1.25rem 0;
  }
  .draft-placeholder {
    border-left: 4px solid #d97706;
    background: rgba(217, 119, 6, 0.08);
    padding: 0.85rem 1.05rem;
    border-radius: 6px;
    margin: 1.2rem 0;
  }
---

Running strong reasoning models locally on consumer hardware usually forces an uncomfortable trade-off: either settle for a small model that fits comfortably in VRAM, or offload a large Mixture-of-Experts (MoE) checkpoint across PCIe and watch tokens trickle out at single-digit speeds.

When Thinking Machines Lab released **Inkling 2 Mini**, it immediately stood out as a fascinating target for local, batch-size-1 inference. It packs serious reasoning capability into a 26B-parameter looped MoE checkpoint (`15.46 GiB` in Unsloth's `UD-Q4_K_M` GGUF) and ships with a tiny, high-acceptance speculative drafter (**DSpark**). The catch is that my desktop GPU is an **RTX 3080 with 10 GiB of VRAM**. Out of the box, stock `llama.cpp` ran Inkling 2 Mini at **6.3 tok/s**. Even after careful manual layer placement, tuned `llama.cpp` hit a hard ceiling at **~28 tok/s** and **12K context**—and speculative decoding failed to speed it up at all.

This post tells the story of how we built **[Engine Name]** from scratch around the quirks of Inkling 2 Mini's architecture to push that same unchanged `UD-Q4_K_M` checkpoint on the same 10 GiB RTX 3080 to **70+ tok/s** on real reasoning traces and **256K context**—while keeping output distributions nearly indistinguishable from a dense FP16 KV oracle.

---

## What is Inkling 2 Mini?

Inkling 2 Mini is not a standard decoder-only transformer. Almost every major optimization in our engine exists because of four unusual architectural choices baked into its checkpoint (`inkling2_loop`):

1. **Looped execution (24 physical blocks $\rightarrow$ 48 logical layer visits).** The model has 24 physical transformer blocks (`blk.0–23`, hidden dimension $d = 2304$, vocabulary $V = 200{,}058$). Blocks `0–5` run once, the middle 12 blocks (`blk.6–17`) execute **three times** in a loop—communicating across passes via rank-64 message gates and block-wise Attention Residuals (depth mixing)—and blocks `18–23` run once. Every loop pass maintains its own independent KV cache and convolution state. Crucially, **75% of all layer visits (36 of 48) happen inside just 12 physical blocks.**
2. **Fine-grained MoE everywhere.** Every physical block contains **128 routed experts** (FFN width `1152`, softcapped SiTU/SwiGLU activation) with **top-8 routing**. That adds up to `26.07B` total parameters (`24.46B` in experts alone, `3,072` experts total) and **`384` expert evaluations per generated token** (`48` visits $\times$ `8` experts).
3. **Hybrid 5:1 attention, no RoPE, bounded relative bias, sinks, and short convolutions.** Attention uses GQA (`24` query heads, `8` KV heads, `head_dim = 128`) in a `5:1` sliding-window (`W = 1024`) to full-attention pattern: across all 48 visits, `40` are sliding-window and only **`8` are full-attention** (`v5, 11, 17, 23, 29, 35, 41, 47`). Most importantly for long context, Inkling 2 Mini has **no Rotary Position Embeddings (`rope_dim = 0`)**. Instead, positional structure comes from 4-tap depthwise short convolutions (`192` live states across K/V and post-attention/post-MLP) and a learned relative-position bias that drops to **strictly zero beyond distance `1,024`**, paired with learned per-head attention sinks. Beyond 1,024 tokens, keys are completely position-invariant.
4. **Native DSpark speculative drafter.** Inkling 2 Mini pairs with a `481 MiB` (`Q8_0`) 3-layer DFlash drafter (`SWA · Full · SWA`) topped with a rank-256 Markov RNN head. Conditioned on hidden states tapped from four target visits (`v5, v23, v41, v48`), it drafts blocks of 3–7 tokens per step with high acceptance.

{% include figure.liquid loading="eager" path="assets/img/blog/inkling-2-mini/fig1-inkling-architecture.svg" class="img-fluid" zoomable=true caption="<strong>Figure 1.</strong> Inkling 2 Mini executes 24 physical blocks as 48 logical layer visits (3 passes through <code>blk.6–17</code>) with 128-expert top-8 MoE, 5:1 sliding-window-to-full attention, no RoPE, and a 3-layer DSpark speculative drafter." %}

---

## What We Are Working With

Everything in this project targets a single local desktop workstation at **batch size 1** (interactive single-user chat, math reasoning, and local coding agents like OpenCode):

| Component | Specification | Key Constraint |
| --- | --- | --- |
| **GPU** | NVIDIA GeForce RTX 3080 (Ampere, SM 8.6) | **10 GiB GDDR6X** (~760 GB/s); PCIe 4.0 x16 (`19.1–25.3 GB/s` pinned H2D) |
| **CPU** | AMD Ryzen 7 5800X (8 cores / 16 threads) | AVX2, 32 MiB L3; dual-channel DDR4 bandwidth |
| **System RAM** | 30 GiB reported usable DDR4 | Holds host-resident experts + long-context KV slabs |
| **Checkpoint** | `Inkling-2-Mini-UD-Q4_K_M.gguf` (pinned SHA-256) | **`15.46 GiB`** total (`14.09 GiB` experts, `1.27 GiB` non-expert GPU weights) |
| **Drafter** | `dspark-Inkling-2-Mini-Q8_0-mainline.gguf` | `481 MiB` weights (~`555 MiB` total GPU footprint with state) |

We imposed one strict ground rule from day one: **no requantization and no modifying weights.** Every benchmark compares engines on the exact same SHA-256-verified `UD-Q4_K_M` GGUF (`NVFP4` experts at `4.27 MiB` each in `blk.0–19`, `Q5_K`/`Q8_0` experts at `6.17 MiB` each in `blk.20–23`, `Q8_0` attention/LM-head weights).

The core hardware puzzle is simple to state: **the experts alone (`14.09 GiB`) exceed the RTX 3080's `10 GiB` VRAM by more than 4 GiB**, before accounting for attention weights (`1.27 GiB`), DSpark (`0.55 GiB`), KV caches, or CUDA runtime overhead.

---

## Establishing the Baseline: Tuned `llama.cpp`

We pinned upstream `llama.cpp` (`b12651`, commit `f5e6915`) and evaluated on AIME 2026 (`medium` reasoning, Unsloth's recommended `temp = 1.0, top_p = 1.0`, natural stopping).

Out of the box, `llama.cpp`'s automatic memory fitter placed **0 MiB of model weights on the GPU** and reserved `8.4 GiB` for compute scratch, crawling along at **6.3–6.5 tok/s**. Disabling host op offload (`--no-op-offload`), shrinking the prefill microbatch to `64` tokens, and manually overriding tensor placement transformed performance—because Inkling's looped core (`blk.6–17`) accounts for 75% of all layer visits:

| `llama.cpp` Placement (12K ctx, FP16 KV) | Free VRAM | Server Decode | AIME P1 E2E (128 tok) |
| --- | ---: | ---: | ---: |
| Stock auto-fit (all weights on CPU) | 709 MiB | 6.51 tok/s | 25.33 s |
| Last 12 full blocks on CPU | 727 MiB | 10.91 tok/s | 15.32 s |
| Loop-first: 13 full blocks on GPU | 433 MiB | 20.41 tok/s | 7.97 s |
| Loop-first: 11 looped expert blocks + all attn on GPU | 901 MiB | 26.00 tok/s | 6.65 s |
| **Loop-first: all 12 looped expert blocks + all attn on GPU** | **337 MiB** | **28.29 tok/s** | **6.00 s** |

Across the first three AIME 2026 problems (capped at 2,048 tokens), this tuned 12-loop baseline averaged **27.85 tok/s** decode (**~138 tok/s** prefill) and topped out at **12,288 tokens** of FP16 context. Profiling with an `LD_PRELOAD` probe around `ggml_graph_compute` immediately revealed where time went: **45% of every decode step (`15.5 ms` of `33.4 ms`) was spent synchronously executing the 12 outer blocks' experts on the CPU.**

### Why Speculative Decoding Doesn't Speed Up `llama.cpp`

At first glance, speculative decoding with DSpark looks like an easy win—if the GPU is mostly idle while waiting on memory bandwidth, verifying 4–8 tokens in parallel should be almost free.

In a statically offloaded engine, the opposite happens. We measured `libllama` forward latency as we swept verification batch size $N \in \{1, 4, 6, 8, 16\}$, and also built `llama.cpp` PR `#32218` to test DSpark directly:

{% include figure.liquid loading="eager" path="assets/img/blog/inkling-2-mini/fig2-baseline-and-spec-wall.svg" class="img-fluid" zoomable=true caption="<strong>Figure 2.</strong> <em>Left:</em> Static loop-first expert placement peaks at 28.3 tok/s and 12K context in <code>llama.cpp</code>. <em>Right:</em> Verifying <em>N</em> speculative tokens scales the 12 CPU-resident outer expert layers from 15.3 ms (46% of step) to 69.3 ms at <em>N</em>=8 (64%), wiping out speculative speedups." %}

Two walls hit at once:

1. **VRAM collision:** Adding DSpark (`481 MiB` weights + state) overflowed the 12-loop layout by `~300 MiB`, forcing `llama.cpp` to kick `blk.6` back to CPU (`11loop`).
2. **CPU expert scaling:** At `N = 1`, each outer layer runs 8 CPU experts (`15.25 ms` total). At `N = 4`, those 4 tokens route to `20.4` unique experts per outer layer (`42.13 ms`, 59% of the step). At `N = 8`, it's `31.0` unique experts (`69.32 ms`, 64% of the step).

Even though DSpark landed `3.33–3.75` accepted tokens per step on AIME Problem 1 (`temp = 1.0`, `Q8_0` KV), CPU expert compute grew almost as fast as accepted tokens:

| `llama.cpp` PR `#32218` Config (12K, `Q8_0` KV, AIME P1) | Decode (`temp=1.0`) | Decode (greedy) | Mean tok/step |
| --- | ---: | ---: | ---: |
| `nodraft_12loop` (AR baseline) | — | 28.96 tok/s | 1.00 |
| `dspark_11loop_n3` | — | 35.39 tok/s | 2.80 |
| `dspark_11loop_n5` | **29.95 tok/s** | 31.92 tok/s | 3.33 |
| `dspark_11loop_n7` | **28.45 tok/s** | 29.48 tok/s | 3.75 |

At `temp = 1.0`, `n = 5` gained barely 3% and `n = 7` actually went **slower** than autoregressive decoding. Static layer placement and speculative decoding are fundamentally at odds on a 10 GiB card.

---

## Two Hillclimbs: Speed and Context Length

At this point we split development into two explicit tracks:

1. **Part 1 — Hillclimbing Decode Speed:** Push interactive batch-size-1 throughput from `<30 tok/s` into the `70–80+ tok/s` regime by eliminating static CPU expert bottlenecks and unlocking speculative decoding.
2. **Part 2 — Hillclimbing Context Length:** Stretch usable context by more than $20\times$—from `12K` to **`256K` tokens**—without sacrificing our decode speed or degrading model quality.

Both matter, and on a 10 GiB GPU they fight directly over the same scarce VRAM. A fast 12K engine runs out of room mid-thought on hard AIME problems (several of which think for 17K–32K tokens) and can't hold a multi-file coding agent session. Conversely, a 256K engine that drains VRAM into KV caches starves the expert cache and falls back to sluggish CPU speeds. Solving one without breaking the other is the central engineering challenge of this project.

---

## Starting the Custom Engine: Fighting 9,972 Launches per Token

To prototype custom caching, speculative verification, and sparse KV layouts quickly, we started from Hugging Face Transformers' `Inkling2LoopForCausalLM` bound directly to packed `ggml` GGUF matrices—keeping the exact same 12-loop GPU / 12-outer CPU placement and verifying full-vocabulary numerical parity against `libllama` at every step. Our first working eager forward ran at a humbling **5.57 tok/s** (`179.4 ms/token`, versus `33.4 ms/token` for tuned `llama.cpp`).

Nsight profiling made the culprit obvious. On a warmed decode step, actual GPU kernel execution occupied only `26.4 ms` and synchronous CPU experts took `16.2 ms`. The remaining **`~130 ms` was pure Python/ATen host overhead**: `9,972` direct CUDA kernel launches, `1,276` device-wide synchronizations, and `1,877` async device-to-device copies per single token. Exclusive component timing on our early async+graph build (`127.4 ms/token`, Figure 3A) showed the cost spread thinly across hundreds of tiny ops: `192` attention projections (`24.9 ms`), `192` 4-tap short convolutions (`20.4 ms`), `48` relative-position biases (`11.7 ms`), `48` attention/sink bodies (`11.4 ms`), and `154` RMSNorm calls (`8.4 ms`, each issuing 6 separate PyTorch kernels).

{% include figure.liquid loading="eager" path="assets/img/blog/inkling-2-mini/fig3-eager-to-graphs-profiling.svg" class="img-fluid" zoomable=true caption="<strong>Figure 3.</strong> <em>Left:</em> Exclusive host-attributed timing of our early 127.4 ms decode step showed overhead fragmented across hundreds of tiny ops. <em>Right:</em> Fusing short convolutions, RMSNorm, packed projections, and capturing all-loop plus outer-attention CUDA graphs cut direct launches from 9,972 to 124 and brought latency within 4.7 ms of tuned <code>llama.cpp</code>." %}

Over a tight sequence of parity-verified passes—checking bitwise-identical logits against our PyTorch control across every change—we systematically collapsed that host overhead:

- **Async packed projections + shared-pool PyTorch graphs + sink-aware ggml Flash Attention:** Eliminated `1,275` of `1,276` device syncs and brought step time from `179.4` $\rightarrow$ `125.5 ms`.
- **Custom fused CUDA kernels for 4-tap short convolutions and bitwise-identical RMSNorm:** Replaced `176` static convolution call trees and `154 × 6` RMSNorm kernels with single-kernel launches (`125.5` $\rightarrow$ `112.0` $\rightarrow$ `98.9 ms`).
- **Packed `Q8_0` attention projections + fixed in-place FP16 KV + native GPU MoE:** Merged Q, relative-bias, output-gate (and K/V where inputs match) rows from `240` packed matvecs down to `104`, shared Torch device buffers with `ggml`, and fused softcapped SiTU + scaling (`98.9` $\rightarrow$ `77.4 ms`).
- **Growing-context whole-region CUDA graphs:** Captured all 36 visits of the GPU-resident loop core (`blk.6–17`) into **one single CUDA graph** (`77.4` $\rightarrow$ `46.5 ms`), then captured the 12 outer layers' attention blocks between CPU expert calls (`46.5` $\rightarrow$ **`38.1 ms`**, `124` direct launches), with automatic 256-key bucket recapture and wrap-around chronological ring copies across the 1,024-token sliding window.

That brought our custom engine within `4.7 ms` of `llama.cpp` while keeping a hackable Python + C++/CUDA runtime. We then wired in our native **DSpark** drafter (with batched `N = 1..8` CUDA verify kernels and exact KV + 192 short-conv state rollback). On the static 12-loop layout, 3-prompt AIME decode moved from `27.85` $\rightarrow$ **`32.78 tok/s`**—confirming our diagnosis: until we fixed the **`38.8 ms/step` (`46.6%`)** spent on static CPU outer experts, we were stuck in the low 30s.

---

## The Big Speed Unlock: A Dynamic 2-Slab GPU Expert Cache

Static layer placement treats all 128 experts in a layer as equally important. In reality, MoE routing is dramatically skewed and temporally local.

We logged routing traces across `2,692` tokens of diverse non-AIME workloads (math, C++ concurrent LRU implementation, algebra proof, and a held-out Raft linearizability debugging trace). On the held-out sequence:
- The **top 50% of experts carry `87.9%` (`blk.0–5`), `93.8%` (`blk.6–17`), and `96.7%` (`blk.18–23`)** of all activations.
- **Temporal & loop locality is huge:** adjacent tokens reuse `40.1%` (outer) to `45.5%` (looped) of top-8 experts, and the same token reuses **`62.3%`** (`Pass 1 → Pass 2`) and **`52.6%`** (`Pass 2 → Pass 3`) of experts across loop iterations.
- Across an 8-token speculative verify window, each layer touches only `31.0 / 128` unique outer experts (versus `51.6` under uniform routing) and `41.1 / 128` looped experts across all three passes combined.

Keeping 12 whole layers statically on GPU means dedicating precious VRAM to cold, rarely-touched looped experts while taking a **guaranteed 100% cache miss rate** on every single outer-layer expert.

### Unified Per-Expert Caching with Decaying-LFU

We replaced static layer placement with a **unified, dynamic 2-slab GPU expert cache** spanning all 24 physical layers (`--expert-cache-mib 6500` in Part 1, later standardized to `6000 MiB` for 256K):
- **Slab A (`NVFP4`, `blk.0–19`):** `1,241` fixed-size `4.27 MiB` slots.
- **Slab B (`Q5_K`/`Q8_0`, `blk.20–23`):** `194` fixed-size `6.17 MiB` slots.

One subtle detail mattered immediately: **plain LRU thrashes under speculative decoding.** When a single verify step evaluates $N = 8$ tokens across all 48 visits, it touches hundreds of distinct experts in one sweep. Below `5 GiB`, a plain LRU cache evicts genuinely hot experts before the next step even finishes (Figure 4A).

Switching the eviction policy to **Decaying-LFU weighted by visits per MiB** (`decay = 0.92` per step, `3×` weight for looped blocks since each cached looped expert serves 3 visits per token, plus a `1.15×` hysteresis threshold before evicting an incumbent) completely eliminated thrashing. Promotions happen asynchronously on a dedicated non-blocking `copy_stream` (later gated on DDR4-idle windows so PCIe DMA never stalls CPU miss threads, dropping main-thread promotion overhead from `10.5 ms` $\rightarrow$ `0.15 ms/step`), and CPU misses are **compacted per token** (`max_k_miss` instead of always running `TOP_K = 8`) while overlapping with GPU slab execution.

{% include figure.liquid loading="eager" path="assets/img/blog/inkling-2-mini/fig4-dynamic-expert-cache.svg" class="img-fluid" zoomable=true caption="<strong>Figure 4.</strong> <em>Left:</em> On held-out non-AIME routing traces, Decaying-LFU avoids plain LRU's speculative thrashing and far outperforms static layer placement; live AIME N=4 achieves 96.5% GPU hits. <em>Right:</em> The Part 1 speed hillclimb on 3-prompt AIME 2026, from 27.9 tok/s (<code>llama.cpp</code>) to 83.2 tok/s steady decode." %}

### Why It Pairs So Well with Speculative Decoding

The dynamic expert cache and DSpark speculative decoding reinforce each other in two compounding ways:

1. **Collapsing the CPU wall:** On 3-prompt AIME 2026 (`spec_draft = 3`, $N = 4$), the 6.5 GiB dynamic cache immediately achieved a **96.5% GPU expert hit rate**—with **`62.6%` of all layer visits experiencing zero CPU misses**. CPU expert time fell `3.5×` overnight, from `38.8 ms/step` (`46.6%`) to `11.1 ms/step` (`20.0%`), jumping steady decode from `32.78` $\rightarrow$ **`49.81 tok/s`** (`+78%` over tuned `llama.cpp`).
2. **Amortizing GDDR6X reads via expert-grouped CUDA MoE:** Under speculative verification ($N = 4$ or $8$), multiple draft tokens in the same batch frequently route to the *same* GPU-cached expert slot. Standard per-token GEMV (`ggml_cuda_mul_mat_vec_q`) reloads that `4.27 MiB` weight matrix from GDDR6X separately for each token. We wrote custom **expert-grouped CUDA `dp4a` MoE kernels** (`NVFP4`, `Q5_K`, `Q8_0`) that coalesce all batch tokens sharing a GPU slot and read each active expert matrix **once**—cutting GDDR6X expert weight traffic by **`1.92×` at `N = 4`** and **`2.72×` at `N = 8`**, while skipping missed slots completely. That single kernel pushed 3-prompt AIME steady decode from `50.74` $\rightarrow$ **`59.75 tok/s`**.

| Milestone (3-Prompt AIME 2026, `temp=1.0`, FP16 KV, `6.5 GiB` Cache) | Pooled Steady Decode | Aggregate E2E | CPU Experts / Step | GPU Hit Rate |
| --- | ---: | ---: | ---: | ---: |
| Tuned `llama.cpp` 12-loop (AR) | 27.85 tok/s* | 27.20 tok/s | 15.5 ms | 75.0% (static) |
| Custom + DSpark `sd=3`, static 12-loop | 32.78 tok/s | 31.24 tok/s | 38.8 ms (46.6%) | 75.0% (static) |
| **+ Dynamic 2-Slab Cache (`6.5 GiB`)** | **49.81 tok/s** | **43.54 tok/s** | **11.1 ms (20.0%)** | **96.5%** |
| + Fused pre/post-MoE segment graphs + GPU prefill | 50.74 tok/s | 47.26 tok/s | 11.3 ms | 96.6% |
| + Expert-grouped CUDA MoE + DDR4-idle promoter | 59.75 tok/s | 54.89 tok/s | — | ~96.5% |
| **+ 49-Graph Verify Chain + AVX2 CPU NVFP4 MoE** | **81.96 tok/s** | **72.90 tok/s** | — | ~96.5% |
| **+ Batched PCIe Prefill + Direct MMQ** | **83.16 tok/s** | **78.15 tok/s** | — | ~96.5% |

<p style="font-size:0.84rem; color:var(--global-text-color-light); margin-top:-0.6rem;"><em>*Full-request server decode for <code>llama.cpp</code>; all custom runs report pooled steady-state decode after 16 warm-up steps.</em></p>

---

## Side Quest: Why Expert Prediction Didn't Pay Off

With `11 ms/step` still spent on the remaining `3.5%` CPU misses (and more under tighter `4.5 GiB` long-context budgets), an obvious question arose: **can we predict upcoming layers' experts early and prefetch misses over PCIe before we reach them?**

On paper, the numbers looked phenomenal. We collected `24` diverse non-AIME sequences (`12,427` tokens) and trained lightweight lookahead-2 and mid-loop tail predictors (`2304 → 128` linear probes, `29.8 MiB` in FP16—which actually beat bottleneck MLPs on held-out recall: **`R@8 = 73.8%`**, **`R@16 = 89.8%`**, **`R@24 = 94.5%`**). In offline simulation, prefetching predicted misses cut CPU miss rates by **`-66.1%`** at `6.2 GiB` (`8.21% → 2.78%`) and **`-60.2%`** at `4.5 GiB` (`14.85% → 5.92%`).

We built the full hardware implementation: wired the probes directly into our `pre_moe` CUDA graphs, pinned host weights for zero-copy `CUDA_Host` PCIe DMA (`~25 GB/s`), and added a 3-bank `159 MiB` ping-pong staging buffer with zero-PCIe D2D promotion.

Then we measured real wall-clock latency—and the simulated win almost vanished:

- **Saturation at `6.5 GiB`:** The Decaying-LFU cache was already hitting `95.9%`. Cutting misses by `25%` only nudged decode from `51.32` $\rightarrow$ **`51.86 tok/s`** (`+1.0%`).
- **Probe overhead + DDR4 contention at `4.5 GiB`:** Just running the in-graph linear probes and syncing top-k IDs added `+1.51 ms/step`. Aggressive thresholds (`logit_threshold <= +1.0`) issued `42–55` PCIe DMAs per step whose **DDR4 memory-bandwidth contention** with the Ryzen's CPU miss threads ate up almost all CPU savings. Tuning confidence gating to `logit_threshold = +2.0` trimmed CPU miss time by `4.57 ms/step` (`28.15 → 23.58 ms`), netting only **`-1.98 ms/step` (`+2–3%`)** end-to-end.
- **Painful operational cost:** Zero-copy `CUDA_Host` DMA required pinning all `15 GiB` of experts into host RAM (`LLAMA_LOAD_MODE_NONE`), blowing up cold server startup from **`4 seconds` to `45 seconds`**.

We ran a similar sanity check on **mid-depth Tuned Lens early-rejection** for speculative drafts and hit a textbook "scissors trap": early in the forward pass where compute remains (`v17`/`v29`), the looped model hasn't converged (`0.65–0.69` ROC-AUC vs DSpark's own Depth-0 probability at `0.849` ROC-AUC); by `v44` where the lens surpasses DSpark (`0.886` AUC), `91%` of the forward pass is already done and even a zero-latency oracle caps at `+0.5–1.5%`. Both experiments were kept cleanly off by default so complexity stays low and VRAM stays dedicated to the expert cache.

---

## Further Speed Optimizations (59.8 → 83.2 tok/s)

Three focused systems passes closed the remaining gap in Part 1:

1. **49-graph verify chain, fused loop kernels, and graphed DSpark (`4f016b7`):** Instead of returning to Python between every visit, we chained the entire 48-visit verify forward plus output head into pre-captured segment graphs, fused Inkling's loop message gates and Attention Residuals into custom CUDA kernels (`fused_loop_ops.cu`), and captured DSpark's own 3-layer draft forward into CUDA graphs.
2. **Expert-grouped AVX2 CPU NVFP4 MoE (`cpu_nvfp4_moe.cpp`):** Even with `96.5%` GPU hits, the `3.5%` CPU misses still mattered—and `ggml`'s generic CPU path wasn't specialized for compacted, multi-token NVFP4 misses. Writing an expert-grouped AVX2 kernel (`vpmaddubsw` + `vfmadd231ps` over only the missed `(token, expert)` pairs) combined with the 49-graph chain delivered a massive **`+37.2%` jump** on 3-prompt AIME: **`59.75 → 81.96 tok/s`** steady decode (`72.90 tok/s` E2E), and pushed **pure autoregressive decode (`sd = 0`) to `60.12 tok/s`**—faster than our speculative engine had been one commit earlier!
3. **Batched PCIe prefill MoE + direct MMQ (`b9a8a10`):** During long prefills (`chunk = 512`), every expert gets touched, making CPU MoE the bottleneck (`~138 tok/s` in `llama.cpp`). Streaming uncached experts in batches over PCIe onto GPU scratch slabs and running fused MMQ kernels cut AIME prefill **`2.10×`** (`1,867 → 888 ms`, lifting 3-prompt AIME to **`83.16 tok/s` steady / `78.15 tok/s` E2E**) and accelerated cold LongBench-v2 prefill **`3.37×`** over `llama.cpp` (`456–476 tok/s` vs `138–142 tok/s`).

*(We also tested lossless confidence-gated `{4, 8}` dynamic speculative bucketing, `--spec-conf 0.65`, which gave `+4.5%` at tight `4.5 GiB` budgets, while fixed `sd = 3` remained fastest at `6.0–6.5 GiB`.)*

---

## Part 2: Climbing Context from 12K to 256K

With speed solved at short context, we turned to Part 2. The VRAM budget math on a 10 GiB RTX 3080 makes the problem stark (Figure 5A):

- Fixed non-expert weights (`1.28 GiB`) + DSpark (`0.55 GiB`) + 40 sliding-window KV caches (`0.11 GiB` in `Q8_0`) + CUDA graphs/scratch (`0.45 GiB`) = **`2.39 GiB`**.
- To preserve 70+ tok/s decode, we locked the dynamic expert cache at **`6.00 GiB`**.
- That leaves roughly **`1.0–1.5 GiB` of VRAM** for all 8 full-attention KV caches and safety margin.

Meanwhile, storing 256K tokens of dense **FP16** KV across 8 full-attention layers takes **`8.70 GiB`**, and `llama.cpp` also tried to materialize `3.19 GiB` of full-context attention masks (`19.9 GiB` total!). Even compressing KV to **`Q8_0`** still needs **`4.35 GiB`** at 256K—more than 3× our remaining VRAM.

{% include figure.liquid loading="eager" path="assets/img/blog/inkling-2-mini/fig5-vram-budget-256k.svg" class="img-fluid" zoomable=true caption="<strong>Figure 5.</strong> <em>Left:</em> Dense FP16 (19.9 GiB) and dense Q8_0 (12.7 GiB) both blow past the RTX 3080's 10 GiB ceiling at 256K; Q8_0 + ClusterKV fits comfortably at 8.7 GiB while preserving the full 6.0 GiB expert cache. <em>Right:</em> O(1)-VRAM Host-Streamed Far/Near prefill stays flat at 409–476 tok/s through 64K (3.3× faster than <code>llama.cpp</code>)." %}

### The Smaller Gains First

Before touching sparse attention, we knocked out three strictly lossless (or near-lossless) memory walls:

1. **`Q8_0` KV Cache (`-46.9%` KV VRAM):** Implemented exact ggml `block_q8_0` CUDA quantize/write/gather kernels (`34 B / 32 elements = 136 B / head-token`, `17.0 MiB / 1K` full-attention tokens), wired straight into `ggml_flash_attn_ext`. That doubled usable dense context immediately with `8/8` top-1 parity vs FP16 KV (`KL <= 0.0014` at short context).
2. **Ring-buffered DSpark KV (`<= 64 MiB` forever):** Bounded DSpark's 2 SWA layers to `1,040` tokens and its 1 full-attention layer to a `16,384`-token ring with on-the-fly RoPE past 16K.
3. **`O(1)`-VRAM Exact Far/Near Flash Attention & Host-Streamed Prefill:** Remember that Inkling 2 Mini's learned relative bias is **strictly zero for all keys at distance $\ge 1,024$**. We split prefill attention into:
   - **Far (`0 .. pos - 1024`):** zero attention mask bytes! Evaluated via 2K-chunked Q8_0 dequantization (`<= 16 MiB` scratch) + unmasked native FlashAttention-2.
   - **Near (`pos - 1024 .. visible`):** bounded FP16 bias (`<= 36 MiB` forever) + memory-efficient attention.
   - **Exact 3-way FP32 LSE merge (`Far + Near + virtual sink`):** By keeping the virtual sink in FP32 instead of baking `bias - sink` (values up to `13.8`) into an FP16 additive mask, numerical error against an FP32 reference dropped **`31×`** (`max 0.0054` vs `0.168`)!
   - By evicting completed Far `Q8_0` blocks to pinned Host RAM (`16.6 MiB / 1K` $\rightarrow$ `4.25 GiB` at 256K) and double-buffer streaming them back on `copy_stream` overlapped with FlashAttention-2, **prefill KV VRAM stays constant at `34.9 MiB` all the way to 256K**—sustaining `443.8 tok/s` at 8K, `437.1 tok/s` at 16K, `429.8 tok/s` at 32K, and `408.9 tok/s` at 64K (Figure 5B).

### The Big Gain: Position-Invariant ClusterKV

Host-streamed prefill solved prefill VRAM, but during decode we cannot stream `4.25 GiB` of host KV over a `25 GB/s` PCIe bus on every token—that alone would take `170 ms/token` (`<6 tok/s`). We need sparse attention for the 8 full-attention layers.

#### Why Semantic Clustering Over Contiguous Pages (Quest) or Vanilla ClusterKV?

Most sparse KV methods—such as **Quest**—partition the KV cache into contiguous temporal pages and track per-page min/max key bounds. That works well for RoPE models, where keys rotate with position and only nearby tokens stay aligned, but mixing unrelated sentences or code symbols inside one contiguous page loosens the bounding boxes and wastes retrieval budget.

Inkling 2 Mini hands us a gift: **no RoPE (`rope_dim = 0`) and zero relative bias beyond distance 1,024.** Far keys are strictly **position-invariant**. Whether a variable definition or mathematical identity appeared 2,000 tokens ago or 200,000 tokens ago, its key vector points in the exact same direction. That makes per-head semantic clustering (**ClusterKV**) dramatically tighter than contiguous paging.

However, we also departed from vanilla ClusterKV in three critical ways (Figure 6):

1. **Exact FP16 Local-1K Ring in VRAM:** The most recent `1,024` tokens stay dense in FP16 VRAM with Inkling's exact learned relative-position bias and rollback safety for DSpark. Older tokens are evicted into far clusters in deferred batches of `256`.
2. **VRAM LRU Cache of Hot Clusters Backed by `Q8_0` Host Slabs:** All far tokens are clustered per KV head on GPU via streaming Euclidean K-means (target size $B = 32$, local 2-means split at $B_{\max} = 64$, hard cap $C_{\max} = 4096$ with cold-pair cosine merge). Exact far K/V tensors live packed by cluster in pinned Host RAM in **`Q8_0`** (`4.25 GiB` at 256K), while a fixed **64-slot FP16 VRAM LRU cache per head** holds the active working set (`~256 MiB` total across all 8 full-attention layers). Consecutive decode steps hit the same semantic clusters **`~85.6%` of the time**, requiring zero PCIe traffic.
3. **Far-Cold Cluster Summaries + Exact 4-Way FP32 LSE Merge:** Vanilla top-$k$ cluster selection drops all unselected clusters completely (`cold = False`), distorting the softmax denominator and discarding diffuse background context. Because we already keep every cluster's key centroid $k_c$, mean value $v_c$, and token count $n_c$ in VRAM, **every unselected cold cluster still participates in attention as a weighted summary $(k_c, v_c)$ with logit bias $+\log(n_c)$**. We combine all four sources—**Local 1K + Far-Hot Exact Tokens ($k = 1024$) + Far-Cold Summaries + Virtual Sink**—in an exact FP32 online-softmax 4-way Log-Sum-Exp merge.

{% include figure.liquid loading="eager" path="assets/img/blog/inkling-2-mini/fig6-cluster-kv-architecture.svg" class="img-fluid" zoomable=true caption="<strong>Figure 6.</strong> ClusterKV exploits Inkling 2 Mini's position-invariant far keys: dense Local-1K in FP16 VRAM, top-<em>M</em> exact far clusters via a 64-slot C++ VRAM LRU backed by Host <code>Q8_0</code> slabs, Far-Cold cluster summaries weighted by +log(<em>n<sub>c</sub></em>), and learned virtual sinks merged in one fused FP32 online-softmax CUDA kernel." %}

#### Nearly Lossless Quality: Multi-Domain KL Divergence Evals

To verify that ClusterKV truly preserves Inkling 2 Mini's distribution—not just toy passkey recall—we ran teacher-forced next-token KL divergence evaluations across **six diverse 4K–16K domains** (LongBench-v2 Code Repository Understanding, Literary, Many-Shot ICL, Dialogue, Multi-Doc QA, and SWE-Agent Tool-Calling trajectories).

*Note: All subsequent speed optimizations to ClusterKV (our fused CUDA kernel, C++ flat-array LRU, and fused routing/dequant-scatter) implement the exact same `k = 1024, B = 32, B_max = 64, cold = True` math to `~1.3e-6` mean attention diff, so these KL tables remain valid for the final engine.*

First, comparing ClusterKV variants against an **Exact Dense `Q8_0` KV Oracle** (`768` evaluated tokens across all 6 domains):

| ClusterKV Config (vs Dense `Q8_0` Oracle) | Mean KL | Median KL | p95 KL | p99 KL | Top-1 Agree | Top-5 Overlap | LRU Hit % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `k = 256, B = 32, cold = True` | 0.0086 | 0.0000 | 0.0339 | 0.1160 | 97.3% | 91.7% | 89.8% |
| `k = 512, B = 32, cold = True` | 0.0038 | 0.0000 | 0.0173 | 0.0636 | 97.5% | 92.9% | 89.3% |
| `k = 512, B = 16, cold = True` | 0.0026 | 0.0000 | 0.0124 | 0.0367 | 98.0% | 93.4% | 88.9% |
| **`k = 1024, B = 32, cold = True` (shipped)** | **0.0018** | **0.0000** | **0.0078** | **0.0262** | **98.4%** | **94.2%** | **85.6%** |
| `k = 1024, B = 32, cold = False` (no summaries) | 0.0031 | 0.0000 | 0.0148 | 0.0315 | 98.3% | 92.9% | 85.5% |

Adding Far-Cold summaries cuts mean KL nearly in half (`0.0031 → 0.0018`) and slashes p95 KL by `47%` (`0.0148 → 0.0078`) at almost zero latency cost.

Even more telling is the end-to-end comparison against a **Dense FP16 KV Oracle** (`640` evaluated tokens across 5 real 4K–8K domains):

| System (all vs Dense FP16 KV Oracle) | Mean KL | Median KL | p95 KL | p99 KL | Top-1 Agree | Flip Rate | Top-5 Overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense `Q8_0` KV (no clustering) | 0.0112 | 0.0001 | 0.0357 | 0.0886 | 98.0% | 2.0% | 91.4% |
| `Q8_0` + ClusterKV (`k = 512, B = 16, cold = True`) | 0.0124 | 0.0001 | 0.0433 | 0.0931 | 97.3% | 2.7% | 90.1% |
| `Q8_0` + ClusterKV (`k = 1024, B = 32, no-cold`) | 0.0091 | 0.0001 | 0.0398 | 0.1086 | 97.7% | 2.3% | 90.3% |
| **`Q8_0` + ClusterKV (`k = 1024, B = 32, cold = True`)** | **0.0082** | **0.0001** | **0.0391** | **0.0871** | **98.6%** | **1.4%** | **90.9%** |

Combined `Q8_0 + ClusterKV (k = 1024, B = 32, cold = True)` achieves **`0.0082` mean KL** (`0.0001` median KL, **`98.6%` top-1 agreement**) against Dense FP16 KV—actually **beating Dense `Q8_0` KV (`0.0112`)** because ClusterKV keeps the Local-1K window in FP16 and merges the virtual sink in FP32! For context, `0.0082` nats is **`2×–6×` smaller** than the `~0.015–0.05` mean KL introduced by `UD-Q4_K_M` weight quantization itself. On Needle-in-a-Haystack retrieval across 16K, 32K, and 64K contexts (at 20%, 25%, 50%, and 80% depths), it achieved **100% verbatim passkey recall**.

---

## Making ClusterKV Acceptably Fast

Our first PyTorch ClusterKV prototype proved the math, but ran at just **`8.4 tok/s`** at 16K context because it bypassed `LoopGraph` and did pure-Python cluster gathers. Turning ClusterKV into a production-speed path took three engineering iterations (Figure 7B):

1. **`LoopGraph` + DSpark + `Q8_0` Host Slabs:** We split the 8 full-attention visits cleanly around ClusterKV (`pre_g` CUDA graph $\rightarrow$ `ClusterKV.append_local + attend` $\rightarrow$ `post_g` CUDA graph $\rightarrow$ `cached_experts`), switched Host RAM slabs from FP16 to `Q8_0` (`2×` less RAM and PCIe traffic), and enabled DSpark `sd = 3`. 16K decode jumped **`4.9×`** (`8.4 → 41.2 tok/s`), with PCIe fetch overhead down to just `0.83 ms/token`.
2. **Single-pass Fused CUDA Attention (`inkling_cluster_attend_f16`):** PyTorch's `attend()` was still copying `64 MB/step` of gathered hot clusters across VRAM. We wrote a single-pass FP32 online-softmax CUDA kernel (`grid(H_q = 24, T)`, 8 warps/block, vectorized `half2` loads) that reads the Local ring, follows indirect VRAM LRU slot pointers for Far-Hot clusters with zero copies, skips cold V loads whenever $s \le m - 25$, and fuses the virtual sink. That cut 8-layer `attend()` **`3.65×`** (`11.18 → 3.06 ms/step` for `T = 4`), lifting 16K decode to **`46.6 tok/s`** and 64K decode **`+93%`** (`22.8 → 44.0 tok/s`).
3. **C++ Flat-Array LRU (`ClusterFastLayer`) + 4 Fused CUDA Kernels + `evict_batch = 256`:** Profiling long AIME problems at 12K context still exposed `12.67 ms/step` of ClusterKV overhead (`5.41 ms` eager routing & 8 `tolist()` syncs, `3.79 ms` Python dict LRU, `3.46 ms` online `evict_batch = 64` splits). We moved all LRU tables and miss DMA staging into C++ (`csrc/cluster_lru.h`), added 4 fused CUDA kernels (direct FP32-query centroid scoring, single-kernel top-$M$, fused `dequant_scatter_q8_slabs_f16` writing misses straight into VRAM slots, and zero-copy `attend_into`), and raised `evict_batch` from `64` to `256` (`4×` fewer online splits).

{% include figure.liquid loading="eager" path="assets/img/blog/inkling-2-mini/fig7-cluster-kv-optimization.svg" class="img-fluid" zoomable=true caption="<strong>Figure 7.</strong> <em>Left:</em> Against a Dense FP16 KV oracle across 5 real domains, <code>Q8_0 + ClusterKV (k=1024, cold=True)</code> achieves 0.0082 mean KL and 98.6% top-1 agreement—beating Dense <code>Q8_0</code> KV and staying far below weight quantization error. <em>Right:</em> Engineering ClusterKV from an 8.4 tok/s prototype to 48.6 tok/s steady at 17.6K and 43.8 tok/s at 76K." %}

The final C++ + CUDA pass slashed total 12K ClusterKV overhead **`4.21×`** (`12.67 → 3.01 ms/step`):

| ClusterKV Speed Benchmark (`6000 MiB` Cache, `Q8_0`, `sd=3`) | Before (`dbc8aef`) | **After (`ClusterFastLayer`)** | Improvement |
| --- | ---: | ---: | ---: |
| 12K Full-Model ClusterKV (`append` / `attend` / **total**) | 3.46 / 9.20 / **12.67 ms/step** | **0.63 / 2.38 / 3.01 ms/step** | **`4.21×` faster (`-9.66 ms/step`)** |
| AIME 2026 Problem #10 (handoff @ `4K`, `7,163` tok) | 63.1 tok/s (`44.8 ms/step`) | **72.0 tok/s (`39.0 ms/step`)** | **`+14.1%`** (fetch `0.25 ms/step`) |
| 16K–17.6K Prompt (full / steady decode, Needle PASS) | 39.4 / 46.6 tok/s (`786 MiB`) | **46.4 / 48.6 tok/s (`634 MiB`)** | **`+17.8%` full** (fetch `0.57 ms/step`) |
| 64K–76.1K Prompt (full / steady decode, Needle PASS) | 34.8 / 44.0 tok/s (`821 MiB`) | **39.5 / 43.8 tok/s (`701 MiB`)** | **`+13.5%` full** @ +15% ctx |

We also added a **mid-decode handoff at `4,096` tokens**: short prompts start on the zero-overhead dense `Q8_0` path and seamlessly cluster into `ClusterKV` only if a long chain-of-thought crosses `4,096` tokens. Finally, we verified the full **256K (`262,144`-token)** 8-layer Host-Stream + ClusterKV pipeline on the RTX 3080 (`34.9 MiB` prefill KV VRAM, `296.1 MiB` post-build VRAM / `460 MiB` peak, `10.12 GiB` Host RSS), and wrapped everything into an OpenAI-compatible server (`inkling-serve`) with fail-fast memory checks, native tool calling, and a bounded `100 GiB` on-disk LRU Radix Tree (`./prev_convos`) for multi-turn OpenWebUI and OpenCode sessions.

---

## Final Performance (V0 Placeholder)

<div class="draft-placeholder">
  <strong>V0 Placeholder Notice:</strong> The table below reports the patched re-run of the <strong>5 longest / stress-test AIME 2026 problems (P15, P24, P28–P30)</strong> served end-to-end over HTTP/SSE through <code>inkling-serve</code> under the unified 256K deployment profile (<code>--expert-cache-mib 6000 --kv-cache-type q8_0 --cluster-kv --spec-draft 3 --ctx-len 262144</code>). Full 30-problem AIME 2026 numbers and non-math agentic coding (SWE-agent) benchmarks will be filled in here in the next draft.
</div>

Even on extreme `17K–32K` chain-of-thought generations—contexts that OOM `llama.cpp` by more than `2×`—the unified 256K server sustains **`55.7–73.5 tok/s` decode** with zero `NaN`s across all saved disk snapshots and `4/5` correct answers (with only P15 hitting the `32,768`-token generation ceiling):

| AIME 2026 Problem (HTTP/SSE, 256K Profile) | Output Tokens | Wall Time | E2E / Decode Speed | Finish Reason | Result | Disk Snapshot Audit |
| --- | ---: | ---: | ---: | --- | --- | --- |
| **Problem 15** | 32,768 | 560.7 s | 58.4 / **58.6 tok/s** | `length` | Cap hit (gt `83`) | `790.9 MB`, `max_c = 899`, `0` NaNs |
| **Problem 24** | 3,800 | 54.2 s | 70.1 / **73.5 tok/s** | `stop` | **`669` (PASS)** | — (below 4K handoff) |
| **Problem 28** | 17,301 | 311.8 s | 55.5 / **55.7 tok/s** | `stop` | **`107` (PASS)** | `503.8 MB`, `max_c = 442`, `0` NaNs |
| **Problem 29** | 28,731 | 505.2 s | 56.9 / **57.1 tok/s** | `stop` | **`157` (PASS)** | `715.3 MB`, `max_c = 763`, `0` NaNs |
| **Problem 30** | 29,156 | 481.1 s | 60.6 / **60.9 tok/s** | `stop` | **`393` (PASS)** | `722.1 MB`, `max_c = 754`, `0` NaNs |

Putting the full journey side by side on the exact same RTX 3080 10 GiB and unchanged `UD-Q4_K_M` checkpoint:

| Metric | Stock `llama.cpp` | Tuned `llama.cpp` | **[Engine Name] (Unified 256K Profile)** |
| --- | ---: | ---: | ---: |
| **Max Context Length** | 12K | 12K | **256K (`21.3×`)** |
| **Cold Prefill Speed (512–8K / 64K)** | — | ~138 tok/s / OOM | **444–476 tok/s (`3.3×`) / 409 tok/s** |
| **Short/Medium Decode (<4K–8K)** | 6.3 tok/s | 27.9 tok/s | **72–83 tok/s (`~2.6–3.0×`)** |
| **Long-Context Decode (17K–32K / 76K)** | OOM | OOM | **56–61 tok/s (AIME) / 44 tok/s (76K)** |
| **Fidelity vs Dense FP16 KV (5 Domains)** | — | Exact FP16 (≤12K) | **`0.0082` mean KL (`98.6%` top-1)** |

---

## Takeaways

Building a model-specific inference engine for a single consumer GPU turned out to be an exercise in listening closely to both the hardware and the architecture:

- **Layer-level offloading leaves massive performance on the table for MoE.** Treating 128 experts per layer as an indivisible unit forced static `llama.cpp` into a CPU wall that also killed speculative decoding. Dynamic per-expert Decaying-LFU caching + expert-grouped CUDA kernels turned DSpark from a `0%` wash into a `2.5–3×` multiplier.
- **Offline simulations lie when memory bandwidth is shared.** Our linear expert predictor cut simulated misses by `60–66%`, yet DDR4 bandwidth contention and launch overhead erased almost all real-world speedup. Always benchmark on real silicon before shipping complexity.
- **Exploit every architectural invariant.** Inkling 2 Mini's lack of RoPE and bounded `1,024`-token relative bias made position-invariant ClusterKV + exact Far/Near Host-Streamed prefill not just possible, but *more* numerically accurate than dense `Q8_0` KV with baked FP16 sinks.

*[Placeholder for closing links: GitHub repository link, reproduction commands, and full 30-problem AIME + SWE-agent benchmark addendum to be added in V1.]*
