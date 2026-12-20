# Interpretation

*[Version française](findings.fr.md)*

This document deliberately separates three things: what this campaign measured,
what the book measured, and what was not reproduced at all.

Every figure quoted here comes from [`results/summary.csv`](../results/summary.csv)
and the logs in [`results/raw/`](../results/raw/), produced on a 46 GB L40S with
vLLM 0.29.0.

## 1. The memory profile reproduces to within 1 %

| Measurement | This repo | Book | Gap |
|---|---|---|---|
| `base` weights | 27.52 GiB | 27.5185 GiB | identical |
| `base` KV cache | 11.06 GiB | 11.00 GiB | +0.5 % |
| `base` cacheable tokens | 72,496 | 72,064 | +0.6 % |
| `base` max concurrency | 1.77× | 1.76× | +0.6 % |
| `awq` weights | 9.44 GiB | 9.36 GiB | +0.9 % |
| `awq` KV cache | 29.09 GiB | 29.15 GiB | -0.2 % |
| `awq` cacheable tokens | 190,672 | 191,056 | -0.2 % |

The vLLM version used here is substantially newer than the book's, and yet
nothing moves. The reason is mechanical: these numbers are a subtraction between
the card's capacity and the model's size. The server only intervenes through the
margin it reserves for activations and CUDA graphs, and that margin has barely
changed between the two versions.

This is good methodological news: **the memory profile is the most stable and
most transferable part of the chapter.** It can be computed in advance and
checked by reading four log lines, without running a single benchmark.

On the serving side, reproduction is good on throughput (+1 % on both `base`
runs, +4 % on `awq__sharegpt`) and on ITL (42.4 ms against 43.2 on
`base__sharegpt`), which places model execution at the same level.

**One metric diverges sharply: TTFT.**

| Run | This repo | Book | Gap |
|---|---|---|---|
| `base__sharegpt` | 145.2 ms | 104.2 ms | +39 % |
| `awq__sharegpt` | 75.6 ms | 59.3 ms | +27 % |

The gap is too wide to ignore and too isolated to blame on the GPU: if
computation were slower, ITL and throughput would show it too. It points to the
request admission path, the tokenizer or the host rather than to decoding. That
part was not instrumented during the campaign, so the cause remains unknown. It
is recorded here as an unresolved divergence, not as a detail.

## 2. The AWQ gain is real, its explanation is not

The book lays out this causal chain: 4-bit weights free VRAM, the freed VRAM
goes to the KV cache, a larger cache allows bigger batches and fewer evictions,
so throughput rises. The first two links are confirmed by the table above. **The
third does not hold under these measurement conditions.**

The calculation that shows it is a single division. On ShareGPT, a request
averages 429 tokens (223 input, 206 output). The `base` KV cache, the smallest
of the three, holds 72,496 of them, which is room for **169 concurrent
requests**. The benchmark launches 10. The cache is used at 6 % of its usable
capacity, and at 9 % on Prefix Repetition.

In other words, `base` and `awq` both held all 10 in-flight requests without the
slightest memory pressure. Batching therefore cannot explain the throughput gap.
What does explain it:

| | `base` | `awq` | ratio |
|---|---|---|---|
| Model weights | 27.52 GiB | 9.44 GiB | **2.92×** |
| Mean ITL | 42.4 ms | 15.2 ms | **2.79×** |
| Output TPS (ShareGPT) | 230.8 | 640.1 | **2.77×** |
| Run duration | 1,783 s | 643 s | **2.77×** |

At low batch sizes, decoding is bound by memory bandwidth: for every token
generated, the GPU re-reads the entire set of weights. Dividing the weights by
2.92 therefore divides per-token time by a similar factor, and that is exactly
what we observe (2.79). The three other ratios follow at 2.77, which is the
signature of a system where **only one quantity changed**.

The distinction matters, because it changes the prediction the measurement
supports. If the gain came from batching, it would grow with concurrency. If it
comes from weight bandwidth, it is already fully present at a single request and
**erodes** as the batch grows, since the cost of reading the weights is then
amortized across several sequences.

This is not an error in the book: the cache expansion from 1.77× to 4.66×
sustainable concurrency is entirely real, and it is what matters on a saturated
workload or with long contexts. It is the measurement protocol that never
reaches it, by capping concurrency at 10. The correct conclusion is narrower
than the stated one: **on this workload, AWQ accelerates decoding; the memory
benefit stays in reserve.**

Testing it would mean re-running the matrix with `--max-concurrency` well past
170 on ShareGPT, and seeing whether the `awq` / `base` ratio collapses or holds.
The load test in point 6 did exactly that: the ratio collapses (from 2.82 to
1.30) and never climbs back.

## 3. Manual tuning has no measurable effect

| Run | `awq` | `tuned` | Gap |
|---|---|---|---|
| ShareGPT | 1,334.2 TPS | 1,335.3 TPS | +0.08 % |
| Prefix Repetition | 2,873.0 TPS | 2,867.1 TPS | -0.2 % |

`tuned` nonetheless adds six flags: `--gpu-memory-utilization 0.95`,
`--enable-prefix-caching`, `--enable-chunked-prefill`, `--max-num-seqs 512`,
`--max-num-batched-tokens 8192` and `--block-size 16`. Two causes compound to
cancel their effect.

**Prefix caching and chunked prefill have been on by default since vLLM 0.29.**
Requesting them explicitly changes nothing: `base` was already benefiting from
them, which the reuse rate in point 4 confirms directly. The book presents them
as optimizations to switch on; they are now defaults, and part of the gain the
chapter attributes to tuning is already in the baseline.

**The only real gain is 0.94 GiB of KV cache** (29.09 to 30.03 GiB), obtained by
pushing `--gpu-memory-utilization` from 0.90 to 0.95. It applies to the resource
that point 2 shows was not binding. Widening a reserve already used at 6 %
produces nothing.

The result is negative, and it is the most useful of the set: it is a reminder
that a flag only improves a workload if it relaxes the constraint limiting it,
and that the constraint therefore has to be identified before anything gets
tuned.

## 4. Prefix caching worked without showing

The server logs a cumulative reuse rate. On the `base` run, which chains
ShareGPT then Prefix Repetition without restarting:

| Moment | Cumulative rate |
|---|---|
| End of the ShareGPT phase | 0.2 % |
| End of the Prefix Repetition phase | 49.5 % |

The two phases total 958,647 input tokens, 512,028 of them in the prefix phase.
Since the ShareGPT phase contributes almost no hits, the cumulative 49.5 %
concentrates on the second, which puts it **around 90 % reuse**. The mechanism
worked perfectly, and the 0.2 % against 90 % contrast is a good illustration of
what the choice of dataset decides: real conversational traffic shares almost
nothing, synthetic traffic with 10 prefixes shares almost everything.

And yet TTFT does not move: 150 ms on `base__prefix` with 512 input tokens,
against 145 ms on `base__sharegpt` with 223. Serving twice the prompt at the
same price is indeed the signature of the cache, but the absolute gain is
drowned. Prefill costs 145 ms when decoding a response costs roughly 8,600.

**Prefix caching pays off in TTFT, and this campaign measures throughput.** On an
interactive workload with short responses, the hierarchy would flip.

## 5. Distributed serving (not reproduced)

This section reports the book's results. **No measurement in this repository
confirms or contradicts them**: step 8 requires two multi-GPU pods with
different interconnects, which is outside this campaign's budget. The `tp2` and
`tp4` configs exist in `scripts/01-serve.sh` for anyone with the hardware.

**Result A: multi-GPU can be worse than single-GPU.**

| Instance | GPU | Interconnect | Winner |
|---|---|---|---|
| g6e.12xlarge | 4× L40S | PCIe, no NVLink | **single-GPU** |
| p4d.24xlarge | 8× A100 | NVLink | 4-GPU |

The L40S is nonetheless better than the A100 at single-GPU inference. The
interconnect is what decides: without NVLink, tensor parallelism's
synchronization overhead cancels the parallelism gain.

**Result B: even when distributed wins, four independent instances beat it on
throughput**: 9,816 against 3,926 TPS on p4d.

Hence the conclusion: **the benefit of going distributed is not throughput, it is
latency and the model size you can reach.** On p4d, going from 1 to 4 GPUs drops
TTFT from 66 to 33 ms. Horizontal scaling never reaches that gain: adding
replicas does not improve the latency of a single request.

## 6. Under load: the AWQ gain shrinks, and the freed memory does not help throughput

Load test run on December 19, 2026, as a follow-up to point 2: same GPU (L40S
46 GB, a different RunPod pod), same vLLM 0.29.0, unchanged `base`, `awq` and
`tuned` configs. Protocol: ShareGPT only, unlimited request rate,
`--max-concurrency` at 10, 64, 170, 256, 350 and 512, and 4 × N prompts (500 at
least). Prefix Repetition is left out: prefix sharing in the cache would blur
the saturation point this test looks for. The data is in
[`results/load-sweep/`](../results/load-sweep/), and the full table, with the
server-side columns (running and waiting requests, KV cache usage, preemptions),
in [`results/load-sweep/report.md`](../results/load-sweep/report.md).

A second session on December 20, on a third pod (same GPU, same version),
answered three questions left open: `awq` with only `--max-num-seqs 512`, two
repeats at 170, 256 and 512, and long contexts. Its results are further down,
in [“Second session”](#second-session-three-open-questions).

### The prediction, written before the run

- `base` saturates around 169 concurrent requests (72,496 tokens / 429 per
  request), `awq` around 444, `tuned` around 459.
- Once the cache is full: throughput plateaus, TTFT explodes, ITL stays flat.
- `tuned` beats `awq` by about 3 % (its cache is 3 % larger), and its
  `--max-num-seqs 512` may help between 256 and 350.
- If point 2 is right, the `awq` / `base` ratio drops as load rises, then climbs
  back once the `base` cache is saturated: a U-shaped curve.

### What was measured

| Concurrency | `base` (tok/s) | `awq` (tok/s) | `tuned` (tok/s) | `awq` / `base` | TTFT `awq` | TTFT `tuned` |
|---|---|---|---|---|---|---|
| 10 | 440 | 1,243 | 1,245 | **2.82** | 74 ms | 75 ms |
| 64 | 1,847 | 3,628 | 3,826 | 1.96 | 280 ms | 281 ms |
| 170 | 2,902 | 4,278 | 4,504 | 1.47 | 0.85 s | 0.85 s |
| 256 | 3,294 | 4,318 | 4,310 | 1.31 | 1.5 s | 1.5 s |
| 350 | 2,950 | 4,007 | 3,980 | 1.36 | 8.7 s | **2.1 s** |
| 512 | 3,205 | 4,154 | 3,780 | **1.30** | 22.3 s | **3.1 s** |

Total token throughput, mean TTFT.

![Throughput under load](../figures/load-throughput.png)

![TTFT under load](../figures/load-ttft.png)

![ITL under load](../figures/load-itl.png)

### What it shows

**There is no U-shaped curve.** The `awq` / `base` ratio goes from 2.82 to
about 1.3 and never climbs back. All three configs plateau between 170 and 256
requests: around 3,000 to 3,300 tokens/s for `base`, around 4,000 to 4,300 for
`awq` and `tuned`.

**At saturation, weight size no longer matters.** With 256 requests running, all
three configs show the same ITL, about 102 ms, even though the `base` weights
are 2.9× heavier. The back-of-the-envelope calculation below shows why.

### The theoretical cost of a decode step

At each step, the GPU produces one token for every running request. That takes
two jobs: reading the weights and the KV cache from memory, and doing the matrix
multiplications. Both durations can be estimated from the L40S datasheet
(864 GB/s of memory bandwidth, 362 TFLOPS dense FP16):

- **read**: the weights (27.52 or 9.44 GiB) plus the occupied KV cache, at
  160 KB per token. That value comes from the logs (11.06 GiB for 72,496 tokens)
  and matches the theory: 40 layers × 8 KV heads × 128 dimensions × 2 (K and V)
  × 2 bytes;
- **compute**: about 28 GFLOP per processed token (2 × 14 billion parameters
  used), for the decoding requests plus the interleaved prompt tokens, derived
  from the measured input throughput.

**At 10 requests** (1 block ≈ 2 ms):

```
          read                 compute    measured
base   █████████████████ 35   ▏ 2         █████████████████████ 42
awq    ██████ 12              ▏ 2         ███████ 15
```

The numbers add up. Reads account for 82 to 83 % of the measured time for both
configs, and compute is negligible. This is an independent confirmation of
point 2: AWQ reads 3× less, so it runs almost 3× faster.

**At 256 requests** (1 block ≈ 4 ms):

```
          read          compute (100 %)    measured
base   ████████████ 48   ████████ 33       ██████████████████████████ 103
awq    ███████ 29        █████████ 38      █████████████████████████ 102
                                           └── ~55-65 ms nothing explains ──┘
```

The numbers no longer add up. Even adding read and compute, `awq` only reaches
67 ms out of 102. Two things remain certain:

- **reads are no longer the limit**: if they were, `awq` (29 ms) would be much
  faster than `base` (48 ms), yet their measured times are equal;
- **compute is the same for both configs**, since AWQ only stores the weights
  in 4 bits and computes in 16 bits. It is the most likely candidate, but it
  only explains 102 ms if the GPU runs at about 35 % of its theoretical peak.

The rest may come from kernels that are less efficient at large batch sizes
(4-bit kernels included), from attention, or from the CPU (16 vCPUs) scheduling
256 requests at every step. Only profiling a decode step can settle it.

**The crossover explains why the AWQ advantage shrinks so fast.** Compute
outweighs weight reads from 50 to 150 tokens per step for `awq`, but only from
155 to 440 for `base` (depending on whether the GPU runs at 35 % or 100 % of
its peak):

```
requests →     10        64          170         256
awq      :  [read ][------------- compute + ? -----------]
base     :  [---------- read ---------][--- compute + ? ----]
```

`awq` has little to read, so compute catches up early. `base` stays read-bound
for longer. In between, `awq` has already hit its ceiling while `base` is still
gaining throughput, and the gap narrows from 2.8 to 1.3.

These numbers are orders of magnitude: vendor peaks are never reached, and
context lengths are averages.

### The other observations

**`base` is the only config that saturates its memory.** Its KV cache reaches
89 % at 170 requests, then stays at 100 % from 256 onward, with 241, 416 and 597
preemptions at 256, 350 and 512. Saturation lands between 170 and 256 rather
than at 169, because a running request does not yet occupy its 429 tokens.

**`awq` never fills more than 51 % of its cache.** The default `--max-num-seqs`
(256 in this version) caps the number of running requests: the server log never
shows more than 256. Beyond that, requests wait in the queue, hence a TTFT of
8.7 s at 350 and 22 s at 512, with half the cache empty. With default settings,
the memory AWQ frees goes unused.

**`tuned` lifts that cap, and trades waiting for slowness.** With
`--max-num-seqs 512`, it runs up to 509 requests at once and fills its cache to
95 %. Its throughput does not rise: +5 % at 64 and 170, around 0 at 256 and
350, -9 % at 512. The +5 % at 64 and 170 is a measurement artifact, explained
in the second session: the repeats put `awq` and `tuned` within 0.2 % of each
other at 170. At
512, TTFT drops from 22.3 to 3.1 s, but ITL doubles, from 113 to 229 ms. Over an
average 206-token response, total duration does not improve: about 46 s for
`awq` against about 50 s for `tuned`. That is a good trade for interactive use,
where the first token matters, not for batch processing.

### Verdict

1. At 10 requests, AWQ gives 2.8× throughput through weight reads (weights 2.9×
   lighter, ITL from 42 to 15 ms), with a nearly empty KV cache.
2. From 170 to 256 requests, throughput plateaus for all three configs (about
   3,000 tokens/s for `base`, 4,200 for `awq` and `tuned`) and the AWQ advantage
   drops to 1.3×. With 256 requests running, all three show the same ITL: weight
   size no longer matters.
3. `base` is the only config that saturates its memory (100 %, up to 597
   preemptions at 512). `awq` stays below 51 % of its cache, capped by the
   default `--max-num-seqs` = 256.
4. `tuned` (`--max-num-seqs 512`) does not raise throughput: at 512 it trades a
   22 s TTFT for 3 s, at the cost of a doubled ITL (113 to 229 ms), with no gain
   in total response time.
5. AWQ speeds things up first by lightening weight reads. The memory it frees
   does not help throughput on this GPU and this workload, and only helps
   latency if `--max-num-seqs` is raised.

### The prediction against the measurements

| Prediction | Measurement |
|---|---|
| `base` saturates around 169 | right, between 170 and 256 |
| `awq` and `tuned` saturate around 444 and 459 | throughput plateaus much earlier, from 170, for a reason that is not memory; for `awq`, the real limit is `--max-num-seqs` |
| Throughput plateaus, TTFT explodes | right for `base` and `awq`; `tuned` keeps its TTFT in check (3.1 s at 512) |
| ITL stays flat once saturated | right as long as the batch stops growing; it rises before, and keeps rising for `tuned` |
| `tuned` beats `awq` by about 3 % | wrong on throughput; the `--max-num-seqs` intuition was right, but the effect is on latency |
| U-shaped `awq` / `base` ratio | refuted |

### Second session: three open questions

The prediction was again written before the run. The `base`, `awq` and `tuned`
configs are unchanged; `awq512` is added, that is `awq` with
`--max-num-seqs 512` and nothing else.

#### `max-num-seqs` alone explains how `tuned` behaves

Prediction: with the cap lifted, `awq512` catches up with the TTFT of `tuned`,
its ITL doubles and its throughput does not move.

| At 512 requests | `awq` | `awq512` | `tuned` |
|---|---|---|---|
| Total throughput (tok/s) | 4,070 | 3,734 | 3,762 |
| Mean TTFT | 22.4 s | 3.8 s | 3.2 s |
| Mean ITL | 114 ms | 230 ms | 230 ms |
| Running requests (max) | 256 | 512 | 512 |

`awq512` behaves like `tuned`, within 3 % on throughput (a single run for
`awq512`). The other `tuned` settings (memory at 0.95, an 8,192-token budget
per step, block size 16) change almost nothing on ShareGPT. The prediction was
right on TTFT and ITL, wrong on throughput: lifting the cap costs about 8 % of
throughput at 512.

#### Noise is small, and the 5 % gap came from the prefix cache

Prediction: run-to-run noise is about 5 %, so the +5 % of `tuned` at 64 and 170
is noise.

The r2 and r3 repeats run on the same pod, one after the other. Between them,
the gap is 1 to 3 %: at 256, `awq` gives 4,264 and 4,270 tokens/s, `tuned`
4,260 and 4,298. At 170, however, the first-session run (r1) comes out 8 %
higher for `awq` and 14 % higher for `tuned`:

| Throughput at 170 (tok/s) | r1 | r2 | r3 |
|---|---|---|---|
| `base` | 2,902 | 2,885 | 2,895 |
| `awq` | 4,278 | 3,967 | 3,960 |
| `tuned` | 4,504 | 3,963 | 3,953 |

The explanation is in vLLM's `/metrics` counters. Prefix caching is on by
default, and the benchmark always draws the same ShareGPT prompts. In the first
session, the 170 run came after the 10 and 64 runs: part of its prompts was
already in the cache. In the second, it was the first run after server start.

| Run at 170 | Prompt tokens found in the cache |
|---|---|
| `awq` r1 | 23 % |
| `tuned` r1 | 39 % |
| `awq` and `tuned`, r2 and r3 | 0.7 % |

`tuned` benefited more because its memory is larger (0.95 against 0.9): it kept
more prompts from earlier runs. `base`, whose cache is nearly full at 170 (close
to 90 %), found only 0.7 % of its prompts there,
hence its near-zero gap. Without a warm cache, `awq` and `tuned`
are within 0.2 % of each other. The prediction's conclusion holds (the gap does
not come from the config), but not its reason: it was not noise, it was a
protocol bias. The same bias probably affects the 64 point, which was not
repeated. The 256 and 512 runs came after other runs in both sessions, hence
their agreement.

#### Long contexts: the AWQ gain shrinks too, with no U-shape

Protocol: random 2,048-token prompts, 512 generated tokens per request (end of
sequence ignored), concurrency from 8 to 128, 4 × N prompts (100 at least), one
run per point. A finished request holds 2,560 tokens, or 400 MB of KV cache:
`base` fits about 28, `awq` about 74, `tuned` about 77. The data is in
[`results/long-context/`](../results/long-context/), the full table in
[`results/long-context/report.md`](../results/long-context/report.md).

Prediction: an `awq` / `base` ratio of about 2.3 at 8, 1.9 at 32 and 2.8 at
128. The `base` cache saturates: its throughput plateaus, preemptions from 32,
TTFT around 30 s at 128. `tuned` reaches about 1.05 × `awq`, thanks to prefill.

| Concurrency | `base` (tok/s) | `awq` (tok/s) | `tuned` (tok/s) | `awq` / `base` | `tuned` / `awq` |
|---|---|---|---|---|---|
| 8 | 789 | 1,773 | 1,767 | **2.25** | 1.00 |
| 16 | 1,280 | 2,417 | 2,410 | 1.89 | 1.00 |
| 32 | 1,990 | 3,095 | 3,134 | 1.56 | 1.01 |
| 64 | 1,989 | 3,372 | 3,492 | 1.70 | 1.04 |
| 128 | 2,053 | 3,031 | 3,183 | **1.48** | 1.05 |

![Throughput under load, long contexts](../figures/long-throughput.png)

![TTFT under load, long contexts](../figures/long-ttft.png)

![ITL under load, long contexts](../figures/long-itl.png)

**`base` saturates as predicted.** Its throughput plateaus around 2,000
tokens/s from 32 requests, its cache is at 100 %, with 4, 55 and then 107
preemptions at 32, 64 and 128. It never runs more than 38 requests. At 128,
mean TTFT is 103 s, not 30: 512 requests queue behind 38 slots.

**`awq` saturates too, and that is what kills the U-shape.** At 128, its cache
is at 100 %, with 84 preemptions. It runs up to 93 requests against 38 for
`base`, 2.4× more. But each of its steps takes 132 ms against 83 ms, 1.6×
longer. The throughput ratio is therefore about 2.4 / 1.6 ≈ 1.5, which is the
measurement.

**Why `awq` steps slow down that much: a hypothesis.** Each request brings a
2,048-token prompt to read, about 61 TFLOP of compute (2 × 14.8 billion
parameters × 2,048 tokens). AWQ lightens weight reads, not this compute. At the
roughly 35 % efficiency found at saturation on ShareGPT, one prompt costs about
0.5 s of GPU time. At 128, `awq` completes about 1.2 requests per second:
prefill would take on the order of half the GPU time, plus the recomputes
caused by preemptions. This is an order of magnitude, not a measurement: only
profiling can confirm it.

**`tuned` only does better under heavy load, and not for the predicted
reason.** It matches `awq` up to 32, then sits 4 to 5 % above at 64 and 128, on
a single run. Under light load, its mean TTFT is even higher: 2.0 s against
1.4 s at 8, 3.0 s against 1.7 s at 16, with the same p99 TTFT. Since all
requests arrive at once, its 8,192-token budget per step reads four prompts at
a time, and the first ones wait for the others. ITL is 5 to 10 % lower in
exchange. The default budget of `awq` does not appear in the logs, so a
number-for-number comparison is not possible.

| Prediction | Measurement |
|---|---|
| `awq512` catches up with the TTFT of `tuned` | right: 3.8 s against 3.2 s |
| Its ITL doubles | right: 114 to 230 ms |
| Its throughput does not move | almost: -8 % |
| Noise around 5 %, the +5 % of `tuned` is noise | noise of 1 to 3 %; the gap came from the prefix cache |
| Long contexts, `awq` / `base`: 2.3 at 8 | right: 2.25 |
| 1.9 at 32 | 1.56 |
| 2.8 at 128 | wrong: 1.48, `awq` saturates too |
| `base` plateaus, preemptions from 32 | right |
| `base` TTFT around 30 s at 128 | 103 s, because of the queue |
| `tuned` about 1.05 × `awq` | right at 128 only, on one run |

**What the second session changes in the verdict.** The AWQ gain shrinks under
load on both workloads tested: from 2.8 to 1.3 on ShareGPT, from 2.25 to 1.5 on
long contexts. On ShareGPT, the limit for `awq` was `--max-num-seqs`; on long
contexts, it is also its memory. The memory AWQ frees does count this time
(2.4× more running requests), but only part of it turns into throughput.

### Limits of this test

- **Few repeats.** Only the 170, 256 and 512 ShareGPT points have three runs;
  `awq512` and the long contexts have one. Between two runs on the same pod, the
  gap is 1 to 3 %.
- **The prefix cache biases run order.** Since the ShareGPT prompts are the same
  from one run to the next, a run that follows another on the same server
  starts with a warm cache. A clean protocol would restart the server, or turn
  prefix caching off, before each point.
- **The pod is not the one from point 2**: 16 vCPUs against 32. Throughput and
  ITL depend on the GPU, but TTFT also depends on the CPU (tokenization,
  scheduling). The 10-request point also follows a different protocol
  (unlimited rate, 500 prompts, against 10 requests per second and 2,000
  prompts): it is not directly comparable to the point 2 run, even though the
  throughputs are close (1,243 against 1,334 tokens/s for `awq`).
- **The server-side columns are sampled every 10 s.** The maxima for running
  and waiting requests and for cache usage are therefore approximate.
- **The long contexts are synthetic.** Random tokens and a fixed length:
  neither the length distribution nor the prefix sharing of a real workload.
- **The bottleneck at saturation is only identified by elimination**: weight
  reads are ruled out, compute is the most likely candidate, but the numbers
  only add up if the GPU runs at about 35 % of its theoretical peak. What
  consumes the rest, and the share of prefill with long contexts, take
  profiling.

## What the lab does not measure

- **Where GPU time goes at saturation.** The load test in point 6 saturates the
  cache on ShareGPT and with long contexts, but only attributes step time
  (reads, compute, prefill, recomputes) through the theoretical calculation.
  Measuring it takes profiling.
- **Quantized model degradation.** The harness measures throughput, not output
  quality at 4 bits. A 2.77× throughput gain says nothing about the precision
  cost, and the memory-versus-quality tradeoff is the second of the chapter's
  five tradeoffs.
- **The targeted techniques of step 7.** LMCache for prefill-heavy workloads and
  speculative decoding for decode-heavy ones each require their own protocol,
  with a dataset that leans firmly one way. The `tuned` config only covers the
  general caching and batching levers.
- **Variance between runs in the original campaign.** Its data points are
  single runs. The load test measures a 1 to 3 % gap between two runs on the
  same pod: the +1 % and +4 % against the book stay within that range.

## The guiding principle

> In practice, we spend most of our effort identifying which optimization
> techniques to apply rather than chasing the perfect configuration.

This campaign is an unintentional illustration of it. The two most instructive
results are a negative one (the `tuned` configuration adds nothing) and an
explanation that collapses under verification (the AWQ gain does not come from
batching). In both cases, what was missing was not a flag but the identification
of the constraint that actually limited the workload.

The resulting order of work: understand the scenario, pick a representative
dataset and representative metrics, apply the general optimizations to get a
solid baseline, and only then target the workload. A configuration overfitted to
one GPU and one traffic pattern is not portable, and may be bad elsewhere.
