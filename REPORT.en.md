# Fitting a 35B character dialogue model on an 8 GB laptop GPU

[中文](REPORT.md) · [Model page](README.en.md) · [Experiment index and reproduction](EXPERIMENTS.md)

**Why remove over half the routed experts, then spend some of the savings on attention and shared experts?** Dialogue needs both a sound reading of the situation and a line that sounds natural. We measured which experts the 35B teacher actually used, priced precision upgrades on fixed continuations, then let each version finish its own replies.

The release is **PureKD step 32, Mix291**. With 41.88% of the teacher's text parameters, it reached 29 good-or-better replies on 49 original scenarios, the same count as the larger teacher. Stronger evidence comes from comparing the same student under two quantizations. An extra 780.81 MiB over direct Q3 yielded 25 more good-or-better replies in 200 paired prompts.

![Loss by precision tier and paired grades on 200 prompts](results.en.svg)

## 1　Teach the task first

[35B DPO224](https://github.com/2485384996-bit/xiaozhuang-35b/tree/ab5b1477acde54ce0df36106e113179750262f9b/releases/dpo224) started with 4,708 demonstrations and six preference experiments. The first three started independently from the rank-64 supervised checkpoint. Later runs followed 170 → 184 → 187 → 224. The final run used 1,255 preference pairs across 1,110 distinct inputs. A rank-64 LoRA with α 128 updated linear and full attention, leaving the experts fixed.

Input fields are memory, scene, the other speaker's turn and a short analysis. The model writes a character note followed by a spoken reply. A fluent reply can hide a mistaken assumption about a person or a promise in the first section. Grading therefore covers both sections. The application displays only the spoken one. Upstream analysis affects task difficulty. These experiments measure conditional generation and say little about retrieval, memory management, tool use or general instruction following.

## 2　Observe routing before changing the model

### Parameter accounting

Load the causal text backbone of [this Qwen3.5-35B-A3B-Base revision](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base/tree/0f0813072d2358973511097385626f21fcb6d422) without vision or auxiliary multi-token prediction heads. The teacher uses DPO224. Merge the adapter once into a separate student copy. Counts use equivalent merged text networks, avoiding double counting the adapter.

| Property | Teacher | Student |
|---|---:|---:|
| Text parameters | 34,660,610,688 | 14,514,844,288 |
| Theoretical BF16 weight GiB | 64.560 | 27.036 |
| Blocks, linear / full attention | 40, 30 / 10 | 40, 30 / 10 |
| Hidden width, vocabulary | 2,048, 248,320 | Same, untied embeddings |
| Full-attention query heads / KV heads / head width | 16 / 2 / 256 | 16 / 2 / 256 |
| Routed / shared intermediate width | 512 / 512 | 512 / 512 |
| Routed candidates / selected per token per layer | 256 / 8 | 96 / 8 |
| Routed slots across the network | 10,240 | 3,840 |
| Shared experts per layer | 1 | 1 |

Every fourth block keeps full attention. A routed expert contributes three 2,048 × 512 projections plus a router row of width 2,048. At E candidates per layer the count is `2,427,384,448 + 40 × E × (3 × 2,048 × 512 + 2,048)`. Removing 6,400 slots cuts text parameters by **58.12%**. Each token still uses eight routed experts and a shared expert. The primary savings concern resident weight bytes and repeated storage reads. Arithmetic per token falls by a much smaller fraction.

### Why 96 candidates per layer

Run 225 replayed text through the frozen teacher. The run 227 archive provided routing counts. Use only the first answer per single-turn prompt and split by scene group into 2,072 discovery and 1,928 check prompts. The four input and two output fields contributed 305,895 and 280,798 content positions respectively. Each position casts eight votes per layer, so longer prompts carry more weight. Extra samples and rolling dialogues do not add votes. Retokenization during replay can change routing from the original generation.

| Uniform width, body only | Parameters B | Estimated Q3 GiB | Check coverage | Speech coverage | Worst layer |
|---:|---:|---:|---:|---:|---:|
| 60 | 9.982 | 4.210 | 84.67% | 82.59% | 62.60% |
| 96 | 14.515 | 6.034 | 92.26% | 90.24% | 76.91% |
| 100 | 15.018 | 6.237 | 92.81% | 90.89% | 78.15% |
| 128 | 18.544 | 7.655 | 95.75% | 94.39% | 85.70% |

Run 232 also simulated global allocation and allocation in groups of eight. At 3,840 slots, variable widths from 61 to 174 reached 92.79% check coverage and 91.25% in the weakest layer. This remains an interesting direction. Uniform width 96 preserves the standard inference path while leaving headroom for higher precision, context and buffers. Only width 96 went through training and release. Historical coverage neither establishes causal importance nor predicts exact routing after pruning.

### Why reserve 20% of the score for template positions

An early 12-prompt diagnostic on a local Q3 teacher covered the first 39 layers. The candidate list near 15B covered 93.40% of routing events on 1,177 content positions and just 64.15% on 668 other positions. System tokens, role markers, headings and line breaks help produce stable two-section output. The small check motivated a change.

Normalize content and training-template counts separately within each layer. Rank by `0.8 × content share + 0.2 × template share`. The template side covers 28,528 positions from 512 training samples. Take the top 96 per layer, break ties by lower source ID, then sort selected IDs ascending. Apply the same indices along the expert axis to the router, packed gate/up and down projections. Preserve shared experts, attention, input embeddings, output head and normalization.

| Coverage under original routes | Content only | 80/20 |
|---|---:|---:|
| Discovery content | 92.359% | 90.937% |
| Training template | 63.439% | 88.687% |
| Check content | 92.260% | 90.822% |

The lists differ by **529 slots**. Zero-based layer 2 has the lowest check coverage at 74.55%. We traded some content coverage for a large gain on structure. No fully trained sweep establishes 80/20 as optimal. [Aggregate counts and exact lists](pruning/router.json) · [39 budget simulations](pruning/budgets.csv) · [Reconstruction](prune.py)

## 3　Preserve alternatives in the teacher distribution

At each scored position both models see the same prefix and produce distributions over all 248,320 tokens. Mask the input. Score from the first output heading through EOS at temperature 1. PureKD minimizes `KL(teacher || student)`. Alternative phrasings also contribute gradients, which matters when a character can plausibly answer in several ways. The ablation replaces part of this supervision with hard targets.

- Training used 512 prompts, 108,465 total tokens and 26,080 target positions. Development added 32 prompts and 1,786 targets. The teacher cache covered 544 prompts and 27,866 positions. Longest training sequence including its reply was 620 tokens.
- There were 128 supervised anchors and 384 replay samples. Each update used four anchors and twelve replays. Average within each sequence and assign weights of 1/8 and 1/24 per sequence respectively. Each group contributes half the objective. The mixed arm used hard cross-entropy on anchors only. Both arms started separately from identical pruned weights.
- Microbatch 4, effective batch 16, seed 234. Learning rate 1×10⁻⁷ on step one and 2×10⁻⁷ for the remaining 31 steps. Full-model BF16 updates used FP32 factored second moments and no first momentum. Keep expert matrices separate, tile large matrices, clip update RMS to 1 and apply stochastic BF16 rounding. Compute full-vocabulary loss in chunks of 16 time positions. Accumulate hidden-state gradients before propagating through the backbone.
- In an eight-prompt, two-update pilot, pure KL started at 0.04095 and rose to **0.13382** at peak rate 2×10⁻⁶. With a tenfold lower peak it reached **0.03938**. The formal mask changed another 61 slots, so the pilot baseline stays separate.

| 24 development prompts outside pilot tuning | Teacher KL ↓ | Reference cross-entropy ↓ | Argmax agreement ↑ |
|---|---:|---:|---:|
| Newly pruned | 0.03432 | 2.1631 | 90.68% |
| PureKD | **0.03080** | 2.1476 | 89.23% |
| Mixed hard labels | 0.06992 | **2.0420** | 86.04% |

PureKD moved the full distribution closer despite slightly lower argmax agreement. Hard supervision assigned greater probability to the reference continuation while moving farther from the teacher. We prioritized distribution fidelity and checked that choice with generated replies.

On one RTX PRO 6000 96 GB, pure update times sum to 167.17 seconds. Recorded elapsed time excluding saving was 195.87 seconds. Peak allocated / reserved memory was 56.33 / 58.34 GiB. The mixed run took 181.86 seconds in updates, 210.60 seconds excluding saving and 56.33 / 59.36 GiB at peak. Teacher forward and student construction ran separately, peaking near 65.30 and 65.36 GiB reserved. Update times exclude loading, caching, saving and verification. They cannot predict long-context costs.

## 4　Three tests before quantization

**Next-token distributions.** Run 240 used 500 SFT matches and 500 prompts with no exact SFT or DPO match. One malformed teacher response could not be separated. Over 38,219 content positions in 999 prompts, pure versus mixed KL was **0.04513 vs 0.07404** by token and **0.04362 vs 0.07356** by prompt. Pure was closer on 984 prompts. [Recompute paired uncertainty](history.py).

**Complex conditions and conversation history.** Run 243 derived 104 single-turn tests from 26 parent scenes. Teacher, pure and mixed solved 72 / 71 / 68 completely and got 11 / 16 / 17 wrong. On 11 critical turns, completion counts with the same full history were 8 / 9 / 8. Letting each version continue its own history yielded 7 / 6 / 5. Fixed history can hide accumulated errors.

**Complete replies.** Run 245 generated one greedy reply per version on each of 300 prompts, with at most 256 new tokens. Half matched SFT and half had no exact match in either training stage. Group IDs were disjoint from run 234 training and development. A single AI judge read both sections with version order randomized and concealed. Reordering 30 cases for a second read added no independent observations. Intervals use 30,000 paired, stratified resamples.

| Grade | Teacher | Pure BF16 | Mixed BF16 | Pure minus teacher, pp and 95% interval |
|---|---:|---:|---:|---:|
| Excellent | 84 | 81 | 73 | −1.0 [−6.3, +4.3] |
| Good or better | 214 | 203 | 187 | −3.7 [−9.7, +2.7] |
| Usable or better | 274 | 268 | 253 | −2.0 [−5.7, +1.7] |
| Definite hard errors | 6 | 15 | 15 | +3.0 [+0.7, +5.3] |

Only the pure student reached excellent on 34 prompts, only the teacher on 37. On the SFT-matched half the student recorded 48 excellent replies to the teacher's 45. The unmatched half reversed that pattern at 33 vs 39. Excluding 55 previously sampled prompts left 245 cases with 67 excellent replies each and 10 vs 4 hard errors. **The smaller specialist won individual scenarios at a measurable cost in factual reliability.** These comparisons concern students before quantization.

## 5　What we tried and set aside

Run 246 encoded the original BF16 student directly to Q3_K_S with the llama.cpp b13368 reference encoder and no importance matrix. It occupied 6,479,016,224 bytes, or 6.034 GiB and 3.571 bits per parameter including the header. Q3 raised negative log likelihood on every one of the first 24 teacher-prefix checks.

| Experiment | Observation | Lesson |
|---|---|---|
| 248 and 270, 1,000 paired prompts | BF16 → Q3 good-or-better 687 → 569, clear failures 68 → 110. Character-note-only hard errors rose from 22 to 40 while spoken hard errors went from 26 to 22. | Judging only spoken words misses some damage. |
| 259 and 264, local repair | Only 59 of 500 proposed span targets corrected a demonstrated mistake. The other 441 were historical positives. Two 32-example, four-step pilots kept the correct token ahead of the mistaken one on 12/25 comparable positions, unchanged from baseline. All tokens in the target span ranked uniquely first on 18/50 checks in all three versions. | A small local update did not resolve the reference errors. |
| 272–285, post-quantization distillation | Freeze Q3 and add a 393,216-parameter LoRA on attention output projections in the last eight blocks. Teacher KL fell from 0.23156 to 0.20193 on 64 development prompts, improving on 62. In a separate 192-prompt generation review, usable counts fell from 143 to 135. | A better fixed-prefix fit does not guarantee better replies. |
| 287–290, small precision budgets | On 196 prompts, fixed / redistributed loss was 1.03693 / 1.03787 near 15 MiB and 1.00351 / 1.00193 near 102 MiB. Paired intervals crossed zero in both comparisons. | Measure whole-network effects of each matrix group, then verify combinations. |

The formal repair run was **283**. Earlier records concern a 64-prompt pilot or preparation. DPO224 taught the frozen Q3 plus LoRA using full-vocabulary KL at temperature 1, weighted 45% character note, 45% speech and 10% structure. Rank 8, α 16, learning rate 10⁻⁴, four examples per update, 448 examples, 112 steps and 279.26 seconds recorded. Run 285 separately graded four versions on the same 1,000 prompts. Good-or-better counts were 669 for the teacher, 665 for the BF16 student, 541 for Q3 and 570 for Q3 plus LoRA. The repair gained 2.9 percentage points with an original 95% interval of −0.8 to +6.5. Usable count fell from 875 to 872. Keep grading rounds separate. **No repair adapter is attached to Mix291.**

## 6　Pricing precision in Mix291

Re-encode upgraded matrices from original BF16 shards. Retain the other tensors from direct Q3. There is no intermediate dequantization of Q3 into a higher-bit substitute and no further training. Swap one group at a time and score the entire network on 4,992 content positions in 128 calibration prompts. All versions use the same historical 35B continuation and prefix. Average character note and speech equally within a prompt, then weight prompts equally. Run 291 fixed GPU placement at 26 layers. The four small-budget alternatives in run 290 logged 31/41 and are reported separately.

### Single-group interventions

| Group | Tensors and new type | Extra MiB | Q3 loss minus new loss, nats | Gain per MiB |
|---|---|---:|---:|---:|
| Linear-attention α and β | 60 × Q8_0 | 2.37 | 0.00263 | 0.001108 |
| Shared experts | 120 × Q6_K | 46.88 | 0.02929 | 0.000625 |
| Full attention | 40 × Q6_K | 101.56 | 0.05936 | 0.000584 |
| Linear-attention output | 30 × Q6_K | 93.75 | 0.04750 | 0.000507 |
| Linear-attention QKV | 30 × Q6_K | 187.50 | 0.05137 | 0.000274 |
| Linear-attention gate | 30 × Q6_K | 93.75 | 0.01367 | 0.000146 |
| Routed down, last 20 blocks | 20 × Q4_K | 255.00 | 0.00072 | 0.000003 |
| Input embeddings | 1 × Q6_K | 189.45 | −0.00070 | −0.000004 |

[Single-group intervals](results/ablation.csv) crossed zero for α/β and the second-half down group. The embedding upgrade cost 189.45 MiB and showed no gain, so it stayed Q3. Of 13 planned groups, eight covering 331 candidate tensors were measured at selection time. A separate ninth check upgraded first-half down to Q4_K. For another 255 MiB, its stand-alone calibration reduction was 0.00392 with an original interval of about −0.00198 to +0.00983. This check did not enter the frozen selection. The four gate/up groups lack full matched results. The study cannot establish an optimum across all layers and bit widths.

### Verify the actual combinations

Enumerate all 256 subsets of eight groups, ranking feasible subsets by the sum of their separate loss reductions. Budgets of 256, 768, 1,536 and 4,096 MiB yielded three distinct candidates. Additivity was a screening approximation. Assemble each candidate and replay it on 196 selection prompts with 7,410 content positions. The panel includes 98 SFT matches and 98 without exact matches in either stage. The recorded rule required a positive lower interval bound to pay for an upgrade.

| Cumulative candidate | Extra MiB | Calibration NLL | Selection NLL | Adjacent gain and paired 95% interval |
|---|---:|---:|---:|---:|
| Direct Q3 | 0 | 1.07897 | 1.06452 | — |
| Shared, full attention, linear output, α/β | 244.56 | 0.93177 | 0.91194 | 0.15258 [0.13980, 0.16531] |
| Add linear QKV and gate | 525.81 | 0.86973 | 0.85499 | 0.05695 [0.04887, 0.06511] |
| Add second-half down, Mix291 | 780.81 | 0.86562 | **0.84784** | 0.00715 [0.00322, 0.01095] |

The last 255 MiB helped the character note most, reducing loss by 0.01233. The speech reduction of 0.00197 had an interval crossing zero. Both the underlying combination and the panel changed since the stand-alone test, so interactions alone may not explain the difference. Tier two already recovered 75.1% of the gap. This release distributes the final tier only.

The unquantized student scored 0.78552. The ratio `(Q3 − Mix291) / (Q3 − BF16)` is **77.66%**, with a 95% interval of 75.27%–80.05% from 10,000 paired, stratified resamples. NLL fell on 195/196 prompts. Agreement with BF16's first choice rose from 74.19% to 86.95%. This measures the recovery of a fixed-prefix loss gap. It cannot be read as a percentage of overall capability. The 196 prompts informed the decision. The 675 prompts reserved for a full 13-group confirmation were never used for that final test. Intervals are unadjusted for multiple selection.

### Inspecting the bytes

The file is GGUF v3, architecture `qwen35moe`. The global `general.file_type=11` is inherited from the Q3 baseline. Use the [per-tensor manifest](tensors.csv) to inspect precision.

| Type | Tensors | Parameters | Payload bytes | Assignment |
|---|---:|---:|---:|---|
| Q3_K | 101 | 10,574,888,960 | 4,543,897,600 | Input embeddings, all routed gate/up, routed down in blocks 0–19 |
| Q4_K | 20 | 2,013,265,920 | 1,132,462,080 | Routed down in blocks 20–39 |
| Q6_K | 251 | 1,913,651,200 | 1,569,792,000 | Output head, shared experts and large attention matrices above |
| Q8_0 | 60 | 3,932,160 | 4,177,920 | Linear-attention α and β |
| F32 | 301 | 9,106,048 | 36,424,192 | Routers, norms and remaining small tensors |

Seven groups replaced 330 tensors. Before Q4_K encoding, groups of 32 values with absolute maximum below 10⁻²⁰ were zeroed. The output head was already Q6_K in the baseline. Header and alignment add 11,001,632 bytes. Total size is **7,297,755,424 bytes**, or 6.797 GiB, averaging 4.022 bits per parameter including quantization overhead. Runtime buffers and caches require additional space.

## 7　Generate with the release file

### The same student, two quantizations

Run 294 froze a prompt list and used local llama.cpp on Windows. Single-stream generation reset context for each prompt, using matched input IDs and stops, greedy decoding and a cap of 256 new tokens. Each version answered 224 prompts. Of the 200 regular prompts, 100 participated in precision selection. Another 100 were sampled by source and length after excluding selection and earlier timing probes. Both halves have 50 SFT matches and 50 without exact matches in SFT or DPO. A single Codex AI judge saw both complete responses in randomized order with identities hidden. Intervals use 12,000 paired resamples within the four strata. The original focus was excellent replies and clear hard errors. Both intervals include zero.

| Metric | Q3 | Mix291 | Difference, pp and 95% interval | Entered / left category |
|---|---:|---:|---:|---:|
| Excellent | 14 | 20 | +3.0 [−2.5, +8.5] | 19 / 13 |
| Good or better | 115 | **140** | **+12.5 [+3.5, +21.5]** | 56 / 31 |
| Usable or better | 184 | 189 | +2.5 [−1.5, +7.0] | 12 / 7 |
| Hard error | 7 | 4 | −1.5 [−5.0, +1.5] | 4 / 7 |

Good-or-better counts were 56 → 70 on selection prompts, 59 → 70 on additional prompts and 54 → 68 on exact-unmatched prompts. A two-sided exact test on the 87 discordant pairs gives p = 0.00967. This is exploratory, with no adjustment for multiple comparisons. All seven Q3 hard errors disappeared, alongside four new ones. A separate panel of 16 conditional diagnostics in eight pairs yielded 4 → 2 hard errors. The eight longest inputs yielded 3 → 1. In one diagnostic, both models recognized an anonymity requirement in their notes but disclosed attribution in speech. Do not rely on this model to make authorization or safety decisions.

### The unquantized student

Run 295 reused the same Mix291 answers and regraded them against historical BF16 outputs. Input and stopping conditions matched, while generation time and backend differed. BF16 used Transformers. In 200 cases, excellent went from 14 to 12, good-or-better from 144 to 139, usable from 187 to 190 and hard errors from 4 to 3. The good-or-better difference was −2.5 pp with a 95% interval of −10.0 to +5.5. Mix291 grades shifted between comparisons. These panels cannot form a pooled three-way ranking or prove equivalence without a predefined margin.

### The larger DPO224 teacher

For this release we matched saved input ID arrays, digests, replies and stop records from runs 285 and 294. Dual-section structure was parseable for 200 teacher and 199 Mix291 responses on the regular panel. To compare semantics directly we included **all 49 original-scenario prompts** within that panel, using one recorded greedy answer per version. None matched an SFT or DPO prompt exactly. Selection contributed 26 and the additional panel contributed 23. This is a post-hoc choice of task, with no inference to the other 151 cases.

We set the rubric before grading, concealed model identities and balanced left/right positions within each panel. One Codex AI judge assessed each complete response for contextual fit, factual correctness and delivery before giving a preference. Cosmetic differences could tie. Grades were frozen before decoding the order. The reviewer had seen some previous findings, so this is not independent human validation. Good-or-better was the primary statistic for this check. Intervals resample pairs within the two panels 20,000 times. Exact tests use only discordances.

| Measure | 35B | Released 14.51B | Difference, pp and 95% interval | p |
|---|---:|---:|---:|---:|
| Good or better | 29 | 29 | 0.00 [−18.37, +18.37] | 1.00 |
| Usable or better | 45 | 48 | +6.12 [0.00, +14.29] | 0.25 |
| Hard error | 1 | 0 | −2.04 [−6.12, 0.00] | 1.00 |
| Excellent | 1 | 2 | +2.04 [0.00, +6.12] | 1.00 |
| Preferred | 14 | 15 | +2.04 [−18.37, +22.45] | 1.00 |

Twenty preferences tied. Each version alone reached good on twelve cases. The extra three usable replies and one preference win are observed counts with wide uncertainty. The released model is competitive on this particular panel. We have no matched evidence of overall superiority over the teacher or larger general-purpose frontier models.

## 8　What fits on an 8 GB laptop GPU

Run 294 used an RTX 5060 Laptop 8 GB with 38/41 placement units on GPU, counting the 40 blocks and output. Context 1,536, batch and microbatch 128, one stream, background load present. Median input was 118 tokens on the 200 regular prompts. Times in seconds.

| Regular prompts, medians unless specified | Q3 | Mix291 |
|---|---:|---:|
| Output tokens | 42 | 38.5 |
| First generated token | 0.168 | 0.152 |
| Start of spoken section | 0.797 | 0.768 |
| Complete response | 0.970 | 0.941 |
| Complete response p95 | 1.623 | 1.554 |
| Decode tokens/s | 55.08 | 52.08 |

First token includes prompt processing. Waiting for speech also includes writing the character note. One malformed Mix291 response left 199 identifiable speech starts. Other measures retain 200. The median paired difference favored Mix291 by 3.55 milliseconds, with 101 faster replies. Remove each batch's first request and require output lengths within five tokens. On those 89 pairs Mix291 was **36.1 milliseconds slower** at the median. The larger file reduced decode throughput. Shorter outputs offset part of the wait.

| Two loads and 224 requests, MiB | Q3 | Mix291 |
|---|---:|---:|
| CUDA weights | 5,540.76 | 6,280.31 |
| CPU mapped weights | 627.62 | 668.88 |
| Whole-card peak including desktop | 6,111 | 6,857 |
| Process working set peak, capped at 1,050 | 902.52 | 969.12 |
| Process private commit peak | 7,350.93 | 8,124.75 |

Working set excludes some file cache and driver allocation. Private commit is distinct from physical RAM, and the card peak includes other activity. Mix291 loaded in 8.204 and 8.538 seconds. Background conditions and caches differed across loads.

**Separate 40-layer run.** Run 297 capped working set at 600 MiB. One 8.45-second load served 61 requests, peaking at 7,241 MiB on the card and 8,521 MiB private commit. The 30 warm regular cases reached median first token in 0.101 seconds and completion in 0.708. Twelve longer cases had median input 578 and completed in 1.441 seconds. Just three synthetic 4,096-token prompts reached first token in 3.035 seconds and completion in 3.652. The 262,144 context metadata has no corresponding quality or memory validation here.

**With less GPU placement.** A fixed 52-token prompt on the same laptop took 1.89 / 6.56 / 16.65 / 28.47 seconds for first generation at 40 / 28 / 16 / 4 layers. Output lengths differed. These are placement tests on one GPU. A separate 16-layer deployment in run 300 used 125 input tokens. One empty-compiler-cache request took 130.57 seconds end to end and one warm request took 3.54 seconds. Cache state, memory pressure and runtime can dominate the first user experience.

## 9　What can be reproduced

The [experiment appendix](EXPERIMENTS.md) maps runs to records. Public scripts reconstruct the routing mask, precision map, byte accounting, distillation gradients, rating summaries and latency statistics. Historical prompts, private conversations, individual identifiers and training text are excluded. Regrading those replies or recreating the full weights from these tables alone is impossible. Performance numbers are drawn from archived measurements. The three newly written [fictional probes](examples.json) demonstrate template wiring and output style only.
