# 复现实验附录 · Experiment ledger

[中文报告](REPORT.md) · [English report](REPORT.en.md) · [模型页](README.md)

实验号沿用项目原编号。训练批次、检查点步数、量化组合和推理设置分别标注。同一批题可能被多次回放，一行数据只用于其对应的比较。  
Run numbers follow the research archive. Run IDs, update steps, quantization groups and runtime settings are separate. Prompts recur across experiments. Interpret each panel within its own comparison.

## 1　离线复算 · Local audit

在仓库根目录运行，Python 3.10+。前两条只需标准库。数值复算用 NumPy，生成图表只需标准库。运行这些脚本无需权重、网络或显卡。  
Run from the repository root with Python 3.10+. Only numerical resampling requires NumPy. With dependencies present, all commands below work offline on a CPU.

```bash
python prune.py
python recipe.py
python -m pip install numpy
python recompute.py
python history.py
python plot.py
```

| 文件 / File | 核对内容 / Check | 预期结果 / Expected |
|---|---|---|
| [prune.py](prune.py) | 由每层频次重建 40 张名单，复核切分独立计分 / Rebuild the 40 lists and score check counts separately | 529 replacements, check 92.260% → 90.822%, 14,514,844,288 parameters |
| [recipe.py](recipe.py) | 核对 24 题、小型目标函数及全部矩阵类型 / Recompute 24-case means and the type map | 6,479,016,224 → 6,735,456,544 → 7,030,368,544 → 7,297,755,424 bytes |
| [recompute.py](recompute.py) | 复核主要表格与配对区间 / Main paired analysis | 77.66% gap recovery, 115 → 140 good+, 29 vs 29 good+ on original scenarios |
| [history.py](history.py) | 历史方案、校准组合搜索和配对计时 / Historical alternatives, subset search and matched timings | 984/999 lower pure KL, 3 distinct plans, 89 matched-length pairs |
| [plot.py](plot.py) | 从指标表生成两种语言的静态图，会写入下列两个文件 / Regenerate the two chart files | [中文图](results.zh.svg) · [English figure](results.en.svg) |

### 核对实际文件 · Verify the artifact

```bash
python verify_gguf.py Xiaozhuang-14.51B-PureKD-Mix291-89f3b3cefa.gguf
```

[校验器](verify_gguf.py)先解析 GGUF v3 的头、类型和尺寸，再按文件偏移顺序读取。对照[逐张量表](tensors.csv)的 733 行及[整文件 SHA-256](WEIGHTS.sha256)。校验器只接受本次发布的布局。同名或同尺寸无法代替哈希。  
The verifier checks header fields, tensor sizes and offsets, streams every tensor once and compares 733 digests plus the whole-file SHA-256. This strict parser accepts this exact release layout only.

| 身份 / Artifact | SHA-256 |
|---|---|
| [DPO224 PEFT](https://github.com/2485384996-bit/xiaozhuang-35b/releases/tag/dpo224) | `d57891916043d7d811677c4216d742b8b7193e2efabe5794ae60f7072fa5b954` |
| 246 direct Q3 reference, comparison only | `7db3ce2d1a75374d4279eda143ffcf89b2bb27a4a29d41ffffba8d570b6b0444` |
| **291 released Mix291** | `89f3b3cefa77588c28535ed75bf62a48cfbaff9cc549689aecd102606f1d59c3` |

## 2　从版本找到记录 · Run-to-source map

表中链接指向从原始日志和评审表筛出的数值。训练、推理和盲评使用不同记录。无链接的早期结论来自当期项目汇总，无法仅凭此处数据独立还原。  
Links point to numeric extracts from step logs, replay arrays, measurements and grade sheets. Earlier observations without attached tables are attributed to archived summaries and cannot be independently reconstructed here.

| 批次 / Run | 对应材料 / Source | 口径 / Scope |
|---|---|---|
| 132, 148, 170, 184, 187, 224 | [教师训练日志 / Teacher traces](https://github.com/2485384996-bit/xiaozhuang-35b/blob/ab5b1477acde54ce0df36106e113179750262f9b/releases/dpo224/training.csv) | Six DPO runs, 1,289 steps. 170 → 184 → 187 → 224 is the final branch |
| 225, 227, 232, 234 | [路由计数 / Counts](pruning/router.json) · [预算 / Budgets](pruning/budgets.csv) | 40 × 256 expert counts per field set. `body` = discovery, `check` = independent routing check, `template` = training template, `kept` = source IDs in student order |
| 233, 234 | [小试 / Pilot](history/pilot.csv) · [逐步 / Steps](results/kd_steps.csv) · [开发 / Dev](results/kd_dev.csv) | Two pilot rates, two full arms × 32 updates. `tuned=1` flags eight development prompts used during tuning |
| 237, 240 | [分布 / Distributions](history/distributions.csv) | 999 pairs, derived from per-token arrays. Equal-prompt and token-weighted means use different denominators |
| 243 | [复杂题 / Complex tasks](history/complex.csv) | 104 single-turn cases from 26 parent scenes plus 11 critical turns × 3 history conditions |
| 245 | [三版评分 / Three-way grades](results/teacher_vs_student.csv) | 300 prompts. Teacher vs PureKD vs mixed hard targets, before quantization |
| 246 | [初次量化 / First Q3 check](history/q3_first.csv) | 24 fixed teacher continuations, Q3_K_S from BF16, no importance matrix |
| 248, 270 | [早期盲评 / Early Q3 panel](history/q3_review.csv) | 1,000 BF16/Q3 pairs, archived grading round. Excludes 231 specialized probes |
| 249–265 | [局部纠错结论 / Local repair](REPORT.md) · [English](REPORT.en.md) | Data audit and two four-update pilots. No source fragments or candidate text |
| 271–283 | [量化补偿更新 / Repair steps](history/repair_steps.csv) · [开发 / Dev](history/repair_dev.csv) | 64-prompt pilot, then the 448-example run 283 from a fresh adapter. The 64 development prompts are separate |
| 284 | [补偿复核 / Additional sample](history/repair192.csv) | 192 of 488 external cases drawn with seed 284192, graded separately |
| 285, 286 | [四版同测 / Four-way panel](history/repair.csv) | 1,000 prompts. `bf16` is the 14.51B student, `repaired` is Q3 plus LoRA. Never add this adapter to Mix291 |
| 287–290 | [早期分配 / Small budgets](history/budget290.csv) | 196 paired rows. Compare fixed and redistributed precision at similar sizes, within run only |
| 291 | [单组 / Single groups](results/ablation.csv) · [校准 / Calibration](history/calibration.csv) · [选档 / Selection](results/replay.csv) | 128 calibration + 196 selection in separate panels. `down0` is the extra intervention outside the eight-group search |
| 292 | [张量清单 / Tensor map](tensors.csv) | 431 candidates checked against the allocation table, 330 changed. The file audit covers all 733 tensors |
| 294 | [盲读 / Grades](results/q3_vs_mix.csv) · [配对 / Matched timings](history/paired_time.csv) | 200 regular + 16 diagnostic + 8 long inputs. Only the 200 regular enter the main quality table |
| 294 | [Q3](results/perf_q3.csv) · [Mix291](results/perf_mix.csv) · [加载 / Loads](history/loads38.csv) | Two loads per model, 38/41 placement units, all 224 requests per version |
| 295 | [与原精度比较 / BF16 comparison](results/bf16_vs_mix.csv) | 200 regular. Same Mix291 outputs as 294, regraded with a different counterpart |
| 285 × 294 | [发布复核 / Release review](results/matched49.csv) | All 49 original scenarios in the regular panel. 26 reused and 23 additional. One blinded AI review |
| 297 | [驻留 / Warm run](history/resident.csv) · [不同卸载层数 / Offload](history/offload.csv) | One 61-request run plus a separate 52-token prompt across seven placements on the same laptop |
| 298–300 | [冷启动 / Cold starts](history/cold_start.csv) | Run 300 only. Two setups, cold and warm in each. Direct and relayed requests differ. One 125-token input, identical output hashes |

[PureKD 234 的 22 个 BF16 分片摘要 / BF16 source checksums](history/source_bf16.sha256)

这份清单摘自第 234 轮 PureKD 存档，用于辨认量化前的学生版本。分片未随本次发布提供，未重新读取这些分片。验证最终 GGUF 请使用 [WEIGHTS.sha256](WEIGHTS.sha256)。

These checksums identify the pre-quantization student in the archived run 234 manifest. The 22 BF16 shards are excluded from this release and were not rehashed. Use [WEIGHTS.sha256](WEIGHTS.sha256) for the final GGUF.

## 3　如何复核训练方法 · Auditing the training method

历史环境包括 PyTorch 2.11.0、Transformers 5.24.0、PEFT 0.22.0、Accelerate 1.16.0、safetensors 0.8.0、Triton 3.6.0、flash-linear-attention 0.6.1、causal-conv1d 1.7.0。小测试仅用 PyTorch。  
These versions identify the logged training environment. The tiny CPU test needs only PyTorch.

```bash
python -m pip install torch
python step_check.py
```

[step_check.py](step_check.py)使用 16 条长度不同的合成序列。把[分段全词表损失和分解优化器](kd_step.py)与[直接目标函数](recipe.py)的两种训练模式对照，检查损失和梯度一致，再做两次 BF16 随机舍入写回。无原题，无需模型。  
The check uses 16 synthetic sequences of different lengths. It compares the chunked objective against a direct computation in both arms, checks gradients and exercises BF16 writes on vectors, matrices and expert stacks.

如已合法持有本地底座和 DPO224，可按下列接口在资源充足的独立环境构建**蒸馏前**学生。函数会在内存中消耗传入副本。不要传入正在服务的对象。该示例不保存文件，不能产生最终 GGUF。  
With local copies of the base and adapter, the following interface builds a **pre-distillation** student in a well-provisioned isolated environment. It consumes the in-memory copy passed to it. Never pass a live serving instance. It does not write weights or produce Mix291.

```python
from pathlib import Path
import torch
from peft import PeftModel
from transformers import Qwen3_5MoeForCausalLM
from prune import make_student

def build_initial_student(base_dir: Path, adapter_dir: Path):
    backbone = Qwen3_5MoeForCausalLM.from_pretrained(
        str(base_dir), dtype=torch.bfloat16, local_files_only=True,
        attn_implementation="eager", experts_implementation="eager"
    )
    copy = PeftModel.from_pretrained(
        backbone, str(adapter_dir), is_trainable=False, local_files_only=True
    )
    student = make_student(copy)
    assert sum(p.numel() for p in student.parameters()) == 14_514_844_288
    return student
```

发布复核使用底座配置构建不分配实际权重的 meta 模型，对照 DPO224 的 260 个 LoRA 张量名称及形状，在模拟卸载后执行裁剪并检查总数。历史训练执行了实际合并与训练。本次未重新跑上面的全尺寸加载。  
Release validation instantiated the architecture on the meta device, matched 260 LoRA tensor names and shapes and exercised pruning after a simulated adapter unload. Historical training performed the real merge. The full-size example above was not rerun for publication.

## 4　评分与统计 · Grading and statistics

- **E / G / P**　优秀、良好、可用。E 需要具体且贴合语境的选择，G 要自然接住关键细节，P 允许普通表达或轻微生硬。 / Excellent, context-specific good, or serviceable. E requires a distinctive well-judged detail. P allows a generic but workable answer.
- **B / U**　明显漏答或偏离情境 / 题意存疑。两者保留在分母。 / Substantial miss or uncertain case. Both stay in the denominator.
- **S / M / F**　发言硬错、仅心理硬错、格式失败。同一答只记一类。245 的 D 是边界错误，不计明确硬错。49 题的 H 合并三类硬错。 / Hard error in speech, in the character note alone, or in format. D marks a borderline case in 245. H combines hard errors in the 49-prompt panel.
- `additional=1` 表示新增面板，`sft_seen=0` 指该轮未精确匹配训练原题，仍可能有同源材料。偏好列 −1 表示教师胜，0 平局，+1 表示 Mix291 胜。 / The additional panel is flagged by 1. Exact-unmatched examples can still share sources. Preference −1 favors the teacher, 0 ties, +1 favors Mix291.
- 从每个分层中有放回抽相同数量的题，同题各版始终同行。正向变化统一用后一版减前一版，损失改善用旧损失减新损失。双侧精确检验按分歧题数计算。 / Resample complete rows with replacement within each stratum. Report second minus first for rates and old minus new for NLL reductions. Exact two-sided tests use discordant pairs.
- `recompute.py` 使用 291 / 290、2941239、2951201、245、1049 等固定种子。`history.py` 的补充区间使用 10,000 次、种子 291，可能与当年用不同种子或抽样方式的结果略有差别。 / The main script reproduces the specified seeds. The historical audit uses a separate 10,000-draw bootstrap with seed 291. Minor interval differences from the original analyses are expected.
- 表中的数字是归档测量、公开脚本重算或明确标注的理论估算。模型效果只对应当时的题、模板、解码和单评审。未附原题及完整答案，不能再次盲读同一批文本。 / Measurements, recomputations and explicit theoretical estimates are distinct. Historical grading cannot be repeated without the excluded prompts and outputs.

## 5　推理检查 · Inference checks

正式 40 层本地运行器对三个新写场景做过推理。[示例](examples.json)只附发言。分别核对过 111、104、98 个输入词元的 SHA-256。分词器只处理正文，保留前后缀编号。通用 [llama.cpp 服务器](https://github.com/ggml-org/llama.cpp/tree/master/tools/server)示例已单独核对词元拼接、摘要和异常栏目拦截。本机第二份通用服务的端到端测试因可用内存不足提前停止，没有用它生成上述性能数据。

The deployed 40-layer runner generated the three fictional examples. Only spoken output is shared. The reference input lengths are 111, 104 and 98 tokens. Tokenize the body only. The [generic client](run_gguf.py) was checked for prompt composition, input hashes and malformed-section rejection. A separate local server test stopped at a low-memory guard before end-to-end completion. The performance tables come from the archived production experiments, and different builds may produce different replies.
