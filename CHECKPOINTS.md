# 小庄模型与实验版本 · Xiaozhuang releases and checkpoints

[中文](#中文) · [English](#english) · [发布主页 / Project](https://2485384996-bit.github.io/xiaozhuang-14.51b/) · [四款主模型 / Collection](https://huggingface.co/collections/lougic/xiaozhuang-chinese-dialogue-and-writing-6b38010ce555e3258d243c94) · [下载脚本 / Downloader](get_xiaozhuang.py) · [校验清单 / Manifest](CHECKPOINTS.json)

## 中文

**在 8 GB 笔记本上体验小庄，先下载 [Mix291](https://huggingface.co/lougic/Xiaozhuang-14.51B-PureKD-Mix291-GGUF)。** 它是 6.797 GiB 的独立 GGUF，已在 RTX 5060 Laptop 8 GB 上实测。下面的模型可以单独下载。两份 BF16 每份仅权重就约 27 GiB。使用适配器时还需另备对应底座。

| 研究问题 | 选择 | 同条件观察 |
|---|---|---|
| 裁掉 58.12% 的文本参数后，角色语气还能保留多少？ | 35B DPO224 与 PureKD BF16 | 300 道角色题中，14.51B 有 34 题独自达到优秀，35B 则有 37 题。学生明确硬错为 15 次，教师为 6 次。 |
| 锚点改用硬标签会怎样？ | PureKD BF16 与 HybridKD BF16 | 相同剪枝初值。24 道开发题中参考交叉熵由 2.1476 降至 2.0420，但 300 道完整回答中良好及以上从 203 降至 187。 |
| 如何给有限的空间分配精度？ | Q3_K_S 与 Mix291 | 同一学生的 200 道常规题中，良好及以上从 115 增至 140。解码中位数从 55.08 降至 52.08 token/s，整卡峰值多了 746 MiB。 |
| 训练走到哪一步值得保留？ | 35B DPO 与 8B Writer 中间版本 | 同一底座和提示下，一次选一个版本比较。各目录是完整的阶段适配器，不需要按时间顺序叠加。 |

**四条使用提示**

- PureKD 是 Mix291 的量化前学生。HybridKD 混合的是训练目标，全部张量仍是 BF16。Q3_K_S 是量化对照。
- DPO224 的 PEFT 和 GGUF LoRA 二选一。DPO170、184 与 187 属于它的训练历史。4B V14 只负责单句台词，提示字段与 35B 不同。
- 8B 默认 A150。`8b-all` 是原发布四版，另有 13 份早中期节点。C226 沿用原包，同名但不同内容的工作副本已排除。写作模型包含成人题材提示。
- 300 题与 200 题分别由一位 AI 盲评，样本和模型精度不同，不能跨表排名。300 题中 150 题曾见于 SFT。200 题中 100 题参加过精度选择。报告提供区间、误差分析、匿名成绩与可复算脚本。训练语料和历史对话不随附。

查看 [技术报告](REPORT.md)、[实验记录](EXPERIMENTS.md) 和各模型卡的底座、许可与用途说明。下表只统计权重大小，含多份适配器的行按整仓相加。所有链接均指向公开仓库或发布时的固定版本。

## 版本索引 · Release index

| 仓库 / Model | 标签 / Tag | 提交 / Commit | 权重文件 / Weights | 合计 / GiB |
|---|---|---|---:|---:|
| [14.51B Mix291 GGUF](https://huggingface.co/lougic/Xiaozhuang-14.51B-PureKD-Mix291-GGUF) | [mix291](https://huggingface.co/lougic/Xiaozhuang-14.51B-PureKD-Mix291-GGUF/tree/mix291) | [a9929916df2b](https://huggingface.co/lougic/Xiaozhuang-14.51B-PureKD-Mix291-GGUF/commit/a9929916df2bb81b611108eaa940c08e18e6ba8a) | 1 | 6.797 |
| [35B DPO224 LoRA](https://huggingface.co/lougic/Xiaozhuang-35B-DPO224-LoRA) | [dpo224](https://huggingface.co/lougic/Xiaozhuang-35B-DPO224-LoRA/tree/dpo224) | [b46ae88d7cb1](https://huggingface.co/lougic/Xiaozhuang-35B-DPO224-LoRA/commit/b46ae88d7cb19e6531f7e7500649209b7f79c64c) | 2 | 0.319 |
| [8B Writer v8](https://huggingface.co/lougic/Xiaozhuang-8B-Writer-LoRA-v8) | [xz8b-v8](https://huggingface.co/lougic/Xiaozhuang-8B-Writer-LoRA-v8/tree/xz8b-v8) | [198330a1db10](https://huggingface.co/lougic/Xiaozhuang-8B-Writer-LoRA-v8/commit/198330a1db109edd7124af9cb1cbaf10582df6b5) | 4 | 1.301 |
| [4B V14 LoRA](https://huggingface.co/lougic/Xiaozhuang-4B-V14-LoRA) | [v14-epoch3](https://huggingface.co/lougic/Xiaozhuang-4B-V14-LoRA/tree/v14-epoch3) | [e1b6fcd25420](https://huggingface.co/lougic/Xiaozhuang-4B-V14-LoRA/commit/e1b6fcd25420916ba14c4a9bf9c03d4266385210) | 1 | 0.062 |
| [14.51B PureKD Q3_K_S](https://huggingface.co/lougic/Xiaozhuang-14.51B-PureKD-Q3_K_S-GGUF) | [q3-246](https://huggingface.co/lougic/Xiaozhuang-14.51B-PureKD-Q3_K_S-GGUF/tree/q3-246) | [e6b698afab13](https://huggingface.co/lougic/Xiaozhuang-14.51B-PureKD-Q3_K_S-GGUF/commit/e6b698afab13b429c3f8a8ca5e1b87d556eefe8f) | 1 | 6.034 |
| [14.51B PureKD BF16](https://huggingface.co/lougic/Xiaozhuang-14.51B-PureKD-BF16) | [kd234-pure](https://huggingface.co/lougic/Xiaozhuang-14.51B-PureKD-BF16/tree/kd234-pure) | [a8f81cba8c87](https://huggingface.co/lougic/Xiaozhuang-14.51B-PureKD-BF16/commit/a8f81cba8c87be5e1bd97b9dbaca1db56a5dfacc) | 22 | 27.036 |
| [14.51B HybridKD BF16](https://huggingface.co/lougic/Xiaozhuang-14.51B-HybridKD-BF16) | [kd234-hybrid](https://huggingface.co/lougic/Xiaozhuang-14.51B-HybridKD-BF16/tree/kd234-hybrid) | [211e2b31c2ed](https://huggingface.co/lougic/Xiaozhuang-14.51B-HybridKD-BF16/commit/211e2b31c2edc1e69449637f7070ac93d8f02bca) | 22 | 27.036 |
| [35B DPO 170–187](https://huggingface.co/lougic/Xiaozhuang-35B-DPO-Checkpoints) | [dpo-170-187](https://huggingface.co/lougic/Xiaozhuang-35B-DPO-Checkpoints/tree/dpo-170-187) | [f81ded30e0aa](https://huggingface.co/lougic/Xiaozhuang-35B-DPO-Checkpoints/commit/f81ded30e0aab182d0df69c5a6b2dc2637f85e4f) | 4 | 0.850 |
| [8B Writer v8 A/B/C](https://huggingface.co/lougic/Xiaozhuang-8B-Writer-v8-Checkpoints) | [v8-abc](https://huggingface.co/lougic/Xiaozhuang-8B-Writer-v8-Checkpoints/tree/v8-abc) | [2b3748adf265](https://huggingface.co/lougic/Xiaozhuang-8B-Writer-v8-Checkpoints/commit/2b3748adf265549d7a381496ec993d0540abf70f) | 13 | 4.228 |

## 选择下载 · Select one build

将本页的 [get_xiaozhuang.py](get_xiaozhuang.py) 与 [CHECKPOINTS.json](CHECKPOINTS.json) 放在同一目录。使用 Python 3.10+，`plan` 可离线显示实际文件与总字节数。`get` 只下载缺少的文件，已有文件先验证。`check` 全程离线逐文件检查 SHA-256。脚本不会加载模型。只取说明、代码与配置可加 `--docs-only`。

```bash
python get_xiaozhuang.py plan mix291
python -m pip install huggingface_hub
python get_xiaozhuang.py get mix291
python get_xiaozhuang.py check mix291
```

用下表任一选择名替换 `mix291`。字节数包含配套文件，不含底座、缓存和文件系统开销。每个版本写入独立目录。

| 选择名 / Selector | 目标文件或目录 / Target | 所选文件字节数 / Selected bytes |
|---|---|---:|
| `mix291` | `Xiaozhuang-14.51B-PureKD-Mix291-89f3b3cefa.gguf` | 7,297,882,087 |
| `35b-peft` | `adapter_model.safetensors` | 228,304,690 |
| `35b-gguf` | `xz224-r64-f16.gguf` | 114,249,399 |
| `8b-a150` | `adapter_model.safetensors` | 349,280,567 |
| `8b-all` | `A150 + SFT + R2 + C226` | 1,397,015,417 |
| `4b-v14` | `adapter_model.safetensors` | 66,143,303 |
| `q3` | `Xiaozhuang-14.51B-PureKD-Q3_K_S.gguf` | 6,479,041,492 |
| `pure-bf16` | `22 BF16 shards` | 29,052,763,415 |
| `hybrid-bf16` | `22 BF16 shards` | 29,052,763,570 |
| `dpo170` | `dpo170` | 228,216,957 |
| `dpo184` | `dpo184` | 228,216,957 |
| `dpo187-step55` | `dpo187-step55` | 228,216,957 |
| `dpo187` | `dpo187` | 228,216,957 |
| `writer-a50` | `mixedA-s50` | 349,262,776 |
| `writer-a100` | `mixedA-s100` | 349,262,776 |
| `writer-a200` | `mixedA-s200` | 349,262,776 |
| `writer-a250` | `mixedA-s250` | 349,262,776 |
| `writer-a300` | `mixedA-s300` | 349,262,776 |
| `writer-b50` | `mixedB-s50` | 349,262,776 |
| `writer-b100` | `mixedB-s100` | 349,262,776 |
| `writer-b150` | `mixedB-s150` | 349,262,776 |
| `writer-b159` | `mixedB-s159` | 349,262,776 |
| `writer-c50` | `mixedC-s50` | 349,262,776 |
| `writer-c100` | `mixedC-s100` | 349,262,776 |
| `writer-c150` | `mixedC-s150` | 349,262,776 |
| `writer-c200` | `mixedC-s200` | 349,262,776 |

## English

Start with [Mix291](https://huggingface.co/lougic/Xiaozhuang-14.51B-PureKD-Mix291-GGUF) for the 6.797 GiB standalone build tested on an RTX 5060 Laptop 8 GB. Use the two BF16 models for training comparisons. Each needs about 27 GiB just for the weights. Adapters require their matching base model.

- **Expert pruning.** After removing 58.12% of text parameters, PureKD alone reached excellent on 34 of 300 dialogue prompts. The 35B DPO224 teacher alone did so on 37. Clear hard errors rose from 6 to 15.
- **Training objective.** PureKD and HybridKD share a pruned starting point. Using hard targets on anchors reduced reference cross-entropy from 2.1476 to 2.0420 on 24 dev cases. Good-or-better replies fell from 203 to 187 on the separate 300 prompts. Both checkpoints use BF16. PureKD is the ancestor of Mix291.
- **Precision allocation.** Relative to Q3_K_S, Mix291 raised good-or-better from 115 to 140 on 200 matched prompts, while median decode fell from 55.08 to 52.08 tokens/s. Peak whole-GPU usage including the desktop rose by 746 MiB.
- **Training trajectory.** Select one cumulative adapter at a time. For 35B DPO224 choose PEFT or GGUF LoRA. The original four 8B variants are in `8b-all`, with A150 as the default. Thirteen earlier checkpoints are listed separately. The original C226 takes precedence over a differing working copy. The 8B writing series carries a mature-content label. V14 has its own single-line dialogue format.

One blinded AI reviewer scored each comparison. Half of the 300 prompts had appeared in SFT, and half of the 200 prompts had been used for precision selection. The samples and numerical formats differ. See the [report](REPORT.en.md) for uncertainty and limits. Private training material and archived conversations are excluded. Refer to each model card for licenses and required base models.

To run the commands above, place the script and JSON manifest from this directory together. Use Python 3.10 or later. Replace `mix291` with one selector. The downloader pins repository commits, checks existing files first, and verifies every SHA-256 digest. The `plan` and `check` modes work offline. To omit weights, use `--docs-only` consistently. Selected bytes include support files. Base models, caches and filesystem overhead are additional.
