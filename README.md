# 小庄 14.51B · PureKD Mix291

[English](README.en.md) · [完整技术报告](REPORT.md) · [实验索引](EXPERIMENTS.md) · [逐张量清单](tensors.csv) · [复算](recompute.py) · [逐层专家图与模型下载](https://2485384996-bit.github.io/xiaozhuang-14.51b/) · [权重与模型卡](https://huggingface.co/lougic/Xiaozhuang-14.51B-PureKD-Mix291-GGUF) · [下载与中间版本](CHECKPOINTS.md)

**把 35B 角色模型的判断和口吻，装进一份 6.797 GiB 的 GGUF。** 小庄读入一段记忆、眼前的场景、对方发言和当轮分析，先写角色的心理，再写她愿意说出口的话。应用只展示后一段。模型本身不检索记忆，也不发送消息。

> 收到一张手绘明信片。上面的桥歪歪扭扭，桥边画了两把小伞。画画的人问，“这桥画成这样，你还敢过吗？”
>
> **小庄**　桥是歪了点，伞倒是画得挺齐。

这是正式 Mix291 本地实答。输入明确提醒模型留意细节。[另两道新写的例子](examples.json)里，它能区分照片署名和公开许可，但核对改约通知时只纠正时间，漏掉了地点。三个例子供检查接线和观察风格，不计入评测。

## 让容量花在对话最需要的地方

| 项目 | 关键选择 | 结果 |
|---|---|---|
| 结构剪枝 | 每层按正文与模板路由频次 80∶20 排序，物理抽取专家和路由行 | 256 → 96 个路由专家，保留 40 层、共享专家和 top-8。文本参数减少 58.12% |
| 全参数蒸馏 | 在相同前文上学习 35B DPO224 的全词表概率，32 次更新 | 24 道未参与本轮调参的题，教师到学生平均 KL 从 0.03432 降到 0.03080 |
| 混合精度 | 逐组切换精度，整模回放，比较每多用 1 MiB 带来的损失变化 | 比原 Q3 多用 780.81 MiB，196 题上收回 77.7% 的额外负对数损失 |
| 本机推理 | Windows，RTX 5060 Laptop 8 GB，单路，38/41 个放置单元上卡 | 200 道常规题，完整回复中位 0.941 秒，解码速度中位 52.08 token/s |

![量化体积和复核损失，以及 200 道同题的回答分级](results.zh.svg)

## 和更大模型放在同一道题上

从已有常规样本中取全部 49 道原创情境，核对输入词元，打乱两版顺序，由一个 AI 评审同时盲读。35B 是训练过的 DPO224 教师。表中的 14.51B 是**最终发布的量化文件**。

| 指标 | 35B DPO224 | 14.51B Mix291 |
|---|---:|---:|
| 良好及以上，主要指标 | 29/49 | 29/49 |
| 至少可用 | 45/49 | 48/49 |
| 同题偏好 | 14 | 15 |

另有 20 题持平。两版在良好及以上的总数相同，各有 12 题独自达到这一档。差值的 95% 重抽区间为 −18.37 至 +18.37 个百分点。样本小，使用过的题和不同生成后端限制了推断。可用数与偏好数的领先都不足以证明稳定优势。更广的 300 题比较中，**量化前**的纯蒸馏学生仍比教师多犯了 9 个明确硬错。[评审办法与全部结果](REPORT.md)

更清楚的提升来自量化方案本身。同一 14.51B 学生、相同后端、200 道同题，良好及以上从 Q3 的 **115/200** 增至 **140/200**，配对差 +12.5 个百分点，95% 区间 +3.5 至 +21.5。单独看未参与选档的 100 题，结果为 59 → 70。代价是多占显存，解码速度也略低。该轮与上表的判读分开进行。

## 下载和运行

[Hugging Face](https://huggingface.co/lougic/Xiaozhuang-14.51B-PureKD-Mix291-GGUF) · [下载 Mix291 · GGUF · 6.797 GiB](https://huggingface.co/lougic/Xiaozhuang-14.51B-PureKD-Mix291-GGUF/resolve/a9929916df2bb81b611108eaa940c08e18e6ba8a/Xiaozhuang-14.51B-PureKD-Mix291-89f3b3cefa.gguf) · [版本文件 · mix291](https://huggingface.co/lougic/Xiaozhuang-14.51B-PureKD-Mix291-GGUF/tree/mix291) · [SHA-256](https://huggingface.co/lougic/Xiaozhuang-14.51B-PureKD-Mix291-GGUF/blob/a9929916df2bb81b611108eaa940c08e18e6ba8a/WEIGHTS.sha256)

| 文件 | 内容 |
|---|---|
| `Xiaozhuang-14.51B-PureKD-Mix291-89f3b3cefa.gguf` | 合并后的纯文本模型，7,297,755,424 字节。独立加载，无须再挂 DPO224 或其他 LoRA |
| [WEIGHTS.sha256](WEIGHTS.sha256) | 整文件 SHA-256 |
| [prompt.json](prompt.json) | 固定模板和前后缀词元，正文单独分词 |
| [run_gguf.py](run_gguf.py) | 用 llama.cpp 本机接口检查输入并只打印发言 |

准备支持 `qwen35moe` 的近期 [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) 和 Python 3.10+。把 GGUF 放到这些脚本旁，在该目录执行。下面以 38 层卸载为例，请按显存余量下调 `-ngl`。安装包、系统负载、缓存和后端都会影响内存。

```bash
python verify_gguf.py Xiaozhuang-14.51B-PureKD-Mix291-89f3b3cefa.gguf
llama-server -m Xiaozhuang-14.51B-PureKD-Mix291-89f3b3cefa.gguf --host 127.0.0.1 --port 8091 -c 1536 -b 128 -ub 128 -np 1 -ngl 38
```

另开终端，切到同一目录。`--check-only` 对照三条虚构输入的词元摘要。遇到截断、缺栏或重复标题，示例会报错并拦下正文。

```bash
python run_gguf.py --check-only
python run_gguf.py --case 1
```

示例发言取自在用的 40 层本机运行器。通用服务器在不同构建上可能生成不同文字。通用示例的验证范围见[复现实验附录](EXPERIMENTS.md)。

## 不下载权重也能核对

```bash
python prune.py
python recipe.py
python -m pip install numpy
python recompute.py
python history.py
```

前两项重新生成 40 层专家名单，核对三档矩阵精度和文件大小。后两项从数值记录复算分数、区间、组合选择和性能。另有[分块蒸馏与优化器](kd_step.py)及[小规模梯度检查](step_check.py)。原始训练语料、历史题面和私有部署环境不随附，完整训练和盲评无法仅凭本仓逐字重做。

[35B 教师](https://github.com/2485384996-bit/xiaozhuang-35b) · [8B 中文写作](https://github.com/2485384996-bit/xiaozhuang-kit/tree/main/models/xz8b-v8) · [4B 台词适配器](https://github.com/2485384996-bit/xiaozhuang-kit/tree/main/models/v14-epoch3)

模型以 [Qwen3.5-35B-A3B-Base](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base) 为起点，GGUF 元数据声明 Apache-2.0。详见[许可原文](LICENSE)和[修改与权利说明](NOTICE.md)。本项目为非官方角色对话研究，与原作及基座发布方无隶属关系。
