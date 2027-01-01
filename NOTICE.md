# 修改与权利说明 · Modifications and attribution

## 小庄 14.51B PureKD Mix291

本项目使用 [Qwen/Qwen3.5-35B-A3B-Base](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base/tree/0f0813072d2358973511097385626f21fcb6d422)，沿用上游 [Apache License 2.0](LICENSE)。保留上游声明 **Copyright 2026 Alibaba Cloud**。该上游版本未发现另附的 NOTICE 文件。GGUF 中的通用架构、来源和若干默认标记来自上游，识别本次修改请使用文件摘要和逐张量清单。

发布文件已经修改。选取文本主干，不含视觉与附加多词元预测组件。合并小庄 DPO224 角色适配器，每层将路由专家从 256 个裁为 96 个，保留共享专家和 top-8，随后进行第 234 批纯蒸馏全参数更新，并按第 291 批选出的张量精度导出 GGUF。该版本是独立衍生模型。底座作者没有对本项目背书。

庄方宜出自《明日方舟：终末地》。角色名、作品、商标与相关美术权利属于鹰角网络及其他相应权利人。本项目为非官方文本模型研究。没有随附原作素材、私有训练文本或历史对话，也未授权使用第三方标识。示例场景为本次新写。生成内容可能不准确或复现已有措辞，公开使用前应复核。

## English

Derived from the [pinned Qwen3.5-35B-A3B-Base release](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base/tree/0f0813072d2358973511097385626f21fcb6d422). The upstream [Apache License 2.0](LICENSE) and attribution **Copyright 2026 Alibaba Cloud** are preserved. No separate NOTICE file was found at this upstream revision. Some generic GGUF identifiers and defaults are inherited. Identify the modified artifact by file digest and tensor manifest.

The model has been modified. We used the text backbone, excluding vision and auxiliary multi-token prediction components. We merged the Xiaozhuang DPO224 adapter, reduced routed experts from 256 to 96 per block while preserving shared experts and top-8, updated all student parameters with run 234 PureKD and exported a mixed-precision GGUF using the run 291 allocation. This independent derivative carries no upstream endorsement.

Zhuang Fangyi is a character from Arknights: Endfield. Characters, works, trademarks and art belong to Hypergryph and their respective rights holders. This unofficial text-model study includes no game assets, private training texts or archived conversations and conveys no rights to third-party marks. Example scenarios were written for this release. Check generated text before public use, as it may be inaccurate or reproduce existing phrases.
