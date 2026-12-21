---
license: agpl-3.0
library_name: peft
base_model: Qwen/Qwen2.5-0.5B-Instruct
pipeline_tag: text-generation
tags:
- not-for-all-audiences
- chinese
- roast
- humor
- dialogue
- lora
- qwen2.5
---

# 怼人模型 LoRA（Roast Bot）

基于 Qwen2.5-0.5B-Instruct 的 LoRA 微调，专用于中文怼人/毒舌对话（娱乐向），同时内置拒答能力。

[English README](./README.md)

## 用途

仅供**研究、娱乐与学习**。输出为虚构对话，不针对真实个人。
禁止用于骚扰、霸凌、攻击真实个人、生成违法或歧视内容。

## 你需要什么

本仓库是 **LoRA 适配器**，不是独立模型。运行时需要两样东西：

1. **基座模型** — `Qwen/Qwen2.5-0.5B-Instruct`（约 1 GB，从 Hugging Face / ModelScope 下载）
2. **本适配器** — `adapter_model.safetensors`（34 MB，来自 v1.0 Release）

适配器单独无法生成文本，必须挂在基座上才能运行。想要**单文件独立模型**：用 `model.merge_and_unload()` 把适配器合并进基座后保存，得到一个约 1 GB 的普通模型，加载时不再需要 peft 库。

## 使用

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base = "Qwen/Qwen2.5-0.5B-Instruct"                      # 基座模型（固定）
lora = "Hello666cpu/roast-lora-qwen2.5-0.5b"             # 训练好的 LoRA 模型名
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, device_map="auto")
# 权重在 GitHub Release：下载 roast-lora-weights.zip 解压到本地 ./adapter
model = PeftModel.from_pretrained(model, "./adapter")

msg = "<|im_start|>user\n礼貌吗<|im_end|>\n<|im_start|>assistant\n"
enc = tok(msg, return_tensors="pt").to(model.device)
out = model.generate(**enc, max_new_tokens=60, do_sample=True, temperature=0.9)
print(tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True))
```

## 训练

- LoRA r=16, alpha=32, 目标模块 q/k/v/o/gate/up/down proj（约 880 万可训练参数）
- 语料：2547 条怼人 + 160 条拒答（14 类）+ 5 条日常反例
- 3 轮训练，覆盖 40 种 instruction 形式（15 祈使句 + 25 自然对话句式）

## 安全说明

模型内置拒答训练，实测对武器制造、生化毒气、人肉搜索、自残、歧视等违规请求会拒绝。
但拒答非 100% 可靠，且风格偶有脏话——部署时建议额外加输出过滤层。
本仓库不包含也不鼓励任何用于真实伤害的内容。

## 许可与署名

**本仓库的原创贡献**（LoRA adapter 权重 `adapter_model.safetensors`、`adapter_config.json`
及本项目训练脚本）采用 **GNU AGPL-3.0** 许可证，完整文本见 [LICENSE](./LICENSE)。

**基座模型** Qwen/Qwen2.5-0.5B-Instruct 由阿里云 Qwen 团队发布，采用 Apache-2.0 许可证。
本仓库不包含基座权重，使用时请遵守其原始许可与署名要求：
- Base model: Qwen/Qwen2.5-0.5B-Instruct (https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- Base model license: Apache-2.0

AGPL-3.0 义务范围：若你分发本 adapter 的修改版，或通过修改版向网络用户提供服务，
需按 AGPL-3.0 向用户提供相应源码。第三方组件（基座权重、tokenizer 数据）保留其原有许可，不受此约束。

## 已知局限

- 拒答语料 160 条，未穷尽所有违规表述
- 风格质量受约 2500 条语料规模限制
- 偶有脏话，需过滤层兜底
