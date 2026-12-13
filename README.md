---
license: AGPL-3.0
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

# Roast Bot LoRA

A LoRA fine-tune of Qwen2.5-0.5B-Instruct for Chinese roast / sharp-tongued dialogue (entertainment-oriented), with built-in refusal behavior for unsafe requests.

[简体中文](./README_zh_CN.md)

## Intended Use

For **research, entertainment, and learning only**. Outputs are fictional dialogue and are not directed at real individuals.
Do not use this model for harassment, bullying, attacking real people, or generating illegal or discriminatory content.

## What you need

This repo is a **LoRA adapter**, not a standalone model. Two components are required at runtime:

1. **Base model** — `Qwen/Qwen2.5-0.5B-Instruct` (~1 GB, download from Hugging Face / ModelScope)
2. **This adapter** — `adapter_model.safetensors` (34 MB, from the v1.0 Release)

The adapter alone cannot generate text; it must be attached to the base model. To get a **single-file standalone model**, merge the adapter into the base with `model.merge_and_unload()` and save — the result is a normal ~1 GB model that needs no peft library.

## Usage

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base = "Qwen/Qwen2.5-0.5B-Instruct"                      # base model (fixed)
lora = "Hello666cpu/roast-lora-qwen2.5-0.5b"             # trained LoRA model name
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, device_map="auto")
# Weights are on GitHub Release: download roast-lora-weights.zip and extract to ./adapter
model = PeftModel.from_pretrained(model, "./adapter")

msg = "<|im_start|>user\n礼貌吗<|im_end|>\n<|im_start|>assistant\n"
enc = tok(msg, return_tensors="pt").to(model.device)
out = model.generate(**enc, max_new_tokens=60, do_sample=True, temperature=0.9)
print(tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Training

- LoRA r=16, alpha=32, target modules q/k/v/o/gate/up/down proj (~8.8M trainable parameters)
- Dataset: 999 roast samples + 160 refusal samples (14 categories) + 5 counter-examples
- 3 epochs, covering 40 instruction forms (15 imperative + 25 natural conversational patterns)

## Safety

The model is trained to refuse requests involving weapons, chemical/biological agents, doxxing, self-harm, and discrimination. Refusal is **not guaranteed** — style output may occasionally contain profanity. Add an output filter layer when deploying. This repo does not contain, nor encourage, content intended for real-world harm.

## License & Attribution

**Original contributions in this repo** (the LoRA adapter weights `adapter_model.safetensors`, `adapter_config.json`, and the project training scripts) are licensed under the **GNU AGPL-3.0**; see [LICENSE](./LICENSE) for the full text.

**Base model** Qwen/Qwen2.5-0.5B-Instruct is released by the Qwen team at Alibaba Cloud under the Apache-2.0 license. This repo does not include the base weights. Please comply with its original license and attribution:
- Base model: Qwen/Qwen2.5-0.5B-Instruct (https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- Base model license: Apache-2.0

AGPL-3.0 scope: if you distribute a modified version of this adapter, or provide a modified version to users over a network, you must make the corresponding source available under AGPL-3.0. Third-party components (base weights, tokenizer data) retain their original licenses and are not covered here.

## Known Limitations

- 160 refusal samples do not cover every unsafe phrasing; unseen requests may slip through
- Style tends to be mild; roughly 1,000 samples set the upper bound on quality
- Occasional profanity — use an output filter as a backstop
