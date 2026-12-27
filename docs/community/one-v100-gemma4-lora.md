# One V100 PCIe on Linux: a LoRA adapter on Gemma 4

Reported by **nebod99** in [issue #31](https://github.com/chris83-dev/lapilli-v100/issues/31#issuecomment-8124583102),
December 27, 2026, with v0.16. nebod99 asked for LoRA adapters, then checked them on another card and another system than
ours. The figures below are as reported.

## The machine

| | |
|---|---|
| GPU | 1 x Tesla V100 PCIe 32 GB |
| System | Linux, NVIDIA driver 580.196.07, CUDA 12.6.3 |
| Version | v0.16 (`255981e`, the `v0.16.0-v100.1` release) |
| Model | Gemma 4 26B A4B, the `NVFP4-F8` pack, with the rank-8 GGUF adapter of the issue, made by hotdogs on Hugging Face |

## The answers

- The engine's own test (`gemma4_lora_test`) passes on the card.
- 18 requests out of 18: with the adapter at scale 0, with no adapter chosen, and back to the model alone after an adapter, the
  answers are those of the model loaded without it. At scale 1, two prompts out of three get another answer, the same each time.
- 19 requests out of 19 on conversations taken in turn, with the scale of the adapter changing, and on refusals: an unknown id, a
  scale out of range and the same id twice get a 400, and the next request is served.
- Without drafts (`--spec 0 --suffix-draft 0`), ten answers out of ten are the ones written with drafts, at both scales.

## The speed

131,072 tokens of context, fp16 KV, one request at a time, temperature 0, thinking off. The median of six pairs of runs in
alternation (three runs for the model alone), tokens/s:

| | after 77 tokens | after 7,238 tokens |
|---|--:|--:|
| The model alone | 204.67 | 172.86 |
| The adapter loaded, scale 0 | 206.16 | 173.84 |
| The adapter in use, scale 1 | 189.05 | 164.44 |

An adapter that is loaded and not used costs nothing. In use, it takes 8.3% on the short prompt and 5.4% on the long one, the change
of text and of drafts included. It holds 3 MiB of VRAM.

Not tested: other model names (`--lora-alias`), several requests at once, the quality of the model as a whole.

## The report

The full report is in [issue #31](https://github.com/chris83-dev/lapilli-v100/issues/31#issuecomment-8124583102).
Thank you, nebod99.
