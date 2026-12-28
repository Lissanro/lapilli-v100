# One V100 SXM2: a fine-tune of Qwen4-35B-A3B

Reported by **huh-admin** in [issue #53](https://github.com/chris83-dev/lapilli-v100/issues/53), December 27, 2026. Eleutheria, a
fine-tune of Qwen4-35B-A3B published as BF16 weights, is converted for a V100, then served on one card. The figures below are as
reported.

## The machine

| | |
|---|---|
| GPU | Tesla V100-SXM2-32GB |
| Build | CUDA 12.8, `-DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=70`; the family's 23 tests pass |
| Version | not given (the engine's message it quotes came with v0.16) |
| Model | `CVLTAI/Eleutheria` (Apache-2.0), BF16 safetensors without an MTP head; a pack of 35.4 GB with the image encoder |
| Settings | 16,384 tokens of context, four slots, the DFlash 2 drafter |

## The pack a V100 reads

The five steps of the [guide](../model-file/qwen4-35b-a3b.md), with `--dense-i8`, `--head-i8` and `--hc-fp8`, make a pack that a V100
refuses at start, and that pack cannot be repaired: the conversion has to be run again. Since v0.18 the guide says so. These two
commands work:

```sh
python3 tools/convert/convert.py --checkpoint Eleutheria --out BASE.basalt --ple-q iq4_nl
python3 tools/convert/convert.py --drafter RadixArk/Qwen4-35B-A3B-Dflash2 --into BASE.basalt --undo-dir UNDO
```

The second one adds the drafter to the pack in place, so it needs no room for a second copy.

## Writing

Temperature 0, two runs each, wall-clock tokens/s:

| | With the drafter | Without it |
|---|--:|--:|
| Short prose, 200 tokens | 95.2 / 103.1 | 88.3 (warm) |
| Long prose, 256 tokens | 101.4 / 109.0 | 84.9 / 89.6 |
| Structured JSON, 400 tokens | 138.1 / 146.1 | 90.2 / 94.5 |

The drafter is the original model's, not trained on the new weights: 53 to 58% of its drafts are accepted on these prompts. On their own
evaluation the pack answers as well as the same model served from a GGUF: 14 right answers out of 25, against 13.

## The report

The full report is in [issue #53](https://github.com/chris83-dev/lapilli-v100/issues/53). Thank you, huh-admin.
