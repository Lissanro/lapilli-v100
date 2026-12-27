# Two V100 SXM2 on PCIe x8 and x16: which card goes first

Reported by **863944536** in [issue #45](https://github.com/chris83-dev/lapilli-v100/issues/45), December 22 to 25, 2026, with
v0.16, then v0.17, built from source. Qwen3.8-Flash-Next runs on two V100s whose links do not have the same width: the
report answers which one should be the main card. The figures below are as reported. Those of v0.17 were measured and written
up by the model itself, served by Lapilli on this machine.

## The machine

| | |
|---|---|
| GPU | 2 x Tesla V100-SXM2-32GB, power limit 249 W, no NVLink |
| PCIe | 3.0: x8 for GPU 0, x16 for GPU 1 |
| CPU | Intel Xeon E5-2696 v3 |
| Memory | 123 GiB |
| System | Ubuntu 26.04, NVIDIA driver 580.196.07, CUDA 12.9 |
| Version | v0.16 (`255981e`), then v0.17 (`v0.17.0-v100.1`) |
| Model | Qwen3.8-Flash-Next `UD-Q4_K_XL`, converted there from Unsloth's GGUF, with the MTP drafter and without the vision part |

## The main card on x8, then on x16

```sh
basalt serve Qwen3.8-FN-UD-Q4_K_XL-novision.basalt \
  --gpu 1,0 --gpu-mode peer --kv int8 --mmap-experts --resident-experts \
  --peer-exclusive --vram-reserve-mib 700 --ram-reserve-mib 16384 \
  --max-context 262144 --port 8080
```

v0.17, `tools/bench_serve.py`, 300 tokens an answer, the median of three passes after a warm-up:

| | x8 first (`--gpu 0,1`) | x16 first (`--gpu 1,0`) |
|---|--:|--:|
| Thinking, tokens/s | 147.1 | 151.6 |
| Code, tokens/s | 133.8 | 142.8 |
| Conversation, tokens/s | 100.5 | 106.9 |
| Reading a prompt of 26,273 tokens, tokens/s | 3,463 | 3,785 |
| Writing after it, tokens/s | 103.3 | 110.0 |
| The main card, at most | 39 °C, 244 W | 39 °C, 261 W |
| The second card, at most | 32 °C, 184 W | 35 °C, 158 W |

With the x16 card first, writing gains 3 to 7% and reading 9%.

These runs are short. In a long session with v0.16, the main card had reached 70 °C, where another engine kept both cards near
45 °C: that is what the issue first reported.

An agent then built a small Python package with its tests, once in each order. The two sessions are not the same work (12 requests
and 9,417 tokens, then 30 and 19,941), but both wrote at a median of about 145 tokens/s (145.2 and 144.2). In their real work with
the same agent, the report gives 120 tokens/s on average.

## `peer` or `split`

v0.16, three prompts, `--gpu 0,1`, tokens/s:

| | `--gpu-mode peer` | `--gpu-mode split` |
|---|--:|--:|
| Thinking | 141.2 | 117.2 |
| Code | 143.0 | 139.9 |
| Conversation | 98.1 | 99.1 |

In `peer`, the default, the main card runs every layer and works harder than the second one. In `split`, each card holds half of
the layers: the load and the temperatures are close, and writing is as fast or slower.

## The report

The full report, with the start logs, is in [issue #45](https://github.com/chris83-dev/lapilli-v100/issues/45).
Thank you, 863944536.
