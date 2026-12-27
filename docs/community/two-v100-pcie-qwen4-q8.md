# Two V100 PCIe on Linux: a Q8_0 GGUF of Qwen4-35B-A3B, against Ollama

Reported by **Factual6672** in [issue #19](https://github.com/chris83-dev/lapilli-v100/issues/19#issuecomment-8014727435)
(v0.16, December 24, 2026) and [issue #51](https://github.com/chris83-dev/lapilli-v100/issues/51) (v0.17, December 27).
Qwen4-35B-A3B, converted from their own Q8_0 GGUF, runs on two V100s with its layers split between them, against Ollama with
the same GGUF. The figures below are as reported.

## The machine

| | |
|---|---|
| GPU | 4 x Tesla V100 PCIe 32 GB (PG500-216), 250 W; the two used here are on PCIe 3.0 x8 |
| CPU | Intel Core i5-7600K, 4 cores, no AVX-512 |
| Memory | 64 GB |
| System | Linux Mint 22.3, NVIDIA driver 580.196.07, Lapilli in Docker, built from its `Dockerfile` |
| Version | v0.16 (`v0.16.0-v100.1`), then v0.17 (`v0.17.0-v100.1`), with the same pack |
| Model | Qwen4-35B-A3B Q8_0: 61.5 GB once converted, the drafter and the vision part from the official pack |

## The figures

`--gpu 0,1 --gpu-mode split --kv int8 --max-context 262144 --ple-io direct`. The median of three passes after a warm-up,
temperature 0, thinking off, one request at a time:

| | Ollama 0.40.25 (draft 2) | v0.16 | v0.17 |
|---|--:|--:|--:|
| Conversation, tokens/s | 75 | 114 | 116 |
| JSON, tokens/s | 95 | 169 | 172 |
| Prose, tokens/s | 66 | 107 | 108 |
| Code, tokens/s | 96 | 156 | 152 |
| The four, on average, tokens/s | 83 | 137 | 137 |
| Reading 13,154 tokens, tokens/s | 1,587 | 6,240 | 6,219 |
| Reading 28,424 tokens, tokens/s | 1,377 | 6,336 | 6,641 |
| Right answers out of 21 | 19 | 20 | 21 |
| Ready after | already loaded | 63 s | 63 s |
| Memory on the two cards | another setup | about 51 GB | about 45 GB |

Ollama ran the way they use it every day, over three cards with a context of 1M: the settings are not the same. All the wrong
answers were on the long-document question, and the report says that the questions are too few to compare accuracy.

## From the start log (v0.16)

The first card holds layers 0 to 18, the second one 19 to 39, with every expert on the cards. The KV memory grows with each
conversation (elastic KV, on Linux), peer access is off, and the second card receives 6.5 GB/s from the host.

`--ple-io ram` made no real difference to the speeds, and the server was ready after 85 s instead of 64.

## To know when upgrading

Since v0.17 the server of the image runs as uid 1000: a key file that only root can read, fine in v0.16, stops the start
([platforms](../platforms.md)).

## The report

The full reports are in [issue #19](https://github.com/chris83-dev/lapilli-v100/issues/19#issuecomment-8014727435) and
[issue #51](https://github.com/chris83-dev/lapilli-v100/issues/51). Thank you, Factual6672.
