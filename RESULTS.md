# Local AI test results

Tested 2026-11-04 to 2026-12-05 on one AMD Radeon RX 7900 XT (20 GB) under CachyOS. The full hardware and software list is in the [README](README.md#hardware-and-software). Raw data is in `results/`.

## Recommendations

| Job | Use | Start with |
|---|---|---|
| Fast chat, code, agents | Qwen4-35B-A3B UD-IQ3_XXS + MTP and an expert cache on upstream llama.cpp, ROCm | `scripts/chat_qwen4.sh` |
| Fast chat when VRAM is tight (other GPU apps open) | Ternary Bonsai 2.5 27B Q2_0 + MTP on the PrismML llama.cpp fork, ROCm | `scripts/chat_bonsai.sh` |
| Slovenian text | Qwen3.8-27B IQ4_XS on ROCm | `scripts/chat.sh` |
| Long output where tokens/s matters | Bonsai (above); before that, Qwen3.6-35B-A3B IQ4_XS on ROCm | See below |
| Speech to text (Slovenian) | Whisper turbo fully fine-tuned on ARTUR (`models/artur_full_v1/best`), PyTorch ROCm | `scripts/artur_eval.py` and `scripts/stt_eval.py` score it; no transcription tool yet |
| Text to video | Wan 2.2 TI2V-5B Q8 in ComfyUI, 20 steps, tiled decode | `scripts/video_ui.sh` |
| Phone/remote use of chat and video | Password gate plus Cloudflare quick tunnels | `scripts/remote.sh up` |

## LLM

12 tasks at temperature 0, one seed, 4,096 token limit, 16K context. This is a smoke test, not a ranking. Nine tasks are auto-checked; translation, writing and code were read by Claude, not a native Slovenian speaker. Only Bonsai's code answer was run (it passed 5 hand-written cases); the others were read, not run.

| Model | Backend | Auto-checks | Answered | Total time | Median | Tokens/s |
|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B UD-IQ3_XXS + MTP, reasoning low** | ROCm, llama.cpp `e339c7d` | 9/9 | 12/12 | **22 s** | **1.6 s** | 98 |
| Qwen4-35B-A3B UD-IQ3_XXS + MTP, default reasoning | ROCm, llama.cpp `e339c7d` | 9/9 | 12/12 | 37 s | 2.5 s | 100 |
| Ternary Bonsai 2.5 27B Q2_0 + MTP | ROCm, PrismML fork | 9/9 | 12/12 | 41 s | 1.9 s | 94 |
| Ternary Bonsai 2.5 27B, reasoning effort medium | ROCm, PrismML fork | 9/9 | 12/12 | 46 s | 3.0 s | 100 |
| Qwen3.8-27B IQ4_XS | ROCm | 9/9 | 12/12 | 77 s | 4.3 s | 35 |
| gemma-4-26B Q4_K_XL | Vulkan | 8/9 | 11/12 | 91 s | 4.5 s | 118 |
| Qwen3.8-27B Q4_K_XL | ROCm | 9/9 | 12/12 | 158 s | 4.2 s | 31 |
| Qwen3.6-35B Q4_K_XL `-ncmoe 8` | ROCm | 9/9 | 12/12 | 176 s | 15.6 s | 68 |
| Qwen3.6-35B IQ4_XS | ROCm | 9/9 | 11/12 | 186 s | 12.3 s | 92 |

- **Tokens/s does not predict answer time.** The Qwen3.6-35B wrote about 6x the tokens of Qwen3.8-27B IQ4_XS, mostly reasoning. Turning reasoning down may change this and is untested.
- **Empty answers:** Qwen3.6-35B IQ4_XS (code) and gemma (arithmetic) spent the whole token limit reasoning.
- **Slovenian:** gemma invented words ("pratim", "tork", "nalogne"). The Qwen models were much better but still made grammar errors, such as "krajši srečanje". Bonsai was clearly worse than Qwen3.8 in Slovenian: "tork" for "torek", "bom občasno na dostopni", "se izvinjam za morebitne nevsebe", and an invented note that its translation was "naravno in plesno".
- **Bonsai at reasoning effort medium** was not faster here: it wrote more tokens on the short math tasks (476 vs 89 on arithmetic) and fewer on others.

### Ternary Bonsai 2.5 27B (added 2026-11-25)

[PrismML's ternary build of Qwen3.8-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF): weights are −1/0/+1 with one scale per 128, stored in a Hadamard-rotated basis, 6–8 GB on disk. The `-mtp` files add a multi-token-prediction draft head for speculative decoding. Three packings of the same weights:

- `Q2_0` (7.1 GiB) runs on stock llama.cpp from b11556.
- `PQ2_0` (7.0 GiB) and `PTQ1_0` (5.8 GiB) need the [PrismML fork](https://github.com/PrismML-Eng/llama.cpp).

PrismML only tests the fork on CUDA and Metal. It builds for ROCm with [one two-line patch](patches/prism-llama.cpp-hip-events.patch) and with `-DLLAMA_USE_PREBUILT_UI=OFF`, because its web-UI download no longer matches the published assets. Perplexity on 300 KB of English docs (2048 context, 20 chunks) agrees across builds, so the fork's kernels compute correctly on RDNA3: stock Q2_0 3.611, fork Q2_0 3.610, fork PTQ1_0 3.626.

**llama-bench**, batch 1, flash attention on, 3 repetitions:

| Build | File | Prompt (pp2048) | Generation (tg128) |
|---|---|---|---|
| Stock llama.cpp `9e2a04a`, ROCm | Q2_0 | 943 | 47.7 |
| Upstream master `52f6e02` (2026-11-25), ROCm | Q2_0 | 957 | 48.2 |
| Stock llama.cpp, Vulkan | Q2_0 | 811 | 17.8 |
| PrismML fork `910442b`, ROCm | Q2_0 | 924 | 54.5 |
| PrismML fork, ROCm | PQ2_0 | 914 | 55.7 |
| PrismML fork, ROCm | PTQ1_0 | 695 | 56.3 |

Generation at 8K depth is 50.0 tokens/s, so long chats barely slow down. HIP graphs off (`GGML_CUDA_DISABLE_GRAPHS=1`) and flash attention off each change it by under 2 tokens/s.

**Real prompts through llama-server** (`scripts/server_speed.py`): 5 prompts (code, prose, reasoning, JSON, Slovenian), 768 new tokens each, temperature 0.6, reasoning effort medium. llama-bench can't measure drafting because it uses synthetic tokens.

| Build | File | Drafting (tokens ahead, min probability) | Tokens/s | Drafts accepted |
|---|---|---|---|---|
| Stock | Q2_0 | off | 47.3 | – |
| Stock | Q2_0-mtp | 3, 0 | 77.3 | 58% |
| Fork | Q2_0 | off | 53.7 | – |
| **Fork** | **Q2_0-mtp** | **2, 0** | **89.4** | 66% |
| Fork | Q2_0-mtp | 2, 0.2 | 89.5 | 68% |
| Fork | Q2_0-mtp | 3, 0 | 85.8 | 56% |
| Fork | Q2_0-mtp | 3, 0.3 | 87.0 | 62% |
| Fork | Q2_0-mtp | 4, 0 | 85.0 | 51% |
| Fork | PQ2_0-mtp | 2, 0 | 90.6 | 66% |
| Fork | PQ2_0-mtp | 3, 0 | 86.2 | 56% |
| Fork | PTQ1_0-mtp | 2, 0 | 66.2 | 67% |
| Fork | PTQ1_0-mtp | 3, 0 | 44.1 | 57% |
| Fork | PTQ1_0-mtp | 4, 0 | 21.6 | 50% |
| Fork, 8-bit KV cache | Q2_0-mtp | 2, 0 | 79.4 | 63% |

- **Use Q2_0-mtp on the fork, drafting 2 tokens.** PQ2_0 is within noise of it, and Q2_0 also runs on stock llama.cpp.
- **PTQ1_0 is a trap on AMD.** It's the smallest file and the fastest at plain decoding, but checking several drafted tokens at once is slow on HIP, and it gets worse the further it drafts. PrismML recommends it for NVIDIA.
- **Why not faster:** the weights are 7.1 GiB, which the card's bandwidth could read about 110 times a second. Plain decoding reaches about 54. Matrix-vector kernels alone run near bandwidth in `test-backend-ops`, so the rest of the time goes to the many small non-matmul ops. That's unconfirmed: no ROCm profiler is installed.

**Context and VRAM** (whole card, including about 2.9 GB of desktop):

| Context | KV cache | VRAM | Tokens/s |
|---|---|---|---|
| 64K | f16 | 15.6 GB | ~89 |
| 128K | f16 | 20.0 GB, card full | not used |
| 128K | q8_0 | 16.6 GB | 79 |
| 256K | f16 | fails to load | – |

`scripts/chat_bonsai.sh` defaults to 64K; `LONG=1` gives 128K with an 8-bit KV cache.

**Tool calling** (`scripts/tool_calls.py`): 6 OpenAI-style requests with 4 tools, temperature 0. Each is checked for the right tool and arguments: a weather lookup, a currency conversion with ISO codes, a calendar event asked in Slovenian (the date has to come out as 2026-12-03), a file search, a question that needs no tool, and two parallel weather calls.

| Model | Passed | Total time |
|---|---|---|
| Qwen4-35B-A3B (`chat_qwen4.sh`) | 6/6 | 5.5 s |
| Bonsai 2.5 27B (`chat_bonsai.sh`) | 6/6 | 6.6 s |
| Qwen3.8-27B IQ4_XS (`chat.sh`) | 6/6 | 17.5 s |

Both produced identical calls. Six cases is a smoke test; PrismML's own agentic benchmarks are on the model card.

**Help from the community:** the model comes from Qwen3.8-27B, so I checked 0xSero's work. 0xSero publishes no Qwen- or Bonsai-specific skills. Their [model-toolkit](https://github.com/0xSero/model-toolkit) has general agent skills for measuring models: throughput, runtime checks, KL divergence, lm-eval, GPQA, Terminal-Bench and DeepSWE. Their [local-ai-registry](https://github.com/sybil-solutions/local-ai-registry) has a Bonsai 2 recipe for NVIDIA but nothing for RDNA3. Neither is used here yet.

### Qwen4-35B-A3B (added 2026-12-05)

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) is a multimodal MoE with 3B active parameters. Unsloth's GGUFs come in two shards. The first holds the transformer and a built-in MTP draft layer. The second (10.7 GiB, the same in every quant) is the "engram" per-layer embedding table, which [Unsloth's guide](https://unsloth.ai/docs/models/qwen4) keeps off the GPU with `-ot per_layer_token_embd=CPU` and `--lazy-mode on`. Support landed in llama.cpp `74e7f44` (#33626). This build is `e339c7d`, in the `third_party/llama.cpp-master` worktree.

The first shard of `UD-IQ4_XS` is 19.1 GiB and `UD-IQ3_XXS` 16.0 GiB, so neither fits the card fully once context and the desktop are counted. Two flags make up the difference. `-ncmoe N` keeps the experts of the first N layers in system RAM. `--moe-cache-mib` keeps a GPU cache of the experts those layers actually use.

**Real prompts through llama-server** (`scripts/server_speed.py`, same 5 prompts and 768 tokens as Bonsai, 16K context, reasoning effort low because Qwen4's template rejects `medium`). Desktop used about 4 GB of VRAM during this sweep:

| File | Experts in RAM (layers) | Expert cache | MTP draft | Tokens/s |
|---|---|---|---|---|
| UD-IQ3_XXS | 2 | – | off | 58.0 |
| UD-IQ3_XXS | 2 | – | 2 | 83.9 |
| **UD-IQ3_XXS** | **4** | **1500 MiB** | **2** | **92.7** |
| UD-IQ3_XXS | 4 | 2500 MiB | 2 | 92.7 |
| UD-IQ3_XXS | 6 | 2000 MiB | 2 | 91.0 |
| UD-IQ3_XXS | 8 | 3000 MiB | 2 | 90.4 |
| UD-IQ4_XS | 10 | 1500 MiB | 2 | 83.5 |
| UD-IQ4_XS | 12 | 2000 MiB | 2 | 75.1 |

- **MTP drafting 2 tokens is worth about 45%** (58.0 to 83.9). Drafting 3 was slower in single-prompt tests (72.7 vs 75.4), as Unsloth reports. A draft cutoff of `--spec-draft-p-min 0.6` dropped it to 70.8, and `--moe-cache-cpu-share 0.3` changed nothing (91.5 vs 91.4).
- **The expert cache makes RAM offload nearly free.** Without it, each RAM-resident layer costs about 2 tok/s (llama-bench tg128: 65.6 at 0 layers, 55.6 at 4). With a 1.5 GB cache, 8 layers in RAM still run at 90.
- **IQ3_XXS beats IQ4_XS on speed here.** IQ4_XS needs about 3 GB more VRAM, so more of it sits in RAM. Its quality difference is untested.
- **Without MTP or offload, llama-bench reaches 65.6 tok/s** (IQ3_XXS fully on the GPU at short context). The rest comes from drafting.

**Context and VRAM.** Context is cheap: only 10 layers keep a full KV cache, about 25 MiB per 1K tokens (64K is 1.6 GB). `scripts/chat_qwen4.sh` reads free VRAM at start and picks the number of RAM-resident expert layers to fit. Measured with the script, 5-prompt client, reasoning low:

| Context | Other VRAM in use | Experts in RAM (layers) | Tokens/s | Peak VRAM |
|---|---|---|---|---|
| 64K | 0.7 GB (fresh desktop) | 8 | 89.1 | 19.2 GB |
| 128K | 0.7 GB | 14 | 84.1 | 19.4 GB |
| 64K | 4.7 GB (desktop + 4 GB test allocation) | 22 | 73.4 | 19.3 GB |
| 128K | 4.7 GB | – | refuses to start | – |

**Gotchas:**

- **Use `--load-mode none`.** With the default mmap loading and RAM under pressure (about 28 GB of swap in use at the time), the server sat at 100% CPU for over 5 minutes without finishing. With `none` it loads in 12-30 s.
- **Don't overfill VRAM.** A 128K run with too few experts in RAM spilled past VRAM and ran at 22.8 tok/s. An earlier attempt hung at load, and the desktop session restarted later (cause not confirmed). The launch script refuses to start rather than overflow.
- **llama.cpp's `--fit` doesn't help here.** It aborts when any `-ot` is set. Without the `-ot`, it picked a split that ran at 77.6 tok/s (64K) and 37.7 (128K), against 89 and 84 for the script's choice.
- **Reasoning effort is `xhigh`, `high` (default), `low` or `off`.** Passing `medium` returns HTTP 500 from the chat template.

**Flags from a community recipe** ([sybil-solutions' Intel Arc B390 launch](https://github.com/sybil-solutions/local-ai-registry/blob/main/registry/launches/llama.cpp-vulkan-qwen4-35b-a3b-ud-q4-k-xl-mtp-vision-512k-b390.json)). Its `QWEN4_*` speedups are patches in a custom image, not upstream. The upstream flags were tested here after warming the page cache, alternating with the baseline (baseline 92.6, 92.7 and 92.8 tok/s):

| Change | Tokens/s |
|---|---|
| 8-bit KV cache for the draft layer (`-ctkd q8_0 -ctvd q8_0`) | 93.5, 93.4 |
| `--spec-draft-backend-sampling` | 92.6 |
| Both | 93.4 |
| Draft 1 token instead of 2 | 90.9 |

The draft-layer 8-bit KV cache is now in `chat_qwen4.sh`, which then ran at 92.0 tok/s at 64K. **The page cache matters more than any flag.** The engram table is read from disk per token, and right after 90 GB of downloads evicted it, the same config ran at 54 tok/s until it warmed up.

**ExLlamaV3 (EXL3) doesn't work on this card yet.** Two EXL3 quants were tried: [0xSero's experts-only 3.0 bpw](https://huggingface.co/0xSero/Qwen4-35B-A3B-EXL3-MCG3) and turboderp's 3.17 bpw. Both ran on exllamav3 1.7.0's prebuilt ROCm wheel with torch 2.13.0+rocm10.0.0. Both crash on gfx1100 with `Memory access fault ... on address 0x600400000` and `sq_intr` errors in the kernel log, as in [exllamav3#668](https://github.com/turboderp-org/exllamav3/issues/668). The automatic split faults while loading. A single-device load (`model.load(device=0)`, 18.2 GiB for 0xSero's quant, 15.0 GiB for turboderp's) gets to generation, but produced unrelated text before faulting. Setup notes for anyone retrying: AMD's pip ROCm needs `torch[device-gfx1100]` and `rocm[libraries,device-gfx1100]`. Without them every kernel fails with `device kernel image is invalid`.

Quality, from the 12-task smoke test above: 9/9 at both reasoning levels. Slovenian at default reasoning read as correct and natural. At low reasoning it made small slips ("ekpipe", "kakšna pomembna sestanka"). Not checked by a native speaker.

### Backend and settings

| Model | ROCm tokens/s | Vulkan tokens/s |
|---|---|---|
| Qwen3.6-35B IQ4_XS | 95 | 44.5 |
| Qwen3.8-27B IQ4_XS | 35.4 | 17.1 |
| Qwen3.8-27B Q4_K_XL | 31 | 16.1 |
| gemma-4-26B Q4_K_XL | 84 | 94.5 |

Short context, generation speed, stable in both run orders. The cause of the Qwen gap on Vulkan is unknown.

- **q8 KV cache:** skip it. It saves little VRAM and costs 7-13% generation speed.
- **Flash attention:** almost no effect.
- **`-ub 2048`:** on Qwen3.6-35B at 16K depth, prompt speed rises from 2,705 to 3,473 t/s with generation unchanged, but VRAM peaks at 19.9 GB. `-ub 1024` gives 3,059 t/s at 18.9 GB.
- **Qwen3.8-27B Q4_K_XL at 16K:** peaks at 20.1 GB, which is very tight. IQ4_XS peaks at 16.4 GB.
- **Qwen3.6-35B Q4_K_XL:** won't load fully on the GPU. `-ncmoe 8` runs at 76 t/s in the benchmark with an 18.7 GB peak.

## Speech to text (Slovenian)

The goal is meetings and conversations in Slovenian. Engines are scored on two test sets:

- **ARTUR 1.0** ([CLARIN.SI](http://hdl.handle.net/11356/1776), CC BY-SA 4.0): the Artur-N (spontaneous: free talk, faces, home) and Artur-J (public speech) parts. Split by speaker, so the 46 test speakers never appear in training. `scripts/fetch_artur.sh`, `scripts/artur_prepare.py`.
- **FLEURS Slovenian** test set: clean read speech, out of domain for the ARTUR fine-tune.

### Full fine-tune on ARTUR (best result)

Whisper large-v3-turbo, all 809M parameters, 25,265 training clips, 6,000 steps, batch 8, learning rate 1e-5, float32 weights (float16 makes Adam's weights NaN). It took 178 minutes with a 16.7 GiB VRAM peak. `scripts/stt_train.py artur_full_v1`. Development WER fell from 22.3% to 6.3%.

ARTUR test split, 2,026 clips, 8.6 hours:

| Engine | WER, all clips | WER, leak-free | Speed |
|---|---|---|---|
| **Turbo, full ARTUR fine-tune** | **7.64%** | **6.23%** | 203x realtime |
| Large-v3 | 22.53% | 17.69% | 92x |
| Turbo | 23.89% | 18.77% | 205x |
| Turbo + FLEURS LoRA | 25.43% | – | 174x |

- **Leak-free** drops test clips whose dialogue session also has tracks in training, and repeated smart-home sentences: 1,368 clips, 33 speakers. That's the number to trust. All 33 speakers improved (95% CI for the change: −14.9 to −10.8 points).
- **Leak-free by section:** public speech 5.4%, faces 4.2%, home 4.8%, free talk 7.8%, against 15.1–22.8% for stock turbo.
- **Caveat:** the leak-free set has almost no real dialogue, and ARTUR has almost no overlapping speech. A clean dialogue score needs a re-split by session. `artur_prepare.py` is already patched for that, but the re-split means retraining.
- **The FLEURS LoRA made ARTUR worse** (33 of 46 speakers worse), so don't use it.

### FLEURS

834 clips, 2.3 hours of audio. No sentence overlap with the training sets.

| Engine | WER | CER | Speed |
|---|---|---|---|
| **Turbo, full ARTUR fine-tune, PyTorch ROCm** | **17.02%** | 7.93% | 132x realtime |
| Turbo + FLEURS LoRA adapter, PyTorch ROCm | 17.95% | 5.33% | 115x realtime |
| Large-v3, PyTorch ROCm | 18.99% | 5.44% | 64x |
| Turbo, whisper.cpp ROCm | 20.03% | 5.56% | 40x |
| Turbo q8, whisper.cpp ROCm | 20.06% | 5.42% | 41x |
| Turbo, whisper.cpp Vulkan | 20.00% | 5.53% | 13x |
| Turbo, PyTorch ROCm | 20.54% | 5.71% | 143x |

- **The ARTUR fine-tune spells numbers out.** ARTUR transcripts write numbers as words, so it never writes a digit: "ob 23.35" comes out as "ob triindvajset pika petintrideset". That explains its higher CER. On the 678 FLEURS clips without digits it beats stock turbo clearly: WER 13.7% vs 20.0%, CER 4.3% vs 5.3%. On the 156 clips with digits it's worse: WER 29.8% vs 22.6%. A transcription tool built on it needs a number-normalizing step, or a fine-tune on digit transcripts.
- **FLEURS LoRA:** 600 steps, batch 8, 13 minutes, 18.2 GB peak VRAM. Loss fell from 0.39 to 0.12 in one run. It helps on FLEURS but hurts on ARTUR.
- **whisper.cpp** is slower than PyTorch here (40x vs 143x realtime for turbo), and Vulkan is slower still.

## Text to video

Wan 2.2 TI2V-5B Q8 GGUF, umt5 fp8, 24 fps, one prompt and seed. Samples are in `results/video_samples/`.

| Size | Frames | Clip | Steps | Render time | Result |
|---|---|---|---|---|---|
| 640x352 | 25 | 1 s | 10 | 21 s | Works, but unusable picture |
| 704x400 | 49 | 2 s | 20 | 42 s | Picture not reviewed |
| 960x544 | 49 | 2 s | 20 | 87 s | Good |
| 1280x704 | 49 | 2 s | 20 | 144 s | Picture not reviewed |
| 1280x704 | 121 | 5 s | 20 | 534 s | Good, though the fox blurs near the camera and ignored the requested side-on tracking shot |

- **`--reserve-vram 6` is required.** Without it, VAE decode runs out of memory even at 640x352.
- **Tiled decode is required at 1280x704.** Plain decode fails after sampling has finished.
- **Not tested:** LTX-2.3 and Wan 2.2 14B.

## Decision models (Liquid AI d1, 2026-11-24)

Small models that answer fixed questions about a text, image or audio clip with calibrated choice probabilities instead of free text. `scripts/liquid_decision_demo.py` runs the English demo; `scripts/liquid_decision_slovenian.py` asks three-way multiple-choice questions about Slovenian support tickets, screenshots of the same text, and FLEURS audio. Raw output is in `results/liquid-*.txt`. This was a small smoke test and its speed wasn't recorded.

| Model | Runtime | Text | Screenshot | Audio |
|---|---|---|---|---|
| d1-Omni-2B Q8_0 | llama.cpp ROCm | 16/20 | 20/20 | 5/6 |
| d1-omni 600M | Ollama | 7/10 | 0/10 | 1/6 |

- d1-Omni-2B reads Slovenian screenshots reliably and handles text and audio reasonably for its size.
- The Ollama 600M build scored 0/10 on screenshots. Nobody checked whether the images actually reached the model, so treat that as unexplained, not as proof it can't read them.
- English demo on ROCm (support tickets, an OK/E42 status panel, a speech clip): both 2B models routed every ticket to the right team and read both panels. d1-2B leaned the wrong way on one yes/no question: it gave 0.64 that "the package never arrived" asks for a refund. d1-Omni gave 0.15.

## Remote access

`scripts/remote.sh up|down|status` serves chat (llama-server) and ComfyUI over Cloudflare quick tunnels. Each sits behind `scripts/auth_proxy.py`, a password gate. The password is generated into `~/.config/localai/tunnel_password` and never leaves the machine. Tunnel URLs change on every `up`, and the services stop on reboot. Chat unloads after 5 idle minutes to free VRAM for video.

## Decision log

| Date | Decision | Why |
|---|---|---|
| 2026-11-04 | Use ROCm, not Vulkan, for Qwen models | 2x faster generation for Qwen; gemma is the exception |
| 2026-11-04 | Keep f16 KV cache, default batch sizes | q8 KV costs 7–13% speed for little VRAM |
| 2026-11-05 | Chat on Qwen3.8-27B IQ4_XS | Fastest time to answer with every check passed; Qwen3.6-35B wastes tokens reasoning |
| 2026-11-05 | Wan 2.2 TI2V-5B with `--reserve-vram 6` and tiled decode | Both needed to avoid out-of-memory at 1280x704 |
| 2026-11-05 | Target language for STT is Slovenian, meetings and conversations | User's stated priority |
| 2026-11-05 | Drop the FLEURS LoRA | It made ARTUR worse for 33 of 46 speakers |
| 2026-11-05 | Fully fine-tune turbo on ARTUR, float32 weights | A LoRA on read speech didn't transfer; float16 Adam went NaN |
| 2026-11-25 | Report only leak-free ARTUR numbers | Some dialogue sessions were split across train and test |
| 2026-11-25 | Add Ternary Bonsai 2.5 27B as the fast chat model, keep Qwen3.8-27B for Slovenian | 2.5x the tokens/s and half the answer time, same checks passed; Slovenian clearly worse |
| 2026-11-25 | Bonsai on the PrismML fork with Q2_0-mtp, drafting 2 tokens | 89 tok/s vs 77 on stock llama.cpp; PTQ1_0 drafting is slow on HIP |
| 2026-12-05 | Skip ExLlamaV3 for Qwen4 on this card | Both EXL3 quants tried fault on gfx1100 (exllamav3#668) |
| 2026-12-05 | Qwen4-35B-A3B UD-IQ3_XXS becomes the fast chat model, with MTP 2, a 1.5 GB expert cache and RAM offload sized from free VRAM | 89 tok/s at 64K, fastest time to answer (22 s at reasoning low, 37 s default), 6/6 tool calls in 5.5 s |

## Open follow-ups

- STT: a real transcription tool on `models/artur_full_v1/best`, with number normalization; a session-grouped ARTUR re-split and retrain for an honest dialogue score; a native speaker's read of the output.
- LLM: a longer, sampled benchmark (the 12-task set is a smoke test); a real agent harness run for Bonsai (only a 6-case tool-calling smoke test so far); a ROCm profile of Bonsai decode.
- Video: LTX-2.3 and Wan 2.2 14B.
