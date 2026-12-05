<img src="assets/icon.svg" width="64" height="64" alt="">

# Local AI lab

Practical benchmarks and working setups for running local AI on a single consumer AMD GPU (**Radeon RX 7900 XT, 20 GB**, ROCm on Linux) — measured rather than guessed.

Everything here is backed by runnable scripts in [`scripts/`](scripts/) and raw JSONL logs in [`results/`](results/). For full tables, methodology notes, the decision log, and open follow-ups, see [**RESULTS.md**](RESULTS.md).

## What works right now

| Workload | Best setup found | Measured result | Run it |
|---|---|---|---|
| **Fast chat, code & tool calling** | [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) `UD-IQ3_XXS` with MTP drafting and a GPU expert cache, upstream `llama.cpp` (ROCm) | **~92 tok/s at 64K context**, 9/9 checks in **22 s** (reasoning low), 6/6 tool calls in **5.5 s** | [`scripts/chat_qwen4.sh`](scripts/chat_qwen4.sh) |
| **Fast chat with less VRAM** | [Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) `Q2_0-mtp` on PrismML's `llama.cpp` fork (ROCm) | **~90 tok/s**, 9/9 checks in **41 s**, 6/6 tool calls in **6.6 s** | [`scripts/chat_bonsai.sh`](scripts/chat_bonsai.sh) |
| **Slovenian chat & writing** | Qwen3.8-27B `IQ4_XS` on upstream `llama.cpp` (ROCm) | **35 tok/s**, 9/9 checks in **77 s**, 6/6 tool calls in **17.5 s** | [`scripts/chat.sh`](scripts/chat.sh) |
| **Slovenian speech-to-text** | Whisper `large-v3-turbo` fully fine-tuned on ARTUR 1.0 (PyTorch ROCm) | **6.23% WER** on leak-free held-out speakers (stock **18.77%**), **203x realtime** | [`scripts/artur_eval.py`](scripts/artur_eval.py) |
| **Text-to-video** | Wan 2.2 TI2V-5B `Q8_0` GGUF in ComfyUI | **5 s @ 1280×704** in **~9 min** (534 s) | [`scripts/video_ui.sh`](scripts/video_ui.sh) |
| **Multimodal classification** | Liquid AI `d1-Omni-2B` `Q8_0` on `llama.cpp` (ROCm) | **20/20** Slovenian screenshots, **16/20** text, **5/6** audio | [`scripts/liquid_decision_slovenian.py`](scripts/liquid_decision_slovenian.py) |

---

## Daily drivers

```bash
# Fastest chat, code & tool-calling server at http://127.0.0.1:8080 (64K context; CTX=131072 for 128K)
scripts/chat_qwen4.sh

# Bonsai: smaller (7 GiB), for when other GPU apps hold VRAM (64K context; LONG=1 for 128K)
scripts/chat_bonsai.sh

# Better Slovenian chat server at http://127.0.0.1:8080 (16K context)
scripts/chat.sh

# ComfyUI at http://127.0.0.1:8188 (stop any chat server first)
scripts/video_ui.sh

# Remote access over Cloudflare quick tunnels behind a local password gate
scripts/remote.sh up|down|status
```

---

## Key findings

### 1. Qwen4-35B-A3B on a 20 GB card: MTP drafting plus a GPU expert cache

Qwen4-35B-A3B's smallest sensible GGUF (`UD-IQ3_XXS`, 16 GiB of transformer weights plus a 10.7 GiB embedding table kept on disk) doesn't fit the card with context. Three flags on upstream `llama.cpp` get it to **~92 tok/s at 64K context** on [`scripts/server_speed.py`](scripts/server_speed.py)-style prompts:

- `--spec-type draft-mtp --spec-draft-n-max 2` uses the MTP layer built into the file: **58 → 84 tok/s**.
- `-ncmoe N` keeps the experts of N layers in system RAM, and `--moe-cache-mib 1500` caches the ones in use on the GPU. Without the cache each RAM layer costs 2-2.5 tok/s (llama-bench); with it, 8 layers in RAM still run at 90 tok/s with drafting.
- `--load-mode none` avoids a multi-minute mmap stall when RAM is under pressure.

[`scripts/chat_qwen4.sh`](scripts/chat_qwen4.sh) picks N from the VRAM free at start: 89-92 tok/s at 64K and 84 at 128K on an idle desktop, 73 at 64K with 4 GB of VRAM taken by other apps. It passed 9/9 checks in 22 s (reasoning low) and 6/6 tool calls in 5.5 s, faster to answer than Bonsai below. ExLlamaV3 (EXL3) quants of Qwen4 crash on this card for now ([exllamav3#668](https://github.com/turboderp-org/exllamav3/issues/668)). Details are in [RESULTS.md](RESULTS.md#qwen4-35b-a3b-added-2026-12-05).

### 2. Fast LLMs on RDNA3: Bonsai + MTP drafting (and the `PTQ1_0` trap)

[Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) is PrismML's ternary (`-1/0/+1`) build of Qwen3.8-27B (`7.1 GiB` in `Q2_0`), with `-mtp` files that bundle a multi-token-prediction draft head for speculative decoding. On PrismML's `llama.cpp` fork with a [two-line HIP patch](patches/prism-llama.cpp-hip-events.patch), drafting 2 tokens ahead pushes real-prompt generation on [`scripts/server_speed.py`](scripts/server_speed.py) from **47.3 tok/s** (stock, no draft) to **89.4 tok/s** (`Q2_0-mtp`) and **90.6 tok/s** (`PQ2_0-mtp`).

<img src="assets/bonsai-amd-speed.svg" alt="Ternary Bonsai 2.5 27B real-prompt speed on RX 7900 XT (ROCm)">

Five things stood out from the LLM tests:

- **`PTQ1_0` is slower on AMD once drafting is on.** Even though `PTQ1_0` is the smallest file (`5.8 GiB`) and fastest in plain `llama-bench` decode (`56.3 tok/s` vs `54.5` for `Q2_0`), verifying multiple drafted tokens is slow on HIP — throughput drops from **66.2 tok/s** (draft 2) to **44.1** (draft 3) and **21.6** (draft 4). Use **`Q2_0-mtp` with `--spec-draft-n-max 2`**, which also remains compatible with stock `llama.cpp`.
- **Tokens/s does not predict answer time.** On the 12-task smoke test ([`scripts/llm_quality.py`](scripts/llm_quality.py)), Qwen3.6-35B `IQ4_XS` generated **92 tok/s** yet took **186 s** total (and spent the whole 4,096-token budget reasoning on the code task) because it wrote roughly 6× more tokens than Qwen3.8-27B `IQ4_XS` (**35 tok/s**, **77 s** total). Bonsai finished all 12 tasks in **41 s** (median **1.9 s**) and passed **6/6** tool calls in **6.6 s** vs **17.5 s** for Qwen3.8 ([`scripts/tool_calls.py`](scripts/tool_calls.py)).
- **Bonsai stays on English/code; Qwen3.8 stays for Slovenian.** Bonsai's Slovenian grammar breaks down noticeably (*"tork"* instead of *"torek"*, *"nevsebe"*), while Qwen3.8-27B `IQ4_XS` handles Slovenian much better.
- **ROCm beats Vulkan ~2× on Qwen, not on Gemma.** ROCm leads Vulkan on Qwen3.8 `IQ4_XS` (`35.4` vs `17.1` tok/s) and Qwen3.6 `IQ4_XS` (`95` vs `44.5` tok/s), whereas `gemma-4-26B Q4_K_XL` ran faster on Vulkan (`94.5` vs `84` tok/s, though with weak Slovenian and an arithmetic timeout).
- **Context budget:** Counting ~2.9 GB of desktop VRAM, Bonsai `Q2_0-mtp` fits **64K** (`f16` KV cache) in **15.6 GB** at ~89 tok/s, and **128K** (`q8_0` KV via `LONG=1`) in **16.6 GB** at **79.4 tok/s**. `128K` in `f16` hits the 20.0 GB limit and `256K` fails to load.

### 3. Slovenian speech-to-text: cutting Whisper errors by two thirds

Fully fine-tuning all 809M parameters of `openai/whisper-large-v3-turbo` on the **ARTUR 1.0** corpus (25,265 clips, 6,000 steps, `float32` weights, 178 min, 16.7 GiB peak VRAM) cuts word error rate on unseen speakers by roughly two thirds while running at **203x realtime**.

<img src="assets/slovenian-stt-wer.svg" alt="Slovenian Speech-to-Text WER comparison on ARTUR and FLEURS">

- **Leak-free ARTUR score (the number to trust):** After dropping test clips whose dialogue session also appeared in training and repeated smart-home phrases (`1,368` clips across `33` held-out speakers), WER drops from **18.77%** (stock `turbo`) and **17.69%** (`large-v3`) to **6.23%**. **All 33 speakers improved** (95% bootstrap CI: −14.9 to −10.8 percentage points). By section: Faces **4.2%**, Home **4.8%**, Public speech **5.4%**, Free talk **7.8%**.
- **Out-of-domain read speech (FLEURS, 834 clips):** Improves to **17.02% WER** (vs **20.54%** stock `turbo`), the best engine tested. PyTorch ROCm (**132–143x realtime**) is >3× faster than `whisper.cpp` ROCm (**40–41x**) and ~10× faster than `whisper.cpp` Vulkan (**13x**).
- **Two caveats before using it in production:**
  1. **Numbers are spelled out as words.** ARTUR transcripts write numbers as words, so the fine-tune outputs *"triindvajset pika petintrideset"* instead of *"23.35"*. On FLEURS clips *without* digits (678 clips), WER improves **20.0% → 13.7%**; on clips *with* digits (156 clips), it scores **29.8% vs 22.6%**. A real transcription tool needs a number-normalizing post-processor.
  2. **Clean dialogue is still unmeasured.** The leak-free subset contains almost no multi-speaker dialogue or overlapping speech (`scripts/artur_prepare.py` is already patched for session-grouped splits, pending a retrain). Also, a LoRA trained on FLEURS hurt ARTUR performance for 33 of 46 speakers and was dropped.

### 4. Text-to-video & multimodal classification

- **Wan 2.2 TI2V-5B (`Q8_0` GGUF, `umt5` fp8, 24 fps, 20 steps)** in ComfyUI renders `960×544` (2 s / 49 frames) in **87 s**, `1280×704` (2 s) in **144 s**, and `1280×704` (5 s / 121 frames) in **534 s (~9 min)** — provided ComfyUI runs with `--reserve-vram 6` and uses **VAE Decode (Tiled)** (`tile_size=512`) at 1280×704. Sample outputs are in [`results/video_samples/`](results/video_samples/).
- **Liquid AI `d1-Omni-2B` (`Q8_0`, `llama.cpp` ROCm)** answers fixed multiple-choice and yes/no prompts over text, images, and audio using calibrated choice probabilities (`output_tokens: 0`) instead of free-text generation. In a small smoke test ([`scripts/liquid_decision_slovenian.py`](scripts/liquid_decision_slovenian.py)), it scored **20/20** on Slovenian text screenshots, **16/20** on Slovenian support tickets, and **5/6** on FLEURS audio.

### 5. Remote access

[`scripts/remote.sh`](scripts/remote.sh) manages transient `systemd` user units for chat (`Qwen3.8-27B` with `--sleep-idle-seconds 300`, unloading after 5 idle minutes to free VRAM for video) and ComfyUI, each fronted by [`scripts/auth_proxy.py`](scripts/auth_proxy.py) and exposed via Cloudflare quick tunnels:

```mermaid
flowchart LR
  Client["Phone / remote browser"] -->|HTTPS| CF["Cloudflare quick tunnels"]
  CF --> GateChat["auth_proxy.py :18080<br/>(cookie password gate)"]
  CF --> GateComfy["auth_proxy.py :18188<br/>(cookie password gate)"]
  GateChat --> Chat["llama-server :8080<br/>Qwen3.8-27B (--sleep-idle-seconds 300)"]
  GateComfy --> Comfy["ComfyUI :8188<br/>(--reserve-vram 6)"]
```

Tunnel URLs rotate on every `remote.sh up`, services stop on reboot, and the generated password stays in `~/.config/localai/tunnel_password`.

---

## Reproduce

### Hardware and software

| Part | What I used |
|---|---|
| GPU | AMD Radeon RX 7900 XT, 20 GB GDDR6 (`gfx1100`, RDNA3), 290 W power cap. About 2.5–3 GB of VRAM goes to the desktop, so expect 17–18 GB free |
| CPU | AMD Ryzen 7 5800X3D, 8 cores / 16 threads |
| RAM | 32 GB DDR4, plus 32 GB zram swap |
| Motherboard | Gigabyte X570S AORUS ELITE AX |
| Storage | Samsung 970 EVO Plus 2 TB NVMe (models and data), Samsung 870 EVO 1 TB SATA |
| OS | CachyOS (Arch-based), Linux 7.3 |
| ROCm (system) | 10.1 from the distro packages (HIP 7.16); builds `llama.cpp` and `whisper.cpp` |
| PyTorch | `2.14.1+rocm7.2` wheel (bundles its own ROCm 7.2), Python 3.12 |
| Python packages | `transformers 5.22.1`, `peft 0.21.2`, `accelerate 1.15.0`, `datasets 5.1.0`, `jiwer 4.0.0` |
| Vulkan | Mesa 26.2 RADV (used only for comparisons; ROCm is faster for most models here) |
| `llama.cpp` | upstream `9e2a04a` (2026-11-04); upstream `e339c7d` (2026-12-04) in `third_party/llama.cpp-master` for Qwen4; plus the [PrismML fork](https://github.com/PrismML-Eng/llama.cpp) `910442b` for Bonsai |
| `whisper.cpp` | `4da27c4` (2026-11-03) |
| ComfyUI | `7ad7adb` (2026-11-04) with ComfyUI-GGUF |

### Setup and build

`third_party/` (engines), `models/`, `data/`, and `logs/` are gitignored. To rebuild the Python environment, inference engines, and models:

```bash
# Python environment (ROCm PyTorch)
python -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/rocm7.2
.venv/bin/pip install transformers peft accelerate datasets jiwer soundfile huggingface_hub hf_transfer

# llama.cpp for ROCm (RX 7900 XT = gfx1100)
git clone https://github.com/ggml-org/llama.cpp third_party/llama.cpp
cmake -S third_party/llama.cpp -B third_party/llama.cpp/build-hip -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 \
  -DCMAKE_HIP_FLAGS=--rocm-path=/opt/rocm -DCMAKE_BUILD_TYPE=Release
cmake --build third_party/llama.cpp/build-hip -j16

# PrismML fork for Bonsai: needs the HIP patch in patches/ and the prebuilt web UI turned off
git clone https://github.com/PrismML-Eng/llama.cpp third_party/prism-llama.cpp
git -C third_party/prism-llama.cpp apply ../../patches/prism-llama.cpp-hip-events.patch
cmake -S third_party/prism-llama.cpp -B third_party/prism-llama.cpp/build-hip -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 \
  -DCMAKE_HIP_FLAGS=--rocm-path=/opt/rocm -DCMAKE_BUILD_TYPE=Release -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build third_party/prism-llama.cpp/build-hip -j16 --target llama-server llama-bench

# Upstream master for Qwen4 (support landed in 74e7f44), as a second worktree
git -C third_party/llama.cpp worktree add --detach ../llama.cpp-master origin/master
cmake -S third_party/llama.cpp-master -B third_party/llama.cpp-master/build-hip -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100 \
  -DCMAKE_HIP_FLAGS=--rocm-path=/opt/rocm -DCMAKE_BUILD_TYPE=Release
cmake --build third_party/llama.cpp-master/build-hip -j16 --target llama-server llama-bench

# Models
scripts/fetch_llms.sh
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF --include 'UD-IQ3_XXS/*' --local-dir models/Qwen4-35B-A3B-GGUF
.venv/bin/hf download prism-ml/Ternary-Bonsai-2.5-27B-GGUF Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf \
  --local-dir models/Ternary-Bonsai-2.5-27B-GGUF
```

### Gotchas that cost time

- **Qwen4: load with `--load-mode none` and never overfill VRAM.** mmap loading stalled for minutes under RAM pressure, and spilling past VRAM cut speed to ~23 tok/s. [`scripts/chat_qwen4.sh`](scripts/chat_qwen4.sh) sizes the RAM offload from free VRAM. Its reasoning effort takes `xhigh`/`high`/`low`/`off`; `medium` returns HTTP 500.

- **HIP builds need `-DCMAKE_HIP_FLAGS=--rocm-path=/opt/rocm`** on CachyOS/Arch.
- **Load Whisper in `float32` for training.** In `float16`, Adam's `eps` rounds to zero and weights turn `NaN`.
- **ComfyUI needs `--reserve-vram 6`**, plus **VAE Decode (Tiled)** at `1280×704` (plain decode OOMs right after sampling finishes).
- **Bonsai's `PTQ1_0` file is slower than `Q2_0` on AMD** once MTP drafting is on, despite being smaller.
- **Wait for VRAM to drain** between benchmark runs, or the numbers are wrong (`wait_idle` in [`scripts/bench_llm.py`](scripts/bench_llm.py)).

---

## Benchmarks and tools

| Script | What it does |
|---|---|
| [`scripts/bench_llm.py`](scripts/bench_llm.py) | `llama-bench` speed over a config matrix, recording peak VRAM and GTT |
| [`scripts/server_speed.py`](scripts/server_speed.py) | Real-prompt generation speed through `llama-server`, including speculative drafting |
| [`scripts/llm_quality.py`](scripts/llm_quality.py) | 12 small tasks (math, logic, JSON, Slovenian, code), answer time, and auto-checks |
| [`scripts/tool_calls.py`](scripts/tool_calls.py) | 6-case tool-calling smoke test against any OpenAI-compatible server |
| [`scripts/stt_eval.py`](scripts/stt_eval.py) | Whisper WER/CER and speed on FLEURS Slovenian (`whisper.cpp` or PyTorch) |
| [`scripts/fetch_artur.sh`](scripts/fetch_artur.sh), [`scripts/artur_prepare.py`](scripts/artur_prepare.py) | Download ARTUR 1.0 and build speaker-disjoint splits |
| [`scripts/stt_train.py`](scripts/stt_train.py) | Full or LoRA Whisper fine-tune on ARTUR, resumable from `last` |
| [`scripts/artur_eval.py`](scripts/artur_eval.py), [`scripts/artur_report.py`](scripts/artur_report.py) | ARTUR test WER with speaker bootstrap CIs and the leak-free subset |
| [`scripts/video_test.py`](scripts/video_test.py), [`scripts/run_video.sh`](scripts/run_video.sh) | Wan 2.2 render-time sweep through the ComfyUI API |
| [`scripts/liquid_decision_demo.py`](scripts/liquid_decision_demo.py), [`scripts/liquid_decision_slovenian.py`](scripts/liquid_decision_slovenian.py) | Liquid AI `d1` English and Slovenian decision-model checks |
| [`scripts/gpu_check.py`](scripts/gpu_check.py) | Quick PyTorch ROCm visibility and `bf16` matmul sanity check |

Raw measurements are in [`results/`](results/) as JSON lines; video samples are in [`results/video_samples/`](results/video_samples/).

---

## Data, licenses & caveats

- **ARTUR 1.0** speech corpus: [CLARIN.SI](http://hdl.handle.net/11356/1776), CC BY-SA 4.0. `results/artur_hyps_*.jsonl` contain its reference transcripts next to model output, under the same license.
- **FLEURS**: Google, CC BY 4.0.
- **Models**: Bonsai is Apache 2.0; Qwen, Gemma, Whisper, Wan, and Liquid `d1` each keep their own terms.

These are smoke tests on one machine, not leaderboard numbers. Small task sets, single seeds, and model-read answers (Claude, not a native Slovenian speaker) are noted wherever they apply in [**RESULTS.md**](RESULTS.md).
