<img src="assets/icon.svg" width="64" height="64" alt="">

# Local AI lab

What runs well on one consumer AMD GPU, measured rather than guessed: chat LLMs, Slovenian speech-to-text (including a fine-tune that cuts word errors by two thirds), text-to-video, and small decision models. Everything here ran on the PC described below, and the scripts reproduce it.

**Full results, tables and the decision log: [RESULTS.md](RESULTS.md).**

## Headline results

| Job | Best setup found | Result |
|---|---|---|
| Fast chat (English, code, agents) | [Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) Q2_0 + MTP drafting, PrismML llama.cpp fork on ROCm | **~90 tokens/s**, 9/9 checks, 41 s for the 12-task set, 6/6 tool calls |
| Slovenian text | Qwen3.8-27B IQ4_XS, llama.cpp ROCm | 35 tokens/s, best Slovenian of the models tried |
| Slovenian speech to text | Whisper large-v3-turbo fully fine-tuned on ARTUR | **6.2% WER** on held-out speakers (stock turbo 18.8%), 200x realtime |
| Text to video | Wan 2.2 TI2V-5B Q8 GGUF in ComfyUI | 5 s of 1280x704 in about 9 minutes |
| Classify text/screenshots/audio | Liquid AI d1-Omni-2B Q8_0 | Slovenian screenshots 20/20 in a small test |

## Hardware and software

| Part | What I used |
|---|---|
| GPU | AMD Radeon RX 7900 XT, 20 GB GDDR6 (gfx1100, RDNA3), 290 W power cap. About 2.5–3 GB of VRAM goes to the desktop, so expect 17–18 GB free |
| CPU | AMD Ryzen 7 5800X3D, 8 cores / 16 threads |
| RAM | 32 GB DDR4, plus 32 GB zram swap |
| Motherboard | Gigabyte X570S AORUS ELITE AX |
| Storage | Samsung 970 EVO Plus 2 TB NVMe (models and data), Samsung 870 EVO 1 TB SATA |
| OS | CachyOS (Arch-based), Linux 7.3 |
| ROCm (system) | 10.1 from the distro packages (HIP 7.16); builds llama.cpp and whisper.cpp |
| PyTorch | 2.14.1+rocm7.2 wheel (bundles its own ROCm 7.2), Python 3.12 |
| Python packages | transformers 5.22.1, peft 0.21.2, accelerate 1.15.0, datasets 5.1.0, jiwer 4.0.0 |
| Vulkan | Mesa 26.2 RADV (used only for comparisons; ROCm is faster for most models here) |
| llama.cpp | upstream `9e2a04a` (2026-11-04), plus the [PrismML fork](https://github.com/PrismML-Eng/llama.cpp) `910442b` for Bonsai |
| whisper.cpp | `4da27c4` (2026-11-03) |
| ComfyUI | `7ad7adb` (2026-11-04) with ComfyUI-GGUF |

## Reproduce

The heavy pieces aren't in this repo: `third_party/` (engines), `models/`, `data/` and `logs/` are gitignored. To rebuild them:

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

# Models
scripts/fetch_llms.sh
.venv/bin/hf download prism-ml/Ternary-Bonsai-2.5-27B-GGUF Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf \
  --local-dir models/Ternary-Bonsai-2.5-27B-GGUF
```

Gotchas that cost time:

- **HIP builds need `-DCMAKE_HIP_FLAGS=--rocm-path=/opt/rocm`** on this distro.
- **Load Whisper in float32 for training.** In float16, Adam's weights turn NaN.
- **ComfyUI needs `--reserve-vram 6`**, and tiled VAE decode at 1280x704.
- **Bonsai's PTQ1_0 file is slower than Q2_0 on AMD** once MTP drafting is on, despite being smaller.
- **Check that VRAM has drained** between benchmark runs, or the numbers are wrong.

## Run

| Script | What it does |
|---|---|
| `scripts/chat_bonsai.sh` | Bonsai 2.5 27B chat server at http://127.0.0.1:8080, 64K context (`LONG=1` for 128K) |
| `scripts/chat.sh` | Qwen3.8-27B chat server (better Slovenian) |
| `scripts/video_ui.sh` | ComfyUI for Wan 2.2 video |
| `scripts/remote.sh up\|down\|status` | Chat and ComfyUI behind a password over Cloudflare quick tunnels |

## Benchmarks and tools

| Script | Measures |
|---|---|
| `scripts/bench_llm.py` | llama-bench speed over a config matrix, with peak VRAM |
| `scripts/server_speed.py` | Real-prompt generation speed through llama-server, including speculative drafting |
| `scripts/llm_quality.py [filter]` | 12 small tasks (math, logic, JSON, Slovenian, code), answer time and auto-checks |
| `scripts/tool_calls.py` | Tool-calling smoke test against any OpenAI-compatible server |
| `scripts/stt_eval.py` | Whisper WER/CER and speed on FLEURS Slovenian (whisper.cpp or PyTorch) |
| `scripts/fetch_artur.sh`, `artur_prepare.py` | Download ARTUR and build speaker-disjoint splits |
| `scripts/stt_train.py` | Full or LoRA Whisper fine-tune on ARTUR, resumable |
| `scripts/artur_eval.py`, `artur_report.py` | ARTUR test WER with confidence intervals and the leak-free subset |
| `scripts/video_test.py`, `run_video.sh` | Wan 2.2 render-time sweep through the ComfyUI API |
| `scripts/liquid_decision_*.py` | Liquid AI d1 decision-model checks |

Raw measurements are in `results/` as JSON lines. Video samples are in `results/video_samples/`.

## Data and licenses

- **ARTUR 1.0** speech corpus: [CLARIN.SI](http://hdl.handle.net/11356/1776), CC BY-SA 4.0. `results/artur_hyps_*.jsonl` contain its reference transcripts next to model output, under the same license.
- **FLEURS**: Google, CC BY 4.0.
- Models keep their own licenses: Bonsai is Apache 2.0, and Qwen, Gemma, Whisper, Wan and Liquid d1 each have their own terms.

These are smoke tests on one machine, not leaderboard numbers. Small task sets, one seed and model-read answers are noted wherever they apply in [RESULTS.md](RESULTS.md).
