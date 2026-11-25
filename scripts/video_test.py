#!/usr/bin/env python3
"""Queue a Wan 2.2 TI2V-5B text-to-video job on a running ComfyUI and time it.

Usage: video_test.py <width> <height> <frames> <steps> [label] [tile_size]
Appends to results/video.jsonl. ComfyUI must be listening on 127.0.0.1:8188.
"""
import json, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = "http://127.0.0.1:8188"
w, h, frames, steps = map(int, sys.argv[1:5])
label = sys.argv[5] if len(sys.argv) > 5 else f"wan5b_{w}x{h}_{frames}f_{steps}s"
TILE = int(sys.argv[6]) if len(sys.argv) > 6 else 512  # plain VAEDecode OOMs at 1280x704 on 20 GB
PROMPT = ("A red fox trots through fresh snow in a pine forest at sunrise, soft golden light, "
          "breath visible in the cold air, camera tracking alongside, cinematic")
NEG = "blurry, low quality, static, distorted, watermark, text"

wf = {
    "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "Wan2.2-TI2V-5B-Q8_0.gguf"}},
    "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}},
    "3": {"class_type": "VAELoader", "inputs": {"vae_name": "wan2.2_vae.safetensors"}},
    "4": {"class_type": "CLIPTextEncode", "inputs": {"text": PROMPT, "clip": ["2", 0]}},
    "5": {"class_type": "CLIPTextEncode", "inputs": {"text": NEG, "clip": ["2", 0]}},
    "6": {"class_type": "Wan22ImageToVideoLatent", "inputs": {"vae": ["3", 0], "width": w, "height": h, "length": frames, "batch_size": 1}},
    "7": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 8.0}},
    "8": {"class_type": "KSampler", "inputs": {"model": ["7", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0],
          "seed": 42, "steps": steps, "cfg": 5.0, "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1.0}},
    "9": {"class_type": "VAEDecodeTiled", "inputs": {"samples": ["8", 0], "vae": ["3", 0], "tile_size": TILE,
          "overlap": 64, "temporal_size": 64, "temporal_overlap": 8}},
    "10": {"class_type": "CreateVideo", "inputs": {"images": ["9", 0], "fps": 24.0}},
    "11": {"class_type": "SaveVideo", "inputs": {"video": ["10", 0], "filename_prefix": f"video/{label}", "format": "auto", "codec": "auto"}},
}


def post(path, body):
    req = urllib.request.Request(API + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))


t = time.time()
pid = post("/prompt", {"prompt": wf})["prompt_id"]
rec = {"label": label, "w": w, "h": h, "frames": frames, "steps": steps, "tile": TILE}
while True:
    time.sleep(3)
    hist = json.load(urllib.request.urlopen(f"{API}/history/{pid}")).get(pid)
    if hist and hist.get("status", {}).get("completed") is not None or (hist and hist["status"]["status_str"] == "error"):
        break
    if time.time() - t > 2400:
        rec["status"] = "timeout"
        break
rec.setdefault("status", hist["status"]["status_str"])
rec["secs"] = round(time.time() - t)
rec["clip_s"] = round(frames / 24, 2)
if rec["status"] == "error":
    rec["error"] = [m[1].get("exception_message", "")[:400] for m in hist["status"]["messages"] if m[0] == "execution_error"]
elif rec["status"] != "timeout":
    rec["outputs"] = [v["filename"] for o in hist["outputs"].values() for k in o.values() if isinstance(k, list) for v in k if isinstance(v, dict) and "filename" in v]
with open(ROOT / "results/video.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
print(json.dumps(rec))
