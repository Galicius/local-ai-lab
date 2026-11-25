#!/usr/bin/env bash
# Wan 2.2 TI2V-5B resolution/length ladder. Needs ComfyUI started with --reserve-vram 6.
cd "$(dirname "$0")/.."
python3 scripts/video_test.py 704 400 49 20 wan5b_704_49f
python3 scripts/video_test.py 960 544 49 20 wan5b_960_49f
python3 scripts/video_test.py 1280 704 49 20 wan5b_1280_49f
python3 scripts/video_test.py 1280 704 121 20 wan5b_1280_121f
