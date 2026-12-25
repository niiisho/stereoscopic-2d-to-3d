# 2D-to-3D Stereoscopic Video Pipeline

Converts standard 2D video into Side-by-Side (SBS) stereoscopic 3D video using **Depth Anything V3** (`DA3MONO-LARGE`), built for home 3D viewing and tested on VR headset hardware.

## How It Works
1. **Frame Extraction:** Extracts video frames with OpenCV.
2. **Depth to Disparity:** Runs batched inference with `depth-anything/DA3MONO-LARGE`, inverts depth to disparity, and normalizes via 2nd–98th percentile clipping.
3. **Temporal Smoothing:** Applies exponential moving average (`--smooth 0.7`) across frames to reduce depth flicker.
4. **Stereo Synthesis & Encoding:** Generates left/right views via `cv2.remap`, stacks them Side-by-Side, and encodes the MP4 with `ffmpeg` (`libx264`, original audio preserved).

## Local Usage
Requires Python 3.10+, a CUDA GPU (recommended), and `ffmpeg`.

```bash
git clone https://github.com/niiisho/2d-to-3d-video-pipeline.git
cd 2d-to-3d-video-pipeline
bash setup.sh
python convert.py path/to/video.mp4 -o output_3d.mp4
```

## Google Colab Usage
Run in a GPU notebook cell:

```bash
!git clone https://github.com/niiisho/2d-to-3d-video-pipeline.git
%cd 2d-to-3d-video-pipeline
!bash setup.sh
!python convert.py /content/movie_clip.mp4 -o /content/output_3d.mp4
```

## Options
- `--process-res 756` — Depth resolution (`504`, `756`, or `1008`)
- `--batch-size 4` — Frames per GPU batch (lower if out of memory)
- `--strength 0.03` — Stereo depth as fraction of width (`0.02`–`0.04`)
- `--convergence 0.5` — Zero-parallax plane (lower = more pop-out)
- `--smooth 0.7` — Frame-to-frame smoothing (`1.0` = off)

Play `output_3d.mp4` on a VR headset in **3D Full Side-by-Side (SBS)** mode.
