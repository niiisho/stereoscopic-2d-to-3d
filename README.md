# 2D-to-3D Stereoscopic Video Pipeline

A Python prototype that converts standard 2D video into stereoscopic 3D video using **Depth Anything V3** for monocular depth estimation. Built to explore accessible 3D cinema playback at home and validated on VR headset hardware.

<!-- Optional: add a side-by-side preview image or GIF here -->
<!-- ![Preview](assets/preview.png) -->

## How It Works

1. Extracts frames from an input 2D video.
2. Estimates per-frame depth maps using **Depth Anything V3**.
3. Synthesizes stereoscopic left/right views from each frame and its depth map.
4. Reassembles the output into a stereoscopic 3D video playable in VR video players.

## Repository Structure

```text
.
├── <install_script>       # Installs required Python packages and dependencies
└── <convert_script.py>    # Runs the 2D-to-3D depth estimation and stereo conversion
