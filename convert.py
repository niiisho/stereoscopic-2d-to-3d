import sys
sys.path.insert(0, './Depth-Anything-3/src')

import os
import cv2
import numpy as np
from PIL import Image
from depth_anything_3.api import DepthAnything3

# ---- settings you can change ----
video_path = './Clips/HTTYD/movie_clip.mp4'
model_name = 'depth-anything/DA3MONO-LARGE'
process_res = 756      # depth detail: 504, 756 or 1008 (higher = sharper but slower)
batch_size = 8         # lower this if you get an out of memory error
strength = 0.03        # total 3D depth as a fraction of image width (try 0.02 to 0.04)
convergence = 0.5      # lower = more pop out, higher = more depth behind the screen
smooth = 0.7           # 1.0 = no smoothing, lower = steadier depth between frames
# ---------------------------------

model = DepthAnything3.from_pretrained(model_name).to('cuda')

os.makedirs('./content/frames', exist_ok=True)
os.makedirs('./content/stereo', exist_ok=True)

def make_stereo(image, disp):
    h, w = image.shape[:2]
    shift = ((disp - convergence) * strength * w / 2).astype(np.float32)
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    left = cv2.remap(image, xs - shift, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    right = cv2.remap(image, xs + shift, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return left, right

def get_disparity(rgb_images):
    pred = model.inference(rgb_images, process_res=process_res)
    result = []
    for depth in pred.depth:
        disp = 1.0 / np.maximum(depth, 1e-6)   # DA3 gives depth, we need disparity
        lo, hi = np.percentile(disp, [2, 98])
        disp = np.clip((disp - lo) / (hi - lo + 1e-6), 0, 1)
        result.append(disp.astype(np.float32))
    return result

# extract frames
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
frame_idx = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imwrite(f'./content/frames/frame_{frame_idx:04d}.png', frame)
    frame_idx += 1
cap.release()
print('Extracted', frame_idx, 'frames')

# depth + stereo
prev = None
for start in range(0, frame_idx, batch_size):
    idxs = list(range(start, min(start + batch_size, frame_idx)))
    rgb = [Image.open(f'./content/frames/frame_{i:04d}.png').convert('RGB') for i in idxs]
    disps = get_disparity(rgb)
    for i, im, disp in zip(idxs, rgb, disps):
        img = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
        h, w = img.shape[:2]
        disp = cv2.resize(disp, (w, h), interpolation=cv2.INTER_LINEAR)
        if prev is not None:
            disp = smooth * disp + (1 - smooth) * prev
        prev = disp
        left, right = make_stereo(img, disp)
        sbs = np.hstack([right, left])
        cv2.imwrite(f'./content/stereo/frame_{i:04d}.png', sbs)
    print('Processed', idxs[-1] + 1, 'of', frame_idx)

# build the video with the original audio
import subprocess

cmd = [
    "ffmpeg", "-y",
    "-framerate", str(fps),
    "-i", "./content/stereo/frame_%04d.png",
    "-i", video_path,
    "-c:v", "libx264",
    "-crf", "20",
    "-preset", "medium",
    "-pix_fmt", "yuv420p",
    "-movflags", "+faststart",
    "-c:a", "copy",
    "-map", "0:v:0",
    "-map", "1:a:0",
    "-shortest",
    "./content/output_3d.mp4"
]

subprocess.run(cmd, check=True)

print('Completed')
