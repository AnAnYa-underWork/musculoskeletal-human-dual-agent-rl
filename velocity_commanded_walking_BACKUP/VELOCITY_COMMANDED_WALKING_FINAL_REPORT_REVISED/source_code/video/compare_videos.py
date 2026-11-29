"""Side-by-side and sequential clean MP4 comparison utilities."""

import os
from typing import List
import cv2
import imageio
import numpy as np


def make_side_by_side_video(video_left: str, video_right: str, output_mp4: str, fps: int = 30) -> str:
    """Combine two MuJoCo MP4 videos side-by-side without synthetic overlays."""
    r1 = imageio.get_reader(video_left)
    r2 = imageio.get_reader(video_right)
    frames1 = [f for f in r1]
    frames2 = [f for f in r2]
    r1.close()
    r2.close()

    if not frames1 or not frames2:
        raise ValueError("Cannot create side-by-side comparison from empty videos.")

    max_len = max(len(frames1), len(frames2))
    h = min(frames1[0].shape[0], frames2[0].shape[0])
    w = min(frames1[0].shape[1], frames2[0].shape[1])

    combined: List[np.ndarray] = []
    sep = np.full((h, 4, 3), 220, dtype=np.uint8)
    for i in range(max_len):
        f1 = frames1[min(i, len(frames1) - 1)]
        f2 = frames2[min(i, len(frames2) - 1)]
        if f1.shape[:2] != (h, w):
            f1 = cv2.resize(f1, (w, h))
        if f2.shape[:2] != (h, w):
            f2 = cv2.resize(f2, (w, h))
        combined.append(np.hstack([f1, sep, f2]))

    os.makedirs(os.path.dirname(os.path.abspath(output_mp4)), exist_ok=True)
    imageio.mimsave(output_mp4, combined, fps=fps, macro_block_size=1)
    return os.path.abspath(output_mp4)
