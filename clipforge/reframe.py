"""16:9 -> 9:16 reframing that follows the speaker.

Sample frames, detect the largest face, smooth the horizontal centre with an exponential
moving average, then emit an ffmpeg `crop` expression keyed on time.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CropTrack:
    times: list[float]
    centers: list[float]  # 0..1, horizontal centre of the crop window
    src_w: int
    src_h: int


def ema(values: list[float], alpha: float) -> list[float]:
    """alpha close to 1 means heavy smoothing (camera barely moves)."""
    if not values:
        return []
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * out[-1] + (1 - alpha) * v)
    return out


def track_faces(
    video: Path, start: float, end: float, sample_fps: float, smoothing: float
) -> CropTrack:
    import cv2

    cap = cv2.VideoCapture(str(video))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    times, centers = [], []
    last = 0.5
    t = start
    while t < end:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=6, minSize=(h // 10, h // 10)
        )
        if len(faces):
            x, _, fw, _ = max(faces, key=lambda f: f[2] * f[3])
            last = (x + fw / 2) / w
        times.append(t - start)
        centers.append(last)
        t += 1.0 / sample_fps
    cap.release()
    log.info("tracked %d samples, %d px wide source", len(times), w)
    return CropTrack(times, ema(centers, smoothing), w, h)


def crop_filter(track: CropTrack, out_w: int, out_h: int) -> str:
    """Piecewise-linear ffmpeg crop x(t) built from the smoothed track."""
    crop_h = track.src_h
    crop_w = int(round(crop_h * out_w / out_h)) // 2 * 2
    crop_w = min(crop_w, track.src_w)
    max_x = track.src_w - crop_w
    xs = [float(np.clip(c * track.src_w - crop_w / 2, 0, max_x)) for c in track.centers] or [
        max_x / 2
    ]
    ts = track.times or [0.0]

    expr = f"{xs[-1]:.1f}"
    for i in range(len(ts) - 2, -1, -1):
        t0, t1, x0, x1 = ts[i], ts[i + 1], xs[i], xs[i + 1]
        seg = f"{x0:.1f}+({x1 - x0:.1f})*(t-{t0:.2f})/{t1 - t0:.2f}"
        expr = f"if(lt(t,{t1:.2f}),{seg},{expr})"
    return f"crop={crop_w}:{crop_h}:'{expr}':0,scale={out_w}:{out_h}:flags=lanczos"
