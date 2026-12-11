#!/usr/bin/env python3
"""
RoadWatch AI v8 - evidence-based road-incident detector
=======================================================

What changed compared with v7
-----------------------------
1. A vehicle is no longer flagged because its box overlaps another box or
   because it slowed down.  Box overlap is ambiguous (a truck driving *in front
   of* a parked car overlaps it without touching it) and image-space
   deceleration is ambiguous (everything slows down in the image as it drives
   away from the camera).
2. The incident is now detected from a visible *sequence*:
      approach  ->  contact / abrupt change  ->  aftermath (dust or smoke)
   Evidence used:
      * dust / smoke cloud   : bright, low-saturation, persistent region that
                               appears and keeps growing (scene level)
      * contact              : two vehicles touch while standing at the same
                               depth on the road (not just overlapping)
      * abrupt stop          : speed collapses in a fraction of a second
      * lost in the impact   : a vehicle track disappears inside the impact
                               zone (thrown, flipped or hidden by the cloud)
3. A vehicle is only a *suspected participant* when BOTH are true
      (a) it is spatially tied to the impact zone (dust origin), and
      (b) it shows its own dynamic anomaly (contact / abrupt stop / lost) in
          the incident time window.
   Vehicles that merely sit near, behind or beside the dust stay normal.
4. Normal vehicles are drawn GREEN, suspected participants RED.
5. The red incident popup is shown for exactly --popup-seconds (default 2.0 s,
   i.e. round(2.0 * fps) frames; 60 frames at 30 fps).

Assumptions / limits
--------------------
* static camera (dash-cam parked, CCTV); the dust detector learns the scene from
  the quiet part of the clip, so the clip should start a few seconds BEFORE the event
* dust/smoke is part of the required evidence: a crash with no visible cloud is not flagged
* one incident is reported per clip; the first one backed by vehicle evidence

Usage
-----
    pip install opencv-python numpy ultralytics
    python roadwatch_v8.py --input clip.mp4 --output clip_v8.mp4

Only OpenCV + NumPy are needed when the footage already carries the green
boxes burned in by an earlier RoadWatch version (--detector overlay).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

Box = Tuple[float, float, float, float]  # x1, y1, x2, y2

GREEN = (0, 200, 0)
RED = (0, 0, 230)
WHITE = (255, 255, 255)


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
@dataclass
class Config:
    popup_seconds: float = 2.0
    ref_seconds: float = 2.5          # clip start used as "quiet" reference background
    # tracking
    max_gap_s: float = 0.8            # keep a track alive this long without detections
    min_track_s: float = 0.25         # ignore tracks shorter than this
    draw_gap_s: float = 0.27          # interpolate boxes across detection gaps up to this
    ghost_s: float = 1.5              # keep drawing a lost suspect (dashed) this long
    # dust / smoke
    dust_scale: int = 2               # analysis runs at 1/2 resolution
    dust_gain: float = 20.0           # grey-level brightening over reference
    dust_sat_max: int = 60            # dust is nearly colourless
    bg_lag_s: float = 1.5             # background = scene median from 5 s to this long ago
    dust_static_s: float = 1.2        # ignore pixels that stay 'dusty' longer than this
    dust_persist_s: float = 0.2      # pixel must stay "dusty" this long
    dust_min_area: float = 0.004      # fraction of frame (largest blob)
    dust_min_excess: float = 0.002    # ...and it must exceed its own earlier size by this much
    dust_growth: float = 1.4          # blob must grow by this factor in 0.3 s
    dust_still: float = 0.9           # centroid may move < this * sqrt(area) in 0.3 s
    # incident fusion
    window_before_s: float = 1.2      # anomalies searched from onset - this ...
    window_after_s: float = 0.6       # ... to onset + this
    zone_margin: float = 0.25         # impact zone dilation (fraction of its size)
    contact_gap: float = 0.13         # box gap / vehicle size to call "touching"
    contact_depth: float = 0.30       # |dy of ground line| / box height at same depth
    contact_min_s: float = 0.20       # contact must last this long
    stop_drop: float = 0.35           # speed after <= this * speed before
    stop_min_speed: float = 0.25      # vehicle sizes / second before the stop
    min_vehicle_area: int = 120       # ignore tiny boxes (px^2)


# --------------------------------------------------------------------------
# Detection back-ends
# --------------------------------------------------------------------------
@dataclass
class Det:
    box: Box
    conf: float = 1.0
    cls: str = "vehicle"


class YoloDetector:
    VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

    def __init__(self, weights: str, conf: float, imgsz: int):
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError:
            raise SystemExit(
                "ultralytics is not installed.  Run:  pip install ultralytics\n"
                "or use --detector overlay on footage that already has boxes burned in."
            )
        self.model = YOLO(weights)
        self.conf, self.imgsz = conf, imgsz

    def __call__(self, frame: np.ndarray) -> List[Det]:
        res = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz,
                                 classes=list(self.VEHICLES), verbose=False)[0]
        out: List[Det] = []
        if res.boxes is None:
            return out
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        cls = res.boxes.cls.cpu().numpy()
        for b, c, k in zip(xyxy, conf, cls):
            out.append(Det((float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                           float(c), self.VEHICLES.get(int(k), "vehicle")))
        return out


# ---- overlay back-end: re-use boxes that an earlier version burned into the video
def green_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (52, 150, 150), (68, 255, 255)) > 0


def strip_overlay(bgr: np.ndarray) -> np.ndarray:
    """Remove the old pure-green boxes / labels / HUD text so they do not show through."""
    if not green_mask(bgr).any():
        return bgr
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (50, 90, 100), (75, 255, 255))      # includes anti-aliased edges
    m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.inpaint(bgr, m, 3, cv2.INPAINT_TELEA)


def _runs(M: np.ndarray):
    H, W = M.shape
    rr = np.zeros((H, W), np.int16)
    for x in range(W - 1, -1, -1):
        nxt = rr[:, x + 1] if x + 1 < W else 0
        rr[:, x] = (nxt + 1) * M[:, x]
    dr = np.zeros((H, W), np.int16)
    for y in range(H - 1, -1, -1):
        nxt = dr[y + 1] if y + 1 < H else 0
        dr[y] = (nxt + 1) * M[y]
    return rr, dr


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def find_overlay_rects(bgr: np.ndarray, hud_y: int = 24, thr: float = 0.85) -> List[Box]:
    """Find rectangle outlines drawn in pure green (handles overlapping boxes)."""
    M = green_mask(bgr)
    H, W = M.shape
    up = np.zeros_like(M)
    up[1:] = M[:-1]
    lf = np.zeros_like(M)
    lf[:, 1:] = M[:, :-1]
    rr, dr = _runs(M)
    side = 8
    corners = np.argwhere(M & ~up & ~lf & (rr >= side) & (dr >= side))

    def band_h(y, xa, xb):
        ys = [v for v in (y - 1, y, y + 1) if 0 <= v < H]
        return float(M[ys, xa:xb + 1].any(axis=0).mean())

    def band_v(x, ya, yb):
        xs = [v for v in (x - 1, x, x + 1) if 0 <= v < W]
        return float(M[ya:yb + 1, xs].any(axis=1).mean())

    cands: Dict[Tuple[int, int, int, int], float] = {}
    for y, x in corners:
        if y < hud_y:
            continue
        xe, ye = int(x + rr[y, x] - 1), int(y + dr[y, x] - 1)
        xs = [v for v in range(x + side, xe + 1) if dr[y, v] >= side and not up[y, v]]
        if xe >= W - 2:
            xs.append(W - 1)
        ys = [v for v in range(y + side, ye + 1) if rr[v, x] >= side and not lf[v, x]]
        for x2 in set(xs):
            for y2 in set(ys):
                if x2 - x < 12 or y2 - y < 10:
                    continue
                top = band_h(y, x, x2)
                bot = band_h(y2, x, x2) if y2 < H - 2 else 1.0
                lef = band_v(x, y, y2)
                rig = band_v(x2, y, y2) if x2 < W - 2 else 1.0
                if min(top, bot, lef, rig) >= thr:
                    cands[(int(x), int(y), int(x2), int(y2))] = (top + bot + lef + rig) / 4
    out: List[Box] = []
    for r, _ in sorted(cands.items(), key=lambda kv: -kv[1]):
        if all(_iou(r, o) < 0.6 for o in out):
            out.append(tuple(float(v) for v in r))  # type: ignore
    return out


class OverlayDetector:
    def __call__(self, frame: np.ndarray) -> List[Det]:
        return [Det(b) for b in find_overlay_rects(frame)]


def has_overlay(cap: cv2.VideoCapture, n_probe: int = 8) -> bool:
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    hits = 0
    for k in range(n_probe):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (k + 0.5) / n_probe))
        ok, f = cap.read()
        if ok and len(find_overlay_rects(f)) >= 2:
            hits += 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return hits >= max(3, n_probe // 2)


# --------------------------------------------------------------------------
# Tracking (greedy IoU / distance, constant-velocity prediction)
# --------------------------------------------------------------------------
class Track:
    def __init__(self, tid: int, f: int, d: Det):
        self.id = tid
        self.frames = [f]
        self.boxes: List[Box] = [d.box]
        self.cls_votes: Dict[str, int] = {d.cls: 1}
        self.last = f

    def add(self, f: int, d: Det):
        self.frames.append(f)
        self.boxes.append(d.box)
        self.cls_votes[d.cls] = self.cls_votes.get(d.cls, 0) + 1
        self.last = f

    @property
    def cls(self) -> str:
        return max(self.cls_votes, key=self.cls_votes.get)

    def predict(self, f: int) -> np.ndarray:
        n = min(5, len(self.frames))
        b = np.array(self.boxes[-n:], float)
        v = (b[-1] - b[0]) / max(self.frames[-1] - self.frames[-n], 1) if n >= 2 else np.zeros(4)
        return b[-1] + v * (f - self.last) * 0.8

    # ---- dense (gap-interpolated) view of the track
    def dense(self) -> Tuple[np.ndarray, np.ndarray]:
        fr = np.arange(self.frames[0], self.frames[-1] + 1)
        b = np.array(self.boxes, float)
        arr = np.stack([np.interp(fr, self.frames, b[:, i]) for i in range(4)], axis=1)
        return fr, arr

    def observed_at(self, f: int) -> bool:
        return f in set(self.frames)


def run_tracker(dets_per_frame: List[List[Det]], fps: float, cfg: Config) -> List[Track]:
    max_gap = max(1, int(round(cfg.max_gap_s * fps)))
    tracks: List[Track] = []
    active: List[Track] = []
    nid = 1
    for f, dets in enumerate(dets_per_frame):
        pairs = []
        for ti, t in enumerate(active):
            p = t.predict(f)
            for di, d in enumerate(dets):
                s = _iou(p, d.box)
                cp = ((p[0] + p[2]) / 2, (p[1] + p[3]) / 2)
                cd = ((d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2)
                size = max(d.box[2] - d.box[0], d.box[3] - d.box[1], p[2] - p[0], p[3] - p[1])
                dist = math.hypot(cp[0] - cd[0], cp[1] - cd[1]) / max(size, 1)
                if s > 0.15 or dist < 0.5:
                    pairs.append((s + (0.3 if dist < 0.5 else 0.0), ti, di))
        pairs.sort(reverse=True)
        used_t, used_d = set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            active[ti].add(f, dets[di])
        for di, d in enumerate(dets):
            if di not in used_d:
                t = Track(nid, f, d)
                nid += 1
                tracks.append(t)
                active.append(t)
        active = [t for t in active if f - t.last <= max_gap]
    min_len = max(3, int(round(cfg.min_track_s * fps)))
    return [t for t in tracks if len(t.frames) >= min_len]


# --------------------------------------------------------------------------
# Scene-level evidence: dust / smoke
# --------------------------------------------------------------------------
@dataclass
class DustEvent:
    confirm_frame: int
    onset_frame: int
    zone: Box                  # impact zone (full-res px), undilated
    peak_area_frac: float


class DustAnalyzer:
    """Bright, colourless, persistent, growing region = dust / smoke cloud.

    The camera is assumed to be static.  A reference background is the median
    of the first `ref_seconds` of the clip (the quiet part before the event).
    """

    def __init__(self, ref_frames: List[np.ndarray], fps: float, cfg: Config):
        self.cfg, self.fps = cfg, fps
        self.k = cfg.dust_scale
        small = [self._gray(self._small(f)) for f in ref_frames]
        self.bg = np.median(np.stack(small), axis=0).astype(np.float32)
        self.bg_med = float(np.median(self.bg))
        self.persist_n = max(2, int(round(cfg.dust_persist_s * fps)))
        self.win: List[np.ndarray] = []
        self.area: List[float] = []
        self.bbox: List[Optional[Tuple[int, int, int, int]]] = []
        self.cen: List[Tuple[float, float]] = []
        self.frame_area = float(self.bg.shape[0] * self.bg.shape[1])
        # lagging background: median of the scene 1.5-5 s ago (so the reference follows
        # slow changes, and the cloud itself is not absorbed while it is still forming)
        self.hist: List[Tuple[int, np.ndarray]] = []
        self.age = np.zeros(self.bg.shape, np.int32)   # how long each pixel has been 'dusty'
        self.pm_ring: List[np.ndarray] = []
        self.prev_same: List[float] = []
        self.idx = 0
        self.last_refresh = 0

    def _refresh_bg(self):
        lo, hi = self.idx - int(5.0 * self.fps), self.idx - int(self.cfg.bg_lag_s * self.fps)
        sel = [g for (i, g) in self.hist if lo <= i <= hi]
        if len(sel) >= 8:
            self.bg = np.median(np.stack(sel), axis=0).astype(np.float32)
            self.bg_med = float(np.median(self.bg))
        self.last_refresh = self.idx

    def _small(self, f):
        h, w = f.shape[:2]
        return cv2.resize(f, (w // self.k, h // self.k), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _gray(s):
        return cv2.GaussianBlur(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)

    def step(self, frame: np.ndarray, boxes: Optional[List[Box]] = None):
        s = self._small(frame)
        g0 = self._gray(s)
        if self.idx % 3 == 0:
            self.hist.append((self.idx, g0))
            self.hist = [(i, x) for (i, x) in self.hist if i >= self.idx - int(5.5 * self.fps)]
        if self.idx - self.last_refresh >= int(0.5 * self.fps):
            self._refresh_bg()
        self.idx += 1
        g = g0 - (float(np.median(g0)) - self.bg_med)       # cancel auto-exposure
        sat = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)[..., 1]
        m = (((g - self.bg) > self.cfg.dust_gain) & (sat < self.cfg.dust_sat_max)).astype(np.uint8)
        for (x1, y1, x2, y2) in boxes or []:                 # vehicle bodies are not dust
            pw, ph = 0.05 * (x2 - x1), 0.05 * (y2 - y1)
            m[max(0, int((y1 - ph) / self.k)): int((y2 + ph) / self.k) + 1,
              max(0, int((x1 - pw) / self.k)): int((x2 + pw) / self.k) + 1] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        # pixels that have been "dusty" for a long time are static clutter (a bright sign,
        # a parked white object...), not a fresh cloud: ignore them
        self.age = (self.age + 1) * m
        m = (m & (self.age <= int(self.cfg.dust_static_s * self.fps))).astype(np.uint8)
        self.win.append(m)
        self.win = self.win[-self.persist_n:]
        pm = (np.mean(self.win, axis=0) >= 0.8).astype(np.uint8)
        pm = cv2.morphologyEx(pm, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(pm)
        if n > 1:
            # prefer blobs made of FRESH pixels (a cloud that just appeared) over old clutter
            young = (pm > 0) & (self.age <= int(0.4 * self.fps))
            ycnt = np.bincount(lab[young], minlength=n)
            score = st[1:, 4] + 3.0 * ycnt[1:]
            i = 1 + int(np.argmax(score))
            self.area.append(float(st[i, 4]))
            self.bbox.append((int(st[i, 0]), int(st[i, 1]), int(st[i, 2]), int(st[i, 3])))
            self.cen.append((float(cen[i][0]), float(cen[i][1])))
            # how big was the SAME spot 0.3 s ago?  (growth must be measured in place)
            gn = max(2, int(round(0.3 * self.fps)))
            if len(self.pm_ring) >= gn:
                x, y, w, h = self.bbox[-1]
                self.prev_same.append(float(self.pm_ring[-gn][y:y + h, x:x + w].sum()))
            else:
                self.prev_same.append(0.0)
        else:
            self.area.append(0.0)
            self.bbox.append(None)
            self.cen.append((0.0, 0.0))
            self.prev_same.append(0.0)
        self.pm_ring.append(pm.copy())
        self.pm_ring = self.pm_ring[-(max(2, int(round(0.3 * self.fps))) + 1):]

    def events(self) -> List[DustEvent]:
        cfg, fps = self.cfg, self.fps
        raw = np.array(self.area)
        n = len(raw)
        # running max bridges 1-4 frame drop-outs of the blob mask
        br = max(2, int(round(0.25 * fps)))
        a = np.zeros(n)
        src = np.zeros(n, int)
        cen = [(0.0, 0.0)] * n
        for f in range(n):
            lo_i = max(0, f - br + 1)
            j = lo_i + int(np.argmax(raw[lo_i: f + 1]))
            a[f], cen[f], src[f] = raw[j], self.cen[j], j
        g = max(2, int(round(0.3 * fps)))
        a_min = cfg.dust_min_area * self.frame_area
        excess = cfg.dust_min_excess * self.frame_area
        sustain = max(2, int(round(0.15 * fps)))
        ok = np.zeros(n, bool)
        for f in range(g, n):
            prev = max(float(self.prev_same[src[f]]), 1.0)
            if a[f] < a_min or a[f] - prev < excess or a[f] < cfg.dust_growth * prev:
                continue
            c1 = np.array(cen[f])
            lim = cfg.dust_still * math.sqrt(a[f])
            if prev >= 0.5 * a[f]:                             # same blob as 0.3 s ago: must not travel
                if np.linalg.norm(c1 - np.array(cen[f - g])) > lim:
                    continue
            if f + g < n and raw[f + g] > 0:                   # ...and must not travel afterwards
                if np.linalg.norm(np.array(cen[f + g]) - c1) > lim:
                    continue                                   # a moving object, not a cloud
            ok[f] = True
        confs: List[int] = []
        f = 0
        while f < n - sustain:
            if ok[f:f + sustain].sum() >= max(1, sustain - 1):
                end = min(n, f + int(round(0.5 * fps)) + 1)
                if a[f:end].min() >= 0.6 * a[f]:               # cloud does not just vanish
                    confs.append(f)
                    f += int(round(1.5 * fps))                  # next, independent candidate
                    continue
            f += 1
        return [self._build(c, a, raw, src, a_min) for c in confs]

    def _build(self, conf: int, a, raw, src, a_min) -> DustEvent:
        fps = self.fps
        # pre-event noise floor of the blob mask (low percentile ignores passing objects)
        lo_b, hi_b = max(0, conf - int(1.5 * fps)), max(1, conf - int(0.3 * fps))
        floor = float(np.percentile(raw[lo_b:hi_b], 20)) if hi_b > lo_b else 0.0
        onset = conf
        while onset > 0 and a[onset - 1] > 1.3 * floor + 0.1 * a_min and conf - onset < int(1.2 * fps):
            onset -= 1
        # impact zone = where the cloud was "born": the first blob (near the confirmed
        # one) that is big enough to be a cloud, before it spreads out
        x, y, w, h = self.bbox[int(src[conf])]
        cc = np.array([x + w / 2, y + h / 2])
        born = conf
        for f in range(onset, conf + 1):
            if self.bbox[f] is None or raw[f] < 0.8 * a_min:
                continue
            bx, by, bw, bh = self.bbox[f]
            if np.linalg.norm(np.array([bx + bw / 2, by + bh / 2]) - cc) <= 1.5 * max(w, h, bw, bh):
                born = f
                break
        x, y, w, h = self.bbox[born]
        k = self.k
        zone = (x * k, y * k, (x + w) * k, (y + h) * k)
        return DustEvent(conf, onset, zone, float(raw.max() / self.frame_area))


# --------------------------------------------------------------------------
# Vehicle-level evidence
# --------------------------------------------------------------------------
def _scale(b) -> float:
    return math.sqrt(max((b[2] - b[0]) * (b[3] - b[1]), 1.0))


def smooth(x: np.ndarray, k: int = 5) -> np.ndarray:
    if len(x) < 3:
        return x
    k = min(k, len(x) | 1)
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="valid")[: len(x)]


def speed_series(t: Track, fps: float) -> Tuple[np.ndarray, np.ndarray]:
    """Ground-point speed in vehicle-sizes per second (scale invariant)."""
    fr, b = t.dense()
    cx = smooth((b[:, 0] + b[:, 2]) / 2)
    by = smooth(b[:, 3])
    sc = smooth(np.sqrt(np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1.0)))
    k = 3
    v = np.zeros(len(fr))
    for i in range(len(fr)):
        a, c = max(0, i - k), min(len(fr) - 1, i + k)
        if c > a:
            v[i] = math.hypot(cx[c] - cx[a], by[c] - by[a]) / ((c - a) / fps) / sc[i]
    return fr, v


def stop_event(t: Track, fps: float, cfg: Config, lo: int, hi: int) -> Optional[int]:
    fr, v = speed_series(t, fps)
    w0, w1 = int(round(0.5 * fps)), int(round(0.1 * fps))
    best, best_drop = None, 0.0
    for i in range(len(fr)):
        f = int(fr[i])
        if f < lo or f > hi:
            continue
        bef = v[max(0, i - w0): max(0, i - w1) + 1]
        aft = v[i + w1: i + w0 + 1]
        if len(bef) < 3 or len(aft) < 3:
            continue
        mb, ma = float(np.mean(bef)), float(np.mean(aft))
        if mb >= cfg.stop_min_speed and ma <= cfg.stop_drop * mb and mb - ma > best_drop:
            best, best_drop = f, mb - ma
    return best


def lost_event(t: Track, others: List[Track], n_frames: int, fps: float, W: int, H: int,
               cfg: Config) -> Optional[int]:
    """Track vanishes in mid-scene (not through a frame edge, not end of clip) and is NOT
    simply continued by another track (identity switch / fragmentation)."""
    if t.last >= n_frames - 1 - int(cfg.max_gap_s * fps):
        return None
    lb = t.boxes[-1]
    if lb[0] < 4 or lb[1] < 4 or lb[2] > W - 4 or lb[3] > H - 4:
        return None
    area = max((lb[2] - lb[0]) * (lb[3] - lb[1]), 1.0)
    for o in others:
        if o is t:
            continue
        for f in range(t.last - 2, t.last + int(0.5 * fps) + 1):
            b = dense_box(o, f, 10 ** 6)
            if b is None:
                continue
            ix = max(0.0, min(lb[2], b[2]) - max(lb[0], b[0]))
            iy = max(0.0, min(lb[3], b[3]) - max(lb[1], b[1]))
            if ix * iy / min(area, max((b[2] - b[0]) * (b[3] - b[1]), 1.0)) >= 0.5:
                return None                                    # handed over to another track
    return t.last


def contact_event(a: Track, b: Track, fps: float, cfg: Config, lo: int, hi: int) -> Optional[int]:
    fa, ba = a.dense()
    fb, bb = b.dense()
    f0, f1 = max(fa[0], fb[0], lo), min(fa[-1], fb[-1], hi)
    need = max(2, int(round(cfg.contact_min_s * fps)))
    run, first = 0, None
    for f in range(int(f0), int(f1) + 1):
        A, B = ba[f - fa[0]], bb[f - fb[0]]
        gx = max(0.0, max(A[0], B[0]) - min(A[2], B[2]))
        gy = max(0.0, max(A[1], B[1]) - min(A[3], B[3]))
        gap = math.hypot(gx, gy) / min(_scale(A), _scale(B))
        depth = abs(A[3] - B[3]) / max(A[3] - A[1], B[3] - B[1], 1.0)
        if gap <= cfg.contact_gap and depth <= cfg.contact_depth:
            run += 1
            first = f if run == 1 else first
            if run >= need:
                return first
        else:
            run, first = 0, None
    return None


def box_zone_overlap(b: Box, z: Box) -> bool:
    return not (b[2] < z[0] or b[0] > z[2] or b[3] < z[1] or b[1] > z[3])


def dilate_zone(z: Box, m: float) -> Box:
    w, h = z[2] - z[0], z[3] - z[1]
    return (z[0] - m * w, z[1] - m * h, z[2] + m * w, z[3] + m * h)


@dataclass
class Incident:
    confirm_frame: int
    onset_frame: int
    impact_frame: int
    zone: Box
    suspects: Dict[int, dict] = field(default_factory=dict)   # track id -> evidence
    rejected: Dict[int, dict] = field(default_factory=dict)


def analyse_event(tracks: List[Track], dust: DustEvent, n_frames: int,
                  fps: float, W: int, H: int, cfg: Config) -> Optional[Incident]:
    lo = max(0, dust.onset_frame - int(round(cfg.window_before_s * fps)))
    hi = dust.onset_frame + int(round(cfg.window_after_s * fps))
    zone = dilate_zone(dust.zone, cfg.zone_margin)

    ev: Dict[int, dict] = {}
    for t in tracks:
        fr, arr = t.dense()
        inw = (fr >= lo) & (fr <= hi)
        if not inw.any():
            continue
        # last box seen inside the window
        near = any(box_zone_overlap(tuple(box), zone) for box in arr[inw])
        area = (t.boxes[-1][2] - t.boxes[-1][0]) * (t.boxes[-1][3] - t.boxes[-1][1])
        ev[t.id] = dict(near_zone=bool(near), events={}, area=area, track=t)

    # dynamic anomalies
    for t in tracks:
        if t.id not in ev:
            continue
        e = ev[t.id]["events"]
        s = stop_event(t, fps, cfg, lo, hi)
        if s is not None:
            e["abrupt_stop"] = s
        l = lost_event(t, tracks, n_frames, fps, W, H, cfg)
        if l is not None and lo <= l <= dust.onset_frame + int(round(0.15 * fps)):
            e["lost_in_impact"] = l
    ids = list(ev)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ev[ids[i]]["track"], ev[ids[j]]["track"]
            c = contact_event(a, b, fps, cfg, lo, hi)
            if c is not None:
                ev[ids[i]]["events"].setdefault("contact_with_%d" % b.id, c)
                ev[ids[j]]["events"].setdefault("contact_with_%d" % a.id, c)

    inc = Incident(dust.confirm_frame, dust.onset_frame, dust.onset_frame, dust.zone)
    impact_frames: List[int] = []
    fallback_frames: List[int] = []
    for tid, e in ev.items():
        events = e["events"]
        contact_frames = [v for k, v in events.items()
                          if k.startswith("contact_with_")]
        stop_frame = events.get("abrupt_stop")
        lost_frame = events.get("lost_in_impact")
        tolerance = max(1, int(round(0.8 * fps)))

        # Multi-vehicle: contact must have a nearby stop or track loss.
        contact_confirmed = any(
            (stop_frame is not None and abs(c - stop_frame) <= tolerance)
            or (lost_frame is not None and abs(c - lost_frame) <= tolerance)
            for c in contact_frames
        )

        # Single-vehicle: require both sudden stopping and track loss.
        single_vehicle_confirmed = (
            stop_frame is not None
            and lost_frame is not None
            and abs(stop_frame - lost_frame) <= tolerance
        )

        has_anomaly = contact_confirmed or single_vehicle_confirmed
        rec = dict(near_impact_zone=e["near_zone"],
                   anomalies={k: round(v / fps, 2) for k, v in e["events"].items()})
        if e["near_zone"] and has_anomaly and e["area"] >= cfg.min_vehicle_area:
            inc.suspects[tid] = rec
            impact_frames.extend(v for k, v in e["events"].items() if k.startswith("lost"))
            fallback_frames.extend(v for k, v in e["events"].items() if not k.startswith("abrupt_stop"))
        else:
            inc.rejected[tid] = rec
    if not inc.suspects:
        return None
    # a vehicle touching a suspect (same depth, real contact) is a participant too
    for tid, e in ev.items():
        if tid in inc.suspects:
            continue
        for k in e["events"]:
            if k.startswith("contact_with_") and int(k.split("_")[-1]) in inc.suspects:
                inc.suspects[tid] = dict(near_impact_zone=e["near_zone"],
                                         anomalies={kk: round(v / fps, 2) for kk, v in e["events"].items()})
                inc.rejected.pop(tid, None)
                break
    # impact = the first abrupt change (stop / lost) that follows the first contact;
    # if there was no contact, the first strong anomaly
    contacts = [v for tid in inc.suspects for k, v in ev[tid]["events"].items() if k.startswith("contact_with_")]
    changes = [v for tid in inc.suspects for k, v in ev[tid]["events"].items() if not k.startswith("contact_with_")]
    if contacts:
        after = [v for v in changes if v >= min(contacts) - int(0.1 * fps)]
        impact = min(after) if after else min(contacts)
    else:
        impact = min(impact_frames or fallback_frames)
    inc.impact_frame = int(min(impact, dust.confirm_frame))
    return inc


def analyse(tracks: List[Track], dust_events: List[DustEvent], n_frames: int,
            fps: float, W: int, H: int, cfg: Config) -> Optional[Incident]:
    """A dust cloud alone is not an incident: it must be backed by vehicle evidence."""
    for d in sorted(dust_events, key=lambda e: e.confirm_frame):
        inc = analyse_event(tracks, d, n_frames, fps, W, H, cfg)
        if inc is not None:
            return inc            # first backed incident (one incident per clip is reported)
    return None


def analyse_collision_event(tracks, n_frames, fps, W, H, cfg, lo, hi,
                            exclude_pairs=None):
    """Detect persistent vehicle contact with corroborating stop/loss evidence."""
    exclude_pairs = exclude_pairs or set()
    tolerance_before = int(round(0.20 * fps))
    tolerance_after = int(round(0.50 * fps))
    min_area = cfg.min_vehicle_area

    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            a, b = tracks[i], tracks[j]
            pair = tuple(sorted((a.id, b.id)))
            if pair in exclude_pairs:
                continue

            contact = contact_event(a, b, fps, cfg, lo, hi)
            if contact is None:
                continue

            ba = dense_box(a, contact, max(1, int(round(cfg.max_gap_s * fps))))
            bb = dense_box(b, contact, max(1, int(round(cfg.max_gap_s * fps))))
            if ba is None or bb is None:
                continue

            area_a = max(0.0, ba[2] - ba[0]) * max(0.0, ba[3] - ba[1])
            area_b = max(0.0, bb[2] - bb[0]) * max(0.0, bb[3] - bb[1])
            if area_a < min_area or area_b < min_area:
                continue

            event_lo = max(0, contact - tolerance_before)
            event_hi = min(n_frames - 1, contact + tolerance_after)

            evidence = {}
            impact_changes = []

            for track, other_id in ((a, b.id), (b, a.id)):
                events = {"contact_with_%d" % other_id: contact}

                stopped = stop_event(track, fps, cfg, event_lo, event_hi)
                if stopped is not None and event_lo <= stopped <= event_hi:
                    events["abrupt_stop"] = stopped
                    impact_changes.append(stopped)

                lost = lost_event(track, tracks, n_frames, fps, W, H, cfg)
                if lost is not None and contact <= lost <= event_hi:
                    events["lost_in_impact"] = lost

                evidence[track.id] = events

            # Require at least one vehicle to show a measured abrupt stop.
            if not any(
               "abrupt_stop" in evidence[track.id]
               for track in (a, b)
            ):
                continue

            x1 = max(0, int(min(ba[0], bb[0])))
            y1 = max(0, int(min(ba[1], bb[1])))
            x2 = min(W, int(max(ba[2], bb[2])))
            y2 = min(H, int(max(ba[3], bb[3])))
            if x2 <= x1 or y2 <= y1:
                continue

            zone = (x1, y1, x2, y2)
            impact = min(impact_changes)
            incident = Incident(
                confirm_frame=max(contact, n_frames - 1),
                onset_frame=contact,
                impact_frame=min(impact, n_frames - 1),
                zone=zone
            )

            for track in (a, b):
                events = evidence[track.id]
                incident.suspects[track.id] = {
                    "near_impact_zone": True,
                    "anomalies": {
                        key: round(value / fps, 2)
                        for key, value in events.items()
                    }
                }

            return incident

    return None


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def put_text(img, text, org, scale, color, thick=1):
    """Text with a dark outline.  The outline is made by offset copies at the SAME
    thickness (a thicker black pass would be wider in some OpenCV builds)."""
    x, y = org
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, 2)):
        cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def dashed_rect(img, p1, p2, color, thick=2, dash=6):
    x1, y1 = p1
    x2, y2 = p2
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, thick)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, thick)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, thick)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, thick)


def popup_rect(W: int, H: int) -> Tuple[int, int, int, int]:
    """Medium-sized panel (46 % x 22 % of the frame), lower-left so it does not
    hide the road junction where incidents usually happen."""
    pw, ph = int(W * 0.46), int(H * 0.22)
    x1, y1 = int(W * 0.02), int(H * 0.58)
    return x1, y1, x1 + pw, y1 + ph


def _fit_scale(text: str, max_w: int, scale: float, thick: int) -> float:
    w = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]
    return scale if w <= max_w else scale * max_w / w


def draw_popup(img: np.ndarray, t_sec: float, n_suspects: int):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = popup_rect(W, H)
    pw, ph = x2 - x1, y2 - y1
    over = img.copy()
    cv2.rectangle(over, (x1, y1), (x2, y2), (0, 0, 200), -1)
    cv2.addWeighted(over, 0.9, img, 0.1, 0, img)
    cv2.rectangle(img, (x1, y1), (x2, y2), WHITE, 2)
    pad = int(pw * 0.05)
    lines = [("INCIDENT DETECTED", 0.8, 2, 0.34),
             ("Collision suspected: %d vehicle%s" % (n_suspects, "" if n_suspects == 1 else "s"), 0.55, 1, 0.60),
             ("Impact + dust/smoke | t = %.2f s" % t_sec, 0.48, 1, 0.84)]
    for text, sc, th, ypos in lines:
        sc = _fit_scale(text, pw - 2 * pad, sc * W / 640.0, th)
        put_text(img, text, (x1 + pad, y1 + int(ph * ypos)), sc, WHITE, th)


def draw_hud(img):
    s = img.shape[1] / 640.0
    put_text(img, "ROADWATCH AI v8 | MONITORING", (8, int(16 * s)), 0.45 * s, GREEN, 1)


def dense_box(t: Track, f: int, max_gap: int) -> Optional[Box]:
    """Box at frame f, interpolated across short detection gaps only."""
    if f < t.frames[0] or f > t.frames[-1]:
        return None
    i = int(np.searchsorted(t.frames, f))
    if t.frames[i] == f:
        return t.boxes[i]
    f0, f1 = t.frames[i - 1], t.frames[i]
    if f1 - f0 > max_gap:
        return None
    w = (f - f0) / (f1 - f0)
    a, b = np.array(t.boxes[i - 1]), np.array(t.boxes[i])
    return tuple((a * (1 - w) + b * w).tolist())  # type: ignore


def render(args, cfg: Config, tracks: List[Track], inc: Optional[Incident],
           fps: float, W: int, H: int, n_frames: int, clean: bool, tmp_path: str) -> dict:
    cap = cv2.VideoCapture(args.input)
    vw = cv2.VideoWriter(tmp_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not vw.isOpened():
        raise SystemExit("Could not open the output video for writing: " + tmp_path)
    gap = max(1, int(round(cfg.draw_gap_s * fps)))
    ghost = int(round(cfg.ghost_s * fps))
    popup_frames = int(round(cfg.popup_seconds * fps))
    popup_start = inc.confirm_frame if inc else -1
    popup_end = popup_start + popup_frames           # exclusive
    popup_drawn: List[int] = []
    suspects = inc.suspects if inc else {}
    f = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if clean:
            frame = strip_overlay(frame)
        for t in tracks:
            b = dense_box(t, f, gap)
            sus = t.id in suspects and f >= inc.impact_frame
            if b is None:
                if sus and f - t.last <= ghost and f > t.last:
                    x1, y1, x2, y2 = [int(round(v)) for v in t.boxes[-1]]
                    dashed_rect(frame, (x1, y1), (x2, y2), RED, 2)
                    put_text(frame, "SUSPECT #%d (lost)" % t.id, (x1, max(12, y1 - 4)), 0.4, RED, 1)
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in b]
            col = RED if sus else GREEN
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2 if sus else 1)
            label = ("SUSPECT #%d" if sus else "#%d") % t.id
            put_text(frame, label, (x1, max(12, y1 - 4)), 0.4, col, 1)
        draw_hud(frame)
        if inc and popup_start <= f < popup_end:
            draw_popup(frame, f / fps, len(suspects))
            popup_drawn.append(f)
        vw.write(frame)
        f += 1
    cap.release()
    vw.release()
    return dict(popup_first_frame=popup_drawn[0] if popup_drawn else None,
                popup_last_frame=popup_drawn[-1] if popup_drawn else None,
                popup_frames=len(popup_drawn),
                popup_seconds=len(popup_drawn) / fps)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def to_h264(src: str, dst: str) -> bool:
    ff = shutil.which("ffmpeg")
    if not ff:
        return False
    r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast", dst])
    return r.returncode == 0 and os.path.exists(dst)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="RoadWatch AI v8 - evidence-based incident detector")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default=None)
    ap.add_argument("--detector", choices=["auto", "yolo", "overlay"], default="auto",
                    help="yolo = ultralytics; overlay = reuse boxes burned in by an earlier version")
    ap.add_argument("--weights", default="yolov8s.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--popup-seconds", type=float, default=2.0)
    ap.add_argument("--keep-old-boxes", action="store_true",
                    help="do not erase green boxes that are already in the footage")
    ap.add_argument("--no-h264", action="store_true", help="skip the ffmpeg H.264 re-encode")
    args = ap.parse_args(argv)

    cfg = Config(popup_seconds=args.popup_seconds)
    if not os.path.exists(args.input):
        raise SystemExit("Input not found: " + args.input)
    out = args.output or os.path.splitext(args.input)[0] + "_v8.mp4"

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise SystemExit("Cannot open video: " + args.input)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    overlay_present = has_overlay(cap)
    clean = overlay_present and not args.keep_old_boxes

    mode = args.detector
    if mode == "auto":
        try:
            import ultralytics  # noqa: F401
            mode = "yolo"
        except ImportError:
            mode = "overlay" if overlay_present else "yolo"
    if mode == "overlay" and not overlay_present:
        raise SystemExit("--detector overlay needs footage with green boxes burned in.")
    detector = OverlayDetector() if mode == "overlay" else YoloDetector(args.weights, args.conf, args.imgsz)
    print("[roadwatch] %dx%d @ %.2f fps | detector=%s | old overlay %s" % (
        W, H, fps, mode, "found, erasing" if clean else "not erased"))

    # ---- reference background from the quiet start of the clip
    n_ref = max(5, int(round(cfg.ref_seconds * fps)))
    ref = []
    for i in range(n_ref):
        ok, f = cap.read()
        if not ok:
            break
        if i % 3 == 0:
            ref.append(strip_overlay(f) if clean else f)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    dust = DustAnalyzer(ref, fps, cfg)

    # ---- pass 1: detections + dust evidence
    dets: List[List[Det]] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets.append([d for d in detector(frame)
                     if (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]) >= cfg.min_vehicle_area])
        dust.step(strip_overlay(frame) if clean else frame, [d.box for d in dets[-1]])
    cap.release()
    n_frames = len(dets)
    print("[roadwatch] pass 1 done: %d frames" % n_frames)

    tracks = run_tracker(dets, fps, cfg)
    dust_evs = dust.events()
    inc = analyse(tracks, dust_evs, n_frames, fps, W, H, cfg)

    # ---- pass 2: render
    tmp = out + ".tmp.mp4"
    stats = render(args, cfg, tracks, inc, fps, W, H, n_frames, clean, tmp)
    if args.no_h264 or not to_h264(tmp, out):
        os.replace(tmp, out)
    else:
        os.remove(tmp)

    report = dict(video=args.input, output=out, fps=fps, frames=n_frames, detector=mode,
                  dust_candidates=[dict(onset_s=round(d.onset_frame / fps, 2),
                                        confirmed_s=round(d.confirm_frame / fps, 2),
                                        origin_zone_px=[round(v) for v in d.zone],
                                        peak_area_frac=round(d.peak_area_frac, 4),
                                        backed_by_vehicle_evidence=bool(
                                            inc is not None and d.confirm_frame == inc.confirm_frame))
                                   for d in dust_evs],
                  incident=None if inc is None else dict(
                      impact_s=round(inc.impact_frame / fps, 2),
                      popup_start_s=round(inc.confirm_frame / fps, 2),
                      suspects={str(k): v for k, v in inc.suspects.items()},
                      kept_normal={str(k): v for k, v in inc.rejected.items()}),
                  popup=stats)
    rp = os.path.splitext(out)[0] + "_report.json"
    with open(rp, "w") as fh:
        json.dump(report, fh, indent=2)

    print("[roadwatch] tracks: %d" % len(tracks))
    if inc is None:
        print("[roadwatch] no incident supported by the evidence - no popup, all vehicles green")
    else:
        print("[roadwatch] INCIDENT  impact %.2fs | popup %.2fs-%.2fs | suspects: %s" % (
            inc.impact_frame / fps, inc.confirm_frame / fps,
            inc.confirm_frame / fps + stats["popup_frames"] / fps,
            ", ".join("#%d" % k for k in inc.suspects)))
        print("[roadwatch] popup frames %s..%s = %d frames = %.3f s" % (
            stats["popup_first_frame"], stats["popup_last_frame"],
            stats["popup_frames"], stats["popup_seconds"]))
    print("[roadwatch] video  -> " + out)
    print("[roadwatch] report -> " + rp)
    return 0


if __name__ == "__main__":
    sys.exit(main())


