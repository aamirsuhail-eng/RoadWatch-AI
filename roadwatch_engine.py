#!/usr/bin/env python3
"""
RoadWatchAI - general-purpose accident detection engine  (roadwatch_engine.py)
==============================================================================

Standalone module.  It does NOT import or modify roadwatch_v8.py; v8 stays the
protected baseline.  The tracker design (Kalman + gated Hungarian matching,
tentative tracks, shape-change recovery) is carried over from
roadwatch_live_v4_fixed.py.

Why a new engine instead of v8 + a live wrapper
-----------------------------------------------
v8 requires a dust/smoke cloud, a static camera and a "quiet" first 2.5 s that
it learns as background.  Those three assumptions are why it only works on clips
that look like the sample video.  This engine treats every cue as optional
evidence and combines independent cue FAMILIES:

  interaction : two tracked road users touch at the same depth AND were closing
                in on each other just before (congestion / parked contact and
                occlusion by a vehicle at another depth do not qualify)
  dynamics    : abrupt speed collapse, abrupt heading change, lateral deflection
                from the pre-event path (all camera-motion compensated)
  shape       : abrupt box aspect change (rollover, spin, crumple)
  vru         : a pedestrian box going from upright to lying within < 1 s
  loss        : a track vanishing mid-frame without being handed over or occluded
  scene       : local, persistent appearance change around the event
                (debris / dust / smoke / flash) - supporting only, never required

Decision (per candidate event, all thresholds normalised by object size and
measured in SECONDS, so they do not depend on resolution or frame rate):

  CONFIRMED  score >= confirm_score  AND  >= 2 different cue families
  UNCERTAIN  score >= uncertain_score with at least one participant
  (nothing)  otherwise

A vehicle is drawn as a participant only with its OWN evidence (contact, a
shape/vru cue, two dynamics cues, or loss plus another cue).  A car that only
brakes behind a crash stays green.

These rules are hand-designed heuristics.  They are NOT a learned accident
model and they are NOT validated on held-out accident footage in this
deliverable - see the --eval mode for measuring them on your own labelled videos.

Usage (Windows PowerShell)
--------------------------
    python roadwatch_engine.py --webcam
    python roadwatch_engine.py --video crash1.mp4 --video crash2.avi --show
    python roadwatch_engine.py --folder .\\videos --save-video
    python roadwatch_engine.py --eval labels.csv --report-dir reports
    python roadwatch_engine.py            (interactive menu with file pickers)
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import logging
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

try:  # scipy ships with ultralytics; greedy matching is used if it is missing
    from scipy.optimize import linear_sum_assignment as _lsa
except ImportError:  # pragma: no cover - environment dependent
    _lsa = None

LOG = logging.getLogger("roadwatch")
ENGINE_VERSION = "1.0"
Box = Tuple[float, float, float, float]

COCO_CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
FAMILY = {"car": "4w", "truck": "4w", "bus": "4w",
          "motorcycle": "2w", "bicycle": "2w", "person": "ped"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".mpg", ".mpeg",
              ".webm", ".flv", ".3gp", ".ts", ".mts"}
STATUS_RANK = {"UNCERTAIN": 1, "CONFIRMED": 2}

GREEN, RED, ORANGE = (0, 200, 0), (0, 0, 230), (0, 140, 255)
CYAN, WHITE, BLACK = (230, 200, 0), (255, 255, 255), (0, 0, 0)
WINDOW = "RoadWatchAI"
INVALID = 1e6


# --------------------------------------------------------------------------
# Configuration: sizes are relative to the object or the frame, times in seconds
# --------------------------------------------------------------------------
@dataclass
class EngineConfig:
    # detection
    conf: float = 0.25             # YOLO confidence floor
    imgsz: int = 640
    analysis_fps: float = 15.0     # video files: analyse about this many frames per second
    min_box_frac: float = 0.00012  # ignore boxes smaller than this fraction of the frame
    max_box_frac: float = 0.60     # boxes larger than this are never a single road user
    nms_iou: float = 0.65
    # tracking
    track_conf: float = 0.35       # detections at/above this may start or confirm tracks
    min_hits: int = 3
    max_lost_s: float = 0.8
    center_gate: float = 0.7
    max_area_ratio: float = 1.8
    max_aspect_ratio: float = 1.7
    recover_iou: float = 0.30
    recover_max_ratio: float = 3.0
    spawn_block_iou: float = 0.55
    smooth_alpha: float = 0.6
    history_s: float = 8.0
    retain_s: float = 6.0
    # evidence windows
    pre_s: float = 0.7             # motion before the candidate moment
    post_s: float = 0.75           # motion after it (an event is judged this late)
    check_interval_s: float = 0.1
    # evidence thresholds (vehicle sizes = sqrt(box area))
    contact_gap: float = 0.15
    contact_depth: float = 0.45    # |ground-line difference| / taller box height
    contact_min_s: float = 0.10
    min_closing: float = 0.35      # sizes / s closing speed before contact
    min_moving: float = 0.30       # sizes / s
    stop_drop: float = 0.35        # speed after <= this * speed before
    heading_deg: float = 50.0
    deflection: float = 0.60       # lateral offset from the pre-event path, sizes
    shape_ratio: float = 1.60      # aspect-ratio factor
    scene_change: float = 0.15     # fraction of changed pixels around the event
    neighbor_radius: float = 2.0   # event neighbourhood, in sizes of the seed vehicle
    # decision
    confirm_score: float = 3.0
    uncertain_score: float = 1.5
    merge_s: float = 5.0           # cues this close in time and space are one accident
    max_ego_rate: float = 0.5      # camera pan faster than this (frame widths / s) -> uncertain
    # display
    popup_s: float = 2.0
    ghost_s: float = 1.5
    reacquire_s: float = 3.0


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
def box_area(b: Sequence[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def box_inter(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    i = box_inter(a, b)
    u = box_area(a) + box_area(b) - i
    return i / u if u > 0 else 0.0


def box_scale(b: Sequence[float]) -> float:
    return math.sqrt(max(box_area(b), 1.0))


def box_center(b: Sequence[float]) -> Tuple[float, float]:
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def ground_point(b: Sequence[float]) -> Tuple[float, float]:
    return (b[0] + b[2]) / 2.0, b[3]


def box_valid(b) -> bool:
    if b is None or len(b) != 4:
        return False
    if not all(math.isfinite(float(v)) for v in b):
        return False
    return b[2] - b[0] >= 2 and b[3] - b[1] >= 2


def clip_box(b: Sequence[float], W: int, H: int) -> Tuple[int, int, int, int]:
    return (int(round(min(max(b[0], 0), W - 1))), int(round(min(max(b[1], 0), H - 1))),
            int(round(min(max(b[2], 0), W - 1))), int(round(min(max(b[3], 0), H - 1))))


def near_border(b: Sequence[float], W: int, H: int, m: float = 0.02) -> bool:
    return b[0] < m * W or b[1] < m * H or b[2] > (1 - m) * W or b[3] > (1 - m) * H


def to_cxcywh(b: Sequence[float]) -> np.ndarray:
    return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0,
                     max(b[2] - b[0], 1.0), max(b[3] - b[1], 1.0)], float)


def to_xyxy(s: Sequence[float]) -> Box:
    cx, cy = float(s[0]), float(s[1])
    w, h = max(float(s[2]), 1.0), max(float(s[3]), 1.0)
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def apply_h(M: np.ndarray, x: float, y: float) -> Tuple[float, float]:
    v = M @ np.array([x, y, 1.0])
    return float(v[0] / v[2]), float(v[1] / v[2])


def class_penalty(a: str, b: str) -> Optional[float]:
    if a == b:
        return 0.0
    fa, fb = FAMILY.get(a), FAMILY.get(b)
    if fa is None or fb is None:
        return 0.10
    return 0.15 if fa == fb else None


# --------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------
@dataclass
class Det:
    box: Box
    conf: float
    cls: str


class YoloDetector:
    """Loads the model ONCE; prediction is stateless, so it is safe to reuse across videos."""

    def __init__(self, weights: str, conf: float, imgsz: int):
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise RuntimeError("ultralytics is not installed.  Run:  pip install ultralytics") from exc
        if not os.path.isfile(weights):
            LOG.warning("Weights %s not found locally - ultralytics will try to download them.", weights)
        self.model = YOLO(weights)
        self.conf, self.imgsz = conf, imgsz
        self.total_s, self.calls = 0.0, 0

    def __call__(self, frame: np.ndarray) -> List[Det]:
        t0 = time.perf_counter()
        res = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz,
                                 classes=list(COCO_CLASSES), verbose=False)[0]
        self.total_s += time.perf_counter() - t0
        self.calls += 1
        out: List[Det] = []
        if res.boxes is None or len(res.boxes) == 0:
            return out
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy()
        for b, c, k in zip(xyxy, confs, clss):
            name = COCO_CLASSES.get(int(k))
            if name is not None:
                out.append(Det((float(b[0]), float(b[1]), float(b[2]), float(b[3])), float(c), name))
        return out


def clean_detections(dets: Sequence[Det], W: int, H: int, cfg: EngineConfig) -> List[Det]:
    """Validate boxes, suppress duplicates, reject merged boxes and motorcycle riders."""
    fa = float(W * H)
    valid: List[Det] = []
    for d in dets:
        if not box_valid(d.box):
            continue
        x1, y1 = min(max(d.box[0], 0.0), W - 1.0), min(max(d.box[1], 0.0), H - 1.0)
        x2, y2 = min(max(d.box[2], 0.0), W - 1.0), min(max(d.box[3], 0.0), H - 1.0)
        b = (x1, y1, x2, y2)
        a = box_area(b)
        if x2 - x1 < 2 or y2 - y1 < 2 or a < cfg.min_box_frac * fa or a > cfg.max_box_frac * fa:
            continue
        valid.append(Det(b, float(d.conf), d.cls))

    vehicles = [d for d in valid if d.cls != "person"]
    kept: List[Det] = []
    for d in sorted(vehicles, key=lambda x: -x.conf):        # one vehicle seen as car AND truck
        if all(iou(d.box, k.box) < cfg.nms_iou for k in kept):
            kept.append(d)
    final: List[Det] = []
    for i, a in enumerate(kept):                              # box swallowing 2+ vehicles
        aa = box_area(a.box)
        covered = sum(1 for j, b in enumerate(kept)
                      if j != i and box_area(b.box) < 0.7 * aa
                      and box_inter(a.box, b.box) / max(box_area(b.box), 1.0) >= 0.85)
        if covered < 2:
            final.append(a)

    two_wheel = [d for d in final if FAMILY.get(d.cls) == "2w"]
    people: List[Det] = []
    for p in sorted((d for d in valid if d.cls == "person"), key=lambda x: -x.conf):
        if any(box_inter(p.box, v.box) / max(box_area(p.box), 1.0) >= 0.35 for v in two_wheel):
            continue                                          # rider, not a pedestrian
        if all(iou(p.box, k.box) < cfg.nms_iou for k in people):
            people.append(p)
    return final + people


# --------------------------------------------------------------------------
# Constant-velocity Kalman filter on (cx, cy, w, h)   (from roadwatch_live_v4)
# --------------------------------------------------------------------------
class BoxKalman:
    SP, SV = 1.0 / 20.0, 1.0 / 160.0

    def __init__(self, box: Sequence[float]):
        z = to_cxcywh(box)
        self.x = np.concatenate([z, np.zeros(4)])
        w, h = z[2], z[3]
        sp, sv = self.SP, self.SV
        std = np.array([2 * sp * w, 2 * sp * h, 2 * sp * w, 2 * sp * h,
                        10 * sv * w, 10 * sv * h, 10 * sv * w, 10 * sv * h])
        self.P = np.diag(np.square(std))
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.Hm = np.eye(4, 8)

    def predict(self) -> None:
        w, h = max(self.x[2], 1.0), max(self.x[3], 1.0)
        sp, sv = self.SP, self.SV
        q = np.array([sp * w, sp * h, sp * w, sp * h, sv * w, sv * h, sv * w, sv * h])
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + np.diag(np.square(q))
        self.x[2], self.x[3] = max(self.x[2], 2.0), max(self.x[3], 2.0)

    def update(self, box: Sequence[float]) -> None:
        z = to_cxcywh(box)
        r = np.array([self.SP * z[2], self.SP * z[3], self.SP * z[2], self.SP * z[3]])
        S = self.Hm @ self.P @ self.Hm.T + np.diag(np.square(r))
        K = self.P @ self.Hm.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.Hm @ self.x)
        self.P = (np.eye(8) - K @ self.Hm) @ self.P

    def box(self) -> Box:
        return to_xyxy(self.x[:4])


# --------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------
class Track:
    """One road user.  hist holds (t, box, stabilised ground x, stabilised ground y)."""

    def __init__(self, det: Det, t: float, M: np.ndarray):
        self.kf = BoxKalman(det.box)
        self.id = -1                      # assigned when confirmed
        self.hits, self.missed = 1, 0
        self.first_t = self.last_t = t
        self.end_t: Optional[float] = None
        self.last_box: Box = det.box
        self.display_box: Box = det.box
        self.pred_box: Box = det.box
        self.matched_now = True
        self.cls_votes: Dict[str, int] = {det.cls: 1}
        self.hist: List[Tuple[float, Box, float, float]] = []
        self.ht: List[float] = []         # sample times, parallel to hist (for bisect)
        self._record(det.box, t, M)

    @property
    def confirmed(self) -> bool:
        return self.id > 0

    @property
    def cls(self) -> str:
        return max(self.cls_votes, key=self.cls_votes.get)

    def _record(self, box: Box, t: float, M: np.ndarray) -> None:
        gx, gy = apply_h(M, *ground_point(box))
        self.hist.append((t, box, gx, gy))
        self.ht.append(t)

    def predict(self) -> None:
        self.kf.predict()
        if self.missed > 0:
            self.kf.x[6:8] *= 0.5         # unseen: do not let the box balloon or shrink
        self.pred_box = self.kf.box()
        self.matched_now = False

    def apply(self, det: Det, t: float, M: np.ndarray, alpha: float) -> None:
        if iou(self.pred_box, det.box) >= 0.5:
            d, p = np.array(det.box, float), np.array(self.pred_box, float)
            self.display_box = tuple((alpha * d + (1 - alpha) * p).tolist())  # type: ignore
        else:
            self.display_box = det.box    # snap: never lag behind a correction
        self.kf.update(det.box)
        self.last_box, self.last_t = det.box, t
        self.hits += 1
        self.missed = 0
        self.matched_now = True
        self.cls_votes[det.cls] = self.cls_votes.get(det.cls, 0) + 1
        self._record(det.box, t, M)

    def reset_motion(self, box: Box) -> None:
        self.kf = BoxKalman(box)
        self.pred_box = box

    def trim(self, t_min: float) -> None:
        k = min(bisect.bisect_left(self.ht, t_min), len(self.hist) - 2)
        if k > 0:
            del self.hist[:k]
            del self.ht[:k]

    def window(self, t0: float, t1: float):
        """Samples with t0 <= t <= t1 as arrays (T, boxes[n,4], G[n,2])."""
        rows = self.hist[bisect.bisect_left(self.ht, t0):bisect.bisect_right(self.ht, t1)]
        if not rows:
            return np.zeros(0), np.zeros((0, 4)), np.zeros((0, 2))
        T = np.array([r[0] for r in rows], float)
        B = np.array([r[1] for r in rows], float)
        G = np.array([(r[2], r[3]) for r in rows], float)
        return T, B, G

    def sample_near(self, t: float, tol: float):
        i = bisect.bisect_left(self.ht, t)
        best, bd = None, tol
        for j in (i - 1, i):
            if 0 <= j < len(self.ht):
                d = abs(self.ht[j] - t)
                if d <= bd:
                    best, bd = self.hist[j], d
        return best

    def between(self, t0: float, t1: float):
        return self.hist[bisect.bisect_left(self.ht, t0):bisect.bisect_right(self.ht, t1)]


class Tracker:
    """ByteTrack-style: Kalman prediction, gated cost, Hungarian matching, high/low
    confidence stages, tentative tracks, shape-change recovery, bounded memory."""

    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg
        self.active: List[Track] = []
        self.finished: List[Track] = []
        self.next_id = 1

    def _pair_cost(self, t: Track, d: Det) -> Optional[float]:
        c = self.cfg
        pen = class_penalty(t.cls, d.cls)
        if pen is None:
            return None
        p, db = t.pred_box, d.box
        span = 4.0 * (max(p[2] - p[0], p[3] - p[1]) + max(db[2] - db[0], db[3] - db[1]))
        if abs((p[0] + p[2]) - (db[0] + db[2])) > span or abs((p[1] + p[3]) - (db[1] + db[3])) > span:
            return None                     # far apart: skip the full cost
        gap = t.missed
        lim_area = min(c.max_area_ratio + 0.10 * gap, 2.5)
        lim_aspect = min(c.max_aspect_ratio + 0.10 * gap, 2.2)
        lim_center = min(c.center_gate + 0.15 * gap, 1.3)
        lb, db = t.last_box, d.box
        ra = box_area(db) / max(box_area(lb), 1.0)
        if abs(math.log(max(ra, 1e-6))) > math.log(lim_area):
            return None
        ar_l = (lb[2] - lb[0]) / max(lb[3] - lb[1], 1.0)
        ar_d = (db[2] - db[0]) / max(db[3] - db[1], 1.0)
        if abs(math.log(max(ar_d, 1e-6) / max(ar_l, 1e-6))) > math.log(lim_aspect):
            return None
        p = t.pred_box
        ov = iou(p, db)
        cp, cd = to_cxcywh(p), to_cxcywh(db)
        dn = math.hypot(cp[0] - cd[0], cp[1] - cd[1]) / box_scale(p)   # the TRACK's own size
        if (ov < 0.10 and dn > lim_center) or dn > 2.0 * lim_center:
            return None
        return (0.55 * (1 - ov) + 0.35 * min(dn / lim_center, 1.0)
                + 0.10 * abs(math.log(max(ra, 1e-6))) / math.log(lim_area) + pen)

    def _recover_cost(self, t: Track, d: Det) -> Optional[float]:
        """Keep the SAME id on a vehicle whose box changed shape at impact; only allowed
        when the detection sits on the vehicle's own last / predicted position."""
        c = self.cfg
        pen = class_penalty(t.cls, d.cls)
        if pen is None:
            return None
        db, lb = d.box, t.last_box
        ov = max(iou(t.pred_box, db), iou(lb, db))
        if ov < c.recover_iou:
            return None
        lim = math.log(c.recover_max_ratio)
        if abs(math.log(max(box_area(db) / max(box_area(lb), 1.0), 1e-6))) > lim:
            return None
        ar_l = (lb[2] - lb[0]) / max(lb[3] - lb[1], 1.0)
        ar_d = (db[2] - db[0]) / max(db[3] - db[1], 1.0)
        if abs(math.log(max(ar_d, 1e-6) / max(ar_l, 1e-6))) > lim:
            return None
        cd = to_cxcywh(db)
        dn = min(math.hypot(q[0] - cd[0], q[1] - cd[1])
                 for q in (to_cxcywh(t.pred_box), to_cxcywh(lb))) / box_scale(lb)
        return None if dn > 0.5 else (1 - ov) + pen

    @staticmethod
    def _associate(tracks, dets, cost_fn):
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        C = np.full((len(tracks), len(dets)), INVALID)
        for i, t in enumerate(tracks):
            for j, d in enumerate(dets):
                v = cost_fn(t, d)
                if v is not None:
                    C[i, j] = v
        if _lsa is not None:
            rows, cols = _lsa(C)
            pairs = [(int(r), int(c)) for r, c in zip(rows, cols) if C[r, c] < INVALID]
        else:
            pairs, ut, ud = [], set(), set()
            for flat in np.argsort(C, axis=None):
                r, c = divmod(int(flat), C.shape[1])
                if C[r, c] >= INVALID:
                    break
                if r not in ut and c not in ud:
                    ut.add(r)
                    ud.add(c)
                    pairs.append((r, c))
        mt, md = {r for r, _ in pairs}, {c for _, c in pairs}
        return (pairs, [i for i in range(len(tracks)) if i not in mt],
                [j for j in range(len(dets)) if j not in md])

    def update(self, dets: List[Det], t: float, M: np.ndarray):
        """Returns (newly confirmed tracks, tracks that ended in this step)."""
        c = self.cfg
        for tr in self.active:
            tr.predict()
        confirmed = [tr for tr in self.active if tr.confirmed]
        tentative = [tr for tr in self.active if not tr.confirmed]
        high = [d for d in dets if d.conf >= c.track_conf]
        low = [d for d in dets if d.conf < c.track_conf]

        pairs, un_t, un_high = self._associate(confirmed, high, self._pair_cost)
        for i, j in pairs:
            confirmed[i].apply(high[j], t, M, c.smooth_alpha)
        rest = [confirmed[i] for i in un_t]
        pairs2, un_rest, un_low = self._associate(rest, low, self._pair_cost)
        for i, j in pairs2:
            rest[i].apply(low[j], t, M, c.smooth_alpha)
        rest2 = [rest[i] for i in un_rest]
        pool = [(True, j) for j in un_high] + [(False, k) for k in un_low]
        pool_dets = [high[j] if is_high else low[j] for is_high, j in pool]
        pairs_r, un_r, _ = self._associate(rest2, pool_dets, self._recover_cost)
        used_high: Set[int] = set()
        for i, k in pairs_r:
            tr, d = rest2[i], pool_dets[k]
            LOG.debug("t=%.2f vehicle #%d re-attached after shape change", t, tr.id)
            tr.reset_motion(d.box)
            tr.apply(d, t, M, c.smooth_alpha)
            if pool[k][0]:
                used_high.add(pool[k][1])
        for i in un_r:
            rest2[i].missed += 1
        left = [high[j] for j in un_high if j not in used_high]
        pairs3, un_tent, un_left = self._associate(tentative, left, self._pair_cost)
        for i, j in pairs3:
            tentative[i].apply(left[j], t, M, c.smooth_alpha)
        for i in un_tent:
            tentative[i].missed += 1

        for j in un_left:                                    # new tentative tracks
            d = left[j]
            if any(iou(tr.display_box if tr.matched_now else tr.pred_box, d.box) >= c.spawn_block_iou
                   for tr in self.active):
                continue                                     # never spawn on top of a vehicle
            self.active.append(Track(d, t, M))

        new_conf: List[Track] = []
        ended: List[Track] = []
        still: List[Track] = []
        for tr in self.active:
            if not tr.confirmed:
                if tr.missed > 0:
                    continue                                 # tentative: one miss and it is gone
                if tr.hits >= c.min_hits:
                    tr.id = self.next_id
                    self.next_id += 1
                    new_conf.append(tr)
                still.append(tr)
            elif t - tr.last_t > c.max_lost_s:
                tr.end_t = t
                ended.append(tr)
                self.finished.append(tr)
            else:
                still.append(tr)
        self.active = still
        self.finished = [tr for tr in self.finished if t - tr.last_t <= c.retain_s]
        for tr in self.active + self.finished:
            tr.trim(t - c.history_s)
        return new_conf, ended

    def confirmed_tracks(self) -> List[Track]:
        return [tr for tr in self.active if tr.confirmed] + self.finished

    def find(self, tid: int) -> Optional[Track]:
        for tr in self.active + self.finished:
            if tr.id == tid:
                return tr
        return None


# --------------------------------------------------------------------------
# Camera (ego) motion: sparse optical flow on the background, vehicles masked out
# --------------------------------------------------------------------------
class EgoMotion:
    def __init__(self, W: int, H: int):
        self.k = min(1.0, 320.0 / max(W, 1))
        self.size = (max(16, int(W * self.k)), max(16, int(H * self.k)))
        self.W = W
        self.prev: Optional[np.ndarray] = None
        self.prev_mask: Optional[np.ndarray] = None
        self.M = np.eye(3)            # current frame -> reference coordinates

    def step(self, frame: np.ndarray, boxes: Sequence[Box]) -> Tuple[Optional[float], float]:
        """Returns (quality or None when unknown, camera shift as a fraction of the width)."""
        gray = cv2.cvtColor(cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        mask = np.full(gray.shape, 255, np.uint8)
        for b in boxes:
            x1, y1, x2, y2 = [int(v * self.k) for v in b]
            mask[max(0, y1 - 3):y2 + 4, max(0, x1 - 3):x2 + 4] = 0
        quality: Optional[float] = None
        shift = 0.0
        if self.prev is not None:
            A = np.eye(3)
            pts = cv2.goodFeaturesToTrack(self.prev, 150, 0.01, 7, mask=self.prev_mask)
            if pts is not None and len(pts) >= 12:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, pts, None)
                ok = st.reshape(-1) == 1
                if ok.sum() >= 12:
                    A2, inl = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC,
                                                          ransacReprojThreshold=2.0)
                    if A2 is not None and inl is not None:
                        quality = float(inl.mean())
                        tx, ty = A2[0, 2] / self.k, A2[1, 2] / self.k
                        rot_scale = abs(A2[0, 0] - 1) + abs(A2[0, 1])
                        if math.hypot(tx, ty) > 0.5 or rot_scale > 0.002:   # ignore sub-pixel noise
                            A[:2, :2] = A2[:, :2]
                            A[0, 2], A[1, 2] = tx, ty
                            shift = math.hypot(tx, ty) / self.W
                    else:
                        quality = 0.0
            if abs(np.linalg.det(A)) > 1e-6:
                self.M = self.M @ np.linalg.inv(A)
        self.prev, self.prev_mask = gray, mask
        return quality, shift


# --------------------------------------------------------------------------
# Scene buffer: small greyscale frames for the debris / dust / smoke cue
# --------------------------------------------------------------------------
class SceneBuffer:
    def __init__(self, W: int, H: int, keep_s: float = 3.0):
        self.k = min(1.0, 240.0 / max(W, 1))
        self.size = (max(16, int(W * self.k)), max(16, int(H * self.k)))
        self.keep_s = keep_s
        self.frames: Deque[Tuple[float, np.ndarray, List[Box]]] = deque()

    def push(self, frame: np.ndarray, t: float, boxes: List[Box]) -> None:
        if self.frames and t - self.frames[-1][0] < 0.09:
            return
        g = cv2.cvtColor(cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        self.frames.append((t, g.astype(np.float32), list(boxes)))
        while self.frames and t - self.frames[0][0] > self.keep_s:
            self.frames.popleft()

    def change_fraction(self, zone: Box, tc: float) -> Optional[float]:
        base_rows = [(g, b) for (t, g, b) in self.frames if tc - 1.2 <= t <= tc - 0.3]
        base = [g for g, _ in base_rows]
        post = [(abs(t - (tc + 0.5)), g, b) for (t, g, b) in self.frames if tc + 0.3 <= t <= tc + 0.8]
        if len(base) < 3 or not post:
            return None
        _, g1, boxes = min(post, key=lambda x: x[0])
        g0 = np.median(np.stack(base), axis=0)
        g1 = g1 - (float(np.median(g1)) - float(np.median(g0)))       # cancel exposure change
        k = self.k
        h, w = g0.shape
        x1, y1 = max(0, int(zone[0] * k)), max(0, int(zone[1] * k))
        x2, y2 = min(w, int(zone[2] * k) + 1), min(h, int(zone[3] * k) + 1)
        if x2 - x1 < 3 or y2 - y1 < 3:
            return None
        m = np.ones((h, w), bool)
        all_boxes = list(boxes) + [b for _, bs in base_rows for b in bs]
        for b in all_boxes:                       # where any vehicle is or was is not debris
            m[max(0, int(b[1] * k)):int(b[3] * k) + 1, max(0, int(b[0] * k)):int(b[2] * k) + 1] = False
        region = m[y1:y2, x1:x2]
        if region.sum() < 20:
            return None
        diff = np.abs(g1[y1:y2, x1:x2] - g0[y1:y2, x1:x2]) > 25.0
        return float((diff & region).sum() / region.sum())


# --------------------------------------------------------------------------
# Evidence
# --------------------------------------------------------------------------
@dataclass
class Cue:
    name: str
    family: str
    t: float
    detail: Dict[str, float] = field(default_factory=dict)


def _fit(T: np.ndarray, X: np.ndarray, tref: float):
    A = np.vstack([T - tref, np.ones_like(T)]).T
    sol, *_ = np.linalg.lstsq(A, X, rcond=None)
    return sol[0], sol[1]                       # velocity (2,), position at tref (2,)


def _motion(tr: Track, t0: float, t1: float, tref: float):
    T, B, G = tr.window(t0, t1)
    if len(T) < 3 or T[-1] - T[0] < 0.15:
        return None
    v, p = _fit(T, G, tref)
    s = float(np.median(np.sqrt(np.maximum((B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]), 1.0))))
    aspect = float(np.median((B[:, 2] - B[:, 0]) / np.maximum(B[:, 3] - B[:, 1], 1.0)))
    return dict(v=v, p=p, s=s, speed=float(np.linalg.norm(v)) / s, aspect=aspect, boxes=B)


def track_cues(tr: Track, tc: float, cfg: EngineConfig, W: int, H: int) -> List[Cue]:
    """Own (single road user) evidence around time tc."""
    cues: List[Cue] = []
    bef = _motion(tr, tc - cfg.pre_s, tc - 0.05, tc)
    aft = _motion(tr, tc + 0.1, tc + cfg.post_s, tc)
    if bef is None or aft is None:
        return cues
    sb, sa = bef["speed"], aft["speed"]
    if tr.cls != "person":
        if sb >= cfg.min_moving and sa <= cfg.stop_drop * sb:
            cues.append(Cue("abrupt_stop", "dynamics", tc, dict(before=round(sb, 2), after=round(sa, 2))))
        if sb >= cfg.min_moving and sa >= 0.6 * cfg.min_moving:
            vb, va = bef["v"], aft["v"]
            cosang = float(np.dot(vb, va) / max(np.linalg.norm(vb) * np.linalg.norm(va), 1e-9))
            ang = math.degrees(math.acos(min(1.0, max(-1.0, cosang))))
            if ang >= cfg.heading_deg:
                cues.append(Cue("heading_change", "dynamics", tc, dict(degrees=round(ang, 1))))
        if sb >= cfg.min_moving:
            dt = 0.6
            pred = bef["p"] + bef["v"] * dt
            act = aft["p"] + aft["v"] * dt
            u = bef["v"] / max(np.linalg.norm(bef["v"]), 1e-9)
            d = act - pred
            lateral = abs(u[0] * d[1] - u[1] * d[0]) / bef["s"]
            if lateral >= cfg.deflection:
                cues.append(Cue("trajectory_deflection", "dynamics", tc, dict(sizes=round(lateral, 2))))
    clipped = any(near_border(b, W, H) for b in np.vstack([bef["boxes"], aft["boxes"]]))
    if not clipped:
        ab, aa = bef["aspect"], aft["aspect"]
        if tr.cls == "person":
            if ab <= 1 / 1.5 and aa >= 1.0:                   # upright (tall) -> lying (wide)
                cues.append(Cue("person_fall", "vru", tc, dict(aspect_before=round(ab, 2),
                                                                aspect_after=round(aa, 2))))
        elif abs(math.log(max(aa, 1e-6) / max(ab, 1e-6))) >= math.log(cfg.shape_ratio):
            cues.append(Cue("shape_change", "shape", tc, dict(aspect_before=round(ab, 2),
                                                               aspect_after=round(aa, 2))))
    return cues


def best_track_cues(tr: Track, t_lo: float, t_hi: float, cfg: EngineConfig,
                    W: int, H: int) -> Tuple[float, List[Cue]]:
    """Own evidence at the moment within [t_lo, t_hi] where it is strongest.  Box contact
    often starts before the physical impact (perspective, partial occlusion), so the
    anomaly is searched for over a short window instead of at the first touching frame."""
    best_t, best = t_lo, []
    t = t_lo
    while t <= t_hi + 1e-9:
        c = track_cues(tr, t, cfg, W, H)
        if len(c) > len(best):
            best_t, best = t, c
        t += 0.1
    return best_t, best


def loss_cue(tr: Track, tc: float, others: Sequence[Track], W: int, H: int) -> Optional[Cue]:
    """Track vanished mid-frame near the event and was not covered by / handed to another track."""
    if tr.end_t is None or not (tc - 0.3 <= tr.last_t <= tc + 0.8):
        return None
    lb = tr.last_box
    if near_border(lb, W, H):
        return None
    for o in others:
        if o is tr:
            continue
        for (t, b, _, _) in o.between(tr.last_t - 0.1, tr.last_t + 0.6):
            if box_inter(lb, b) / max(min(box_area(lb), box_area(b)), 1.0) >= 0.5:
                return None
    return Cue("lost_in_impact", "loss", tr.last_t)


def touching(a: Sequence[float], b: Sequence[float], cfg: EngineConfig,
             depth_limit: Optional[float] = None) -> bool:
    gx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    gy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    gap = math.hypot(gx, gy) / min(box_scale(a), box_scale(b))
    depth = abs(a[3] - b[3]) / max(a[3] - a[1], b[3] - b[1], 1.0)
    lim = cfg.contact_depth if depth_limit is None else depth_limit
    return gap <= cfg.contact_gap and depth <= lim


def contact_cue(a: Track, b: Track, t0: float, t1: float, cfg: EngineConfig,
                loose: bool = False) -> Optional[Cue]:
    """Contact that was preceded by the two closing in.
    strict (default): boxes touch at the same depth on the road for >= contact_min_s.
    loose: depth is not checked and a single touching sample is enough.  Side impacts
    seen at an angle put the two ground lines far apart, and head-on / glancing impacts
    rebound within a frame or two, so the strict test misses them.  A loose contact is
    only accepted later if BOTH road users show their own post-impact anomaly."""
    run_start, last_t = None, None
    first = None
    depth_limit = 1e9 if loose else None
    for (t, ba, _, _) in a.between(t0, t1):
        s = b.sample_near(t, 0.12)
        if s is not None and touching(ba, s[1], cfg, depth_limit):
            if run_start is None:
                run_start = t
            last_t = t
            if loose or last_t - run_start >= cfg.contact_min_s:
                first = run_start
                break
        else:
            run_start = None
    if first is None:
        return None
    pa0, pb0 = a.sample_near(first - 0.5, 0.2), b.sample_near(first - 0.5, 0.2)
    pa1, pb1 = a.sample_near(first, 0.15), b.sample_near(first, 0.15)
    if None in (pa0, pb0, pa1, pb1):
        return None
    d0 = math.hypot(pa0[2] - pb0[2], pa0[3] - pb0[3])
    d1 = math.hypot(pa1[2] - pb1[2], pa1[3] - pb1[3])
    dt = max(pa1[0] - pa0[0], 0.1)
    s = (box_scale(pa1[1]) + box_scale(pb1[1])) / 2
    closing = (d0 - d1) / dt / s
    if closing < cfg.min_closing:
        return None
    return Cue("loose_contact" if loose else "contact", "interaction", first,
               dict(partner=b.id, closing=round(closing, 2)))


# --------------------------------------------------------------------------
# Events
# --------------------------------------------------------------------------
@dataclass
class Event:
    eid: int
    status: str
    score: float
    t_impact: float
    t_detect: float
    families: List[str]
    participants: Dict[int, dict]
    affected: List[int]
    zone: Box
    notes: List[str] = field(default_factory=list)
    alerted: bool = False

    def to_dict(self) -> dict:
        return dict(id=self.eid, status=self.status, score=round(self.score, 2),
                    impact_s=round(self.t_impact, 2), detected_s=round(self.t_detect, 2),
                    families=sorted(self.families),
                    participants={str(k): v for k, v in sorted(self.participants.items())},
                    affected_not_participants=sorted(self.affected),
                    zone_px=[int(round(v)) for v in self.zone], notes=self.notes)


def _is_participant(cues: List[Cue]) -> bool:
    fams = [c.family for c in cues]
    n_dyn = fams.count("dynamics")
    own = [c for c in cues if c.family != "interaction"]
    if any(c.name == "contact" for c in cues):
        return True
    if any(c.name == "loose_contact" for c in cues) and own:
        return True
    return ("shape" in fams or "vru" in fams or n_dyn >= 2
            or ("loss" in fams and len(cues) >= 2))


class Engine:
    """All per-video state lives here.  Create a NEW Engine for every video."""

    def __init__(self, W: int, H: int, cfg: EngineConfig):
        self.W, self.H, self.cfg = W, H, cfg
        self.tracker = Tracker(cfg)
        self.ego = EgoMotion(W, H)
        self.scene = SceneBuffer(W, H)
        self.ego_log: Deque[Tuple[float, Optional[float], float]] = deque()
        self.pending: List[Tuple[float, frozenset]] = []
        self.recent_cands: Dict[frozenset, float] = {}
        self.events: List[Event] = []
        self.next_eid = 1
        self.alias: Dict[int, int] = {}
        self.last_check = -1e9
        self.popup_until = -1e9
        self.popup_event: Optional[Event] = None
        self.now = 0.0
        self.prev_t: Optional[float] = None
        self.first_detection_t: Optional[float] = None
        self.alerts = 0

    # ---------------------------------------------------------------- input
    def process(self, frame: np.ndarray, raw_dets: Sequence[Det], t: float) -> None:
        if self.prev_t is not None and t <= self.prev_t:
            t = self.prev_t + 1e-3                    # timestamps must increase
        dets = clean_detections(raw_dets, self.W, self.H, self.cfg)
        if dets and self.first_detection_t is None:
            self.first_detection_t = t
        q, shift = self.ego.step(frame, [d.box for d in dets])
        dt = (t - self.prev_t) if self.prev_t is not None else 1.0
        self.ego_log.append((t, q, shift / max(dt, 1e-3)))
        while self.ego_log and t - self.ego_log[0][0] > 6.0:
            self.ego_log.popleft()
        new_conf, ended = self.tracker.update(dets, t, self.ego.M)
        self.scene.push(frame, t, [d.box for d in dets])
        for tr in new_conf:
            self._reacquire(tr, t)
        for tr in ended:
            self._candidate(tr.last_t, frozenset([tr.id]), t)
        self.now, self.prev_t = t, t
        if t - self.last_check >= self.cfg.check_interval_s:
            self.last_check = t
            self._scan(t)
        self._evaluate_ready(t, final=False)

    def finish(self) -> None:
        self._evaluate_ready(self.now, final=True)

    # ---------------------------------------------------------- candidates
    def _candidate(self, tc: float, seeds: frozenset, now: float) -> None:
        last = self.recent_cands.get(seeds)
        if last is not None and abs(tc - last) < 0.3:
            return
        for e in self.events[-20:]:
            if (e.status == "CONFIRMED" and abs(tc - e.t_impact) <= self.cfg.merge_s
                    and seeds <= set(e.participants)):
                return                      # already fully explained
        self.recent_cands[seeds] = tc
        self.pending.append((tc, seeds))
        if len(self.recent_cands) > 500:
            self.recent_cands = {k: v for k, v in self.recent_cands.items() if now - v < 5.0}

    def _scan(self, now: float) -> None:
        cfg = self.cfg
        live = [tr for tr in self.tracker.active if tr.confirmed and tr.matched_now]
        for i, a in enumerate(live):
            for b in live[i + 1:]:
                if touching(a.last_box, b.last_box, cfg):
                    self._candidate(now, frozenset([a.id, b.id]), now)
        self._scan_n = getattr(self, "_scan_n", 0) + 1
        if self._scan_n % 2:
            return                          # own-motion screen every 2nd check (0.2 s)
        tc = now - cfg.post_s
        for tr in self.tracker.confirmed_tracks():
            if tr.last_t >= tc - cfg.pre_s and track_cues(tr, tc, cfg, self.W, self.H):
                self._candidate(tc, frozenset([tr.id]), now)

    def _evaluate_ready(self, now: float, final: bool) -> None:
        keep = []
        for tc, seeds in self.pending:
            if final or now >= tc + self.cfg.post_s + 0.15:
                ev = self._evaluate(tc, seeds, now)
                if ev is not None:
                    self._merge(ev, now)
            else:
                keep.append((tc, seeds))
        self.pending = keep[-200:]

    # ----------------------------------------------------------- evaluation
    def _box_at(self, tr: Track, t: float) -> Optional[Box]:
        s = tr.sample_near(t, 0.4)
        if s is not None:
            return s[1]
        if tr.end_t is not None and 0 <= t - tr.last_t <= 0.8:
            return tr.last_box
        return None

    def _camera_unreliable(self, t0: float, t1: float) -> bool:
        for t, q, rate in self.ego_log:
            if t0 <= t <= t1 and (rate > self.cfg.max_ego_rate or (q is not None and q < 0.25)):
                return True
        return False

    def _evaluate(self, tc: float, seeds: frozenset, now: float) -> Optional[Event]:
        cfg = self.cfg
        tracks = self.tracker.confirmed_tracks()
        seed_boxes = []
        for tr in tracks:
            if tr.id in seeds:
                b = self._box_at(tr, tc)
                if b is not None and box_valid(b):
                    seed_boxes.append(b)
        if not seed_boxes:
            return None
        radius = cfg.neighbor_radius * max(box_scale(b) for b in seed_boxes)
        centers = [box_center(b) for b in seed_boxes]
        near: List[Track] = []
        for tr in tracks:
            b = self._box_at(tr, tc)
            if b is None:
                continue
            c = box_center(b)
            if min(math.hypot(c[0] - x, c[1] - y) for x, y in centers) <= radius + box_scale(b) / 2:
                near.append(tr)

        cues: Dict[int, List[Cue]] = {tr.id: [] for tr in near}
        contact_t: Dict[int, float] = {}
        for i, a in enumerate(near):
            for b in near[i + 1:]:
                if a.cls == "person" and b.cls == "person":
                    continue
                c = contact_cue(a, b, tc - cfg.pre_s - 0.3, tc + cfg.post_s, cfg)
                if c is None:
                    c = contact_cue(a, b, tc - cfg.pre_s - 0.3, tc + cfg.post_s, cfg, loose=True)
                if c is not None:
                    cues[a.id].append(c)
                    cues[b.id].append(Cue(c.name, "interaction", c.t,
                                          dict(partner=a.id, closing=c.detail["closing"])))
                    for tid in (a.id, b.id):
                        contact_t[tid] = min(contact_t.get(tid, c.t), c.t)
        for tr in near:
            if tr.id in contact_t:
                t_own, own = best_track_cues(tr, contact_t[tr.id] - 0.2, contact_t[tr.id] + 0.8,
                                             cfg, self.W, self.H)
            else:
                t_own, own = tc, track_cues(tr, tc, cfg, self.W, self.H)
            cues[tr.id].extend(own)
            lc = loss_cue(tr, t_own, tracks, self.W, self.H)
            if lc is not None:
                cues[tr.id].append(lc)

        parts = {tid: cs for tid, cs in cues.items() if cs and _is_participant(cs)}
        affected = sorted(tid for tid, cs in cues.items() if cs and tid not in parts)
        if not parts:
            return None
        byid = {tr.id: tr for tr in near}
        boxes = [self._box_at(byid[tid], tc) for tid in parts]
        boxes = [b for b in boxes if b is not None]
        zone = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                max(b[2] for b in boxes), max(b[3] for b in boxes))

        # ---- score (per family caps keep one noisy cue from dominating)
        fams: Set[str] = set()
        pairs = {frozenset([tid, c.detail["partner"]]) for tid, cs in parts.items()
                 for c in cs if c.name == "contact"}
        loose = {frozenset([tid, c.detail["partner"]]) for tid, cs in parts.items()
                 for c in cs if c.name == "loose_contact" and c.detail["partner"] in parts}
        if pairs:
            s_inter = min(3.0, 2.0 + 0.5 * (len(pairs) - 1 + len(loose)))
        else:
            s_inter = 1.5 if loose else 0.0             # weaker: depth not confirmed
        s_dyn = s_shape = s_vru = s_loss = 0.0
        for cs in parts.values():
            names = [c.family for c in cs
                     if not (c.name == "loose_contact" and c.detail["partner"] not in parts)]
            nd = names.count("dynamics")
            s_dyn += min(1.5, 1.0 + 0.5 * (nd - 1)) if nd else 0.0
            s_shape += 1.5 if "shape" in names else 0.0
            s_vru += 1.5 if "vru" in names else 0.0
            s_loss += 0.5 if "loss" in names else 0.0
            fams.update(names)
        score = s_inter + min(s_dyn, 2.0) + min(s_shape, 1.5) + min(s_vru, 1.5) + min(s_loss, 1.0)
        notes: List[str] = []
        if self._camera_unreliable(tc - 1.0, tc + cfg.post_s):
            frac = None
            notes.append("camera moving fast or motion estimate unreliable")
        else:
            w, h = zone[2] - zone[0], zone[3] - zone[1]
            frac = self.scene.change_fraction((zone[0] - 0.5 * w, zone[1] - 0.5 * h,
                                               zone[2] + 0.5 * w, zone[3] + 0.5 * h), tc)
        if frac is not None and frac >= cfg.scene_change:
            score += 0.5
            fams.add("scene")
            notes.append("local scene change %.0f%% (debris/dust/smoke/flash)" % (100 * frac))

        if score >= cfg.confirm_score and len(fams) >= 2:
            status = "CONFIRMED"
        elif score >= cfg.uncertain_score:
            status = "UNCERTAIN"
        else:
            return None
        if status == "CONFIRMED" and notes and notes[0].startswith("camera"):
            status = "UNCERTAIN"
            notes.append("downgraded: evidence measured during unreliable camera motion")
        if status == "UNCERTAIN" and len(fams) < 2:
            notes.append("only one evidence family (%s)" % ", ".join(sorted(fams)))
        t_imp = min(c.t for cs in parts.values() for c in cs)
        participants = {}
        for tid, cs in parts.items():
            tr = byid[tid]
            b = self._box_at(tr, min(c.t for c in cs)) or tr.last_box
            participants[tid] = dict(cls=tr.cls, box_at_impact_px=[int(round(v)) for v in b],
                                     cues=[dict(name=c.name, t=round(c.t, 2), **c.detail) for c in cs])
        return Event(0, status, score, t_imp, now, sorted(fams), participants, affected, zone, notes)

    def _merge(self, ev: Event, now: float) -> None:
        ids = set(ev.participants) | {self.alias.get(i, i) for i in ev.participants}
        for e in self.events:
            if abs(e.t_impact - ev.t_impact) > self.cfg.merge_s:
                continue
            eids = set(e.participants) | {self.alias.get(i, i) for i in e.participants}
            if ids & eids or box_inter(e.zone, ev.zone) > 0:
                upgraded = STATUS_RANK[ev.status] > STATUS_RANK[e.status]
                for tid, p in ev.participants.items():
                    if tid not in e.participants or not e.participants[tid].get("cues"):
                        e.participants[tid] = p
                e.affected = sorted((set(e.affected) | set(ev.affected)) - set(e.participants))
                e.families = sorted(set(e.families) | set(ev.families))
                e.zone = (min(e.zone[0], ev.zone[0]), min(e.zone[1], ev.zone[1]),
                          max(e.zone[2], ev.zone[2]), max(e.zone[3], ev.zone[3]))
                e.notes = list(dict.fromkeys(e.notes + ev.notes))
                if ev.score > e.score:
                    e.score = ev.score
                if upgraded:
                    e.status = ev.status
                    e.t_detect = now
                    LOG.info("Event %d upgraded to %s (score %.1f)", e.eid, e.status, e.score)
                self._maybe_alert(e, now)
                return
        ev.eid = self.next_eid
        self.next_eid += 1
        self.events.append(ev)
        if len(self.events) > 500:
            self.events = self.events[-500:]
        LOG.info("Event %d %s at t=%.2fs score=%.1f families=%s participants=%s%s",
                 ev.eid, ev.status, ev.t_impact, ev.score, ",".join(ev.families),
                 ", ".join("#%d %s" % (k, v["cls"]) for k, v in sorted(ev.participants.items())),
                 (" | " + "; ".join(ev.notes)) if ev.notes else "")
        for tid, p in sorted(ev.participants.items()):
            LOG.debug("   #%d evidence: %s", tid, p["cues"])
        self._maybe_alert(ev, now)

    def _maybe_alert(self, e: Event, now: float) -> None:
        if e.alerted or e.status != "CONFIRMED":
            return
        e.alerted = True
        self.alerts += 1
        self.popup_until = now + self.cfg.popup_s
        self.popup_event = e
        LOG.warning("*** INCIDENT DETECTED *** event %d, participants: %s", e.eid,
                    ", ".join("#%d" % k for k in sorted(e.participants)))

    def _reacquire(self, tr: Track, now: float) -> None:
        """A participant that lost its id at impact and came back under a new id stays red."""
        for e in reversed(self.events):
            if now - e.t_impact > 10.0:
                break
            for pid in list(e.participants):
                old = self.tracker.find(pid)
                if old is None or old.end_t is None or now - old.last_t > self.cfg.reacquire_s:
                    continue
                if FAMILY.get(old.cls) != FAMILY.get(tr.cls):
                    continue
                c0, c1 = box_center(old.last_box), box_center(tr.last_box)
                if (iou(old.last_box, tr.last_box) >= 0.3
                        or math.hypot(c0[0] - c1[0], c0[1] - c1[1]) <= 0.6 * box_scale(old.last_box)):
                    root = self.alias.get(pid, pid)
                    self.alias[tr.id] = root
                    e.participants[tr.id] = dict(cls=tr.cls, cues=[], reacquired_from=root)
                    LOG.info("Vehicle #%d is participant #%d re-detected (event %d)", tr.id, root, e.eid)
                    return

    # ------------------------------------------------------------- queries
    def participant_status(self) -> Dict[int, str]:
        out: Dict[int, str] = {}
        for e in self.events:
            for tid in e.participants:
                if STATUS_RANK[e.status] > STATUS_RANK.get(out.get(tid, ""), 0):
                    out[tid] = e.status
        return out


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def put_text(img, text, org, scale, color, thick=1):
    x, y = org
    # outline with the SAME thickness: some OpenCV builds change glyph advance with thickness
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, 2), (2, 0)):
        cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, thick, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def dashed_rect(img, p1, p2, color, thick=2, dash=8):
    (x1, y1), (x2, y2) = p1, p2
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, thick)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, thick)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, thick)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, thick)


def render(img: np.ndarray, eng: Engine, now: float, proc_fps: float, label: str) -> None:
    H, W = img.shape[:2]
    s = W / 640.0
    status = eng.participant_status()
    max_area = eng.cfg.max_box_frac * W * H
    for tr in eng.tracker.confirmed_tracks():
        st = status.get(tr.id)
        col = RED if st == "CONFIRMED" else ORANGE if st == "UNCERTAIN" else (CYAN if tr.cls == "person" else GREEN)
        age = now - tr.last_t
        name = "%s #%d" % (tr.cls.upper(), tr.id)
        if tr.id in eng.alias:
            name += " (was #%d)" % eng.alias[tr.id]
        if st:
            name = ("ACCIDENT " if st == "CONFIRMED" else "POSSIBLE ") + name
        if tr.matched_now and tr.end_t is None:
            b, dashed = tr.display_box, False
        elif tr.end_t is None and age <= 0.3:
            # missed: participants stay on their last MEASURED box (no extrapolated drift
            # onto a neighbour); normal vehicles use the short prediction
            b, dashed = (tr.last_box if st else tr.pred_box), True
        elif st and age <= eng.cfg.ghost_s:
            b, dashed = tr.last_box, True
            name += " (lost)"
        else:
            continue
        if not box_valid(b) or box_area(b) > max_area:
            continue
        x1, y1, x2, y2 = clip_box(b, W, H)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        if dashed:
            dashed_rect(img, (x1, y1), (x2, y2), col, 2)
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 3 if st else 2)
        put_text(img, name, (x1, max(int(14 * s), y1 - 6)), 0.40 * s, col, 1)
    n = sum(1 for tr in eng.tracker.active if tr.confirmed and tr.matched_now)
    put_text(img, "ROADWATCH AI | %s" % label, (8, int(18 * s)), 0.45 * s, GREEN, 1)
    put_text(img, "t %.1fs | processing %.1f FPS | tracked %d | alerts %d" % (now, proc_fps, n, eng.alerts),
             (8, int(36 * s)), 0.38 * s, WHITE, 1)
    if now < eng.popup_until and eng.popup_event is not None:
        e = eng.popup_event
        x1, y1 = int(W * 0.02), int(H * 0.58)
        x2, y2 = x1 + int(W * 0.46), y1 + int(H * 0.22)
        over = img.copy()
        cv2.rectangle(over, (x1, y1), (x2, y2), (0, 0, 200), -1)
        cv2.addWeighted(over, 0.88, img, 0.12, 0, img)
        cv2.rectangle(img, (x1, y1), (x2, y2), WHITE, 2)
        pw, ph = x2 - x1, y2 - y1
        who = ", ".join("#%d" % k for k in sorted(e.participants)) or "unknown"
        lines = [("INCIDENT DETECTED", 0.80, 2, 0.34),
                 ("Participants: " + who, 0.52, 1, 0.62),
                 ("Impact t = %.2f s | evidence: %s" % (e.t_impact, "+".join(e.families)), 0.42, 1, 0.86)]
        for text, sc, th, yp in lines:
            sc = sc * W / 640.0
            tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, sc, th)[0][0]
            if tw > pw * 0.9:
                sc *= pw * 0.9 / tw
            put_text(img, text, (x1 + int(pw * 0.05), y1 + int(ph * yp)), sc, WHITE, th)


# --------------------------------------------------------------------------
# Video files
# --------------------------------------------------------------------------
def list_videos(folder: str, recursive: bool) -> List[str]:
    out = []
    for root, dirs, files in os.walk(folder):
        for f in sorted(files):
            if os.path.splitext(f)[1].lower() in VIDEO_EXTS:
                out.append(os.path.join(root, f))
        if not recursive:
            break
    return sorted(out)


def _unique_stem(path: str, used: Set[str]) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    cand, k = stem, 2
    while cand in used:
        cand, k = "%s_%d" % (stem, k), k + 1
    used.add(cand)
    return cand


def process_video(path: str, detector, cfg: EngineConfig, out_dir: str, stem: str,
                  show: bool = False, save_video: bool = False) -> dict:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError("OpenCV cannot open this file (codec / path?)")
    writer = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        notes = []
        if not math.isfinite(fps) or fps < 1 or fps > 240:
            notes.append("container FPS %r invalid - assumed 30" % fps)
            fps = 30.0
        n_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise IOError("no readable frames")
        H, W = frame.shape[:2]
        stride = max(1, int(round(fps / max(cfg.analysis_fps, 1.0))))
        LOG.info("%s: %dx%d, %.2f FPS, %s frames, analysing every %d frame(s) (%.1f FPS)",
                 os.path.basename(path), W, H, fps, n_meta if n_meta > 0 else "?", stride, fps / stride)
        eng = Engine(W, H, cfg)
        if save_video:
            vp = os.path.join(out_dir, stem + "_annotated.mp4")
            writer = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (W, H))
            if not writer.isOpened():
                LOG.error("cannot write %s - annotated video skipped", vp)
                writer = None
        idx, analysed, wall0 = 0, 0, time.perf_counter()
        proc_fps, last_wall = 0.0, wall0
        stopped_by_user = False
        while True:
            if idx > 0:
                if idx % stride:
                    if not cap.grab():
                        break
                    idx += 1
                    continue
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if frame.shape[:2] != (H, W):
                    frame = cv2.resize(frame, (W, H))
            t = idx / fps
            eng.process(frame, detector(frame), t)
            analysed += 1
            w = time.perf_counter()
            proc_fps = 1.0 / max(w - last_wall, 1e-6) if analysed == 1 else 0.9 * proc_fps + 0.1 / max(w - last_wall, 1e-6)
            last_wall = w
            if show or writer is not None:
                render(frame, eng, t, proc_fps, os.path.basename(path))
                if writer is not None:
                    writer.write(frame)
                if show:
                    cv2.imshow(WINDOW, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        stopped_by_user = key == 27
                        notes.append("stopped early by user")
                        break
            idx += 1
        eng.finish()
        wall = time.perf_counter() - wall0
        duration = idx / fps
        report = dict(engine_version=ENGINE_VERSION, video=os.path.abspath(path), status="ok",
                      width=W, height=H, fps=round(fps, 3), frames_read=idx,
                      frames_in_metadata=n_meta, duration_s=round(duration, 2),
                      analysed_frames=analysed, stride=stride,
                      processing_s=round(wall, 2), processing_fps=round(analysed / max(wall, 1e-6), 2),
                      first_detection_s=None if eng.first_detection_t is None else round(eng.first_detection_t, 2),
                      confirmed=sum(e.status == "CONFIRMED" for e in eng.events),
                      uncertain=sum(e.status == "UNCERTAIN" for e in eng.events),
                      events=[e.to_dict() for e in eng.events], notes=notes,
                      user_abort=stopped_by_user)
        return report
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def run_files(paths: List[str], detector, cfg: EngineConfig, out_dir: str,
              show: bool, save_video: bool) -> List[dict]:
    os.makedirs(out_dir, exist_ok=True)
    used: Set[str] = set()
    rows = []
    for k, p in enumerate(paths, 1):
        stem = _unique_stem(p, used)
        LOG.info("[%d/%d] %s", k, len(paths), p)
        try:
            rep = process_video(p, detector, cfg, out_dir, stem, show, save_video)
        except (IOError, OSError, cv2.error) as exc:
            LOG.error("Skipping %s: %s", p, exc)
            rep = dict(engine_version=ENGINE_VERSION, video=os.path.abspath(p), status="error", error=str(exc))
        except Exception:
            # Unexpected programming error: record it with the full traceback so it is
            # visible, then continue with the next video instead of losing the batch.
            LOG.exception("Unexpected error while processing %s", p)
            rep = dict(engine_version=ENGINE_VERSION, video=os.path.abspath(p), status="error",
                       error="unexpected exception - see log")
        rp = os.path.join(out_dir, stem + "_report.json")
        with open(rp, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=2)
        rows.append(dict(report=rp, **{k: rep.get(k) for k in (
            "video", "status", "width", "height", "fps", "duration_s", "processing_fps",
            "first_detection_s", "confirmed", "uncertain")}))
        if rep.get("status") == "ok":
            LOG.info("  -> %d confirmed, %d uncertain | %.1f FPS | report %s",
                     rep["confirmed"], rep["uncertain"], rep["processing_fps"], rp)
        if rep.get("user_abort"):
            break
    if show:
        cv2.destroyAllWindows()
    sp = os.path.join(out_dir, "summary.csv")
    with open(sp, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["video"])
        wr.writeheader()
        wr.writerows(rows)
    LOG.info("Summary -> %s", sp)
    return rows


# --------------------------------------------------------------------------
# Webcam
# --------------------------------------------------------------------------
def open_camera(index: int, backend: str, width: int, height: int):
    table = {"dshow": [cv2.CAP_DSHOW], "msmf": [cv2.CAP_MSMF], "any": [cv2.CAP_ANY]}
    apis = table[backend] if backend != "auto" else (
        [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY])
    for api in apis:
        cap = cv2.VideoCapture(index, api)
        if not cap.isOpened():
            cap.release()
            continue
        if api == cv2.CAP_DSHOW:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(20):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                return cap, frame
            time.sleep(0.05)
        cap.release()
    return None, None


def run_webcam(detector, cfg: EngineConfig, args) -> int:
    cap, frame = open_camera(args.camera, args.backend, args.width, args.height)
    if cap is None:
        LOG.error("Could not open webcam %d. Try --camera 1 or --backend msmf.", args.camera)
        return 1
    H, W = frame.shape[:2]
    LOG.info("Webcam %d: %dx%d (camera reports %.0f FPS). Monitoring starts now - press Q to quit.",
             args.camera, W, H, cap.get(cv2.CAP_PROP_FPS) or 0)
    eng = Engine(W, H, cfg)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, min(W, 1280), min(H, 720))
    t0 = time.monotonic()
    failures, reconnects, frames = 0, 0, 0
    proc_fps, last = 0.0, time.monotonic()
    try:
        while True:
            if frame is None:
                ok, frame = cap.read()
                if not ok or frame is None:
                    failures += 1
                    frame = None
                    if failures > 30:
                        cap.release()
                        if reconnects >= 3:
                            LOG.error("Webcam lost and could not be reopened - stopping.")
                            break
                        reconnects += 1
                        LOG.warning("Webcam stopped delivering frames - reconnecting (%d/3)", reconnects)
                        time.sleep(1.0)
                        cap, frame = open_camera(args.camera, args.backend, args.width, args.height)
                        if cap is None:
                            LOG.error("Reconnect failed - stopping.")
                            break
                        failures = 0
                    if cv2.waitKey(10) & 0xFF in (ord("q"), ord("Q")):
                        break
                    continue
            failures = 0
            if frame.shape[:2] != (H, W):
                frame = cv2.resize(frame, (W, H))
            now = time.monotonic() - t0
            eng.process(frame, detector(frame), now)
            frames += 1
            w = time.monotonic()
            dt = max(w - last, 1e-6)
            proc_fps = 1 / dt if frames == 1 else 0.9 * proc_fps + 0.1 / dt
            last = w
            render(frame, eng, time.monotonic() - t0, proc_fps, "LIVE webcam %d" % args.camera)
            cv2.imshow(WINDOW, frame)
            frame = None
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    except KeyboardInterrupt:
        LOG.info("Interrupted.")
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    eng.finish()
    LOG.info("Stopped. Frames analysed: %d | confirmed: %d | uncertain: %d", frames,
             sum(e.status == "CONFIRMED" for e in eng.events),
             sum(e.status == "UNCERTAIN" for e in eng.events))
    return 0


# --------------------------------------------------------------------------
# Evaluation on YOUR labelled videos (dev vs held-out validation split)
# --------------------------------------------------------------------------
def evaluate(labels_csv: str, report_dir: str, count_uncertain: bool, tol: float = 1.0) -> dict:
    """labels.csv columns: video,label,start_s,end_s,split
    label = accident | normal ; start/end = accident interval (blank for normal) ;
    split = dev (used while tuning) | val (never used for tuning)."""
    reports = {}
    for f in os.listdir(report_dir):
        if f.endswith("_report.json"):
            with open(os.path.join(report_dir, f), encoding="utf-8") as fh:
                r = json.load(fh)
            reports[os.path.basename(r.get("video", ""))] = r
    pos_status = {"CONFIRMED", "UNCERTAIN"} if count_uncertain else {"CONFIRMED"}
    per_split: Dict[str, dict] = {}
    rows = []
    with open(labels_csv, newline="", encoding="utf-8") as fh:
        for lab in csv.DictReader(fh):
            name = os.path.basename(lab["video"].strip())
            split = (lab.get("split") or "dev").strip().lower()
            m = per_split.setdefault(split, dict(tp=0, fn=0, fp_videos=0, tn=0, missing=0,
                                                 false_events=0, normal_minutes=0.0, delays=[]))
            r = reports.get(name)
            if r is None or r.get("status") != "ok":
                m["missing"] += 1
                rows.append(dict(video=name, split=split, result="NO REPORT"))
                continue
            evs = [e for e in r["events"] if e["status"] in pos_status]
            if lab["label"].strip().lower() == "accident":
                a, b = float(lab["start_s"]), float(lab["end_s"])
                hits = [e for e in evs if a - tol <= e["impact_s"] <= b + tol]
                m["false_events"] += len(evs) - len(hits)
                if hits:
                    m["tp"] += 1
                    d = min(e["detected_s"] for e in hits) - a
                    m["delays"].append(d)
                    rows.append(dict(video=name, split=split, result="TP", delay_s=round(d, 2)))
                else:
                    m["fn"] += 1
                    rows.append(dict(video=name, split=split, result="FN"))
            else:
                m["normal_minutes"] += r["duration_s"] / 60.0
                m["false_events"] += len(evs)
                if evs:
                    m["fp_videos"] += 1
                    rows.append(dict(video=name, split=split, result="FP", events=len(evs)))
                else:
                    m["tn"] += 1
                    rows.append(dict(video=name, split=split, result="TN"))
    out = {}
    for split, m in per_split.items():
        tp, fn, fp, tn = m["tp"], m["fn"], m["fp_videos"], m["tn"]
        out[split] = dict(
            accident_videos=tp + fn, normal_videos=fp + tn, missing_reports=m["missing"],
            recall=None if tp + fn == 0 else round(tp / (tp + fn), 3),
            precision_videos=None if tp + fp == 0 else round(tp / (tp + fp), 3),
            false_alarm_rate_normal_videos=None if fp + tn == 0 else round(fp / (fp + tn), 3),
            false_events_total=m["false_events"],
            false_events_per_normal_minute=None if m["normal_minutes"] == 0 else round(m["false_events"] / m["normal_minutes"], 3),
            median_detection_delay_s=None if not m["delays"] else round(float(np.median(m["delays"])), 2))
    result = dict(counted_as_positive=sorted(pos_status), per_split=out, per_video=rows)
    if "val" not in out:
        result["warning"] = ("No 'val' rows: these numbers come from development videos only "
                             "and say nothing about generalisation to unseen footage.")
    return result


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def pick_interactively() -> Tuple[str, List[str]]:
    print("RoadWatchAI\n  1) Live webcam\n  2) One or more video files\n  3) A folder of videos\n  4) Quit")
    choice = input("Choose 1-4: ").strip()
    if choice == "1":
        return "webcam", []
    if choice not in ("2", "3"):
        return "quit", []
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        if choice == "2":
            sel = list(filedialog.askopenfilenames(title="Select accident video(s)",
                                                   filetypes=[("Video", " ".join("*" + e for e in sorted(VIDEO_EXTS))),
                                                              ("All files", "*.*")]))
        else:
            d = filedialog.askdirectory(title="Select a folder of videos")
            sel = [d] if d else []
        root.destroy()
    except Exception as exc:          # no display / tkinter missing -> plain prompt
        LOG.warning("File dialog unavailable (%s); type the path instead.", exc)
        p = input("Path: ").strip().strip('"')
        sel = [p] if p else []
    if not sel:
        return "quit", []
    return ("files", sel) if choice == "2" else ("folder", sel)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="RoadWatchAI general-purpose accident detection engine")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--webcam", action="store_true", help="live webcam mode")
    src.add_argument("--video", action="append", help="video file (repeat for several)")
    src.add_argument("--folder", help="folder of videos, processed one after another")
    src.add_argument("--eval", metavar="LABELS_CSV", help="score existing reports against labels")
    ap.add_argument("--recursive", action="store_true", help="include sub-folders with --folder")
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--analysis-fps", type=float, default=15.0)
    ap.add_argument("--confirm-score", type=float, default=3.0,
                    help="calibrate on DEV videos only; see --eval")
    ap.add_argument("--uncertain-score", type=float, default=1.5)
    ap.add_argument("--report-dir", default="reports")
    ap.add_argument("--show", action="store_true", help="display file processing")
    ap.add_argument("--save-video", action="store_true", help="write annotated videos to --report-dir")
    ap.add_argument("--count-uncertain", action="store_true", help="--eval: count UNCERTAIN as a detection")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--backend", choices=["auto", "dshow", "msmf", "any"], default="auto")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--debug", action="store_true", help="print per-cue evidence and tracker decisions")
    ap.add_argument("--log-file", help="also write the log to this file")
    return ap.parse_args(argv)


def setup_logging(debug: bool, log_file: Optional[str]) -> None:
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=logging.DEBUG if debug else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S",
                        handlers=handlers, force=True)
    for noisy in ("ultralytics", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def main(argv=None) -> int:
    args = parse_args(argv)
    setup_logging(args.debug, args.log_file)
    if args.eval:
        res = evaluate(args.eval, args.report_dir, args.count_uncertain)
        print(json.dumps(res["per_split"], indent=2))
        if "warning" in res:
            LOG.warning(res["warning"])
        op = os.path.join(args.report_dir, "eval_results.json")
        with open(op, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        LOG.info("Per-video results -> %s", op)
        return 0

    if args.webcam:
        mode, sel = "webcam", []
    elif args.video:
        mode, sel = "files", args.video
    elif args.folder:
        mode, sel = "folder", [args.folder]
    else:
        mode, sel = pick_interactively()
    if mode == "quit":
        return 0

    cfg = EngineConfig(conf=args.conf, imgsz=args.imgsz, analysis_fps=args.analysis_fps,
                       confirm_score=args.confirm_score, uncertain_score=args.uncertain_score)
    if mode == "folder":
        if not os.path.isdir(sel[0]):
            LOG.error("Not a folder: %s", sel[0])
            return 1
        paths = list_videos(sel[0], args.recursive)
        if not paths:
            LOG.error("No video files found in %s", sel[0])
            return 1
    elif mode == "files":
        paths = [p for p in sel if os.path.isfile(p)]
        for p in set(sel) - set(paths):
            LOG.error("File not found: %s", p)
        if not paths:
            return 1

    LOG.info("Loading YOLO model %s ...", args.weights)
    try:
        detector = YoloDetector(args.weights, args.conf, args.imgsz)
    except RuntimeError as exc:
        LOG.error("%s", exc)
        return 1
    if mode == "webcam":
        return run_webcam(detector, cfg, args)
    run_files(paths, detector, cfg, args.report_dir, args.show, args.save_video)
    if detector.calls:
        LOG.info("Average YOLO inference: %.1f ms/frame", 1000 * detector.total_s / detector.calls)
    return 0


if __name__ == "__main__":
    sys.exit(main())
