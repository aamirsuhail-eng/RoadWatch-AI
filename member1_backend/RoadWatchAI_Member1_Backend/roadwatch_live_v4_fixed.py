#!/usr/bin/env python3
"""
RoadWatch AI - live webcam monitor
==================================

Live front-end for the evidence-based detector in roadwatch_v8.py.
roadwatch_v8.py is imported and reused, never modified:

    rw.Config, rw.Det, rw.YoloDetector  detection + all thresholds
    rw.DustAnalyzer                     dust / smoke evidence (wrapped, history bounded)
    rw.Track                            per-vehicle history used by the evidence code
    rw.analyse_event                    contact / abrupt stop / lost-in-impact fusion
    rw.popup_rect, rw.put_text, rw._fit_scale, rw.dashed_rect, rw.draw_hud, rw._iou

What this module fixes compared with the previous roadwatch_live.py
-------------------------------------------------------------------
1. Association.  The old greedy matcher accepted a pair when the centre
   distance divided by the LARGEST of the two boxes was < 0.5.  A large box
   (a merged box covering two colliding cars, or a truck) therefore looked
   "close" to every small vehicle inside it, so a small car's ID could jump to
   a much bigger box.  There was no size, aspect or class check.
   Now: Kalman-predicted position, centre distance normalised by the TRACK's
   own predicted size, hard gates on area change, aspect change and vehicle
   class family, and globally optimal (Hungarian) assignment.
2. Duplicate / merged YOLO boxes.  The same vehicle detected as both "car" and
   "truck", or one box spanning two touching vehicles, spawned duplicate IDs
   or stole identities.  Now removed before tracking (class-agnostic NMS +
   merged-box rejection).
3. Every single detection immediately became a new ID.  Now a track needs
   3 consecutive matches before it receives an ID (ByteTrack-style
   tentative tracks), so flickering false detections never get IDs.
4. Timing.  The old code used the camera's nominal FPS (30) for every
   time-based threshold although YOLO processes far fewer frames per second
   on a laptop CPU.  Speeds, windows and gaps were therefore wrong.  The loop
   is now paced at a measured analysis rate so "frames" really mean time.
5. Unbounded growth.  Track lists, per-track box history and the dust
   analyser's history grew forever, so analysis got slower the longer the
   monitor ran.  All are now bounded.
6. Alerts.  After the first incident the old code ignored every later event.
   Now: one alert per accident (cooldown + participant check), monitoring
   continues, and later independent accidents can still be reported.
7. Popup text now lists the participant vehicle IDs.

Usage
-----
    python roadwatch_live.py
    python roadwatch_live.py --camera 1 --imgsz 480
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import os
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

import roadwatch_v8 as rw

try:  # scipy ships with ultralytics; fall back to greedy matching if absent
    from scipy.optimize import linear_sum_assignment as _linear_sum_assignment
except Exception:  # pragma: no cover - depends on the environment
    _linear_sum_assignment = None

Box = Tuple[float, float, float, float]

WINDOW_NAME = "RoadWatchAI Live Monitor"
INVALID = 1e6

# car / truck / bus are frequently confused by YOLO, motorcycles are not
VEHICLE_FAMILY = {"car": "4w", "truck": "4w", "bus": "4w", "motorcycle": "2w"}


# --------------------------------------------------------------------------
# Live-only settings (the evidence thresholds stay in rw.Config)
# --------------------------------------------------------------------------
@dataclasses.dataclass
class LiveConfig:
    high_conf: float = 0.35        # detections at/above this may start and confirm tracks
                                   # (YOLO is less confident on a phone screen seen by a webcam)
    recover_iou: float = 0.30      # crash recovery: detection must overlap the vehicle's own box
    recover_max_ratio: float = 3.0 # crash recovery: allowed size / aspect change (deformation, spin)
    min_hits: int = 3              # consecutive matches before a track receives an ID
    nms_iou: float = 0.65          # class-agnostic duplicate suppression
    group_cover: float = 0.85      # a box covering >= 2 smaller boxes this much is a merged box
    spawn_block_iou: float = 0.55  # never start a new track on top of an existing vehicle
    max_area_ratio: float = 1.7    # allowed box-area change per frame (grows with missed frames)
    max_aspect_ratio: float = 1.6  # allowed width/height change per frame (grows with missed frames)
    center_gate: float = 0.6       # centre distance / sqrt(predicted box area)
    min_iou_gate: float = 0.10
    smooth_alpha: float = 0.6      # display weight of the current detection
    history_s: float = 12.0        # box history kept per track
    retain_s: float = 15.0         # finished tracks kept (needed for "lost in impact")
    dust_history_s: float = 20.0   # dust analyser history kept
    cooldown_s: float = 6.0        # the same accident cannot alert twice
    max_read_failures: int = 30


# --------------------------------------------------------------------------
# Box helpers
# --------------------------------------------------------------------------
def box_area(b: Sequence[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def box_intersection(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


def to_cxcywh(b: Sequence[float]) -> np.ndarray:
    return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0,
                     max(b[2] - b[0], 1.0), max(b[3] - b[1], 1.0)], float)


def to_xyxy(s: Sequence[float]) -> Box:
    cx, cy, w, h = float(s[0]), float(s[1]), max(float(s[2]), 1.0), max(float(s[3]), 1.0)
    return (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)


def class_penalty(track_cls: str, det_cls: str) -> Optional[float]:
    """0 for the same class, small penalty inside a family, None (forbidden) across families."""
    if track_cls == det_cls:
        return 0.0
    fa, fb = VEHICLE_FAMILY.get(track_cls), VEHICLE_FAMILY.get(det_cls)
    if fa is None or fb is None:
        return 0.10
    return 0.15 if fa == fb else None


def clip_box(b: Sequence[float], W: int, H: int) -> Tuple[int, int, int, int]:
    x1 = int(round(min(max(b[0], 0), W - 1)))
    y1 = int(round(min(max(b[1], 0), H - 1)))
    x2 = int(round(min(max(b[2], 0), W - 1)))
    y2 = int(round(min(max(b[3], 0), H - 1)))
    return x1, y1, x2, y2


# --------------------------------------------------------------------------
# Detection clean-up (removes the sources of duplicate IDs and size jumps)
# --------------------------------------------------------------------------
def clean_detections(dets: List[rw.Det], cfg: rw.Config, lcfg: LiveConfig,
                     W: int, H: int) -> Tuple[List[rw.Det], List[rw.Det]]:
    """Returns (detections for the tracker, all valid boxes for dust masking)."""
    valid: List[rw.Det] = []
    for d in dets:
        x1, y1, x2, y2 = d.box
        x1, x2 = min(max(x1, 0.0), W - 1.0), min(max(x2, 0.0), W - 1.0)
        y1, y2 = min(max(y1, 0.0), H - 1.0), min(max(y2, 0.0), H - 1.0)
        b = (x1, y1, x2, y2)
        if x2 - x1 < 2 or y2 - y1 < 2 or box_area(b) < cfg.min_vehicle_area:
            continue
        valid.append(rw.Det(b, float(d.conf), d.cls))

    # 1. class-agnostic NMS: one vehicle reported as car AND truck -> keep one box
    kept: List[rw.Det] = []
    for d in sorted(valid, key=lambda x: -x.conf):
        if all(rw._iou(d.box, k.box) < lcfg.nms_iou for k in kept):
            kept.append(d)

    # 2. merged boxes: a box that swallows two or more smaller vehicles is not a vehicle
    final: List[rw.Det] = []
    for i, a in enumerate(kept):
        aa = box_area(a.box)
        covered = 0
        for j, b in enumerate(kept):
            if i == j:
                continue
            ab = box_area(b.box)
            if ab >= 0.7 * aa:
                continue
            if box_intersection(a.box, b.box) / max(ab, 1.0) >= lcfg.group_cover:
                covered += 1
        if covered < 2:
            final.append(a)
    return final, valid


# --------------------------------------------------------------------------
# Constant-velocity Kalman filter on (cx, cy, w, h)
# --------------------------------------------------------------------------
class BoxKalman:
    STD_POS = 1.0 / 20.0
    STD_VEL = 1.0 / 160.0

    def __init__(self, box: Sequence[float]):
        z = to_cxcywh(box)
        self.x = np.concatenate([z, np.zeros(4)])
        w, h = z[2], z[3]
        sp, sv = self.STD_POS, self.STD_VEL
        std = np.array([2 * sp * w, 2 * sp * h, 2 * sp * w, 2 * sp * h,
                        10 * sv * w, 10 * sv * h, 10 * sv * w, 10 * sv * h])
        self.P = np.diag(np.square(std))
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.Hm = np.eye(4, 8)

    def predict(self) -> None:
        w, h = max(self.x[2], 1.0), max(self.x[3], 1.0)
        sp, sv = self.STD_POS, self.STD_VEL
        q = np.array([sp * w, sp * h, sp * w, sp * h, sv * w, sv * h, sv * w, sv * h])
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + np.diag(np.square(q))
        self.x[2] = max(self.x[2], 2.0)
        self.x[3] = max(self.x[3], 2.0)

    def update(self, box: Sequence[float]) -> None:
        z = to_cxcywh(box)
        sp = self.STD_POS
        r = np.array([sp * z[2], sp * z[3], sp * z[2], sp * z[3]])
        S = self.Hm @ self.P @ self.Hm.T + np.diag(np.square(r))
        K = self.P @ self.Hm.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.Hm @ self.x)
        self.P = (np.eye(8) - K @ self.Hm) @ self.P

    def damp_size_velocity(self, factor: float = 0.5) -> None:
        """While a vehicle is unseen, do not let the predicted box balloon or shrink."""
        self.x[6:8] *= factor

    def box(self) -> Box:
        return to_xyxy(self.x[:4])


# --------------------------------------------------------------------------
# Tracker
# --------------------------------------------------------------------------
class LiveTrack:
    """One tracked vehicle.  `public` is the rw.Track used by the evidence code;
    it only exists (and the vehicle only has an ID) once the track is confirmed."""

    def __init__(self, frame_index: int, det: rw.Det):
        self.kf = BoxKalman(det.box)
        self.pending: List[Tuple[int, rw.Det]] = [(frame_index, det)]
        self.public: Optional[rw.Track] = None
        self.hits = 1
        self.missed = 0
        self.last_frame = frame_index
        self.last_box: Box = det.box        # last measured (raw detection) box
        self.display_box: Box = det.box     # box drawn on the current frame
        self.pred_box: Box = det.box        # Kalman prediction for the current frame
        self.matched_now = True
        self.cls_votes: Dict[str, int] = {det.cls: 1}

    @property
    def confirmed(self) -> bool:
        return self.public is not None

    @property
    def tid(self) -> int:
        return self.public.id if self.public is not None else -1

    @property
    def cls(self) -> str:
        return max(self.cls_votes, key=self.cls_votes.get)

    def predict(self) -> None:
        self.kf.predict()
        if self.missed > 0:
            self.kf.damp_size_velocity()
        self.pred_box = self.kf.box()
        self.matched_now = False

    def apply(self, frame_index: int, det: rw.Det, alpha: float) -> None:
        # display box: current detection, lightly blended with the motion prediction.
        # Only blend when both clearly describe the same body; otherwise snap to the
        # detection so the box never lags behind or hides a correction.
        if rw._iou(self.pred_box, det.box) >= 0.5:
            d, p = np.array(det.box, float), np.array(self.pred_box, float)
            self.display_box = tuple((alpha * d + (1.0 - alpha) * p).tolist())  # type: ignore
        else:
            self.display_box = det.box
        self.kf.update(det.box)
        self.last_box = det.box
        self.last_frame = frame_index
        self.hits += 1
        self.missed = 0
        self.matched_now = True
        self.cls_votes[det.cls] = self.cls_votes.get(det.cls, 0) + 1
        if self.public is not None:
            self.public.add(frame_index, det)
        else:
            self.pending.append((frame_index, det))

    def reset_motion(self, box: Sequence[float]) -> None:
        """After an impact the old velocity is meaningless: restart the motion model."""
        self.kf = BoxKalman(box)
        self.pred_box = tuple(float(v) for v in box)  # type: ignore

    def mark_missed(self) -> None:
        self.missed += 1
        if not self.confirmed:
            self.hits = 0


class RobustTracker:
    """ByteTrack-style tracker: Kalman prediction, gated cost, Hungarian matching,
    high/low confidence stages, tentative tracks, bounded memory."""

    def __init__(self, fps: float, cfg: rw.Config, lcfg: LiveConfig,
                 log: Callable[[str], None] = print, debug: bool = False):
        self.fps, self.cfg, self.lcfg = fps, cfg, lcfg
        self.log, self.debug = log, debug
        self.max_gap = max(1, int(round(cfg.max_gap_s * fps)))
        self.retain = int(round(lcfg.retain_s * fps))
        self.history = int(round(lcfg.history_s * fps))
        self.active: List[LiveTrack] = []
        self.finished: List[LiveTrack] = []
        self.next_id = 1

    # ---- cost of matching track t with detection d (None = physically impossible)
    def _pair_cost(self, t: LiveTrack, d: rw.Det) -> Optional[float]:
        lc = self.lcfg
        pen = class_penalty(t.cls, d.cls)
        if pen is None:
            return None
        gap = t.missed
        lim_area = min(lc.max_area_ratio + 0.10 * gap, 2.5)
        lim_aspect = min(lc.max_aspect_ratio + 0.10 * gap, 2.2)
        lim_center = min(lc.center_gate + 0.15 * gap, 1.2)

        lb, db = t.last_box, d.box
        ratio_area = box_area(db) / max(box_area(lb), 1.0)
        if abs(math.log(max(ratio_area, 1e-6))) > math.log(lim_area):
            return None
        ar_l = (lb[2] - lb[0]) / max(lb[3] - lb[1], 1.0)
        ar_d = (db[2] - db[0]) / max(db[3] - db[1], 1.0)
        if abs(math.log(max(ar_d, 1e-6) / max(ar_l, 1e-6))) > math.log(lim_aspect):
            return None

        p = t.pred_box
        overlap = rw._iou(p, db)
        scale = math.sqrt(max(box_area(p), 1.0))          # the TRACK's own size
        cp, cd = to_cxcywh(p), to_cxcywh(db)
        dn = math.hypot(cp[0] - cd[0], cp[1] - cd[1]) / scale
        if overlap < lc.min_iou_gate and dn > lim_center:
            return None
        if dn > 2.0 * lim_center:
            return None
        return (0.55 * (1.0 - overlap)
                + 0.35 * min(dn / lim_center, 1.0)
                + 0.10 * abs(math.log(max(ratio_area, 1e-6))) / math.log(lim_area)
                + pen)

    def _recover_cost(self, t: LiveTrack, d: rw.Det) -> Optional[float]:
        """Re-attach a confirmed vehicle whose box changed shape at impact (spin, crumple).
        Size may change more than normal, but ONLY if the detection sits on the vehicle's
        own last / predicted position - this cannot pull the ID onto another vehicle."""
        lc = self.lcfg
        pen = class_penalty(t.cls, d.cls)
        if pen is None:
            return None
        db = d.box
        ov = max(rw._iou(t.pred_box, db), rw._iou(t.last_box, db))
        if ov < lc.recover_iou:
            return None
        lim = math.log(lc.recover_max_ratio)
        ratio_area = box_area(db) / max(box_area(t.last_box), 1.0)
        if abs(math.log(max(ratio_area, 1e-6))) > lim:
            return None
        lb = t.last_box
        ar_l = (lb[2] - lb[0]) / max(lb[3] - lb[1], 1.0)
        ar_d = (db[2] - db[0]) / max(db[3] - db[1], 1.0)
        if abs(math.log(max(ar_d, 1e-6) / max(ar_l, 1e-6))) > lim:
            return None
        cd = to_cxcywh(db)
        scale = math.sqrt(max(box_area(lb), 1.0))
        dn = min(math.hypot(c[0] - cd[0], c[1] - cd[1])
                 for c in (to_cxcywh(t.pred_box), to_cxcywh(lb))) / scale
        if dn > 0.5:
            return None
        return (1.0 - ov) + pen

    def _associate(self, tracks: List[LiveTrack], dets: List[rw.Det], recover: bool = False):
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        cost_fn = self._recover_cost if recover else self._pair_cost
        C = np.full((len(tracks), len(dets)), INVALID)
        for i, t in enumerate(tracks):
            for j, d in enumerate(dets):
                c = cost_fn(t, d)
                if c is not None:
                    C[i, j] = c
        pairs: List[Tuple[int, int]] = []
        if _linear_sum_assignment is not None:
            rows, cols = _linear_sum_assignment(C)
            pairs = [(int(r), int(c)) for r, c in zip(rows, cols) if C[r, c] < INVALID]
        else:
            used_t, used_d = set(), set()
            for flat in np.argsort(C, axis=None):
                r, c = divmod(int(flat), C.shape[1])
                if C[r, c] >= INVALID:
                    break
                if r in used_t or c in used_d:
                    continue
                used_t.add(r)
                used_d.add(c)
                pairs.append((r, c))
        mt = {r for r, _ in pairs}
        md = {c for _, c in pairs}
        return (pairs, [i for i in range(len(tracks)) if i not in mt],
                [j for j in range(len(dets)) if j not in md])

    def _confirm(self, t: LiveTrack) -> None:
        f0, d0 = t.pending[0]
        pub = rw.Track(self.next_id, f0, d0)
        for f, d in t.pending[1:]:
            pub.add(f, d)
        self.next_id += 1
        t.public = pub
        t.pending = []

    def update(self, dets: List[rw.Det], frame_index: int) -> None:
        lc = self.lcfg
        for t in self.active:
            t.predict()

        confirmed = [t for t in self.active if t.confirmed]
        tentative = [t for t in self.active if not t.confirmed]
        high = [d for d in dets if d.conf >= lc.high_conf]
        low = [d for d in dets if d.conf < lc.high_conf]

        # stage 1: confirmed tracks <- confident detections
        pairs, un_t, un_high = self._associate(confirmed, high)
        for i, j in pairs:
            confirmed[i].apply(frame_index, high[j], lc.smooth_alpha)
        # stage 2: still-unmatched confirmed tracks <- weak detections (occlusion, dust)
        rest = [confirmed[i] for i in un_t]
        pairs2, un_rest, un_low = self._associate(rest, low)
        for i, j in pairs2:
            rest[i].apply(frame_index, low[j], lc.smooth_alpha)
        # stage 2b: crash recovery - keep the SAME ID on a vehicle whose box changed
        # shape at impact, instead of losing it and giving it a new (green) ID
        rest2 = [rest[i] for i in un_rest]
        pool = [(True, j) for j in un_high] + [(False, k) for k in un_low]
        pool_dets = [high[j] if is_high else low[j] for is_high, j in pool]
        pairs_r, un_r, _ = self._associate(rest2, pool_dets, recover=True)
        consumed_high = set()
        for i, k in pairs_r:
            t, d = rest2[i], pool_dets[k]
            if self.debug:
                self.log("[tracker] f%d: vehicle #%d re-attached after shape change %s -> %s"
                         % (frame_index, t.tid, [int(v) for v in t.last_box], [int(v) for v in d.box]))
            t.reset_motion(d.box)
            t.apply(frame_index, d, lc.smooth_alpha)
            if pool[k][0]:
                consumed_high.add(pool[k][1])
        for i in un_r:
            rest2[i].mark_missed()
        # stage 3: tentative tracks <- remaining confident detections
        left = [high[j] for j in un_high if j not in consumed_high]
        pairs3, un_tent, un_left = self._associate(tentative, left)
        for i, j in pairs3:
            tentative[i].apply(frame_index, left[j], lc.smooth_alpha)
        for i in un_tent:
            tentative[i].mark_missed()

        # new tentative tracks (never on top of an existing vehicle)
        for j in un_left:
            d = left[j]
            blocked = False
            for t in self.active:
                ref = t.display_box if t.matched_now else t.pred_box
                if rw._iou(ref, d.box) >= lc.spawn_block_iou:
                    blocked = True
                    break
            if blocked:
                if self.debug:
                    self.log("[tracker] f%d: detection %s overlaps an existing vehicle, no new ID"
                             % (frame_index, [int(v) for v in d.box]))
                continue
            self.active.append(LiveTrack(frame_index, d))

        # life cycle
        still: List[LiveTrack] = []
        for t in self.active:
            if not t.confirmed:
                if t.missed > 0:
                    continue                         # tentative: one miss and it is gone
                if t.hits >= lc.min_hits:
                    self._confirm(t)
                still.append(t)
            elif frame_index - t.last_frame > self.max_gap:
                self.finished.append(t)              # kept for "lost in impact" evidence
            else:
                still.append(t)
        self.active = still

        self.finished = [t for t in self.finished if frame_index - t.last_frame <= self.retain]
        if frame_index % max(1, int(self.fps)) == 0:
            self._trim_history(frame_index)

    def _trim_history(self, frame_index: int) -> None:
        cutoff = frame_index - self.history
        for t in self.active + self.finished:
            pub = t.public
            if pub is None or pub.frames[0] >= cutoff:
                continue
            k = int(np.searchsorted(pub.frames, cutoff))
            k = min(k, len(pub.frames) - 2)          # always keep at least 2 samples
            if k > 0:
                del pub.frames[:k]
                del pub.boxes[:k]

    def analysis_tracks(self, min_len: int, earliest: int) -> List[rw.Track]:
        out = []
        for t in self.active + self.finished:
            pub = t.public
            if pub is not None and len(pub.frames) >= min_len and pub.last >= earliest:
                out.append(pub)
        return out

    def confirmed_tracks(self) -> List[LiveTrack]:
        return [t for t in self.active + self.finished if t.confirmed]


# --------------------------------------------------------------------------
# Dust analyser with bounded history (rw.DustAnalyzer is reused unchanged)
# --------------------------------------------------------------------------
class BoundedDust:
    _SERIES = ("area", "bbox", "cen", "prev_same")

    def __init__(self, ref_frames: List[np.ndarray], fps: float, cfg: rw.Config, keep_s: float):
        self.inner = rw.DustAnalyzer(ref_frames, fps, cfg)
        self.keep = max(int(round(keep_s * fps)), int(round(6 * fps)))
        self.chunk = max(1, int(round(2 * fps)))
        self.offset = 0
        self.can_trim = all(isinstance(getattr(self.inner, n, None), list) for n in self._SERIES)

    def step(self, frame: np.ndarray, boxes: List[Box]) -> None:
        self.inner.step(frame, boxes)
        if not self.can_trim:
            return
        lists = [getattr(self.inner, n) for n in self._SERIES]
        n = len(lists[0])
        if n > self.keep + self.chunk and all(len(x) == n for x in lists):
            cut = n - self.keep
            for x in lists:
                del x[:cut]
            self.offset += cut
    def events(self) -> List[rw.DustEvent]:
        original_build = self.inner._build

        def safe_build(conf, a, raw, src, a_min):
            try:
                return original_build(conf, a, raw, src, a_min)
            except TypeError as exc:
                if "cannot unpack non-iterable NoneType object" in str(exc):
                    return None
                raise

        self.inner._build = safe_build
        try:
            built = self.inner.events()
        finally:
            self.inner._build = original_build

        return [
            dataclasses.replace(
                e,
                confirm_frame=e.confirm_frame + self.offset,
                onset_frame=e.onset_frame + self.offset
            )
            for e in built if e is not None
        ]
        
# --------------------------------------------------------------------------
# Diagnostics: why a dust/smoke event did not become an incident
# (mirrors the checks of rw.analyse_event; it never decides anything itself)
# --------------------------------------------------------------------------
def explain_evidence(tracks: List[rw.Track], cand: rw.DustEvent, n_frames: int,
                     fps: float, W: int, H: int, cfg: rw.Config) -> List[str]:
    lo = max(0, cand.onset_frame - int(round(cfg.window_before_s * fps)))
    hi = cand.onset_frame + int(round(cfg.window_after_s * fps))
    zone = rw.dilate_zone(cand.zone, cfg.zone_margin)
    lines: List[str] = []
    for t in tracks:
        fr, arr = t.dense()
        inw = (fr >= lo) & (fr <= hi)
        if not inw.any():
            continue
        near = any(rw.box_zone_overlap(tuple(box), zone) for box in arr[inw])
        found = []
        for o in tracks:
            if o is not t and rw.contact_event(t, o, fps, cfg, lo, hi) is not None:
                found.append("contact with #%d" % o.id)
        lost = rw.lost_event(t, tracks, n_frames, fps, W, H, cfg)
        if lost is not None and lo <= lost <= cand.onset_frame + int(round(0.15 * fps)):
            found.append("lost in impact")
        if rw.stop_event(t, fps, cfg, lo, hi) is not None:
            found.append("abrupt stop (weak on its own)")
        lines.append("Vehicle #%d (%s): %s; %s" % (
            t.id, t.cls, "inside impact zone" if near else "outside impact zone",
            ", ".join(found) if found else "no contact / loss of its own"))
    if not lines:
        lines.append("No tracked vehicle was present during the impact window "
                     "(were there green boxes on the cars before the crash?).")
    else:
        lines.append("Rule: a participant must be inside the impact zone AND show contact "
                     "or loss; abrupt stop alone is not enough.")
    return lines


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------
def draw_incident_popup(img: np.ndarray, participant_ids: Sequence[int], impact_s: float) -> None:
    H, W = img.shape[:2]
    x1, y1, x2, y2 = rw.popup_rect(W, H)
    pw, ph = x2 - x1, y2 - y1
    over = img.copy()
    cv2.rectangle(over, (x1, y1), (x2, y2), (0, 0, 200), -1)
    cv2.addWeighted(over, 0.9, img, 0.1, 0, img)
    cv2.rectangle(img, (x1, y1), (x2, y2), rw.WHITE, 2)
    pad = int(pw * 0.05)
    who = ", ".join("Vehicle #%d" % i for i in participant_ids) or "unknown"
    lines = [("INCIDENT DETECTED", 0.8, 2, 0.34),
             ("Accident participants: " + who, 0.55, 1, 0.62),
             ("Impact at t = %.2f s (monitor time)" % impact_s, 0.45, 1, 0.86)]
    for text, sc, th, ypos in lines:
        sc = rw._fit_scale(text, pw - 2 * pad, sc * W / 640.0, th)
        rw.put_text(img, text, (x1 + pad, y1 + int(ph * ypos)), sc, rw.WHITE, th)


def draw_vehicles(img: np.ndarray, tracks: List[LiveTrack], frame_index: int,
                  suspect_ids: Set[int], draw_gap: int, ghost: int) -> None:
    H, W = img.shape[:2]
    s = W / 640.0
    for t in tracks:
        sus = t.tid in suspect_ids
        col = rw.RED if sus else rw.GREEN
        age = frame_index - t.last_frame
        name = "%s #%d" % (t.cls.upper(), t.tid)
        if t.matched_now and age == 0:
            x1, y1, x2, y2 = clip_box(t.display_box, W, H)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 3 if sus else 2)
            label = ("ACCIDENT " + name) if sus else name
        elif 0 < age <= draw_gap:
            x1, y1, x2, y2 = clip_box(t.pred_box, W, H)      # short detection drop-out
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 1)
            label = (("ACCIDENT " + name) if sus else name) + " (pred)"
        elif sus and 0 < age <= ghost:
            x1, y1, x2, y2 = clip_box(t.last_box, W, H)      # participant no longer visible
            rw.dashed_rect(img, (x1, y1), (x2, y2), rw.RED, 2)
            label = "ACCIDENT %s (lost)" % name
        else:
            continue
        rw.put_text(img, label, (x1, max(int(14 * s), y1 - 6)), 0.42 * s, col, 1)


# --------------------------------------------------------------------------
# Per-frame pipeline (camera independent, so it can be tested offline)
# --------------------------------------------------------------------------
class LiveMonitor:
    def __init__(self, ref_frames: List[np.ndarray], fps: float, W: int, H: int,
                 cfg: rw.Config, lcfg: LiveConfig,
                 log: Callable[[str], None] = print, debug: bool = False):
        self.fps, self.W, self.H = fps, W, H
        self.cfg, self.lcfg, self.log = cfg, lcfg, log
        self.tracker = RobustTracker(fps, cfg, lcfg, log, debug)
        self.dust = BoundedDust(ref_frames, fps, cfg, lcfg.dust_history_s)
        self.frame_index = 0
        self.last_frame_index = -1
        self.check_interval = max(1, int(round(0.25 * fps)))
        self.min_len = max(3, int(round(cfg.min_track_s * fps)))
        self.max_gap = max(1, int(round(cfg.max_gap_s * fps)))
        self.before = int(round(cfg.window_before_s * fps))
        self.after = int(round(cfg.window_after_s * fps))
        self.half_s = int(round(0.5 * fps))
        self.draw_gap = max(1, int(round(cfg.draw_gap_s * fps)))
        self.ghost = int(round(cfg.ghost_s * fps))
        self.dedupe = max(1, int(round(1.0 * fps)))
        self.cooldown = int(round(lcfg.cooldown_s * fps))
        self.too_old = int(round(5.0 * fps))
        self.processed: List[int] = []
        self.suspect_ids: Set[int] = set()
        self.incidents: List[rw.Incident] = []
        self.last_incident_frame: Optional[int] = None
        self.pending_evidence = False
        self.popup_until = 0.0
        self.popup_ids: List[int] = []
        self.popup_impact_s = 0.0
        self.popup_count = 0
        self.announced: Set[int] = set()
        self.contact_logged: Set[Tuple[int, int]] = set()
        self.collision_reported: Set[Tuple[int, int]] = set()
        self.open_incident = None          # (candidate, final_frame, incident) still collecting

    # ---- analysis
    def process(self, frame: np.ndarray, raw_dets: List[rw.Det], now: float) -> None:
        f = self.frame_index
        dets, mask_dets = clean_detections(raw_dets, self.cfg, self.lcfg, self.W, self.H)
        self.tracker.update(dets, f)
        self.dust.step(frame, [d.box for d in mask_dets])      # vehicle bodies are not dust
        if f % self.check_interval == 0:
            self._check_candidates(f, now)
        self.last_frame_index = f
        self.frame_index += 1

    def _check_candidates(self, f: int, now: float) -> None:
        fps = self.fps
        self.pending_evidence = False
        self.processed = [p for p in self.processed if p >= f - self.dust.keep - self.dedupe]
        self.announced = {a for a in self.announced if a >= f - self.dust.keep}
        self._contact_diagnostics(f)
        self._extend_open_incident(f)

        for cand in sorted(self.dust.events(), key=lambda e: e.confirm_frame):
            cid = cand.confirm_frame
            if any(abs(cid - p) <= self.dedupe for p in self.processed):
                continue
            if cid < f - self.too_old:
                self.processed.append(cid)
                continue
            if (self.last_incident_frame is not None
                    and cand.onset_frame <= self.last_incident_frame + self.cooldown):
                self.processed.append(cid)
                self.log("[%.2fs] Dust event belongs to the incident already reported - no new alert."
                         % (cid / fps))
                continue
            if not any(abs(cid - a) <= self.dedupe for a in self.announced):
                   self.announced.add(cid)
                   self.log("[%.2fs] Dust/smoke cloud confirmed (began %.2fs) - checking vehicle evidence..."
                             % (cid / fps, cand.onset_frame / fps))
                   self.log("    Dust impact zone (x1,y1,x2,y2): %s" % (cand.zone,))
            # The full post-impact context v8 uses.  The SAME v8 rules are evaluated on
            # every check before that, so an incident is reported as soon as the evidence
            # exists; evaluating early can only find less evidence, never more.
            final_frame = max(cand.onset_frame + self.after + max(self.max_gap, self.half_s) + 1,
                              cand.confirm_frame + self.half_s + 1)
            is_final = f >= final_frame
            lo = max(0, cand.onset_frame - self.before)
            tracks = self.tracker.analysis_tracks(self.min_len, lo - self.max_gap)
            inc = rw.analyse_event(tracks, cand, f + 1, fps, self.W, self.H, self.cfg)
            if inc is None:
                if not is_final:
                    self.pending_evidence = True
                    continue
                self.processed.append(cid)
                self.log("[%.2fs] No alert: the dust/smoke is not backed by vehicle evidence."
                         % (cid / fps))
                for line in explain_evidence(tracks, cand, f + 1, fps, self.W, self.H, self.cfg):
                    self.log("    " + line)
                continue

            self.processed.append(cid)
            ids = sorted(inc.suspects)
            if self.suspect_ids.intersection(ids):
                self.last_incident_frame = max(self.last_incident_frame or 0, inc.confirm_frame)
                self.log("[%.2fs] Evidence involves vehicles already reported - same accident, no new alert."
                         % (cid / fps))
                continue

            self.incidents.append(inc)
            self.suspect_ids.update(ids)
            self.last_incident_frame = inc.confirm_frame
            self.popup_until = now + self.cfg.popup_seconds
            self.popup_ids = list(ids)
            self.popup_impact_s = inc.impact_frame / fps
            self.popup_count += 1
            if not is_final:
                self.open_incident = (cand, final_frame, inc)
            self.log("")
            self.log("*** INCIDENT DETECTED *** (%.2f s after the cloud began)"
                     % ((f - cand.onset_frame) / fps))
            self.log("Accident participants: " + ", ".join("Vehicle #%d" % i for i in ids))
            self.log("Impact time (monitor clock): %.2f s" % self.popup_impact_s)
            for tid in ids:
                self.log("  Vehicle #%d evidence: %s" % (tid, inc.suspects[tid]))
            if inc.rejected:
                self.log("  Kept normal (insufficient own evidence): "
                         + ", ".join("#%d" % k for k in sorted(inc.rejected)))
            self.log("")


        self._check_collision_candidates(f, now)

    def _check_collision_candidates(self, f: int, now: float) -> None:
        fps = self.fps
        lo = max(0, f - int(round(2.0 * fps)))
        tracks = self.tracker.analysis_tracks(self.min_len, lo - self.max_gap)

        inc = rw.analyse_collision_event(
            tracks, f + 1, fps, self.W, self.H, self.cfg,
            lo, f, self.collision_reported
        )
        if inc is None:
            return

        ids = sorted(inc.suspects)
        pair = tuple(ids[:2])
        self.collision_reported.add(pair)

        if self.suspect_ids.intersection(ids):
            self.last_incident_frame = max(
                self.last_incident_frame or 0, inc.confirm_frame
            )
            self.log("[%.2fs] Collision evidence involves previously reported "
                     "vehicles - same accident, no new alert." % (f / fps))
            return

        if (self.last_incident_frame is not None
                and inc.onset_frame <= self.last_incident_frame + self.cooldown):
            self.log("[%.2fs] Collision evidence is inside the alert cooldown."
                     % (f / fps))
            return

        self.incidents.append(inc)
        self.suspect_ids.update(ids)
        self.last_incident_frame = inc.confirm_frame
        self.popup_until = now + self.cfg.popup_seconds
        self.popup_ids = list(ids)
        self.popup_impact_s = inc.impact_frame / fps
        self.popup_count += 1

        self.log("")
        self.log("*** COLLISION INCIDENT DETECTED ***")
        self.log("Accident participants: " +
                 ", ".join("Vehicle #%d" % i for i in ids))
        self.log("Impact time (monitor clock): %.2f s" % self.popup_impact_s)
        for tid in ids:
            self.log("  Vehicle #%d evidence: %s" % (tid, inc.suspects[tid]))
        self.log("")

    def _extend_open_incident(self, f: int) -> None:
        """After an early alert, keep re-checking the same event until its full context
        has arrived, so a participant whose evidence comes later (e.g. it vanished in the
        impact) also turns red.  No second popup is raised."""
        if self.open_incident is None:
            return
        cand, final_frame, inc = self.open_incident
        lo = max(0, cand.onset_frame - self.before)
        tracks = self.tracker.analysis_tracks(self.min_len, lo - self.max_gap)
        newer = rw.analyse_event(tracks, cand, f + 1, self.fps, self.W, self.H, self.cfg)
        if newer is not None:
            added = sorted(set(newer.suspects) - self.suspect_ids)
            if added:
                self.suspect_ids.update(added)
                self.popup_ids = sorted(set(self.popup_ids) | set(added))
                for tid in added:
                    inc.suspects[tid] = newer.suspects[tid]
                    self.log("  Late evidence: Vehicle #%d is also a participant %s"
                             % (tid, newer.suspects[tid]))
        if f >= final_frame:
            self.open_incident = None

    def _contact_diagnostics(self, f: int) -> None:
        """Report closest vehicle-pair geometry for collision debugging."""
        diagnostic_interval = max(1, int(round(self.fps / self.check_interval)))
        if (f // self.check_interval) % diagnostic_interval != 0:
            return

        lo = max(0, f - int(round(2.0 * self.fps)))
        tracks = self.tracker.analysis_tracks(self.min_len, lo)
        max_gap = max(1, int(round(self.cfg.max_gap_s * self.fps)))

        for i, a in enumerate(tracks):
            fa, ba = a.dense()

            for b in tracks[i + 1:]:
                fb, bb = b.dense()
                f0 = max(int(fa[0]), int(fb[0]), lo)
                f1 = min(int(fa[-1]), int(fb[-1]), f)

                if f1 < f0:
                    continue

                best_gap = float("inf")
                best_depth = 0.0
                best_frame = None

                for frame in range(f0, f1 + 1):
                    A = ba[frame - int(fa[0])]
                    B = bb[frame - int(fb[0])]

                    gx = max(0.0, max(A[0], B[0]) - min(A[2], B[2]))
                    gy = max(0.0, max(A[1], B[1]) - min(A[3], B[3]))
                    scale = min(rw._scale(A), rw._scale(B))
                    gap = (gx * gx + gy * gy) ** 0.5 / max(scale, 1.0)
                    depth = abs(A[3] - B[3]) / max(
                        A[3] - A[1], B[3] - B[1], 1.0
                    )

                    if gap < best_gap:
                        best_gap = gap
                        best_depth = depth
                        best_frame = frame

                if best_frame is not None:
                    self.log(
                        "[DIAG %.2fs] #%d/#%d closest gap=%.3f "
                        "depth=%.3f | required gap<=%.3f depth<=%.3f"
                        % (
                            best_frame / self.fps,
                            a.id, b.id,
                            best_gap, best_depth,
                            self.cfg.contact_gap,
                            self.cfg.contact_depth
                        )
                    )
    # ---- drawing
    def popup_visible(self, now: float) -> bool:
        return now < self.popup_until

    def render(self, frame: np.ndarray, now: float, loop_fps: float) -> None:
        f = self.last_frame_index
        tracks = self.tracker.confirmed_tracks()
        draw_vehicles(frame, tracks, f, self.suspect_ids, self.draw_gap, self.ghost)
        rw.draw_hud(frame)
        s = frame.shape[1] / 640.0
        visible = sum(1 for t in tracks if t.matched_now)
        status = "checking evidence..." if self.pending_evidence else "watching"
        rw.put_text(frame, "Analysis %.1f FPS | vehicles: %d | %s" % (loop_fps, visible, status),
                    (8, int(32 * s)), 0.38 * s, rw.WHITE, 1)
        if self.popup_visible(now):
            draw_incident_popup(frame, self.popup_ids, self.popup_impact_s)


# --------------------------------------------------------------------------
# Camera helpers
# --------------------------------------------------------------------------
def _backend_list(name: str):
    table = {"dshow": [("DirectShow", cv2.CAP_DSHOW)],
             "msmf": [("Media Foundation", cv2.CAP_MSMF)],
             "any": [("default", cv2.CAP_ANY)]}
    if name != "auto":
        return table[name]
    if sys.platform.startswith("win"):
        return table["dshow"] + table["msmf"] + table["any"]
    return table["any"]


def open_camera(index: int, backend: str, width: int, height: int):
    for label, api in _backend_list(backend):
        cap = cv2.VideoCapture(index, api)
        if not cap.isOpened():
            cap.release()
            continue
        if api == cv2.CAP_DSHOW:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # 720p at full rate
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                               # fresher frames
        for _ in range(20):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                return cap, frame, label
            time.sleep(0.05)
        cap.release()
    return None, None, None


def window_closed() -> bool:
    try:
        return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def is_quit_key(key: int) -> bool:
    return key in (ord("q"), ord("Q"))


def learn_background(cap, detector, first_frame: np.ndarray, W: int, H: int,
                     seconds: float, max_failures: int):
    """Collect the quiet reference frames AND measure how fast the full pipeline
    (YOLO included) really runs on this computer.  Returns (frames, fps) or None."""
    refs: List[np.ndarray] = []
    stamps: List[float] = []
    failures = 0
    frame = first_frame
    start = time.monotonic()
    i = 0
    while True:
        if i > 0:
            ok, frame = cap.read()
            if not ok or frame is None:
                failures += 1
                if failures > max_failures:
                    print("ERROR: the webcam stopped delivering frames.")
                    return None
                cv2.waitKey(10)
                continue
            failures = 0
            if frame.shape[1] != W or frame.shape[0] != H:
                frame = cv2.resize(frame, (W, H))
        detector(frame)                                          # same work as monitoring
        small = cv2.resize(frame, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        if i % 2 == 0 and len(refs) < 40:
            refs.append(frame.copy())
        stamps.append(time.monotonic())
        elapsed = stamps[-1] - start

        preview = frame.copy()
        s = W / 640.0
        rw.put_text(preview, "LEARNING QUIET BACKGROUND  %.1f / %.1f s" % (min(elapsed, seconds), seconds),
                    (int(10 * s), int(22 * s)), 0.55 * s, (0, 220, 255), 2)
        rw.put_text(preview, "Keep the camera on a steady, quiet scene - press Q to quit",
                    (int(10 * s), int(44 * s)), 0.40 * s, rw.WHITE, 1)
        cv2.imshow(WINDOW_NAME, preview)
        if is_quit_key(cv2.waitKey(1) & 0xFF) or window_closed():
            return None
        i += 1
        if elapsed >= seconds and len(refs) >= 5 and len(stamps) >= 6:
            break
    use = stamps[2:] if len(stamps) >= 6 else stamps
    measured = (len(use) - 1) / max(use[-1] - use[0], 1e-6)
    return refs, measured


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="RoadWatch AI - live webcam accident monitor")
    ap.add_argument("--camera", type=int, default=0, help="webcam index (try 1 if 0 fails)")
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--conf", type=float, default=0.25, help="YOLO confidence floor")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--backend", choices=["auto", "dshow", "msmf", "any"], default="auto")
    ap.add_argument("--fps", type=float, default=0.0,
                    help="force the analysis rate (default: measured on this computer)")
    ap.add_argument("--track-conf", type=float, default=0.35,
                    help="confidence needed to start a new vehicle track (lower = more vehicles)")
    ap.add_argument("--debug", action="store_true", help="print tracker decisions")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = rw.Config()
    cfg.popup_seconds = 2.0
    lcfg = LiveConfig()
    lcfg.high_conf = max(args.conf, min(args.track_conf, 0.9))

    if not os.path.isfile(args.weights):
        print("ERROR: YOLO weights not found:", args.weights)
        print("Run this script from the RoadWatchAI folder that contains yolo11n.pt.")
        return 1

    print("=" * 55)
    print("       ROADWATCH AI - LIVE WEBCAM MONITOR")
    print("=" * 55)
    print("\nLoading YOLO detector...")
    detector = rw.YoloDetector(args.weights, args.conf, args.imgsz)

    print("Opening webcam %d..." % args.camera)
    cap, first_frame, backend_name = open_camera(args.camera, args.backend, args.width, args.height)
    if cap is None:
        print("ERROR: Could not open the webcam or read a frame.")
        print("Try --camera 1, or --backend msmf.")
        return 1

    H, W = first_frame.shape[:2]
    cam_fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(cam_fps) or cam_fps < 5 or cam_fps > 120:
        cam_fps = 30.0
    if (W, H) != (args.width, args.height):
        print("NOTE: requested %dx%d, the camera delivers %dx%d." % (args.width, args.height, W, H))

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, min(W, 1280), min(H, 720))

    monitor: Optional[LiveMonitor] = None
    frames_done = 0
    try:
        print("Warming up YOLO...")
        detector(first_frame)
        detector(first_frame)

        print("\nCamera resolution: %dx%d (%s backend, camera reports %.0f FPS)"
              % (W, H, backend_name, cam_fps))
        print("\nKeep the camera pointed at a steady, quiet scene.")
        print("Learning background for approximately %.1f seconds." % cfg.ref_seconds)
        print("Do not play the accident video yet.")

        learned = learn_background(cap, detector, first_frame, W, H,
                                   cfg.ref_seconds, lcfg.max_read_failures)
        if learned is None:
            print("Monitoring cancelled.")
            return 0
        refs, measured_fps = learned

        if args.fps > 0:
            fps = float(args.fps)
        else:
            fps = min(float(cam_fps), 0.9 * measured_fps)
        fps = float(min(max(fps, 3.0), 30.0))
        print("Background learning complete (%d reference frames)." % len(refs))
        print("Measured pipeline speed: %.1f FPS -> analysis FPS: %.1f" % (measured_fps, fps))
        if fps < 6.0:
            print("WARNING: below 6 FPS the motion evidence is coarse. "
                  "Try --imgsz 480 or close other programs.")

        monitor = LiveMonitor(refs, fps, W, H, cfg, lcfg, print, args.debug)
        del refs

        print("\nROADWATCH AI IS NOW MONITORING.")
        print("Play your accident video on the phone.")
        print("Press Q in the webcam window to stop.\n")

        target_dt = 1.0 / fps
        loop_fps = fps
        slow_warned = False
        slow_since: Optional[float] = None
        failures = 0
        last_tick = time.monotonic()

        while True:
            tick = time.monotonic()
            ok, frame = cap.read()
            if not ok or frame is None:
                failures += 1
                if failures > lcfg.max_read_failures:
                    print("WARNING: the webcam stopped delivering frames - stopping.")
                    break
                if is_quit_key(cv2.waitKey(10) & 0xFF):
                    break
                continue
            failures = 0
            if frame.shape[1] != W or frame.shape[0] != H:
                frame = cv2.resize(frame, (W, H))

            now = time.monotonic()
            monitor.process(frame, detector(frame), now)
            frames_done += 1

            dt = max(tick - last_tick, 1e-6)
            last_tick = tick
            loop_fps = 0.9 * loop_fps + 0.1 * (1.0 / dt)
            if loop_fps < 0.75 * fps:
                slow_since = slow_since if slow_since is not None else now
                if not slow_warned and now - slow_since > 5.0:
                    print("WARNING: running at %.1f FPS, below the %.1f FPS analysis rate; "
                          "timing-based evidence may be less accurate." % (loop_fps, fps))
                    slow_warned = True
            else:
                slow_since = None

            monitor.render(frame, time.monotonic(), loop_fps)
            cv2.imshow(WINDOW_NAME, frame)

            # pace the loop so one analysed frame = 1 / fps seconds of real time
            remaining = target_dt - (time.monotonic() - tick)
            key = cv2.waitKey(max(1, int(remaining * 1000))) & 0xFF
            if is_quit_key(key) or window_closed():
                break
    except KeyboardInterrupt:
        print("\nMonitoring interrupted.")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    print("\nRoadWatchAI live monitoring stopped.")
    print("Total processed frames:", frames_done)
    if monitor is not None:
        print("Incidents reported:", len(monitor.incidents))
        print("Accident participant IDs:", sorted(monitor.suspect_ids))
    return 0


if __name__ == "__main__":
    sys.exit(main())
