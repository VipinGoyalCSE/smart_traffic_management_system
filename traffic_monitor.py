import cv2
import csv
import json
import math
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import supervision as sv
from tqdm import tqdm
from ultralytics import YOLO
from collections import defaultdict, deque
from adaptive_signal import (          
    AdaptiveSignalController,          
    LaneStats,                         
    draw_signal_hud,                   
    IntersectionSignalController,
    draw_intersection_signal_hud,
)  

# ==============================================================================
# CONFIG FILE LOADING
# ==============================================================================
# All ROI/lane calibration now comes from traffic_config.json, produced by
# roi_calibrator.py. Nothing about the geometry is hand-edited in this file
# any more — running the calibrator against a new video and re-running this
# script is the entire recalibration workflow.
CONFIG_PATH = "traffic_config.json"

with open(CONFIG_PATH, "r") as _f:
    _CONFIG = json.load(_f)

SOURCE_VIDEO_PATH = _CONFIG["video_path"]
TARGET_VIDEO_PATH = os.environ.get("TRAFFIC_OUTPUT_VIDEO_PATH", "output.mp4")
CSV_PER_FRAME = os.environ.get("TRAFFIC_CSV_PER_FRAME", "vehicle_speeds.csv")
CSV_SUMMARY = os.environ.get("TRAFFIC_CSV_SUMMARY", "vehicle_speed_summary.csv")
CSV_FRAME_METRICS = os.environ.get("TRAFFIC_CSV_FRAME_METRICS", "frame_metrics.csv")

CONFIDENCE_THRESHOLD = 0.3
IOU_THRESHOLD = 0.5
MODEL_NAME = "yolov8n.pt"
MODEL_RESOLUTION = 960
SPEED_LIMIT = 60.0  # km/h
HIGH_DENSITY_THRESHOLD = 10  # Vehicles
CUSTOM_PALETTE = sv.ColorPalette.from_hex(['#00FF00', '#FF0000', '#FF00FF', '#FFA500'])
EMERGENCY_CLASSES = ["AMBULANCE", "FIRE TRUCK", "FIRE_TRUCK", "POLICE VEHICLE", "POLICE_VEHICLE"]

EMERGENCY_MODEL_PATH = "best.pt"

# Risk & Congestion Parameters
CONGESTION_THRESHOLDS = {"low": 5, "medium": 10}
RISK_WEIGHTS = {"alpha": 1.2, "beta": 0.4, "gamma": 3.0}

TEXT_SCALE     = 0.4
TEXT_THICKNESS = 1
BOX_THICKNESS  = 2

# Colors (BGR for OpenCV)
COLOR_GREEN  = (0, 255, 0)
COLOR_RED    = (0, 0, 255)
COLOR_PURPLE = (255, 0, 255)

# ==============================================================================
# ROI / LANE CALIBRATION — loaded entirely from traffic_config.json
# ==============================================================================
# ROI_MODE:
#   "straight"     -> a single carriageway with N parallel same-direction (or
#                      opposing) lanes, e.g. a highway/road segment.
#   "intersection" -> a 3-way (T-junction) or 4-way crossing, where traffic
#                      approaches the ROI from multiple directions rather than
#                      one shared travel axis. Each approach gets its own
#                      SOURCE quad + lane count + real-world approach length,
#                      and the shared central overlap ("junction box") is
#                      calibrated as its own region.
#   "divided"      -> a dual carriageway split by a physical median/barrier,
#                      using two independent SOURCE quads, SOURCE_LEFT and
#                      SOURCE_RIGHT, each calibrated and lane-sliced
#                      completely separately.
ROI_MODE = _CONFIG["roi_mode"]   # "straight" | "intersection" | "divided"

_polygons = _CONFIG.get("polygons", {})
_params = _CONFIG.get("parameters", {})


def _pts_to_source(pts):
    return np.array(pts, dtype=np.float64)


# ---- STRAIGHT-ROAD CALIBRATION -------------------------------------------
# SOURCE: the 4 image-pixel corners of the calibrated ROI (order doesn't
#   matter — _orient_source_quad below fixes it).
# NUM_ROAD_LANES: the ACTUAL number of same-axis lanes visible/calibrated
#   inside that SOURCE quad, from the calibrator's JSON.
if ROI_MODE == "straight":
    SOURCE = _pts_to_source(_polygons["source"])
    NUM_ROAD_LANES = int(_params["num_road_lanes"])
    TARGET_WIDTH = float(_params["target_width"])
    TARGET_HEIGHT = float(_params["target_height"])
else:
    SOURCE = np.zeros((4, 2), dtype=np.float64)
    NUM_ROAD_LANES = 1
    TARGET_WIDTH = 1.0
    TARGET_HEIGHT = 1.0


def _is_self_intersecting_quad(pts: np.ndarray) -> bool:
    """True if the 4-point ring (0-1-2-3-0) crosses itself, i.e. edges
    (0,1)-(2,3) or (1,2)-(3,0) intersect."""
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])

    def seg_intersect(a, b, c, d):
        return ccw(a, c, d) != ccw(b, c, d) and ccw(a, b, c) != ccw(a, b, d)

    return (seg_intersect(pts[0], pts[1], pts[2], pts[3])
            or seg_intersect(pts[1], pts[2], pts[3], pts[0]))


def _signed_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * (np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def _convex_ring(pts: np.ndarray) -> np.ndarray:
    """Return the 4 input points reordered into their true polygon winding
    (the unique non-self-intersecting, maximum-area cyclic ordering).

    This is independent of the order the 4 corners were typed/clicked in,
    and — critically — independent of whether the quad's long axis runs
    roughly vertically (a north/south intersection approach, or most
    straight-road ROIs) or roughly horizontally (an east/west approach).
    Only a few distinct orderings of 4 points are possible up to rotation/
    reflection, so brute-forcing all 24 permutations and keeping the one
    that is both valid (non-self-intersecting) and has the largest enclosed
    area is cheap and exact.
    """
    from itertools import permutations
    best, best_area = None, -1.0
    for perm in permutations(range(4)):
        cand = pts[list(perm)]
        if _is_self_intersecting_quad(cand):
            continue
        area = abs(_signed_area(cand))
        if area > best_area:
            best_area, best = area, cand
    return best


def _orient_source_quad(source: np.ndarray, near_ref: np.ndarray = None) -> np.ndarray:
    """Reorder SOURCE's 4 corners so they always correspond, positionally,
    to TARGET's [top-left, top-right, bottom-right, bottom-left] order —
    i.e. index 0/3 are always the "far" pair (top) and 1/2 are always the
    "near" pair (bottom), each sorted left-to-right.

    Why this exists: SOURCE is typed/drawn by hand and pairs positionally
    with TARGET = [(0,0), (W-1,0), (W-1,H-1), (0,H-1)]. That pairing is only
    correct if the 4 points are supplied in a consistent, valid winding
    order with the right points identified as "far"/"near"/"left"/"right".

    This used to be done by sorting all 4 points by raw image-y (assuming
    the two smallest-y points are always "far" and the two largest-y points
    are always "near"), then splitting each pair by raw image-x for
    left/right. That assumption only holds for a road whose near<->far axis
    is roughly vertical in the frame — true for a straight road facing the
    camera, or a north/south intersection approach. For an east/west
    intersection approach the road runs roughly *horizontally* in frame, so
    a plain y-then-x split can pair up corners that were never adjacent in
    the drawn quad, silently producing a geometrically wrong (self-crossing
    or wrong-shape) polygon. That corrupted quad is used both as the
    detection ROI (sv.PolygonZone) and as the perspective-transform source
    (cv2.getPerspectiveTransform), so vehicles on that approach would
    mostly fail the zone test or land in the wrong place — exactly the
    "doesn't detect most vehicles at an intersection" symptom.

    Fix, attempt 1 (superseded below): recover the quad's true convex
    winding order from the 4 points, then call whichever pair of opposite
    edges is SHORTER the far/near ("cross-road") pair, and the longer pair
    the left/right ("along-road") sides — a real road stub's along-road
    edges are physically longer than its near/far cap edges, regardless of
    rotation in frame. This fixed east/west, but still failed for approach
    quads that are drawn closer to a square/diamond (all 4 edges near-equal
    length, e.g. a short, wide-angle approach) — with no edge-length gap to
    exploit, the pair choice is essentially arbitrary and can still land
    90 degrees wrong (this is what caused the south approach to still be
    mis-split even after the edge-length fix).

    Fix, final: when a `near_ref` point is supplied (the intersection's own
    junction-box centroid), use PROXIMITY TO THAT POINT instead of any
    property of the quad's own shape. The two ring corners closest to the
    junction centroid are always the "near" (junction-side) edge, and the
    two farthest are always the "far" (outer) edge — true for any stub
    shape, elongated or square, since it doesn't depend on the quad's shape
    at all, only on where the quad sits relative to the junction. This is
    the only fully shape-independent signal available and is used whenever
    an intersection reference point is available. For "straight"/"divided"
    ROI mode there is no junction to reference (near_ref is None), so the
    edge-length heuristic is kept as the fallback — those ROIs are always
    genuinely elongated road segments, so edge-length is reliable there.
    """
    pts = source.astype(np.float64)
    ring = _convex_ring(pts)
    if _signed_area(ring) < 0:
        ring = ring[::-1]

    if near_ref is not None:
        dists = np.linalg.norm(ring - near_ref, axis=1)
        near_idx = set(np.argsort(dists)[:2].tolist())
        near_pts = ring[sorted(near_idx)]
        far_pts = ring[[i for i in range(4) if i not in near_idx]]
        far_edge, near_edge = (far_pts[0], far_pts[1]), (near_pts[0], near_pts[1])
    else:
        # Opposite edge pairs in a 4-ring are (edge 0,2) and (edge 1,3).
        edge_lens = [np.linalg.norm(ring[(i + 1) % 4] - ring[i]) for i in range(4)]
        if (edge_lens[0] + edge_lens[2]) <= (edge_lens[1] + edge_lens[3]):
            far_edge, near_edge = (ring[0], ring[1]), (ring[2], ring[3])
        else:
            far_edge, near_edge = (ring[1], ring[2]), (ring[3], ring[0])

    far_mid = (far_edge[0] + far_edge[1]) / 2.0
    near_mid = (near_edge[0] + near_edge[1]) / 2.0
    along_axis = near_mid - far_mid
    norm = np.linalg.norm(along_axis)
    along_axis = along_axis / norm if norm > 1e-9 else np.array([0.0, 1.0])
    across_axis = np.array([-along_axis[1], along_axis[0]])  # perpendicular

    far_proj = np.array(far_edge) @ across_axis
    near_proj = np.array(near_edge) @ across_axis
    far_left, far_right = far_edge if far_proj[0] < far_proj[1] else far_edge[::-1]
    near_left, near_right = near_edge if near_proj[0] < near_proj[1] else near_edge[::-1]

    return np.array([far_left, far_right, near_right, near_left], dtype=np.float32)


def _mirror_left_right(oriented_quad: np.ndarray) -> np.ndarray:
    """_orient_source_quad returns [far_left, far_right, near_right,
    near_left] using an across_axis convention that labels physical
    left/right backwards for any quad calibrated WITHOUT a near_ref (i.e.
    every "straight" SOURCE and every "divided" side quad — intersection
    approaches always pass near_ref and are unaffected by this).

    Concretely: for a camera facing down a straight road, the corner this
    function calls "far_left" is actually the physically-right corner as
    driven/viewed, and vice versa for all 4 labelled corners. That
    mismatch is harmless on its own (SOURCE still defines a valid
    perspective transform either way), EXCEPT that the TARGET/lane-
    slicing quad assumes near-left maps to real-world x=0 (the leftmost
    lane) — so with the mirrored SOURCE, real-world x=0 actually lands on
    the rightmost visible lane, and every lane index straight/divided
    mode computes ends up reflected left-for-right relative to what's
    actually on screen (the bug: a vehicle in the true left lane gets
    reported/drawn in the right lane and vice versa).

    Intersection mode doesn't inherit this: it always calls
    _orient_source_quad WITH near_ref, and IntersectionTransformer._place
    already has its own separately-documented compass-based flips for the
    north/east approaches tuned against this exact convention — so
    intersection must be left untouched.

    Fix: swap each far/near pair's left and right entries so real-world
    x=0 lines up with the visually-left lane again for straight/divided.
    """
    far_left, far_right, near_right, near_left = oriented_quad
    return np.array([far_right, far_left, near_left, near_right], dtype=np.float32)


if ROI_MODE == "straight":
    SOURCE = _mirror_left_right(_orient_source_quad(SOURCE))

TARGET = np.array([
    [0, 0], [TARGET_WIDTH - 1, 0],
    [TARGET_WIDTH - 1, TARGET_HEIGHT - 1], [0, TARGET_HEIGHT - 1],
])

# ---- INTERSECTION CALIBRATION ---------------------------------------------
# Only used when ROI_MODE == "intersection". Each entry is one approach
# (a stub of road leading into the junction) with its own SOURCE quad (image
# pixel corners — order doesn't matter, _orient_source_quad fixes it), its
# own lane count, and now its OWN real-world approach length (previously a
# single shared INTERSECTION_APPROACH_LEN applied to every direction, which
# is wrong whenever the visible stubs aren't all the same real-world length).
# Directions are labelled purely for the digital-twin layout (N/S/E/W cross
# arms) — the calibrator enforces at least 3 (T-junction) and at most 4
# approaches; omit any that aren't present in a given video.
INTERSECTION_APPROACHES = {}
INTERSECTION_JUNCTION_SOURCE = None
if ROI_MODE == "intersection":
    for _name, _cfg in _params.get("approaches", {}).items():
        if _name not in _polygons:
            continue
        INTERSECTION_APPROACHES[_name] = {
            "source": _pts_to_source(_polygons[_name]),
            "num_lanes": int(_cfg["num_lanes"]),
            "length": float(_cfg["length"]),
        }
    if "junction" in _polygons:
        INTERSECTION_JUNCTION_SOURCE = _pts_to_source(_polygons["junction"])

# Centroid of the junction box, in raw pixel space — the one shape-
# independent reference point every approach quad can be oriented against
# (see _orient_source_quad's near_ref parameter). None when there's no
# junction polygon (shouldn't happen in intersection mode, but guarded).
INTERSECTION_JUNCTION_CENTROID = (
    INTERSECTION_JUNCTION_SOURCE.mean(axis=0)
    if INTERSECTION_JUNCTION_SOURCE is not None else None
)

# ---- DIVIDED-CARRIAGEWAY CALIBRATION --------------------------------------
# Only used when ROI_MODE == "divided". Two fully independent SOURCE quads,
# one per side of the median barrier, each with its own lane count — this
# is what lets each side be plotted with its own correct lane geometry
# instead of forcing one SOURCE quad to (incorrectly) span both sides of a
# barrier that sits on a different ground plane / perspective than either
# carriageway. Order of the 4 points in each quad doesn't matter —
# _orient_source_quad fixes it automatically, same as SOURCE above.
if ROI_MODE == "divided":
    SOURCE_LEFT = _pts_to_source(_polygons["source_left"])
    NUM_LANES_LEFT = int(_params["num_lanes_left"])

    SOURCE_RIGHT = _pts_to_source(_polygons["source_right"])
    NUM_LANES_RIGHT = int(_params["num_lanes_right"])

    # Real-world gap (in the same units as TARGET_WIDTH) drawn between the two
    # carriageways in the digital twin, representing the median/barrier so the
    # two sides render as visually separate roads rather than touching.
    DIVIDED_MEDIAN_GAP = float(_params["median_gap"])
    DIVIDED_TARGET_HEIGHT = float(_params["target_height"])  # shared travel-length for both sides
else:
    SOURCE_LEFT = np.zeros((4, 2))
    NUM_LANES_LEFT = 1
    SOURCE_RIGHT = np.zeros((4, 2))
    NUM_LANES_RIGHT = 1
    DIVIDED_MEDIAN_GAP = 0.0
    DIVIDED_TARGET_HEIGHT = 1.0

def _build_lane_polygons(source: np.ndarray, target_width: float, target_height: float,
                          num_lanes: int) -> list:
    """Slice a calibrated ROI into `num_lanes` equal-width parallel strips in
    real-world (top-down) space, then map each strip back into the source
    video's pixel space via the inverse perspective transform. Works for any
    lane count — the lane grid always exactly covers the full SOURCE quad,
    so there is no leftover/uncovered strip regardless of how many lanes are
    configured.
    """
    src_f32 = source.astype(np.float32)
    tgt_f32 = np.array([
        [0, 0], [target_width - 1, 0],
        [target_width - 1, target_height - 1], [0, target_height - 1],
    ], dtype=np.float32)
    # inverse: real-world (top-down) coords -> original video pixel coords
    m_inv = cv2.getPerspectiveTransform(tgt_f32, src_f32)

    polys = []
    lane_w = target_width / num_lanes
    for i in range(num_lanes):
        x0 = i * lane_w
        x1 = (i + 1) * lane_w
        real_quad = np.array([
            [x0, 0], [x1, 0],
            [x1, target_height - 1], [x0, target_height - 1],
        ], dtype=np.float32).reshape(-1, 1, 2)
        src_quad = cv2.perspectiveTransform(real_quad, m_inv).reshape(-1, 2)
        polys.append(np.round(src_quad).astype(np.int32))
    return polys


def assign_lane_index(rw_x: float, target_width: float, num_lanes: int) -> int:
    """Single source of truth for which lane a vehicle is in, driven by its
    already-computed real-world x coordinate rather than a second
    polygon-hit-test. Every point inside [0, target_width) always resolves
    to exactly one lane 0..num_lanes-1 — there is no gap a vehicle can fall
    through the way there was when lane assignment depended on a polygon
    grid that could disagree with NUM_ROAD_LANES. Points slightly outside
    the calibrated width (common right at the ROI's ragged edges) are
    clamped to the nearest lane instead of being dropped.
    """
    if num_lanes <= 0 or target_width <= 0:
        return -1
    lane_w = target_width / num_lanes
    idx = int(rw_x // lane_w)
    return max(0, min(num_lanes - 1, idx))


if ROI_MODE == "straight":
    LANE_POLYGONS = _build_lane_polygons(SOURCE, TARGET_WIDTH, TARGET_HEIGHT, NUM_ROAD_LANES)
else:
    LANE_POLYGONS = []


class ViewTransformer:
    def __init__(self, source: np.ndarray, target: np.ndarray) -> None:
        source = source.astype(np.float32)
        target = target.astype(np.float32)
        self.m = cv2.getPerspectiveTransform(source, target)

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        if points.size == 0:
            return points
        reshaped = points.reshape(-1, 1, 2).astype(np.float32)
        transformed = cv2.perspectiveTransform(reshaped, self.m)
        return transformed.reshape(-1, 2)


class IntersectionTransformer:
    """Handles ROI_MODE == "intersection": 3 or 4 independently-calibrated
    approach stubs (any subset of N/S/E/W), each with its own SOURCE quad,
    lane count, AND its own real-world approach length, unified into ONE
    shared digital-twin coordinate space shaped like a cross/plus/T so the
    twin can draw a real junction instead of a single straight carriageway.

    Each approach gets a rectangular lane-strip region in twin space:
      - "north"/"south" stubs are vertical strips stacked above/below a
        central junction box, running along the twin's y-axis.
      - "east"/"west" stubs are horizontal strips to the left/right of the
        junction box, running along the twin's x-axis.
    A vehicle detected in a given approach's SOURCE quad is transformed by
    that approach's own homography into a small local (lane_width x
    approach_len) rectangle, then offset into that approach's slot in the
    shared twin space. This keeps per-approach calibration independent
    (each stub can have a different lane count/geometry/length) while still
    producing one consistent set of coordinates for rendering.

    The shared central JUNCTION BOX (the actual crossing pavement where all
    approaches physically overlap) is handled separately by
    JunctionTransformer below — it isn't part of any single approach's lane
    grid, since a vehicle turning or waiting inside it doesn't belong to any
    one approach's lane index.
    """

    SLOT_GAP = 4.0  # real-world units between a stub's edge and the junction box

    def __init__(self, approaches: dict, junction_centroid: np.ndarray = None):
        self.transformers = {}
        self.lane_counts = {}
        self.widths = {}
        self.approach_lens = {}
        for name, cfg in approaches.items():
            n_lanes = int(cfg.get("num_lanes", 1))
            approach_len = float(cfg.get("length", 40.0))
            width = max(1.0, float(n_lanes) * 3.5)  # ~3.5 real-world units per lane
            local_target = np.array([
                [0, 0], [width - 1, 0],
                [width - 1, approach_len - 1], [0, approach_len - 1],
            ], dtype=np.float32)
            vt = ViewTransformer(
                source=_orient_source_quad(cfg["source"], near_ref=junction_centroid),
                target=local_target)
            self.transformers[name] = vt
            self.lane_counts[name] = n_lanes
            self.widths[name] = width
            self.approach_lens[name] = approach_len

        max_side = max(self.widths.values()) if self.widths else 1.0
        # Junction box sits centered at the origin of twin space.
        #
        # The box is sized to the widest approach's lane width plus a small
        # slot gap, which — for typical narrow multi-lane roads — makes the
        # box read as visibly larger than the approach lanes actually
        # meeting it (the box's own diagonal/footprint dwarfs a 2-3 lane
        # carriageway). JUNCTION_BOX_SCALE shrinks the box around the same
        # center that lane positions are computed from (see _place() and
        # lane_polygons_twin_space() below, which both key off
        # self.junction_half), so the box and every approach's near lane
        # edge stay exactly coincident — no rendering gap — while the box
        # itself reads as a more proportional size. Approach lane lengths
        # (self.approach_lens) are completely unaffected: lanes simply
        # extend a little closer to center to meet the smaller box.
        JUNCTION_BOX_SCALE = 0.5
        self.junction_half = (max_side / 2.0 + self.SLOT_GAP) * JUNCTION_BOX_SCALE
        # Overall twin canvas half-extent (used by callers to size roi_w/roi_h).
        max_len = max(self.approach_lens.values()) if self.approach_lens else 0.0
        self.half_extent = self.junction_half + max_len

        # Flat, GLOBAL lane ids for the signal controller: fixed N,S,E,W
        # order, cumulative across approaches, so every lane in the
        # intersection gets one unique id 0..total_lanes-1 (e.g. north
        # lanes 0-1, south 2-3, east 4-5, west 6-7 for a 2-lane 4-way).
        # Missing approaches (T-junctions) are simply skipped — no gaps are
        # left in the numbering since it's built by walking only the
        # approaches actually present.
        self.global_lane_offset = {}
        self.total_lanes = 0
        for name in ("north", "south", "east", "west"):
            if name in self.lane_counts:
                self.global_lane_offset[name] = self.total_lanes
                self.total_lanes += self.lane_counts[name]

    def roi_dims(self):
        full = self.half_extent * 2.0
        return full, full

    def approach_len_for(self, name: str) -> float:
        return self.approach_lens.get(name, 0.0)

    def global_lane_id(self, name: str, local_lane_idx: int) -> int:
        if name not in self.global_lane_offset or local_lane_idx < 0:
            return -1
        return self.global_lane_offset[name] + local_lane_idx

    def transform_and_place(self, name: str, points: np.ndarray) -> np.ndarray:
        """points: Nx2 pixel coords inside approach `name`'s SOURCE quad.
        Returns Nx2 coords in shared twin space (origin at half_extent,half_extent)."""
        if name not in self.transformers or points.size == 0:
            return np.zeros((0, 2))
        local = self.transformers[name].transform_points(points)
        return self._place(name, local)

    def _place(self, name: str, local: np.ndarray) -> np.ndarray:
        """Map an approach's LOCAL (lane_x, along) coords into the shared
        twin-space cross layout.

        `lane_x` (after centering below) is measured in the oriented
        SOURCE quad's own "left/right" sense from _orient_source_quad:
        lane_x=0 is that quad's "left" side, lane_x=w is its "right" side,
        as seen by an observer standing at the outer end of the approach
        FACING INTO the junction (the direction of increasing `along`).

        Which physical (compass) side that "left"/"right" corresponds to
        depends on which way the approach itself faces:
          - NORTH approach faces south (into the junction) -> local "left"
            is physically EAST, local "right" is physically WEST.
          - SOUTH approach faces north -> local "left" is physically WEST,
            local "right" is physically EAST.
          - WEST approach faces east -> local "left" is physically NORTH,
            local "right" is physically SOUTH.
          - EAST approach faces west -> local "left" is physically SOUTH,
            local "right" is physically NORTH.
        (Derive this by rotating along_axis by the same -90 degree turn
        _orient_source_quad uses for across_axis, for each compass facing.)

        Twin space uses the same convention as the source image: +x is
        physically east, +y is physically south. So "physically east"
        must map to LARGER twin x, "physically south" to LARGER twin y,
        etc. For SOUTH and WEST, local "right" (lane_x > 0) already lines
        up with "physically east"/"physically south" respectively, so
        `+lane_x` maps directly. For NORTH and EAST, local "right" lines
        up with the physically SMALLER-coordinate side instead (west for
        north, north for east) — so lane_x's sign must be FLIPPED for
        those two approaches, or traffic in the local-left lane render on
        the local-right side of the twin's arm and vice versa (the mirrored
        left/right bug reported for north and east).
        """
        w = self.widths[name]
        approach_len = self.approach_lens[name]
        cx = self.half_extent
        cy = self.half_extent
        lane_x = local[:, 0] - w / 2.0   # center the lane block on 0
        along  = local[:, 1]              # 0 (ROI outer edge) .. approach_len (at junction)

        out = np.zeros_like(local)
        if name == "north":
            out[:, 0] = cx - lane_x   # flipped: local "right" (west) -> smaller twin x
            out[:, 1] = cy - self.junction_half - (approach_len - along)
        elif name == "south":
            out[:, 0] = cx + lane_x
            out[:, 1] = cy + self.junction_half + (approach_len - along)
        elif name == "west":
            out[:, 0] = cx - self.junction_half - (approach_len - along)
            out[:, 1] = cy + lane_x
        elif name == "east":
            out[:, 0] = cx + self.junction_half + (approach_len - along)
            out[:, 1] = cy - lane_x   # flipped: local "right" (north) -> smaller twin y
        else:
            out[:, 0] = cx + lane_x
            out[:, 1] = cy + along
        return out

    def local_points(self, name: str, points: np.ndarray) -> np.ndarray:
        """Return the LOCAL (lane_width x approach_len) transform for an
        approach, before placement — used to compute lane index."""
        if name not in self.transformers or points.size == 0:
            return np.zeros((0, 2))
        return self.transformers[name].transform_points(points)

    def lane_index(self, name: str, local_x: np.ndarray) -> np.ndarray:
        """Given LOCAL x (0..width) for approach `name`, return per-point
        lane indices 0..num_lanes-1, clamped so every detected vehicle
        always lands in a real lane — no gaps, regardless of lane count.

        Lane numbering follows the same physical left-to-right convention
        for every approach, consistent with the corrected _place()/
        lane_polygons_twin_space() geometry below: lane 0 is always the
        physically-leftmost lane as seen by a driver facing into the
        junction on that approach. Local x=0 is that driver's physical
        left only for south/west (see _place's docstring); for north/east
        local x=0 is their physical right, so the index must be mirrored
        (n_lanes-1-idx) for those two to keep numbering physically
        consistent across all four approaches.
        """
        n_lanes = self.lane_counts.get(name, 1)
        w = self.widths.get(name, 1.0)
        lane_w = w / n_lanes
        idx = np.floor(local_x / lane_w).astype(int)
        idx = np.clip(idx, 0, n_lanes - 1)
        if name in ("north", "east"):
            idx = (n_lanes - 1) - idx
        return idx

    def lane_polygons_twin_space(self):
        """Returns a flat list of {"approach", "lane", "points"} rectangles
        (twin-space corner points) for every lane of every configured
        approach, for drawing the cross-shaped lane grid in the twin.

        Uses the same lane_x sign convention as _place() (see its
        docstring): north/east flip the lane_x sign relative to south/west
        so that a given physical (compass) side of the road always renders
        on the same physical side of the twin's cross layout, regardless
        of which approach it belongs to.
        """
        out = []
        cx = cy = self.half_extent
        for name, n_lanes in self.lane_counts.items():
            w = self.widths[name]
            approach_len = self.approach_lens[name]
            lane_w = w / n_lanes
            flip = name in ("north", "east")
            for li in range(n_lanes):
                lx0, lx1 = li * lane_w - w / 2.0, (li + 1) * lane_w - w / 2.0
                pts = []
                for along, lxv in [(0, lx0), (0, lx1),
                                    (approach_len, lx1), (approach_len, lx0)]:
                    lxv_signed = -lxv if flip else lxv
                    if name == "north":
                        pts.append((cx + lxv_signed, cy - self.junction_half - (approach_len - along)))
                    elif name == "south":
                        pts.append((cx + lxv_signed, cy + self.junction_half + (approach_len - along)))
                    elif name == "west":
                        pts.append((cx - self.junction_half - (approach_len - along), cy + lxv_signed))
                    elif name == "east":
                        pts.append((cx + self.junction_half + (approach_len - along), cy + lxv_signed))
                out.append({"approach": name, "lane": li, "points": pts})
        return out

    def junction_box_twin_space(self):
        """Returns the corner points (twin space) of the square central
        junction box, for drawing it distinctly from the approach lanes."""
        cx = cy = self.half_extent
        h = self.junction_half
        return [(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)]


class JunctionTransformer:
    """Handles the shared central overlap region of an intersection (the
    actual crossing box where all approaches physically meet). This is
    calibrated as its own quadrilateral (drawn separately in the ROI
    calibrator) and mapped to the square junction-box footprint that
    IntersectionTransformer already reserves in twin space — so a vehicle
    detected inside the junction quad (turning, queued, or passing through)
    renders in the correct place in the twin without being forced into any
    single approach's lane grid.

    Vehicles here intentionally get NO lane index (-1) and are excluded
    from lane-crossing violation checks: the junction is a shared, laneless
    area by nature (vehicles legitimately cross what would be "lane
    boundaries" while turning), so treating it as its own zone avoids
    generating false lane-crossing alerts for normal turning movements.
    """

    def __init__(self, source: np.ndarray, intersection_transformer: IntersectionTransformer):
        self.polygon = _orient_source_quad(source).astype(np.int32)
        box = intersection_transformer.junction_box_twin_space()  # [NW, NE, SE, SW]
        src = self._orient_by_compass_quadrant(source)  # [NW, NE, SE, SW] pixel-space
        tgt = np.array([
            [box[0][0], box[0][1]], [box[1][0], box[1][1]],
            [box[2][0], box[2][1]], [box[3][0], box[3][1]],
        ], dtype=np.float32)
        self.transformer = ViewTransformer(source=src, target=tgt)

    @staticmethod
    def _orient_by_compass_quadrant(source: np.ndarray) -> np.ndarray:
        """Reorder the junction quad's 4 corners into [NW, NE, SE, SW]
        (matching junction_box_twin_space()'s fixed corner order), using
        each corner's actual compass position relative to the junction's
        own centroid — NOT _orient_source_quad's far/near-left/right
        convention.

        Why this is different from every other quad in this file: every
        approach quad has an unambiguous "direction of travel" (the along-
        road axis), so far/near-left/right is a meaningful, well-defined
        labeling for it. The junction quad has no such axis — it's a
        roughly-square, symmetric box with no intrinsic "forward"
        direction — so far/near-left/right is arbitrary for it (whichever
        edge pair the heuristic happens to call "far" for that particular
        quad's shape), which was silently rotating the junction's mapping
        to an unrelated twin-space corner. That's what caused a vehicle's
        rendered position to visibly jump/reassign to a different lane the
        instant it crossed from an approach into the junction box, even
        though its real-world movement was continuous.

        Fix: classify each of the junction quad's own corners by which
        compass quadrant (NW/NE/SE/SW) it falls in relative to the
        junction's own centroid — dx<0,dy<0 is NW; dx>0,dy<0 is NE; dx>0,
        dy>0 is SE; dx<0,dy>0 is SW (pixel space shares the same +x=east,
        +y=south convention as twin space). This is a direct physical/
        positional classification, not dependent on click order or the
        quad's aspect ratio, and correctly pairs (e.g.) the junction's
        corner nearest where north and west meet with the twin box's own
        NW corner, keeping a turning vehicle's position continuous across
        the approach/junction boundary.
        """
        pts = source.astype(np.float64)
        centroid = pts.mean(axis=0)
        by_quadrant = {}
        for pt in pts:
            dx, dy = pt[0] - centroid[0], pt[1] - centroid[1]
            if dx < 0 and dy < 0:
                by_quadrant["NW"] = pt
            elif dx >= 0 and dy < 0:
                by_quadrant["NE"] = pt
            elif dx >= 0 and dy >= 0:
                by_quadrant["SE"] = pt
            else:
                by_quadrant["SW"] = pt
        # A valid convex quad drawn around a roughly-central point should
        # populate all 4 quadrants exactly once; if calibration noise ever
        # collapses two corners into the same quadrant, fall back to the
        # shape-based heuristic rather than silently dropping a corner.
        if len(by_quadrant) != 4:
            return _orient_source_quad(source)
        return np.array([by_quadrant["NW"], by_quadrant["NE"],
                          by_quadrant["SE"], by_quadrant["SW"]], dtype=np.float32)

    def contains(self, x: float, y: float) -> bool:
        return cv2.pointPolygonTest(self.polygon, (float(x), float(y)), False) >= 0

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        return self.transformer.transform_points(points)


class DividedRoadTransformer:
    """Handles ROI_MODE == "divided": two independently-calibrated
    carriageways (left/right of a median barrier), each with its own
    SOURCE quad and lane count, unified into one shared digital-twin
    coordinate space with a visible gap between them for the median.

    Each side keeps its own ViewTransformer/lane polygons (built exactly
    like the single-carriageway "straight" mode), so a vehicle's lane
    index is always resolved against the correct side's own geometry —
    there is no cross-talk between the two sides' lane grids. This is what
    correctly plots the left-of-barrier and right-of-barrier lanes
    separately instead of forcing one SOURCE quad (and one lane grid) to
    span a barrier that physically breaks the road into two planes.
    """

    def __init__(self, source_left, num_lanes_left, source_right, num_lanes_right,
                 target_height, median_gap):
        self.target_height = target_height
        self.median_gap = median_gap

        self.sides = {}
        for name, source, n_lanes in (
            ("left", source_left, num_lanes_left),
            ("right", source_right, num_lanes_right),
        ):
            src = _mirror_left_right(_orient_source_quad(np.asarray(source)))
            width = max(1.0, n_lanes * (11.0 / 3.0))  # same per-lane width convention as straight mode
            target = np.array([
                [0, 0], [width - 1, 0],
                [width - 1, target_height - 1], [0, target_height - 1],
            ], dtype=np.float32)
            vt = ViewTransformer(source=src, target=target)
            polygon = src.astype(np.int32)  # pixel-space quad, used to test which side a point belongs to
            lane_polys = _build_lane_polygons(src, width, target_height, n_lanes)
            self.sides[name] = {
                "source": src, "width": width, "num_lanes": n_lanes,
                "transformer": vt, "polygon": polygon, "lane_polygons": lane_polys,
            }

        # Shared twin-space x-offset for the right side, so left and right
        # sit side-by-side with `median_gap` real-world units between them.
        self.right_x_offset = self.sides["left"]["width"] + median_gap
        self.total_width = self.right_x_offset + self.sides["right"]["width"]

    def classify_side(self, orig_x: float, orig_y: float):
        """Return "left" or "right" depending on which SOURCE quad the
        given ORIGINAL VIDEO pixel point falls inside. Using an actual
        point-in-polygon test (rather than a fixed image-x threshold) is
        what makes this robust to a median barrier that isn't a vertical
        line in the image (it usually converges/angles with perspective).
        Falls back to whichever side's quad centroid is closer if the
        point lands in neither (e.g. right at the barrier's edge)."""
        pt = (float(orig_x), float(orig_y))
        for name, side in self.sides.items():
            if cv2.pointPolygonTest(side["polygon"], pt, False) >= 0:
                return name
        # Fallback: nearest quad centroid.
        best_name, best_dist = None, None
        for name, side in self.sides.items():
            cx, cy = side["polygon"].mean(axis=0)
            d = (cx - orig_x) ** 2 + (cy - orig_y) ** 2
            if best_dist is None or d < best_dist:
                best_name, best_dist = name, d
        return best_name

    def transform_point(self, side_name: str, point: np.ndarray):
        """Transform ONE pixel point through the given side's homography
        and offset it into shared twin space (right side shifted over by
        right_x_offset so the two carriageways don't overlap)."""
        side = self.sides[side_name]
        local = side["transformer"].transform_points(point.reshape(1, 2))[0]
        if side_name == "right":
            local[0] += self.right_x_offset
        return local

    def lane_index(self, side_name: str, local_x_before_offset: float) -> int:
        side = self.sides[side_name]
        return assign_lane_index(local_x_before_offset, side["width"], side["num_lanes"])

    def lane_polygons_pixel_space(self, side_name: str):
        return self.sides[side_name]["lane_polygons"]


def draw_semi_transparent_box(frame, x1, y1, x2, y2, color=(10, 10, 10), alpha=0.45):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def draw_warning_banner(frame, text: str, vh: int, vw: int, color=(0, 0, 160), y_offset=55):
    banner_y = vh - y_offset
    draw_semi_transparent_box(frame, 0, banner_y, vw, banner_y + 55, color, 0.60)
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.82, 2)
    tx, ty = (vw - tw) // 2, banner_y + 36
    cv2.putText(frame, text, (tx + 2, ty + 2), cv2.FONT_HERSHEY_DUPLEX, 0.82, (0, 0, 0), 2)
    cv2.putText(frame, text, (tx, ty),         cv2.FONT_HERSHEY_DUPLEX, 0.82, (255, 255, 255), 2)


def plot_traffic_data(csv_path):
    print(f"\n[INFO] Generating Plots from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"[ERROR] Could not find {csv_path} to generate plots.")
        return

    frame_data = df.groupby('timestamp_sec').agg({
        'overspeed_flag':    'sum',
        'lane_crossing_flag':'sum',
        'risk_score':        'mean'
    }).reset_index()

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.canvas.manager.set_window_title('Traffic Surveillance Metrics')

    axes[0].plot(frame_data['timestamp_sec'], frame_data['overspeed_flag'], color='red', linewidth=2)
    axes[0].set_title('Count of Overspeeding Vehicles Over Time', fontsize=14, fontweight='bold')
    axes[0].grid(True, linestyle='--', alpha=0.7)

    axes[1].plot(frame_data['timestamp_sec'], frame_data['lane_crossing_flag'], color='purple', linewidth=2)
    axes[1].set_title('Count of Lane Crossings Over Time', fontsize=14, fontweight='bold')
    axes[1].grid(True, linestyle='--', alpha=0.7)

    axes[2].plot(frame_data['timestamp_sec'], frame_data['risk_score'], color='darkorange', linewidth=2)
    axes[2].set_title('Traffic Risk Score Over Time', fontsize=14, fontweight='bold')
    axes[2].set_xlabel('Video Time (Seconds)', fontsize=12)
    axes[2].grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.show()

# --- Main Logic ---
if __name__ == '__main__':
    print("[INFO] Loading Standard YOLO model...")
    model            = YOLO(MODEL_NAME)
    
    print("[INFO] Loading Custom Emergency Model...")
    emergency_model  = YOLO(EMERGENCY_MODEL_PATH)
    video_info       = sv.VideoInfo.from_video_path(video_path=SOURCE_VIDEO_PATH)

    # ROI_MODE == "divided": two independent SOURCE quads/transformers (one
    # per side of the median barrier). ROI_MODE == "intersection": N
    # independent approach quads plus a shared junction-box quad.
    # `view_transformer` stays defined for any code path that still expects
    # a single global transformer (e.g. emergency-lane lookups), pointing at
    # a reasonable default, but all real per-vehicle work below dispatches
    # through the mode-appropriate transformer.
    divided_transformer = None
    intersection_transformer = None
    junction_transformer = None

    if ROI_MODE == "divided":
        divided_transformer = DividedRoadTransformer(
            SOURCE_LEFT, NUM_LANES_LEFT, SOURCE_RIGHT, NUM_LANES_RIGHT,
            DIVIDED_TARGET_HEIGHT, DIVIDED_MEDIAN_GAP,
        )
        view_transformer = divided_transformer.sides["left"]["transformer"]
        # Detection zone = union of both carriageway quads, so vehicles on
        # either side of the barrier are kept (a single convex SOURCE quad
        # can't express "left quad OR right quad" as one polygon test, so
        # PolygonZone is built once per side and a detection passes if
        # either accepts it).
        polygon_zone_left  = sv.PolygonZone(polygon=divided_transformer.sides["left"]["source"])
        polygon_zone_right = sv.PolygonZone(polygon=divided_transformer.sides["right"]["source"])
        lane_polygons = (divided_transformer.sides["left"]["lane_polygons"]
                         + divided_transformer.sides["right"]["lane_polygons"])
        polygon_zone = None
        polygon_zones_by_approach = {}

    elif ROI_MODE == "intersection":
        intersection_transformer = IntersectionTransformer(
            INTERSECTION_APPROACHES, junction_centroid=INTERSECTION_JUNCTION_CENTROID)
        if INTERSECTION_JUNCTION_SOURCE is not None:
            junction_transformer = JunctionTransformer(INTERSECTION_JUNCTION_SOURCE, intersection_transformer)
        # One PolygonZone per approach, plus one for the junction box, so a
        # detection is kept if it falls in ANY approach OR the junction —
        # exactly like the "divided" mode's left-OR-right union, generalized
        # to however many approaches (3 or 4) are actually configured.
        polygon_zones_by_approach = {
            name: sv.PolygonZone(
                polygon=_orient_source_quad(cfg["source"], near_ref=INTERSECTION_JUNCTION_CENTROID))
            for name, cfg in INTERSECTION_APPROACHES.items()
        }
        polygon_zone_junction = (
            sv.PolygonZone(polygon=junction_transformer.polygon)
            if junction_transformer is not None else None
        )
        # No single-quad view_transformer makes sense for an intersection;
        # keep a harmless default so any incidental reference doesn't crash.
        _first_name = next(iter(intersection_transformer.transformers), None)
        view_transformer = (intersection_transformer.transformers[_first_name]
                             if _first_name else None)
        polygon_zone = None
        polygon_zone_left = None
        polygon_zone_right = None
        lane_polygons = []  # intersection lane polygons are drawn in twin space, not pixel space

    else:  # "straight"
        view_transformer = ViewTransformer(source=SOURCE, target=TARGET)
        polygon_zone_left  = None
        polygon_zone_right = None
        polygon_zones_by_approach = {}
        polygon_zone_junction = None
        lane_polygons = LANE_POLYGONS

    # rw_lane_polygons: real-world-space lane polygons sent to the digital
    # twin.
    #  - "straight": lane polygons transformed by the single shared transformer.
    #  - "divided": each side's polygon transformed by ITS OWN transformer,
    #    then the right side is offset by divided_transformer.right_x_offset,
    #    so the twin can draw both carriageways side-by-side with a median gap.
    #  - "intersection": lane polygons come directly from
    #    IntersectionTransformer.lane_polygons_twin_space(), which already
    #    places every approach's lanes into the shared cross/T-shaped twin
    #    space; the junction box itself is sent separately.
    rw_lane_polygons = []
    intersection_lane_meta = []   # parallel list: {"approach","lane"} per rw_lane_polygons entry
    junction_box_polygon = None

    if ROI_MODE == "divided":
        for side_name in ("left", "right"):
            side = divided_transformer.sides[side_name]
            for poly in side["lane_polygons"]:
                pts = side["transformer"].transform_points(poly).astype(float)
                if side_name == "right":
                    pts[:, 0] += divided_transformer.right_x_offset
                rw_lane_polygons.append(pts.tolist())
    elif ROI_MODE == "intersection":
        for entry in intersection_transformer.lane_polygons_twin_space():
            rw_lane_polygons.append([[p[0], p[1]] for p in entry["points"]])
            intersection_lane_meta.append({"approach": entry["approach"], "lane": entry["lane"]})
        if junction_transformer is not None:
            junction_box_polygon = [[p[0], p[1]] for p in intersection_transformer.junction_box_twin_space()]
    else:
        for poly in lane_polygons:
            transformed_poly = view_transformer.transform_points(poly).astype(float).tolist()
            rw_lane_polygons.append(transformed_poly)

    # Instantiate the signal controller.
    #
    # A real intersection wires every lane on the same approach road to one
    # signal head, so it needs an approach-level controller (one light per
    # N/S/E/W arm, single-ring right-of-way) rather than the per-lane
    # controller used for a single straight/divided carriageway.
    if ROI_MODE == "intersection":
        signal_controller = IntersectionSignalController(
            approaches=dict(intersection_transformer.lane_counts),
            fps=video_info.fps,
        )
    else:
        _num_signal_lanes = max(1, len(lane_polygons))
        signal_controller = AdaptiveSignalController(
            num_lanes=_num_signal_lanes,
            fps=video_info.fps,
        )

    # Initialize Trackers and Annotators
    byte_track    = sv.ByteTrack(frame_rate=video_info.fps, track_activation_threshold=CONFIDENCE_THRESHOLD)
    if ROI_MODE in ("divided", "intersection"):
        # Multiple independent zones; a detection is kept if it falls
        # inside ANY of them, since a single convex PolygonZone can't
        # represent "this OR that OR that" region when the quads don't
        # overlap (divided: either side of the median; intersection: any
        # approach or the junction).
        polygon_zone = None
    else:
        polygon_zone = sv.PolygonZone(polygon=SOURCE)

    bounding_box_annotator = sv.BoxAnnotator(
        color=CUSTOM_PALETTE, color_lookup=sv.ColorLookup.CLASS, thickness=BOX_THICKNESS)
    trace_annotator = sv.TraceAnnotator(
        color=CUSTOM_PALETTE, color_lookup=sv.ColorLookup.CLASS, thickness=BOX_THICKNESS,
        trace_length=video_info.fps * 2, position=sv.Position.BOTTOM_CENTER)

    # Data Structures
    coordinates          = defaultdict(lambda: deque(maxlen=int(video_info.fps)))
    unique_vehicles      = set()
    track_current_lane   = {}
    track_lane_crossings = defaultdict(int)
    track_lane_cross_timer = defaultdict(int)
    track_all_speeds     = defaultdict(list)
    track_classes        = {}
    track_first_frame    = {}
    track_last_frame     = {}

    HISTORY_WINDOW_SEC = 10
    PREDICTION_HORIZON_SEC = 5
    global_density_history = deque(maxlen=int(video_info.fps * HISTORY_WINDOW_SEC))
    global_risk_history = deque(maxlen=int(video_info.fps * HISTORY_WINDOW_SEC))

    lane_cross_banner_frames = 0
    frame_generator = sv.get_video_frames_generator(source_path=SOURCE_VIDEO_PATH)

    logged_emergency_vehicles = set()

    # Open Video Sink and Metrics
    per_frame_csv_data = [] 
    
    with open(CSV_FRAME_METRICS, "w", newline="") as f_metrics, \
         sv.VideoSink(TARGET_VIDEO_PATH, video_info) as sink:

        w_metrics = csv.writer(f_metrics)
        w_metrics.writerow([
            "frame", "timestamp_sec", "live_vehicles", 
            "pred_vehicles_5s",  
            "overspeeding_vehicles", "lane_crossings", 
            "speed_variation", "risk_score", "pred_risk_score_5s"
        ])

        for frame_idx, frame in tqdm(enumerate(frame_generator, start=1), total=video_info.total_frames):
            ts     = frame_idx / video_info.fps
            
            # 1. Standard Model Inference
            result = model(frame, imgsz=MODEL_RESOLUTION, verbose=False)[0]
            detections = sv.Detections.from_ultralytics(result)
            detections = detections[detections.confidence > CONFIDENCE_THRESHOLD]
            valid_classes = [2, 3, 5, 7]  # Cars, Motorcycles, Buses, Trucks
            detections = detections[np.isin(detections.class_id, valid_classes)]

            if ROI_MODE == "divided":
                in_left  = polygon_zone_left.trigger(detections)
                in_right = polygon_zone_right.trigger(detections)
                detections = detections[in_left | in_right]
            elif ROI_MODE == "intersection":
                keep_mask = np.zeros(len(detections), dtype=bool)
                for zone in polygon_zones_by_approach.values():
                    keep_mask |= zone.trigger(detections)
                if polygon_zone_junction is not None:
                    keep_mask |= polygon_zone_junction.trigger(detections)
                detections = detections[keep_mask]
            else:
                detections = detections[polygon_zone.trigger(detections)]

            detections = detections.with_nms(IOU_THRESHOLD)
            detections = byte_track.update_with_detections(detections=detections)

            # 2. Emergency Model Inference
            em_result = emergency_model(frame, imgsz=640, verbose=False)[0]
            em_detections = sv.Detections.from_ultralytics(em_result)
            em_detections = em_detections[em_detections.confidence > 0.75] 
            em_detections = em_detections.with_nms(0.3)
            em_detections = em_detections[np.isin(em_detections.class_id, [0, 1, 2])]
            
            # Intercept and Upgrade Tracker IDs
            for em_i in range(len(em_detections)):
                em_bbox = em_detections.xyxy[em_i]
                em_cx = (em_bbox[0] + em_bbox[2]) / 2
                em_cy = (em_bbox[1] + em_bbox[3]) / 2
                
                for std_i in range(len(detections)):
                    std_bbox = detections.xyxy[std_i]
                    if std_bbox[0] <= em_cx <= std_bbox[2] and std_bbox[1] <= em_cy <= std_bbox[3]:
                        matched_tid = detections.tracker_id[std_i]
                        em_cls_id = em_detections.class_id[em_i]
                        track_classes[matched_tid] = em_result.names[em_cls_id].upper()
                        break

            unique_vehicles.update(detections.tracker_id)

            points    = detections.get_anchors_coordinates(anchor=sv.Position.BOTTOM_CENTER)

            # vehicle_zone: which region each vehicle is in.
            #   "divided"      -> "left" | "right"
            #   "intersection" -> approach name ("north"/"south"/"east"/"west") | "junction"
            #   "straight"     -> None (single shared ROI)
            if ROI_MODE == "divided":
                rw_points = np.zeros((len(points), 2), dtype=float)
                vehicle_zone = []
                for i, pt in enumerate(points):
                    side_name = divided_transformer.classify_side(pt[0], pt[1])
                    vehicle_zone.append(side_name)
                    rw_points[i] = divided_transformer.transform_point(side_name, np.asarray(pt))
                rw_points = rw_points.astype(int)

            elif ROI_MODE == "intersection":
                rw_points = np.zeros((len(points), 2), dtype=float)
                vehicle_zone = []
                for i, pt in enumerate(points):
                    pxx, pyy = float(pt[0]), float(pt[1])
                    matched_approach = None
                    for name, zone_cfg in INTERSECTION_APPROACHES.items():
                        poly = _orient_source_quad(
                            zone_cfg["source"], near_ref=INTERSECTION_JUNCTION_CENTROID).astype(np.int32)
                        if cv2.pointPolygonTest(poly, (pxx, pyy), False) >= 0:
                            matched_approach = name
                            break
                    if matched_approach is not None:
                        vehicle_zone.append(matched_approach)
                        placed = intersection_transformer.transform_and_place(
                            matched_approach, np.asarray(pt).reshape(1, 2))
                        rw_points[i] = placed[0]
                    elif junction_transformer is not None and junction_transformer.contains(pxx, pyy):
                        vehicle_zone.append("junction")
                        placed = junction_transformer.transform_points(np.asarray(pt).reshape(1, 2))
                        rw_points[i] = placed[0]
                    else:
                        # Detection was kept by the union zone-trigger above
                        # but doesn't fall cleanly inside any single approach
                        # or the junction polygon (can happen right at a
                        # boundary) — treat as junction/unclassified rather
                        # than dropping it, so the twin doesn't lose it.
                        vehicle_zone.append("junction" if junction_transformer is not None else None)
                        if junction_transformer is not None:
                            placed = junction_transformer.transform_points(np.asarray(pt).reshape(1, 2))
                            rw_points[i] = placed[0]
                        else:
                            rw_points[i] = [intersection_transformer.half_extent,
                                             intersection_transformer.half_extent]
                rw_points = rw_points.astype(int)

            else:
                rw_points = view_transformer.transform_points(points=points).astype(int)
                vehicle_zone = [None] * len(points)

            current_frame_speeds = []
            overspeeding_now     = set()
            lane_crossing_now    = set()
            custom_labels_data   = []
            color_indices        = []
            vehicle_positions    = []
            
            # Per-vehicle analysis
            for i in range(len(detections)):
                tracker_id = detections.tracker_id[i]
                class_id   = detections.class_id[i]
                bbox       = detections.xyxy[i]
                orig_cx    = int((bbox[0] + bbox[2]) // 2)
                orig_cy    = int(bbox[3])
                
                if track_classes.get(tracker_id, "") not in EMERGENCY_CLASSES:
                    class_name = result.names[class_id].capitalize()
                    track_classes[tracker_id] = class_name
                else:
                    class_name = track_classes[tracker_id]
                track_first_frame.setdefault(tracker_id, frame_idx)
                track_last_frame[tracker_id] = frame_idx

                # Lane Crossing Logic
                # NOTE: previously this used cv2.pointPolygonTest against the
                # image-space lane_polygons, independently of the rw_points
                # (real-world x) used below for the digital-twin payload. If
                # the calibrated SOURCE quad didn't perfectly cover every
                # configured lane in pixel space (or NUM_ROAD_LANES didn't
                # match the true lane count), a vehicle could get a valid
                # rw_x/rw_y for the twin but STILL fail every polygon test
                # (current_lane_idx = -1) — it would render in the twin
                # floating between lanes with no lane membership, which is
                # exactly the "gap between lane 3 and 4" artifact. Deriving
                # the lane index from the SAME rw_points x-coordinate that
                # is emitted to the twin guarantees the two always agree,
                # for any NUM_ROAD_LANES.
                #
                # In "intersection" mode, a vehicle inside the JUNCTION BOX
                # gets NO lane index (-1) by design — see JunctionTransformer's
                # docstring: it's a shared, laneless area, so it's excluded
                # from lane-crossing checks entirely (no false positives from
                # normal turning movements), and only counted for
                # occupancy/vehicle-count purposes.
                zone_name = vehicle_zone[i]
                global_lane_idx = -1

                if ROI_MODE == "divided":
                    local_x = float(rw_points[i][0])
                    if zone_name == "right":
                        local_x -= divided_transformer.right_x_offset
                    current_lane_idx = divided_transformer.lane_index(zone_name, local_x)
                    global_lane_idx = current_lane_idx  # signal controller keys on (side,lane) below

                elif ROI_MODE == "intersection":
                    if zone_name == "junction" or zone_name is None:
                        current_lane_idx = -1
                    else:
                        local_pt = intersection_transformer.local_points(
                            zone_name, np.asarray(points[i]).reshape(1, 2))
                        local_x = local_pt[0][0] if len(local_pt) else 0.0
                        lane_idx_arr = intersection_transformer.lane_index(zone_name, np.array([local_x]))
                        current_lane_idx = int(lane_idx_arr[0])
                        global_lane_idx = intersection_transformer.global_lane_id(zone_name, current_lane_idx)

                else:
                    current_lane_idx = assign_lane_index(float(rw_points[i][0]), TARGET_WIDTH, NUM_ROAD_LANES) \
                        if lane_polygons else -1
                    global_lane_idx = current_lane_idx

                # Lane-crossing checks are skipped entirely for vehicles with
                # no lane index (intersection junction box, or any zone that
                # failed to resolve a lane) — there is no meaningful "lane"
                # for them to have crossed out of.
                if current_lane_idx != -1:
                    if tracker_id in track_current_lane and track_current_lane[tracker_id] != current_lane_idx:
                        # Guard against a spurious "crossing" when a vehicle's
                        # PREVIOUS lane reading came from a different approach
                        # (e.g. it just left the junction box and re-entered
                        # a different approach's lane grid, which isn't a
                        # same-lane-grid crossing at all).
                        prev_zone = track_current_lane.get((tracker_id, "zone"))
                        if ROI_MODE != "intersection" or prev_zone == zone_name:
                            lane_crossing_now.add(tracker_id)
                            track_lane_crossings[tracker_id] += 1
                            track_lane_cross_timer[tracker_id] = int(video_info.fps * 1.0)
                    track_current_lane[tracker_id] = current_lane_idx
                    track_current_lane[(tracker_id, "zone")] = zone_name
                elif ROI_MODE == "intersection":
                    # Entering the junction box: drop any stale "current
                    # lane" so re-entering an approach afterwards is treated
                    # as a fresh lane assignment, not a crossing.
                    track_current_lane.pop(tracker_id, None)
                    track_current_lane.pop((tracker_id, "zone"), None)

                is_displaying_lane_cross = track_lane_cross_timer[tracker_id] > 0

                # Speed Logic
                coordinates[tracker_id].append(rw_points[i][1])
                speed = 0.0
                if len(coordinates[tracker_id]) >= video_info.fps / 2:
                    dist         = abs(coordinates[tracker_id][-1] - coordinates[tracker_id][0])
                    time_elapsed = len(coordinates[tracker_id]) / video_info.fps
                    speed        = (dist / time_elapsed) * 3.6

                current_frame_speeds.append(speed)
                track_all_speeds[tracker_id].append(speed)

                is_overspeed = speed > SPEED_LIMIT
                if is_overspeed:
                    overspeeding_now.add(tracker_id)

                # Append to Digital Twin Data
                vehicle_positions.append({
                    "id": int(tracker_id),
                    "class": class_name,
                    "x": float(rw_points[i][0]),
                    "y": float(rw_points[i][1]),
                    "lane": int(current_lane_idx),
                    "side": zone_name,   # "left"|"right" (divided) | approach name|"junction" (intersection) | None
                    "speed": float(round(speed, 2)),  
                    "overspeeding": bool(is_overspeed),
                    "lane_crossing": bool(is_displaying_lane_cross)
                })

                # Color Priority
                is_emergency = class_name in EMERGENCY_CLASSES
                if is_emergency:
                    speed_text, color_idx, draw_color = f"{int(speed)} km/h", 3, (0, 165, 255)
                elif is_displaying_lane_cross:
                    speed_text, color_idx, draw_color = f"{int(speed)} km/h", 2, COLOR_PURPLE
                    track_lane_cross_timer[tracker_id] -= 1
                elif is_overspeed:
                    speed_text, color_idx, draw_color = f"{int(speed)} km/h", 1, COLOR_RED
                else:
                    speed_text  = f"{int(speed)} km/h" if speed > 0 else "Calc..."
                    color_idx, draw_color = 0, COLOR_GREEN

                color_indices.append(color_idx)
                custom_labels_data.append((bbox, class_name, speed_text, draw_color))

            if len(detections) > 0:
                detections.class_id = np.array(color_indices)

            # Risk, Congestion & Trend Prediction Calculation
            active_tracks = len(detections)
            global_density_history.append(active_tracks)
            
            if active_tracks < CONGESTION_THRESHOLDS["low"]:
                cong_str, c_val, cong_color = "Low",    1, COLOR_GREEN
            elif active_tracks < CONGESTION_THRESHOLDS["medium"]:
                cong_str, c_val, cong_color = "Medium", 2, (0, 165, 255)
            else:
                cong_str, c_val, cong_color = "High",   3, COLOR_RED

            speed_var  = np.std(current_frame_speeds) if len(current_frame_speeds) > 1 else 0.0
            risk_score = (RISK_WEIGHTS["alpha"] * active_tracks +
                          RISK_WEIGHTS["beta"]  * speed_var     +
                          RISK_WEIGHTS["gamma"] * c_val)

            global_risk_history.append(risk_score)

            # Trend Prediction Logic 
            predicted_density = active_tracks
            pred_cong_str = cong_str
            pred_cong_color = cong_color

            if len(global_density_history) > int(video_info.fps * 3):
                y_data = list(global_density_history)
                x_data = np.arange(len(y_data))
                m, c = np.polyfit(x_data, y_data, 1)
                future_x = len(y_data) + int(video_info.fps * PREDICTION_HORIZON_SEC)
                predicted_density = max(0, int(m * future_x + c))

                if predicted_density < CONGESTION_THRESHOLDS["low"]:
                    pred_cong_str, pred_cong_color = "Low", COLOR_GREEN
                elif predicted_density < CONGESTION_THRESHOLDS["medium"]:
                    pred_cong_str, pred_cong_color = "Medium", (0, 165, 255)
                else:
                    pred_cong_str, pred_cong_color = "High", COLOR_RED
                
            predicted_risk = risk_score
            risk_trend = "Stable"

            if len(global_risk_history) > int(video_info.fps * 3):
                y_risk = list(global_risk_history)
                x_risk = np.arange(len(y_risk))
                m_risk, c_risk = np.polyfit(x_risk, y_risk, 1)
                future_frame = len(y_risk) + int(video_info.fps * PREDICTION_HORIZON_SEC)
                predicted_risk = max(0, float(m_risk * future_frame + c_risk))

                if predicted_risk > risk_score + 1.0:
                    risk_trend = "Increasing"
                elif predicted_risk < risk_score - 1.0:
                    risk_trend = "Decreasing"
                else:
                    risk_trend = "Stable"

            # Unified Emergency Tracking
            emergency_detected = False
            emergency_lane_idx = -1     # numeric lane id — only meaningful for straight/divided mode
            emergency_approach = None   # approach name — only meaningful for intersection mode
            em_class_name = "None"
            current_em_tracker_id = None 
            
            for i in range(len(detections)):
                t_id = detections.tracker_id[i]
                if track_classes.get(t_id, "") in EMERGENCY_CLASSES:
                    emergency_detected = True
                    em_class_name = track_classes[t_id]
                    if ROI_MODE == "intersection":
                        zname = vehicle_positions[i]["side"]
                        emergency_approach = zname if zname not in (None, "junction") else None
                    else:
                        emergency_lane_idx = track_current_lane.get(t_id, -1)
                        if isinstance(emergency_lane_idx, str):
                            emergency_lane_idx = -1
                    current_em_tracker_id = t_id
                    break

            # Decision Recommendation Engine
            recommendations = []
            
            if emergency_detected:
                recommendations.append(f"URGENT: Emergency Priority ({em_class_name})")
                recommendations.append("Recommend Alternate Routing")
            elif pred_cong_str == "High" or (risk_trend == "Increasing" and active_tracks >= CONGESTION_THRESHOLDS["medium"]):
                recommendations.append("Issue Congestion Alert")
                recommendations.append("Recommend Alternate Routing")
            elif predicted_risk >= RISK_WEIGHTS["gamma"] * 3:
                recommendations.append("Issue Erratic Traffic / Speed Alert")
            elif pred_cong_str == "Medium":
                recommendations.append("Increase Green Duration")
            elif pred_cong_str == "Low":
                recommendations.append("Reduce Green Duration")
            else:
                recommendations.append("Maintain Nominal Timing")

            # Write per-frame data to Memory Buffer
            for i in range(len(detections)):
                t_id = detections.tracker_id[i]
                per_frame_csv_data.append({
                    "frame": frame_idx, "ts": ts, "t_id": t_id,
                    "speed": current_frame_speeds[i],
                    "over": int(t_id in overspeeding_now),
                    "lane": int(t_id in lane_crossing_now),
                    "risk": risk_score
                })

            # Adaptive Signal Update
            # Bucket vehicles by the SAME resolved lane index already stored
            # in vehicle_positions[i]["lane"] (assign_lane_index / intersection
            # lane_index, driven by rw_x), instead of re-running an
            # independent pointPolygonTest here. Previously this loop could
            # disagree with the lane used for the digital twin, silently
            # excluding vehicles from a lane's stats even though the twin
            # placed them inside it — another symptom of the same
            # lane/polygon desync that caused the visible lane-3/4 gap.
            # Works for any NUM_ROAD_LANES.
            #
            # In "divided" mode, `lane` is relative to each vehicle's OWN
            # side (0..num_lanes-1 per side), so left-lane-0 and
            # right-lane-0 share the same numeric value — bucketing by
            # `lane` alone would silently merge stats from both
            # carriageways into one bucket. Build a flat list of
            # (side, lane) keys instead, in the same left-then-right order
            # `lane_polygons` was concatenated in, so each side's lanes get
            # their own independent LaneStats entry (and their own signal
            # phase) as required for two physically separate carriageways.
            #
            # In "intersection" mode, `lane` is likewise relative to each
            # vehicle's own APPROACH (0..num_lanes-1 per approach), so the
            # flat bucket key is (approach, local_lane) — walked in the
            # same fixed N,S,E,W / cumulative order used to build
            # intersection_transformer.global_lane_offset, so lane_idx here
            # always matches the GLOBAL flat lane id fed to
            # AdaptiveSignalController. Vehicles inside the junction box
            # (side == "junction", lane == -1) are excluded from every
            # per-lane bucket — they're shared/laneless by design — but are
            # still counted in active_tracks/vehicle_count overall.
            lane_stats_list = []

            if ROI_MODE == "intersection":
                for approach_name in signal_controller.cycle_order:
                    approach_speeds = []
                    approach_overspeed = 0
                    approach_cross = 0
                    for i in range(len(detections)):
                        t_id = detections.tracker_id[i]
                        if vehicle_positions[i]["side"] != approach_name:
                            continue
                        approach_speeds.append(current_frame_speeds[i])
                        if t_id in overspeeding_now:
                            approach_overspeed += 1
                        if t_id in lane_crossing_now:
                            approach_cross += 1

                    n_in_approach = len(approach_speeds)
                    avg_spd_ap = float(np.mean(approach_speeds)) if n_in_approach else 0.0
                    std_spd_ap = float(np.std(approach_speeds)) if n_in_approach > 1 else 0.0

                    if n_in_approach < CONGESTION_THRESHOLDS["low"]:
                        ap_cong = "low"
                    elif n_in_approach < CONGESTION_THRESHOLDS["medium"]:
                        ap_cong = "medium"
                    else:
                        ap_cong = "high"

                    lane_stats_list.append(LaneStats(
                        lane_id=approach_name,
                        vehicle_count=n_in_approach,
                        avg_speed_kmh=avg_spd_ap,
                        speed_std_kmh=std_spd_ap,
                        congestion_level=ap_cong,
                        lane_crossing_count=approach_cross,
                        overspeed_count=approach_overspeed,
                    ))
                lane_keys = []
            elif ROI_MODE == "divided":
                lane_keys = (
                    [("left", i) for i in range(divided_transformer.sides["left"]["num_lanes"])]
                    + [("right", i) for i in range(divided_transformer.sides["right"]["num_lanes"])]
                )
            else:
                lane_keys = [(None, i) for i in range(len(lane_polygons))]

            for lane_idx, (side_key, local_lane_idx) in enumerate(lane_keys):
                lane_vehicle_speeds  = []
                lane_overspeed_count = 0
                lane_cross_count     = 0

                for i in range(len(detections)):
                    t_id = detections.tracker_id[i]
                    if vehicle_positions[i]["lane"] != local_lane_idx:
                        continue
                    if ROI_MODE == "divided" and vehicle_positions[i]["side"] != side_key:
                        continue
                    lane_vehicle_speeds.append(current_frame_speeds[i])
                    if t_id in overspeeding_now:
                        lane_overspeed_count += 1
                    if t_id in lane_crossing_now:
                        lane_cross_count += 1

                n_in_lane  = len(lane_vehicle_speeds)
                avg_spd_ln = float(np.mean(lane_vehicle_speeds)) if n_in_lane else 0.0
                std_spd_ln = float(np.std(lane_vehicle_speeds))  if n_in_lane > 1 else 0.0

                if n_in_lane < CONGESTION_THRESHOLDS["low"]:
                    ln_cong = "low"
                elif n_in_lane < CONGESTION_THRESHOLDS["medium"]:
                    ln_cong = "medium"
                else:
                    ln_cong = "high"

                lane_stats_list.append(LaneStats(
                    lane_id             = lane_idx,
                    vehicle_count       = n_in_lane,
                    avg_speed_kmh       = avg_spd_ln,
                    speed_std_kmh       = std_spd_ln,
                    congestion_level    = ln_cong,
                    lane_crossing_count = lane_cross_count,
                    overspeed_count     = lane_overspeed_count,
                ))

            if not lane_stats_list:
                lane_stats_list.append(LaneStats(
                    lane_id=0,
                    vehicle_count    = active_tracks,
                    avg_speed_kmh    = float(np.mean(current_frame_speeds)) if current_frame_speeds else 0.0,
                    speed_std_kmh    = float(np.std(current_frame_speeds))  if len(current_frame_speeds) > 1 else 0.0,
                    congestion_level = cong_str.lower(),
                ))

            signal_controller.update(frame_idx, lane_stats_list)
            signal_status = signal_controller.get_display_status()

            # Emergency Vehicle Priority Override
            if emergency_detected and ROI_MODE == "intersection" and emergency_approach is not None:
                signal_controller.force_green(emergency_approach)
                signal_status = signal_controller.get_display_status()

                if current_em_tracker_id not in logged_emergency_vehicles:
                    log_entry = (f"Frame {frame_idx} (Time: {ts:.1f}s) - OVERRIDE ACTIVATED: "
                                 f"{em_class_name} (ID: {current_em_tracker_id}) on {emergency_approach.upper()} approach\n")
                    print(f"\n[ALERT] {log_entry.strip()}")
                    with open("emergency_activation_log.txt", "a") as f_log:
                        f_log.write(log_entry)
                    logged_emergency_vehicles.add(current_em_tracker_id)

            elif emergency_detected and ROI_MODE != "intersection" and emergency_lane_idx != -1:
                signal_controller.force_green(emergency_lane_idx)
                signal_status = signal_controller.get_display_status()
                
                if current_em_tracker_id not in logged_emergency_vehicles:
                    log_entry = f"Frame {frame_idx} (Time: {ts:.1f}s) - OVERRIDE ACTIVATED: {em_class_name} (ID: {current_em_tracker_id}) in Lane {emergency_lane_idx + 1}\n"
                    print(f"\n[ALERT] {log_entry.strip()}")
                    with open("emergency_activation_log.txt", "a") as f_log:
                        f_log.write(log_entry)
                    logged_emergency_vehicles.add(current_em_tracker_id)
            
            # Fallback override: force green for most congested lane if stuck on red
            elif lane_stats_list:
                heaviest = max(lane_stats_list, key=lambda s: s.vehicle_count)
                if (heaviest.congestion_level == "high" and signal_status.get(heaviest.lane_id, {}).get("color") == "RED"):
                    signal_controller.force_green(heaviest.lane_id)
                    signal_status = signal_controller.get_display_status()

            if ROI_MODE == "divided":
                _roi_w = divided_transformer.total_width
                _roi_h = DIVIDED_TARGET_HEIGHT
                _median_gap = divided_transformer.median_gap
                _median_x = divided_transformer.sides["left"]["width"]  # left edge of the median band
                _junction_box = None
            elif ROI_MODE == "intersection":
                _roi_w, _roi_h = intersection_transformer.roi_dims()
                _median_gap = None
                _median_x = None
                _junction_box = junction_box_polygon
            else:
                _roi_w = TARGET_WIDTH
                _roi_h = TARGET_HEIGHT
                _median_gap = None
                _median_x = None
                _junction_box = None

            current_state = {
                "frame": frame_idx,
                "timestamp": round(ts, 2),
                "vehicle_count": active_tracks,
                "congestion": cong_str,
                "risk_level": round(risk_score, 2),
                "emergency_status": em_class_name if emergency_detected else "None",
                "signal_phases": signal_status,
                "roi_type": ROI_MODE,          # "straight" | "intersection" | "divided" — tells the twin which layout to draw
                "roi_width": _roi_w,
                "roi_height": _roi_h,
                "median_gap": _median_gap,     # real-world units; only set for "divided" mode
                "median_x": _median_x,         # x-position (real-world units) where the median band starts
                "junction_box": _junction_box, # twin-space quad for the intersection's shared crossing area; only set for "intersection" mode
                "lane_count": len(lane_polygons) if ROI_MODE != "intersection" else intersection_transformer.total_lanes,
                "lanes": rw_lane_polygons,
                # Parallel array to "lanes": which approach (and local lane
                # index within that approach) each lane polygon belongs to.
                # "lanes" is a flat list with one polygon per LANE (not per
                # approach), so the digital twin needs this to know which
                # polygons to group together when drawing one traffic-light
                # head per approach — without it, the twin has no reliable
                # way to tell where one approach's lanes end and the next
                # approach's begin.
                "lane_meta": intersection_lane_meta if ROI_MODE == "intersection" else [],
                "approaches": (
                    [{
                        "name": n,
                        "num_lanes": intersection_transformer.lane_counts[n],
                        "signal_color": signal_status.get(n, {}).get("color", "RED"),
                        "signal_remaining": signal_status.get(n, {}).get("remaining", 0.0),
                    }
                     for n in ("north", "south", "east", "west")
                     if n in intersection_transformer.lane_counts]
                    if ROI_MODE == "intersection" else []
                ),
                "vehicles": vehicle_positions
            }

            try:
                with open("live_state.json", "w") as f_json:
                    json.dump(current_state, f_json)
            except Exception:
                pass
                
            # --- Drawing & Annotation ---
            annotated_frame = frame.copy()

            if ROI_MODE == "intersection":
                # Draw each approach's own pixel-space lane grid (computed
                # fresh per-approach since intersection lane polygons aren't
                # pre-flattened into one pixel-space list the way straight/
                # divided lane_polygons are).
                for name, cfg in INTERSECTION_APPROACHES.items():
                    n_lanes = cfg["num_lanes"]
                    approach_len = cfg["length"]
                    width = intersection_transformer.widths[name]
                    approach_polys = _build_lane_polygons(
                        _orient_source_quad(cfg["source"], near_ref=INTERSECTION_JUNCTION_CENTROID),
                        width, approach_len, n_lanes)
                    for j, poly in enumerate(approach_polys):
                        cv2.polylines(annotated_frame, [poly], isClosed=True,
                                      color=(255, 255, 255), thickness=1, lineType=cv2.LINE_AA)
                        cv2.putText(annotated_frame, f"{name[0].upper()}{j+1}", tuple(poly[0]),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                if junction_transformer is not None:
                    cv2.polylines(annotated_frame, [junction_transformer.polygon], isClosed=True,
                                  color=(0, 200, 255), thickness=2, lineType=cv2.LINE_AA)
                    cv2.putText(annotated_frame, "JUNCTION", tuple(junction_transformer.polygon[0]),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)
            else:
                for j, poly in enumerate(lane_polygons):
                    cv2.polylines(annotated_frame, [poly], isClosed=True,
                                  color=(255, 255, 255), thickness=1, lineType=cv2.LINE_AA)
                    cv2.putText(annotated_frame, f"L{j+1}", tuple(poly[0]),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            annotated_frame = trace_annotator.annotate(scene=annotated_frame, detections=detections)
            annotated_frame = bounding_box_annotator.annotate(scene=annotated_frame, detections=detections)

            font = cv2.FONT_HERSHEY_SIMPLEX
            for bbox, c_name, s_text, s_color in custom_labels_data:
                x1, y1, x2, y2 = bbox
                (w1, h1), _ = cv2.getTextSize(c_name,  font, TEXT_SCALE, TEXT_THICKNESS)
                (w2, h2), _ = cv2.getTextSize(s_text,  font, TEXT_SCALE, TEXT_THICKNESS)
                box_width  = max(w1, w2) + 10
                box_height = h1 + h2 + 15
                label_x    = int(x1)
                label_y    = int(y1) - box_height if int(y1) - box_height > 0 else int(y1)
                cv2.rectangle(annotated_frame,
                              (label_x, label_y),
                              (label_x + box_width, label_y + box_height), (0, 0, 0), -1)
                cv2.putText(annotated_frame, c_name,
                            (label_x + 5, label_y + h1 + 5),
                            font, TEXT_SCALE, (255, 255, 255), TEXT_THICKNESS, cv2.LINE_AA)
                cv2.putText(annotated_frame, s_text,
                            (label_x + 5, label_y + h1 + h2 + 10),
                            font, TEXT_SCALE, s_color, TEXT_THICKNESS, cv2.LINE_AA)

            # VISUALIZATION DASHBOARD
            draw_semi_transparent_box(annotated_frame, 0, 0, 360, 350) 
            cv2.putText(annotated_frame, "TRAFFIC MONITOR & RISK", (8, 20),
                        font, 0.48, (200, 200, 200), 1)
            cv2.line(annotated_frame, (8, 26), (352, 26), (100, 100, 100), 1)
            cv2.putText(annotated_frame, f"Live Vehicles: {active_tracks} | Total: {len(unique_vehicles)}",
                        (8, 50), font, 0.50, (255, 255, 255), 1)
            cv2.putText(annotated_frame, f"Congestion   : {cong_str}",
                        (8, 75), font, 0.50, cong_color, 1)
            cv2.putText(annotated_frame, f"Risk Score   : {risk_score:.1f}",
                        (8, 100), cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 120, 255), 1)

            n_over = len(overspeeding_now)
            n_lane = len(lane_crossing_now)

            w_metrics.writerow([
                frame_idx, round(ts, 3), active_tracks, predicted_density, 
                n_over, n_lane, round(speed_var, 3), round(risk_score, 3), round(predicted_risk, 3) 
            ])

            cv2.putText(annotated_frame, f"Overspeeding : {n_over}",
                        (8, 135), font, 0.50, COLOR_RED if n_over > 0 else (180, 180, 180), 1)
            cv2.putText(annotated_frame, f"Lane Crosses : {n_lane}",
                        (8, 160), font, 0.50, COLOR_PURPLE if n_lane > 0 else (180, 180, 180), 1)

            cv2.putText(annotated_frame, f"Pred Density : {predicted_density} (+{PREDICTION_HORIZON_SEC}s)",
                        (8, 195), font, 0.50, (255, 255, 255), 1)
            cv2.putText(annotated_frame, f"Pred Congest : {pred_cong_str}",
                        (8, 220), font, 0.50, pred_cong_color, 1)
            cv2.putText(annotated_frame, f"Risk Trend   : {risk_trend}",
                        (8, 120), cv2.FONT_HERSHEY_DUPLEX, 0.50, (255, 255, 255), 1)
            cv2.putText(annotated_frame, f"Pred Risk    : {predicted_risk:.1f}",
                        (8, 245), font, 0.50, (0, 120, 255), 1)

            cv2.putText(annotated_frame, "RECOMMENDATIONS:", (8, 280), font, 0.50, (200, 200, 200), 1)
            for r_idx, rec in enumerate(recommendations[:2]):
                cv2.putText(annotated_frame, f"- {rec}", (8, 305 + (r_idx * 20)), font, 0.45, (0, 255, 255), 1)

            cv2.circle(annotated_frame, (10,  365), 5, COLOR_GREEN,  -1)
            cv2.putText(annotated_frame, "Norm", (18,  369), font, 0.38, COLOR_GREEN,  1)
            cv2.circle(annotated_frame, (75,  365), 5, COLOR_RED,   -1)
            cv2.putText(annotated_frame, "Spd",  (83,  369), font, 0.38, COLOR_RED,   1)
            cv2.circle(annotated_frame, (130, 365), 5, COLOR_PURPLE, -1)
            cv2.putText(annotated_frame, "Lane", (138, 369), font, 0.38, COLOR_PURPLE, 1)

            if ROI_MODE == "intersection":
                draw_intersection_signal_hud(annotated_frame, signal_status,
                                              signal_controller.cycle_order, x=0, y=395)
            else:
                draw_signal_hud(annotated_frame, signal_status, x=0, y=395)

            vw, vh = video_info.resolution_wh
            if active_tracks > HIGH_DENSITY_THRESHOLD:
                draw_warning_banner(annotated_frame, f"!! HIGH DENSITY — {active_tracks} VEHICLES !!",
                                    vh, vw, color=(0, 100, 255), y_offset=235)
            if n_over > 0:
                draw_warning_banner(annotated_frame, f"!! OVERSPEED ALERT — {n_over} VEHICLE(S) !!",
                                    vh, vw, color=(0, 0, 160), y_offset=175)

            if n_lane > 0:
                lane_cross_banner_frames = int(video_info.fps * 1.0)
            if lane_cross_banner_frames > 0:
                draw_warning_banner(annotated_frame, "!! ILLEGAL LANE CROSSING !!",
                                    vh, vw, color=(160, 0, 160), y_offset=115)
                lane_cross_banner_frames -= 1

            sink.write_frame(annotated_frame)
            cv2.imwrite("current_frame.jpg", annotated_frame)
            
    # --- Post-Processing (Summary CSV & Plots) ---
    print("\n[INFO] Retroactively generating Per-Frame CSV...")
    with open(CSV_PER_FRAME, "w", newline="") as f_frame:
        w_frame = csv.writer(f_frame)
        w_frame.writerow([
            "frame", "timestamp_sec", "track_id", "vehicle_class",
            "speed_kmh", "overspeed_flag", "lane_crossing_flag", "risk_score"
        ])
        for row in per_frame_csv_data:
            final_class = track_classes.get(row["t_id"], "Unknown")
            w_frame.writerow([
                row["frame"], round(row["ts"], 3), row["t_id"], final_class,
                round(row["speed"], 1), row["over"], row["lane"], round(row["risk"], 2)
            ])

    print("\n[INFO] Writing summary CSV...")
    with open(CSV_SUMMARY, "w", newline="") as sf:
        sw = csv.writer(sf)
        sw.writerow([
            "track_id", "vehicle_class", "first_frame", "last_frame",
            "max_speed_kmh", "avg_speed_kmh", "overspeed_flag", "total_lane_crossings"
        ])
        for tid in sorted(track_all_speeds.keys()):
            speeds = [s for s in track_all_speeds[tid] if s > 0]
            if not speeds:
                continue
            max_spd, avg_spd = max(speeds), sum(speeds) / len(speeds)
            sw.writerow([
                tid, track_classes.get(tid, "Unknown"),
                track_first_frame.get(tid, ""), track_last_frame.get(tid, ""),
                round(max_spd, 2), round(avg_spd, 2),
                int(max_spd > SPEED_LIMIT), track_lane_crossings.get(tid, 0)
            ])

    plot_traffic_data(CSV_PER_FRAME)