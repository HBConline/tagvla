"""Side-path AprilTag detection → body-centre XYZ (spec §4.5a).

Detection logic is an inline copy of D:/dodeca-apriltag/mujoco_scene/vision_live.py
(multi-threshold + OTSU + four-way flip, IPPE_SQUARE cyclic shifts, body-centre
math). Adapted for the static overhead_cam of dodeca_scene.xml: camera pose is a
module constant matching that scene (no MjData in pose_from_rgb).

Public API (Task 6 closed-loop consumes these):
  - render_side(model, data, cam_name, width=1600, height=1200) -> RGB uint8
  - camera_K(model, cam_name, width, height) -> (3,3) intrinsics
  - pose_from_rgb(rgb, K, faces_npz, tag_s_m) -> [x, y, z, visible]
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import mujoco
import numpy as np
from pupil_apriltags import Detector

# spec §4.6: face tag full side in metres (model 39.4 mm * mesh scale 0.00055)
TAG_S_M = 39.4 * 0.00055
# black-border fraction of the 10-module tag (outer quiet zone is white)
TAG_BORDER_FRAC = 8.0 / 10.0
# corner plane tag ids live at 20..23; dodeca face tags are 0..11
N_FACE_TAGS = 12
MIN_DECISION_MARGIN = 8.0

# CV camera frame → MuJoCo camera frame (x right, y up, z back)
R_CV_TO_MJ = np.diag([1.0, -1.0, -1.0])
# overhead_cam in dodeca_scene.xml: pos="0 0 0.45" quat="1 0 0 0" (identity)
OVERHEAD_POS = np.array([0.0, 0.0, 0.45])
OVERHEAD_ROT = np.eye(3)

_SIDE_RENDERER: mujoco.Renderer | None = None
_SIDE_RENDERER_KEY: tuple[int, int, int] | None = None
_DETECTOR: Detector | None = None


def render_side(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str,
    width: int = 1600,
    height: int = 1200,
) -> np.ndarray:
    """Offscreen RGB render of ``cam_name`` at ``width``×``height`` (uint8)."""
    global _SIDE_RENDERER, _SIDE_RENDERER_KEY
    # offscreen framebuffer must fit the side resolution (mutating model is OK)
    if model.vis.global_.offwidth < width:
        model.vis.global_.offwidth = width
    if model.vis.global_.offheight < height:
        model.vis.global_.offheight = height

    key = (id(model), width, height)
    if _SIDE_RENDERER is None or _SIDE_RENDERER_KEY != key:
        if _SIDE_RENDERER is not None:
            _SIDE_RENDERER.close()
        _SIDE_RENDERER = mujoco.Renderer(model, height=height, width=width)
        _SIDE_RENDERER_KEY = key
    _SIDE_RENDERER.update_scene(data, cam_name)
    return _SIDE_RENDERER.render()


def camera_K(
    model: mujoco.MjModel, cam_name: str, width: int, height: int
) -> np.ndarray:
    """Pinhole intrinsics: fx = fy = 0.5*height/tan(fovy/2), principal centre."""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cam_id < 0:
        raise ValueError(f"camera not found: {cam_name}")
    fovy = float(model.cam_fovy[cam_id])
    f = 0.5 * height / math.tan(math.radians(fovy) / 2.0)
    return np.array(
        [[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def pose_from_rgb(
    rgb: np.ndarray,
    K: np.ndarray,
    faces_npz: str | Path | np.lib.npyio.NpzFile,
    tag_s_m: float = TAG_S_M,
) -> np.ndarray:
    """Detect dodeca face tags → body centre in world metres.

    Returns ``np.ndarray(4,)`` = ``[x, y, z, visible]``; ``visible==0`` when
    nothing usable is detected (xyz then all-zero). Assumes the static
    overhead_cam pose of dodeca_scene.xml (OVERHEAD_POS / OVERHEAD_ROT).
    """
    centres, normals, us = _load_faces(faces_npz)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dets = detect_faces(gray, _get_detector())
    est = estimate_body_pos(
        dets,
        K,
        centres,
        normals,
        us,
        tag_s_m=tag_s_m,
    )
    if est is None:
        return np.zeros(4, dtype=np.float64)
    return np.array([est[0], est[1], est[2], 1.0], dtype=np.float64)




# --- pool top-tag estimator (2026-11-26: no dodeca in the scene) ---

POLICY_W, POLICY_H = 640, 480
POLICY_FY = 0.5 * POLICY_H / np.tan(np.deg2rad(70.0) / 2.0)
POLICY_FX = POLICY_FY
POLICY_CX, POLICY_CY = POLICY_W / 2.0, POLICY_H / 2.0
POOL_TAG_S_M = 0.022          # full side of every pool top tag (merge POOL_TAG_HALF*2)
POOL_TAG_BORDER_FRAC = 8.0 / 10.0  # black border fraction of the 10x10 tag


def tag_pose_from_rgb(
    rgb: np.ndarray,
    K: np.ndarray,
    tag_id: int,
    tag_s_m: float = POOL_TAG_S_M,
) -> np.ndarray:
    """Detect one pool top tag (id 13/14/15) -> TAG pose in world frame.

    Returns ``np.ndarray(10,)`` = ``[x, y, z, qw, qx, qy, qz, visible, u, v]``.
    The observation is the TAG pose itself (train GT == eval PnP; object
    centre recovery would need the random per-episode size). ``visible==0``
    yields all zeros. Static overhead_cam pose assumed.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dets = detect_faces(gray, _get_detector())
    det = next((d for d in dets if d.tag_id == tag_id), None)
    if det is None:
        return np.zeros(10, dtype=np.float64)
    # detector corners sit on the black-border outer edge = 0.8 * full side
    rvec, tvec = solve_tag_pose(
        det.corners, tag_s_m * POOL_TAG_BORDER_FRAC, K
    )
    if rvec is None:
        return np.zeros(10, dtype=np.float64)
    pos = cam_to_world(np.asarray(tvec, dtype=np.float64).reshape(3)).reshape(3)
    R_cv, _ = cv2.Rodrigues(rvec)
    # CV camera frame -> MuJoCo world (same map as cam_to_world for points)
    R_w = OVERHEAD_ROT @ R_CV_TO_MJ @ R_cv
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R_w.reshape(-1))
    # pixel anchor (u,v): project the tag into the POLICY frame (640x480).
    # Side render is 1600x1200 but the anchor is resolution-independent
    # when projected with policy intrinsics from the metric position.
    z_cam = max(OVERHEAD_POS[2] - float(pos[2]), 1e-3)
    u = (POLICY_FX * float(pos[0]) / z_cam + POLICY_CX) / POLICY_W
    v = (POLICY_FY * float(pos[1]) / z_cam + POLICY_CY) / POLICY_H
    return np.array([pos[0], pos[1], pos[2],
                     quat[0], quat[1], quat[2], quat[3], 1.0,
                     float(np.clip(u, 0.0, 1.0)),
                     float(np.clip(v, 0.0, 1.0))],
                    dtype=np.float64)


# --- inline copies from vision_live.py (adapted static-camera body) ---


def _get_detector() -> Detector:
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = Detector(
            families="tag36h11",
            nthreads=2,
            quad_decimate=1.0,
            refine_edges=True,
            decode_sharpening=0.25,
            debug=0,
        )
    return _DETECTOR


def _load_faces(
    faces_npz: str | Path | np.lib.npyio.NpzFile,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(faces_npz, (str, Path)):
        data = np.load(faces_npz)
    else:
        data = faces_npz
    return (
        np.asarray(data["centres"], dtype=np.float64),
        np.asarray(data["normals"], dtype=np.float64),
        np.asarray(data["us"], dtype=np.float64),
    )


def cam_to_world(p_cam: np.ndarray) -> np.ndarray:
    """Map CV camera-frame point(s) to world via the static overhead pose."""
    p_mj = (R_CV_TO_MJ @ np.asarray(p_cam, float).reshape(-1, 3).T).T
    return (OVERHEAD_ROT @ p_mj.T).T + OVERHEAD_POS


def tag_object_points(size: float) -> np.ndarray:
    h = size / 2.0
    # BL, BR, TR, TL — y down (OpenCV image convention)
    return np.array(
        [[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64
    )


def solve_tag_pose(corners_img, size: float, K: np.ndarray):
    """IPPE_SQUARE + 3 cyclic shifts; reject absurd depths. Returns (rvec, tvec)."""
    objp = tag_object_points(size).astype(np.float32)
    imgp = np.asarray(corners_img, dtype=np.float32)
    for shift in range(4):
        obj = np.roll(objp, shift, axis=0)
        ok, rvec, tvec = cv2.solvePnP(
            obj,
            imgp,
            K,
            None,
            flags=cv2.SOLVEPNP_IPPE_SQUARE if shift == 0 else cv2.SOLVEPNP_ITERATIVE,
        )
        if ok and 0.05 < float(np.asarray(tvec).ravel()[2]) < 8.0:
            return rvec.ravel(), tvec.ravel()
    ok, rvec, tvec = cv2.solvePnP(
        objp, imgp, K, None, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if ok and 0.05 < float(np.asarray(tvec).ravel()[2]) < 8.0:
        return rvec.ravel(), tvec.ravel()
    return None


def detect_faces(gray: np.ndarray, detector: Detector) -> list:
    """Multi-pass detection; return best tag36h11 dets deduped by id (margin)."""
    best: dict[int, object] = {}

    def feed(img: np.ndarray) -> None:
        for d in detector.detect(img):
            if d.hamming > 0:
                continue
            prev = best.get(d.tag_id)
            if prev is None or d.decision_margin > prev.decision_margin:
                best[d.tag_id] = d

    feed(gray)
    # mirrored renders (AprilTag rejects reflections — try flips)
    feed(gray[:, ::-1])
    feed(gray[::-1, :])
    feed(gray[::-1, ::-1])
    # binarize a few ways (lighting variance)
    for thr in (80, 110, 140):
        b = np.where(gray > thr, 255, 0).astype(np.uint8)
        feed(b)
        feed(b[:, ::-1])
        feed(b[::-1, :])
    # mild blur + OTSU
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, ot = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    feed(ot)
    return list(best.values())


def estimate_body_pos(
    dets: list,
    K: np.ndarray,
    centres: np.ndarray,
    normals: np.ndarray,
    us: np.ndarray,
    tag_s_m: float = TAG_S_M,
) -> np.ndarray | None:
    """Vision-only body centre from face tags 0..11 (handles rotation via PnP)."""
    pnp_size = tag_s_m * TAG_BORDER_FRAC
    ests = []
    for d in dets:
        if d.tag_id < 0 or d.tag_id >= N_FACE_TAGS or d.tag_id >= len(centres):
            continue
        if d.decision_margin < MIN_DECISION_MARGIN:
            continue
        pose = solve_tag_pose(d.corners, pnp_size, K)
        if pose is None:
            continue
        rvec, tvec = pose
        tag_w = cam_to_world(tvec.reshape(1, 3))[0]
        R_cv, _ = cv2.Rodrigues(rvec)
        # object +z from PnP; for our point order, outward ≈ -z when tag faces cam
        z_obj = R_cv[:, 2]
        x_obj = R_cv[:, 0]
        y_obj = np.cross(-z_obj, x_obj)
        R_tag_cv = np.column_stack([x_obj, y_obj, -z_obj])
        R_tag_w = OVERHEAD_ROT @ R_CV_TO_MJ @ R_tag_cv

        c_b = centres[d.tag_id]
        n_b = normals[d.tag_id]
        u_b = us[d.tag_id]
        v_b = np.cross(n_b, u_b)
        R_tag_body = np.column_stack([u_b, v_b, n_b])  # tag axes in body frame
        R_body = R_tag_w @ R_tag_body.T
        # tag origin at face centre (tag_offset = 0 in merged scene)
        ests.append(tag_w - R_body @ c_b)
    if not ests:
        return None
    # median over per-face estimates (spec §4.5a ruling 2026-11-24):
    # grazing-angle PnP outliers inflate mean P95 to ~145 mm; median is the
    # robust estimator. Gate thresholds (P95≤25 mm) remain the hard constraint.
    return np.median(np.stack(ests, axis=0), axis=0)
