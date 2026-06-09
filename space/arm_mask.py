"""人間の手・前腕マスク生成(CPU / MediaPipe Hands)。

iphone/inpaint_arm.py のマスクロジックを Space 用に移植したもの。GPU は使わない
(LaMa inpaint だけを GPU でやり、マスクは CPU で作るのが ZeroGPU クォータ的に得)。
"""
from __future__ import annotations

import logging
import os

import cv2
import numpy as np

os.environ.setdefault("GLOG_minloglevel", "3")
logging.getLogger("absl").setLevel(logging.ERROR)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "models", "hand_landmarker.task")
WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP = 0, 5, 9, 13, 17


def build_landmarker(num_hands: int = 2, min_conf: float = 0.3):
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"hand_landmarker.task が無い: {MODEL_PATH}")
    opts = vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=num_hands,
        min_hand_detection_confidence=min_conf,
        min_hand_presence_confidence=min_conf,
        min_tracking_confidence=min_conf,
    )
    return vision.HandLandmarker.create_from_options(opts), mp


def _ray_to_border_len(px, py, dx, dy, W, H):
    ts = []
    if dx > 1e-6:
        ts.append((W - 1 - px) / dx)
    elif dx < -1e-6:
        ts.append((0 - px) / dx)
    if dy > 1e-6:
        ts.append((H - 1 - py) / dy)
    elif dy < -1e-6:
        ts.append((0 - py) / dy)
    ts = [t for t in ts if t > 0]
    return min(ts) if ts else float(np.hypot(W, H))


def build_arm_mask(hands_landmarks_px, H, W, dilate_px=25, wedge_grow=1.9):
    """手凸包 + 手首→身体側の前腕ウェッジ を union した uint8 マスク(255=除去対象)。"""
    mask = np.zeros((H, W), np.uint8)
    for lm in hands_landmarks_px:
        lm = np.asarray(lm, dtype=np.float32)
        hull = cv2.convexHull(lm.astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 255)
        wrist = lm[WRIST]
        palm = lm[[WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]].mean(axis=0)
        d = wrist - palm
        n = float(np.linalg.norm(d))
        if n < 1e-3:
            continue
        dirv = d / n
        perp = np.array([-dirv[1], dirv[0]])
        hand_w = float(np.linalg.norm(lm[INDEX_MCP] - lm[PINKY_MCP])) + 1e-3
        L = _ray_to_border_len(wrist[0], wrist[1], dirv[0], dirv[1], W, H)
        far = wrist + dirv * L
        hw0 = hand_w * 0.9
        hwL = hand_w * wedge_grow
        poly = np.array([
            wrist + perp * hw0, wrist - perp * hw0,
            far - perp * hwL, far + perp * hwL,
        ], dtype=np.int32)
        cv2.fillConvexPoly(mask, poly, 255)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        mask = cv2.dilate(mask, k)
    return mask


def detect_mask(landmarker, mp, img_bgr, dilate_px=25):
    """1 フレームの BGR 画像 → (mask uint8, n_hands)。手が無ければ全 0 マスク。"""
    H, W = img_bgr.shape[:2]
    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                     data=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)))
    hands_px = []
    if res.hand_landmarks:
        for hlm in res.hand_landmarks:
            hands_px.append([[p.x * W, p.y * H] for p in hlm])
    if not hands_px:
        return np.zeros((H, W), np.uint8), 0
    return build_arm_mask(hands_px, H, W, dilate_px=dilate_px), len(hands_px)
