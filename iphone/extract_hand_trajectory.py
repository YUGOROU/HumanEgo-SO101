# -*- coding: utf-8 -*-
# @FileName: extract_hand_trajectory.py

"""
====================================================================================================
人間の手軌跡抽出 (extract_hand_trajectory.py)  —  iPhone セッション → EE + grasp 時系列
====================================================================================================

役割:
    EgoCapture / record3d_adapter が吐いた iPhone セッション(固定俯瞰, c2w=identity)の
    各フレーム rgb.png に MediaPipe Hands(Tasks API)をかけて手 21 ランドマークを取り、
    LiDAR depth.png + 内部パラメータ K で **camera frame の metric 3D** へ逆投影する。
    そこから HumanEgo の単腕 action 定義に沿って

        - pos_cam : 操作点 = thumb_tip と index_tip の中点(pinch point)の 3D 位置
        - rot_cam : wrist フレーム(y=wrist→palm, x=y×(index_mcp-middle_mcp), z=x×y)
        - grasp   : ‖thumb_tip-index_tip‖ / ‖wrist-middle_mcp‖ を [0,1] の開閉度へ

    を時系列で抽出し、`<session>/preprocess/hand_trajectory.json` に保存する。

    カメラは固定俯瞰なので camera frame = world frame。よって per-frame カメラ姿勢
    (_capture.transforms)は使わず、逆投影した camera frame をそのまま一貫 world 座標とみなす。

入力:
    <session>/preprocess/session_meta.json   (k, w, h, n_frames)
    <session>/preprocess/all_data/<idx>/rgb.png, depth.png(uint16 mm)

出力:
    <session>/preprocess/hand_trajectory.json
        {
          "session", "n_frames", "fps", "side", "k",
          "frames":[{"frame", "valid", "pos_cam"[3], "rot_cam"[9 row-major], "grasp", "grasp_ratio"}],
        }

依存: numpy, opencv-python, mediapipe(Tasks API), scipy
    モデル: iphone/models/hand_landmarker.task (無ければ DL 手順を表示)
====================================================================================================
"""

from __future__ import annotations

import os
import json
import argparse
import logging
from typing import Optional

import numpy as np

# MediaPipe / absl の冗長ログを抑制
os.environ.setdefault("GLOG_minloglevel", "3")
logging.getLogger("absl").setLevel(logging.ERROR)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "models", "hand_landmarker.task")

# MediaPipe Hands ランドマーク index
WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP = 0, 4, 5, 8, 9


# ==================================================================
# MediaPipe ランドマーカ
# ==================================================================
def _build_landmarker(num_hands: int = 2, min_conf: float = 0.3):
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision

    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"hand_landmarker.task が見つかりません: {MODEL_PATH}\n"
            "下記で取得してください:\n"
            "  mkdir -p iphone/models && curl -sSL -o iphone/models/hand_landmarker.task \\\n"
            "    https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/1/hand_landmarker.task"
        )
    opts = vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=num_hands,
        min_hand_detection_confidence=min_conf,
        min_hand_presence_confidence=min_conf,
        min_tracking_confidence=min_conf,
    )
    return vision.HandLandmarker.create_from_options(opts), mp


# ==================================================================
# RGB パス解決(rgb.jpg / rgb.png 両対応)
# ==================================================================
def resolve_rgb(frame_dir: str):
    """frame_dir 内の rgb.jpg を優先し、無ければ rgb.png を返す。どちらも無ければ None。"""
    for name in ("rgb.jpg", "rgb.png"):
        p = os.path.join(frame_dir, name)
        if os.path.isfile(p):
            return p
    return None


# ==================================================================
# 幾何ユーティリティ
# ==================================================================
def _depth_at(dep_mm: np.ndarray, u: float, v: float, win: int = 5) -> float:
    """(u,v) 近傍 win 画素窓の有効深度中央値[m]。無効なら 0.0。"""
    H, W = dep_mm.shape
    ui, vi = int(round(u)), int(round(v))
    u0, u1 = max(0, ui - win), min(W, ui + win + 1)
    v0, v1 = max(0, vi - win), min(H, vi + win + 1)
    patch = dep_mm[v0:v1, u0:u1].astype(np.float32)
    patch = patch[patch > 0]
    if patch.size == 0:
        return 0.0
    return float(np.median(patch)) / 1000.0


def _backproject(u: float, v: float, z: float, k: np.ndarray) -> np.ndarray:
    """画素 (u,v) + 深度 z[m] を camera frame の 3D 点へ。"""
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z], dtype=np.float64)


def _rotation_from_world_landmarks(wl: np.ndarray) -> Optional[np.ndarray]:
    """
    MediaPipe world_landmarks(手中心・メートル・21x3)から wrist フレーム回転を構築。
    HumanEgo MediaPipeHands._build_hand_data と同じ作法:
        y = wrist→palm_center, x = y×(index_mcp-middle_mcp), z = x×y, y = z×x
    palm_center ≈ mean(wrist, index_mcp, middle_mcp)
    """
    wrist = wl[WRIST]
    palm = (wl[WRIST] + wl[INDEX_MCP] + wl[MIDDLE_MCP]) / 3.0
    v_wp = palm - wrist
    n = np.linalg.norm(v_wp)
    if n < 1e-6:
        return None
    y = v_wp / n
    lateral = wl[INDEX_MCP] - wl[MIDDLE_MCP]
    x = np.cross(y, lateral)
    nx = np.linalg.norm(x)
    if nx < 1e-6:
        return None
    x /= nx
    z = np.cross(x, y)
    z /= (np.linalg.norm(z) + 1e-9)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


# ==================================================================
# 抽出本体
# ==================================================================
def extract(session_dir: str, side: str = "auto", num_hands: int = 2,
            min_conf: float = 0.3, smooth_win: int = 5,
            grasp_ratio_open: float = -1.0, grasp_ratio_closed: float = -1.0) -> dict:
    import cv2

    meta_path = os.path.join(session_dir, "preprocess", "session_meta.json")
    with open(meta_path) as f:
        meta = json.load(f)
    k = np.array(meta["k"], dtype=np.float64).reshape(3, 3)
    n_frames = int(meta["n_frames"])
    fps = float(meta.get("fps", 30))
    all_data = os.path.join(session_dir, "preprocess", "all_data")

    landmarker, mp = _build_landmarker(num_hands=num_hands, min_conf=min_conf)

    # side ごとに per-frame の生抽出を貯める(Left/Right の MediaPipe handedness で分類)
    raw = {"Left": [None] * n_frames, "Right": [None] * n_frames}

    print(f"[hand] {n_frames} フレームを処理中 (model={os.path.basename(MODEL_PATH)})...")
    for fi in range(n_frames):
        fdir = os.path.join(all_data, f"{fi:05d}")
        rgb_path = resolve_rgb(fdir)
        dep_path = os.path.join(fdir, "depth.png")
        if not (rgb_path and os.path.isfile(dep_path)):
            continue
        img = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        dep = cv2.imread(dep_path, cv2.IMREAD_UNCHANGED)
        if img is None or dep is None:
            continue
        h, w = img.shape[:2]
        mpimg = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        res = landmarker.detect(mpimg)
        if not res.hand_landmarks:
            continue

        for hi, hlm in enumerate(res.hand_landmarks):
            label = res.handedness[hi][0].category_name  # "Left" / "Right"
            wl = res.hand_world_landmarks[hi]
            wl_np = np.array([[p.x, p.y, p.z] for p in wl], dtype=np.float64)

            # pinch 中点 / wrist の画素
            tt, it = hlm[THUMB_TIP], hlm[INDEX_TIP]
            mid_u = (tt.x + it.x) / 2.0 * w
            mid_v = (tt.y + it.y) / 2.0 * h
            z = _depth_at(dep, mid_u, mid_v, win=smooth_win)
            if z <= 1e-3:
                # pinch で深度欠落 → wrist 画素で代替
                z = _depth_at(dep, hlm[WRIST].x * w, hlm[WRIST].y * h, win=smooth_win + 3)
            if z <= 1e-3:
                continue
            pos_cam = _backproject(mid_u, mid_v, z, k)

            rot = _rotation_from_world_landmarks(wl_np)
            if rot is None:
                rot = np.eye(3)

            # grasp 比(metric world_landmarks で計算)
            d_ti = float(np.linalg.norm(wl_np[THUMB_TIP] - wl_np[INDEX_TIP]))
            palm = float(np.linalg.norm(wl_np[MIDDLE_MCP] - wl_np[WRIST]))
            ratio = d_ti / palm if palm > 1e-4 else 1.0

            raw[label][fi] = {
                "pos_cam": pos_cam,
                "rot_cam": rot,
                "ratio": ratio,
                "score": float(res.handedness[hi][0].score),
            }
    landmarker.close()

    n_left = sum(1 for x in raw["Left"] if x is not None)
    n_right = sum(1 for x in raw["Right"] if x is not None)
    print(f"[hand] 検出フレーム数: Left={n_left}  Right={n_right}")

    # side 決定
    if side == "auto":
        chosen = "Left" if n_left >= n_right else "Right"
    else:
        chosen = "Left" if side.lower().startswith("l") else "Right"
    print(f"[hand] 採用する手: {chosen} (side={side})")

    track = raw[chosen]
    valid_idx = [i for i, x in enumerate(track) if x is not None]
    if not valid_idx:
        raise RuntimeError(f"{chosen} 手が 1 フレームも検出できませんでした。")

    # 欠損フレームを線形補間で埋める(端は最近傍ホールド)
    pos = np.zeros((n_frames, 3))
    ratio = np.zeros(n_frames)
    valid = np.zeros(n_frames, dtype=bool)
    rots = [None] * n_frames
    for i in valid_idx:
        pos[i] = track[i]["pos_cam"]
        ratio[i] = track[i]["ratio"]
        rots[i] = track[i]["rot_cam"]
        valid[i] = True

    lo, hi = valid_idx[0], valid_idx[-1]
    # 端の外側はホールド
    for i in range(0, lo):
        pos[i] = pos[lo]; ratio[i] = ratio[lo]; rots[i] = rots[lo]
    for i in range(hi + 1, n_frames):
        pos[i] = pos[hi]; ratio[i] = ratio[hi]; rots[i] = rots[hi]
    # 内側の欠損は線形補間(位置・比) + 最近傍回転
    last = lo
    for i in range(lo + 1, hi + 1):
        if valid[i]:
            if i - last > 1:
                a, b = last, i
                for j in range(a + 1, b):
                    t = (j - a) / (b - a)
                    pos[j] = (1 - t) * pos[a] + t * pos[b]
                    ratio[j] = (1 - t) * ratio[a] + t * ratio[b]
                    rots[j] = rots[a] if t < 0.5 else rots[b]
            last = i

    # 時系列平滑化(移動平均, 奇数窓)
    if smooth_win >= 3:
        ksz = smooth_win | 1
        pad = ksz // 2
        pos_s = pos.copy()
        rt_s = ratio.copy()
        for c in range(3):
            ext = np.pad(pos[:, c], pad, mode="edge")
            pos_s[:, c] = np.convolve(ext, np.ones(ksz) / ksz, mode="valid")
        ext = np.pad(ratio, pad, mode="edge")
        rt_s = np.convolve(ext, np.ones(ksz) / ksz, mode="valid")
        pos, ratio = pos_s, rt_s

    # grasp 比 → 開閉度 grasp∈[0,1] (1=閉/把持, 0=開)。
    # 手・人によって絶対レンジが違うため、検出区間の ratio 分布(p10/p90)で自動較正する。
    # 固定しきい値を明示指定したい場合は grasp_ratio_open/closed を負以外で渡す。
    rr = ratio[lo:hi + 1]
    if grasp_ratio_open <= 0 or grasp_ratio_closed <= 0:
        r_closed = float(np.percentile(rr, 10))   # よく閉じている側
        r_open = float(np.percentile(rr, 90))     # よく開いている側
    else:
        r_closed, r_open = grasp_ratio_closed, grasp_ratio_open
    if r_open - r_closed < 1e-3:
        r_open = r_closed + 1e-3
    grasp = np.clip((r_open - ratio) / (r_open - r_closed), 0.0, 1.0)
    print(f"[hand] grasp 較正: ratio p10={np.percentile(rr,10):.3f} p90={np.percentile(rr,90):.3f} "
          f"→ closed={r_closed:.3f} open={r_open:.3f}")

    frames = []
    for i in range(n_frames):
        rot = rots[i] if rots[i] is not None else np.eye(3)
        frames.append({
            "frame": i,
            "valid": bool(valid[i]),
            "pos_cam": pos[i].tolist(),
            "rot_cam": np.asarray(rot, dtype=float).reshape(-1).tolist(),
            "grasp": float(grasp[i]),
            "grasp_ratio": float(ratio[i]),
        })

    out = {
        "session": os.path.basename(session_dir.rstrip("/")),
        "n_frames": n_frames,
        "fps": fps,
        "side": chosen,
        "k": k.tolist(),
        "detect_span": [int(lo), int(hi)],
        "n_detected": int(valid.sum()),
        "frames": frames,
    }
    out_path = os.path.join(session_dir, "preprocess", "hand_trajectory.json")
    with open(out_path, "w") as f:
        json.dump(out, f)
    # 位置レンジを報告
    P = pos[lo:hi + 1]
    print(f"[hand] pos_cam レンジ[m]: min={P.min(0).round(3).tolist()} "
          f"max={P.max(0).round(3).tolist()}")
    print(f"[hand] grasp: 閉frame率={float((grasp>0.5).mean()):.2f}  ratioレンジ=[{ratio.min():.2f},{ratio.max():.2f}]")
    print(f"[hand] → {out_path}  (検出 {int(valid.sum())}/{n_frames}, span {lo}..{hi})")
    return out


def main():
    p = argparse.ArgumentParser(description="iPhone セッション → 手 EE+grasp 軌跡抽出")
    p.add_argument("--session", required=True, help="セッションディレクトリ")
    p.add_argument("--side", default="auto", help="採用する手: auto / left / right")
    p.add_argument("--num_hands", type=int, default=2)
    p.add_argument("--min_conf", type=float, default=0.3)
    p.add_argument("--smooth_win", type=int, default=5)
    args = p.parse_args()
    extract(args.session, side=args.side, num_hands=args.num_hands,
            min_conf=args.min_conf, smooth_win=args.smooth_win)


if __name__ == "__main__":
    main()
