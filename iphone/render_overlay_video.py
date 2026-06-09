# -*- coding: utf-8 -*-
# @FileName: render_overlay_video.py

"""
====================================================================================================
重ね合わせ検証動画レンダラ (render_overlay_video.py)
====================================================================================================

役割:
    so101_trajectory.json(関節 Action 軌道)と収録セッションから、ブラウザ preview_server と
    同じ内容 ——「registration を適用して robot base frame に乗せた収録点群」+「FK で描いた
    SO-101 アーム」—— を各フレーム重ねてレンダし、人間動作を SO-101 が追従する様子を mp4 で出す。
    ブラウザを開かずに「動画を重ねて確認」できる検証成果物。

出力: <session>/preprocess/overlay_<side>.mp4

依存: numpy, opencv-python, matplotlib, ffmpeg(PATH), retarget_to_so101.SO101Kinematics
====================================================================================================
"""

from __future__ import annotations

import os
import json
import argparse
import subprocess
import tempfile

import numpy as np

from iphone.retarget_to_so101 import SO101Kinematics, make_T, axis_angle_R, DEFAULT_URDF, EE_LINK


def link_points(kin: SO101Kinematics, q_arm: np.ndarray) -> np.ndarray:
    """各 joint origin(チェーン各段)の base frame 位置列 + EE を返す(アーム骨格描画用)。"""
    qmap = dict(zip(kin.arm_joints, q_arm))
    T = np.eye(4)
    pts = [T[:3, 3].copy()]
    for jn in kin.chain:
        j = kin.joints[jn]
        T = T @ make_T(j["R"], j["t"])
        if j["type"] != "fixed":
            T = T @ make_T(axis_angle_R(j["axis"], float(qmap.get(jn, 0.0))), np.zeros(3))
        pts.append(T[:3, 3].copy())
    return np.array(pts)


def cloud_robot_frame(session_dir, frame, reg, stride=8, max_points=3000, max_depth_m=3.0):
    import cv2
    meta = json.load(open(os.path.join(session_dir, "preprocess", "session_meta.json")))
    k = np.array(meta["k"]).reshape(3, 3)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    fdir = os.path.join(session_dir, "preprocess", "all_data", f"{frame:05d}")
    rgb_path = next((os.path.join(fdir, n) for n in ("rgb.jpg", "rgb.png")
                     if os.path.isfile(os.path.join(fdir, n))), None)
    rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR) if rgb_path else None
    dep = cv2.imread(os.path.join(fdir, "depth.png"), cv2.IMREAD_UNCHANGED)
    if rgb is None or dep is None:
        return np.zeros((0, 3)), np.zeros((0, 3))
    H, W = dep.shape
    us = np.arange(0, W, stride); vs = np.arange(0, H, stride)
    uu, vv = np.meshgrid(us, vs)
    z = dep[vv, uu].astype(np.float64) / 1000.0
    m = (z > 1e-3) & (z <= max_depth_m)
    uu, vv, z = uu[m], vv[m], z[m]
    x = (uu - cx) * z / fx; y = (vv - cy) * z / fy
    pts = np.stack([x, y, z], -1)
    cols = rgb[vv, uu][:, ::-1] / 255.0
    if len(pts) > max_points:
        idx = np.random.choice(len(pts), max_points, replace=False)
        pts, cols = pts[idx], cols[idx]
    M = np.array(reg["M"]); cen = np.array(reg["centroid"]); s = reg["scale"]; off = np.array(reg["offset"])
    pts = (pts @ M.T - cen) * s + off
    return pts, cols


def render(session_dir, urdf_path=DEFAULT_URDF, every=8, fps=20, elev=22, azim=-60):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa

    traj = json.load(open(os.path.join(session_dir, "preprocess", "so101_trajectory.json")))
    reg = traj["registration"]
    kin = SO101Kinematics(urdf_path)
    n = traj["n_frames"]
    side = traj["side"]
    frames = list(range(0, n, every))

    tmp = tempfile.mkdtemp(prefix="overlay_")
    print(f"[render] {len(frames)} フレームを描画中 ...")
    for fi_i, fi in enumerate(frames):
        fr = traj["frames"][fi]
        q = np.array(fr["qpos"][:len(kin.arm_joints)])
        pts, cols = cloud_robot_frame(session_dir, fi, reg)
        lp = link_points(kin, q)
        tgt = np.array(fr["ee_target"])

        fig = plt.figure(figsize=(7, 6))
        ax = fig.add_subplot(111, projection="3d")
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=np.clip(cols, 0, 1), s=2, alpha=0.45)
        # SO-101 骨格
        ax.plot(lp[:, 0], lp[:, 1], lp[:, 2], "-o", color="#1f77b4", lw=3, ms=4, label="SO-101")
        ax.scatter(*lp[-1], color="#d62728", s=60, label="gripper")
        ax.scatter(*tgt, color="#2ca02c", s=40, marker="x", label="hand target")
        ax.set_xlim(0.0, 0.36); ax.set_ylim(-0.28, 0.24); ax.set_zlim(0.0, 0.30)
        ax.set_xlabel("x(前)"); ax.set_ylabel("y(左)"); ax.set_zlabel("z(上)")
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(f"iphone {traj['session']}  frame {fi}/{n-1}  "
                     f"grasp={fr['grasp']:.2f}  IK={fr['pos_err_mm']:.1f}mm  [手={side}]", fontsize=9)
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(tmp, f"{fi_i:05d}.png"), dpi=110)
        plt.close(fig)

    out_path = os.path.join(session_dir, "preprocess", f"overlay_{side}.mp4")
    cmd = ["ffmpeg", "-y", "-framerate", str(fps), "-i", os.path.join(tmp, "%05d.png"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", out_path]
    subprocess.run(cmd, check=True, capture_output=True)
    print(f"[render] → {out_path}  ({len(frames)} フレーム @ {fps}fps)")
    return out_path


def main():
    p = argparse.ArgumentParser(description="重ね合わせ検証動画レンダラ")
    p.add_argument("--session", required=True)
    p.add_argument("--urdf", default=DEFAULT_URDF)
    p.add_argument("--every", type=int, default=8, help="何フレームごとに描画するか")
    p.add_argument("--fps", type=int, default=20)
    args = p.parse_args()
    render(args.session, urdf_path=args.urdf, every=args.every, fps=args.fps)


if __name__ == "__main__":
    main()
