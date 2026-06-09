# -*- coding: utf-8 -*-
# @FileName: retarget_to_so101.py

"""
====================================================================================================
人間手軌跡 → SO-101 関節 Action retarget (retarget_to_so101.py)
====================================================================================================

役割:
    extract_hand_trajectory.py が出した `hand_trajectory.json`(camera frame の手 EE 位置・
    向き・grasp の時系列)を読み、SO-101 の関節角時系列(=実際の Action 軌道)へ変換する。

    1. URDF を汎用パースして base_link → gripper_frame_link の運動学チェーンを構築し、
       自前の Forward Kinematics(revolute は局所 Z 軸回転、fixed は origin 変換)を組む。
    2. camera frame の手軌跡を robot base frame へ相似変換(回転 M + 並進 + 一様スケール)で
       配置する。固定俯瞰なので camera frame = world frame。SO-101 の可達域に収まるよう
       自動スケール/オフセットする(--scale/--offset で上書き可)。
    3. 各フレームで減衰最小二乗 IK(scipy least_squares, 関節リミット拘束, 前フレーム warm
       start)を解き、5 関節 + gripper の qpos を求める。EE は「上から掴む」姿勢を既定の
       向きターゲットにし、位置追従を優先する。
    4. grasp(1=閉/0=開)を gripper 関節角へ線形マップ。

出力:
    <session>/preprocess/so101_trajectory.json
        joint_names / joint_limits / registration / frames[{frame,qpos[6],ee_target,ee_pos_fk,pos_err_mm,grasp}]

依存: numpy, scipy
====================================================================================================
"""

from __future__ import annotations

import os
import json
import argparse
import xml.etree.ElementTree as ET
from typing import List, Optional

import numpy as np

DEFAULT_URDF = os.path.expanduser("~/SO-101/maniskill3_env/assets/robot/so101.urdf")
EE_LINK = "gripper_frame_link"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
GRIPPER_JOINT = "gripper"


# ==================================================================
# 回転ユーティリティ
# ==================================================================
def rpy_to_R(r: float, p: float, y: float) -> np.ndarray:
    """URDF rpy(固定軸 X→Y→Z)→ 回転行列 R = Rz(y)·Ry(p)·Rx(r)。"""
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def axis_angle_R(axis: np.ndarray, theta: float) -> np.ndarray:
    """単位軸 axis まわり theta 回転(Rodrigues)。"""
    a = axis / (np.linalg.norm(axis) + 1e-12)
    x, y, z = a
    c, s = np.cos(theta), np.sin(theta)
    C = 1 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


# ==================================================================
# URDF 運動学チェーン
# ==================================================================
class SO101Kinematics:
    def __init__(self, urdf_path: str, ee_link: str = EE_LINK):
        tree = ET.parse(urdf_path)
        root = tree.getroot()
        self.joints = {}
        child_to_joint = {}
        for j in root.findall("joint"):
            name = j.get("name")
            jt = j.get("type")
            parent = j.find("parent").get("link")
            child = j.find("child").get("link")
            o = j.find("origin")
            xyz = np.array([float(v) for v in (o.get("xyz") if o is not None else "0 0 0").split()])
            rpy = np.array([float(v) for v in (o.get("rpy") if o is not None else "0 0 0").split()])
            ax = j.find("axis")
            axis = np.array([float(v) for v in (ax.get("xyz") if ax is not None else "0 0 1").split()])
            lim = j.find("limit")
            limit = (float(lim.get("lower")), float(lim.get("upper"))) if lim is not None else (-np.pi, np.pi)
            self.joints[name] = dict(type=jt, parent=parent, child=child,
                                     R=rpy_to_R(*rpy), t=xyz, axis=axis, limit=limit)
            child_to_joint[child] = name

        # ee_link から base まで遡ってチェーン(joint 名)を作る
        chain = []
        link = ee_link
        while link in child_to_joint:
            jn = child_to_joint[link]
            chain.append(jn)
            link = self.joints[jn]["parent"]
        chain.reverse()
        self.chain = chain  # base→EE 順
        self.actuated = [n for n in chain if self.joints[n]["type"] != "fixed"]
        self.arm_joints = [n for n in ARM_JOINTS if n in self.actuated]
        self.limits = np.array([self.joints[n]["limit"] for n in self.arm_joints])

    def fk(self, q_arm: np.ndarray) -> np.ndarray:
        """アーム関節角(arm_joints 順)→ EE の base frame 4x4。"""
        qmap = dict(zip(self.arm_joints, q_arm))
        T = np.eye(4)
        for jn in self.chain:
            j = self.joints[jn]
            T = T @ make_T(j["R"], j["t"])
            if j["type"] != "fixed":
                theta = float(qmap.get(jn, 0.0))
                T = T @ make_T(axis_angle_R(j["axis"], theta), np.zeros(3))
        return T

    def fk_pos(self, q_arm: np.ndarray) -> np.ndarray:
        return self.fk(q_arm)[:3, 3]


# ==================================================================
# camera frame → robot base frame 相似変換
# ==================================================================
# cam: +X=右, +Y=画像下(身体側), +Z=シーン奥(机へ・カメラから遠ざかる)
# robot: +X=前, +Y=左, +Z=上
# 画像上(身体から遠い, cam -Y)=ロボット前(+X), 画像右(cam +X)=ロボット右(-Y),
# 机奥(cam +Z)=下(-Z)。
M_CAM_TO_ROBOT = np.array([
    [0.0, -1.0, 0.0],   # robot_x =  -cam_y
    [-1.0, 0.0, 0.0],   # robot_y =  -cam_x
    [0.0, 0.0, -1.0],   # robot_z =  -cam_z
])


def build_registration(pos_cam: np.ndarray, scale: Optional[float],
                       offset: np.ndarray, max_reach: float = 0.12):
    """
    手軌跡(camera frame, Nx3)を robot base frame へ。回転 M → 中心化 → スケール → オフセット。
    scale 未指定なら中心からの 3D 半径(95 パーセンタイル)が max_reach に収まる一様スケールを
    自動決定(上限1.0)。SO-101 の可達域(~0.30m)に確実に収めるため 3D 半径基準で縮める。
    """
    P = pos_cam @ M_CAM_TO_ROBOT.T           # robot 向きへ回転
    centroid = P.mean(axis=0)
    Pc = P - centroid
    radius = np.linalg.norm(Pc, axis=1)      # 中心からの 3D 半径
    extent = float(np.percentile(radius, 95)) + 1e-6
    if scale is None:
        scale = min(1.0, max_reach / extent)
    Pr = Pc * scale + offset
    reg = dict(M=M_CAM_TO_ROBOT.tolist(), centroid=centroid.tolist(),
               scale=float(scale), offset=offset.tolist(), extent=extent)
    return Pr, reg


# ==================================================================
# IK (damped least squares via scipy.least_squares)
# ==================================================================
def retarget(session_dir: str, urdf_path: str = DEFAULT_URDF,
             scale: Optional[float] = None,
             offset=(0.18, 0.0, 0.12), max_reach: float = 0.12,
             w_orient: float = 0.03,
             grip_closed: float = 0.2, grip_open: float = 1.5) -> dict:
    from scipy.optimize import least_squares

    kin = SO101Kinematics(urdf_path)
    htraj_path = os.path.join(session_dir, "preprocess", "hand_trajectory.json")
    with open(htraj_path) as f:
        ht = json.load(f)
    frames = ht["frames"]
    n = ht["n_frames"]

    pos_cam = np.array([fr["pos_cam"] for fr in frames])
    grasp = np.array([fr["grasp"] for fr in frames])

    ee_targets, reg = build_registration(pos_cam, scale, np.array(offset, float), max_reach)
    print(f"[retarget] registration: scale={reg['scale']:.3f} extent={reg['extent']:.3f}m offset={offset}")
    print(f"[retarget] EE target レンジ[m]: min={ee_targets.min(0).round(3).tolist()} "
          f"max={ee_targets.max(0).round(3).tolist()}")

    # 目標 EE 向き: 上から掴む(EE 接近軸をワールド下 -Z へ)。
    # q=0 の FK で EE の各局所軸の向きを調べ、最も下を向く局所軸を接近軸とみなす。
    T0 = kin.fk(np.zeros(len(kin.arm_joints)))
    R0 = T0[:3, :3]
    down = np.array([0, 0, -1.0])
    approach_local = int(np.argmax([down @ R0[:, c] for c in range(3)]  # 既に下向き
                                   + [down @ (-R0[:, c]) for c in range(3)]))
    sign = 1.0 if approach_local < 3 else -1.0
    approach_axis_idx = approach_local % 3
    print(f"[retarget] q=0 EE pos={T0[:3,3].round(3).tolist()}  "
          f"接近軸=局所{'xyz'[approach_axis_idx]}*{sign:+.0f}")

    lo = kin.limits[:, 0]
    hi = kin.limits[:, 1]
    q_prev = np.clip(np.zeros(len(kin.arm_joints)), lo, hi)

    def residual(q, target):
        T = kin.fk(q)
        pos_err = T[:3, 3] - target
        # 接近軸を下へ向ける向き誤差(重み低め)
        a = sign * T[:3, approach_axis_idx]
        orient_err = w_orient * (a - down)
        # 関節を前フレームへ緩く正則化(連続性)
        reg_err = 0.02 * (q - q_prev)
        return np.concatenate([pos_err, orient_err, reg_err])

    qpos_list = []
    pos_errs = []
    for i in range(n):
        target = ee_targets[i]
        sol = least_squares(residual, q_prev, args=(target,),
                            bounds=(lo, hi), method="trf",
                            xtol=1e-4, ftol=1e-4, max_nfev=60)
        q = sol.x
        q_prev = q
        err_mm = float(np.linalg.norm(kin.fk_pos(q) - target) * 1000.0)
        pos_errs.append(err_mm)
        # gripper: grasp 1=閉→grip_closed, 0=開→grip_open
        g = float(grip_open + grasp[i] * (grip_closed - grip_open))
        g = float(np.clip(g, *kin.joints[GRIPPER_JOINT]["limit"]))
        qpos_list.append([float(v) for v in q] + [g])

    pos_errs = np.array(pos_errs)
    print(f"[retarget] IK 位置誤差[mm]: mean={pos_errs.mean():.1f} "
          f"median={np.median(pos_errs):.1f} p95={np.percentile(pos_errs,95):.1f} max={pos_errs.max():.1f}")

    out = {
        "session": ht["session"],
        "n_frames": n,
        "fps": ht["fps"],
        "side": ht["side"],
        "joint_names": kin.arm_joints + [GRIPPER_JOINT],
        "joint_limits": [list(kin.joints[j]["limit"]) for j in kin.arm_joints + [GRIPPER_JOINT]],
        "registration": reg,
        "ik_pos_err_mm": {"mean": float(pos_errs.mean()), "median": float(np.median(pos_errs)),
                          "p95": float(np.percentile(pos_errs, 95)), "max": float(pos_errs.max())},
        "frames": [
            {"frame": i, "qpos": qpos_list[i],
             "ee_target": ee_targets[i].tolist(),
             "ee_pos_fk": kin.fk_pos(np.array(qpos_list[i][:len(kin.arm_joints)])).tolist(),
             "pos_err_mm": float(pos_errs[i]),
             "grasp": float(grasp[i]),
             "valid": bool(frames[i]["valid"])}
            for i in range(n)
        ],
    }
    out_path = os.path.join(session_dir, "preprocess", "so101_trajectory.json")
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(f"[retarget] → {out_path}  ({n} フレーム, joints={out['joint_names']})")
    return out


def main():
    p = argparse.ArgumentParser(description="手軌跡 → SO-101 関節 Action retarget")
    p.add_argument("--session", required=True)
    p.add_argument("--urdf", default=DEFAULT_URDF)
    p.add_argument("--scale", type=float, default=None, help="一様スケール(未指定=自動)")
    p.add_argument("--offset", type=float, nargs=3, default=[0.18, 0.0, 0.12],
                   metavar=("X", "Y", "Z"), help="robot base frame での軌跡中心オフセット[m]")
    p.add_argument("--max_reach", type=float, default=0.12, help="自動スケール時の中心3D半径目標[m]")
    p.add_argument("--w_orient", type=float, default=0.03, help="向き(上から掴む)拘束の重み")
    args = p.parse_args()
    retarget(args.session, urdf_path=args.urdf, scale=args.scale,
             offset=tuple(args.offset), max_reach=args.max_reach, w_orient=args.w_orient)


if __name__ == "__main__":
    main()
