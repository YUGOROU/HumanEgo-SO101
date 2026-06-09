# -*- coding: utf-8 -*-
"""
record3d_adapter のセルフテスト(ハードウェア不要)。

合成 .r3d(metadata + lzfse 圧縮の float32 深度 + conf + jpg)を生成し、
convert_r3d_to_session を通して出力(rgb.png / depth.png(uint16 mm) /
session_meta.json)を検証する。

実行:
    pip install numpy opencv-python pyliblzfse
    python -m iphone.test_record3d_adapter
"""
import os
import sys
import json
import zipfile
import tempfile
import shutil

import numpy as np
import cv2
import liblzfse

# パッケージとして実行されない場合のフォールバック
try:
    from iphone.record3d_adapter import convert_r3d_to_session
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from iphone.record3d_adapter import convert_r3d_to_session


RGB_H, RGB_W = 144, 192      # 4:3 RGB(テスト用)
DEP_H, DEP_W = 18, 24        # 4:3 低解像 LiDAR 深度(RGB と同アスペクト)
N_FRAMES = 3
FX, FY, CX, CY = 150.0, 150.0, 96.0, 72.0  # RGB 解像度基準の K


def _make_r3d(path: str) -> None:
    # metadata: K は列優先 [fx,0,0,s,fy,0,x0,y0,1]
    K_colmajor = [FX, 0, 0, 0.0, FY, 0, CX, CY, 1]
    meta = {"K": K_colmajor, "fps": 30, "w": RGB_W, "h": RGB_H}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("metadata", json.dumps(meta))
        for i in range(N_FRAMES):
            rgb = np.full((RGB_H, RGB_W, 3), 40 + i * 30, np.uint8)
            cv2.rectangle(rgb, (40, 30), (120, 100), (0, 0, 200), -1)
            _, jpg = cv2.imencode(".jpg", rgb)
            z.writestr(f"rgbd/{i}.jpg", jpg.tobytes())

            depth = np.full((DEP_H, DEP_W), 0.5, np.float32)
            depth[:, :4] = 4.0   # max_depth_m=3.0 で無効化される領域
            depth[0, :] = 0.0    # 既に無効
            z.writestr(f"rgbd/{i}.depth", liblzfse.compress(depth.tobytes()))

            conf = np.full((DEP_H, DEP_W), 2, np.uint8)
            conf[-1, :] = 0      # min_conf=1 で無効化
            z.writestr(f"rgbd/{i}.conf", liblzfse.compress(conf.tobytes()))


def test_convert_rgb_target():
    tmp = tempfile.mkdtemp()
    try:
        r3d = os.path.join(tmp, "test_000.r3d")
        out = os.path.join(tmp, "session")
        _make_r3d(r3d)
        meta = convert_r3d_to_session(r3d, out, target="rgb", min_conf=1, max_depth_m=3.0)

        assert meta["w"] == RGB_W and meta["h"] == RGB_H
        assert meta["n_frames"] == N_FRAMES
        assert meta["source_type"] == "iphone"
        assert meta["cameras"]["cam0"]["c2w"] == np.eye(4).tolist()
        k = np.array(meta["k"])
        assert abs(k[0, 0] - FX) < 1e-6 and abs(k[0, 2] - CX) < 1e-6

        ad = os.path.join(out, "preprocess", "all_data")
        assert sorted(os.listdir(ad)) == ["00000", "00001", "00002"]
        for fr in sorted(os.listdir(ad)):
            rgb = cv2.imread(os.path.join(ad, fr, "rgb.png"))
            dep = cv2.imread(os.path.join(ad, fr, "depth.png"), cv2.IMREAD_UNCHANGED)
            assert rgb.shape == (RGB_H, RGB_W, 3)
            assert dep.shape == (RGB_H, RGB_W)     # 深度が RGB 解像度へアップサンプル
            assert dep.dtype == np.uint16
            vals, counts = np.unique(dep, return_counts=True)
            assert vals[np.argmax(counts)] == 500   # 0.5m → 500mm
            assert (dep == 4000).sum() == 0         # max_depth 超は無効
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_convert_depth_target_rescales_k():
    tmp = tempfile.mkdtemp()
    try:
        r3d = os.path.join(tmp, "test_000.r3d")
        out = os.path.join(tmp, "session_depth")
        _make_r3d(r3d)
        meta = convert_r3d_to_session(r3d, out, target="depth", min_conf=1, max_depth_m=3.0)

        assert meta["w"] == DEP_W and meta["h"] == DEP_H
        k = np.array(meta["k"])
        assert abs(k[0, 0] - FX * DEP_W / RGB_W) < 1e-6  # fx は w 比でスケール
        dep0 = cv2.imread(
            os.path.join(out, "preprocess", "all_data", "00000", "depth.png"),
            cv2.IMREAD_UNCHANGED,
        )
        assert dep0.shape == (DEP_H, DEP_W)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_convert_rgb_target()
    test_convert_depth_target_rescales_k()
    print("[OK] record3d_adapter 全テスト通過 ✅")
