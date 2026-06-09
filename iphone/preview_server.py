# -*- coding: utf-8 -*-
# @FileName: preview_server.py

"""
====================================================================================================
SO-101 URDF + Record3D セッション ブラウザプレビューサーバ (preview_server.py)
====================================================================================================

役割:
    変換済み iPhone セッション(record3d_adapter の出力)と SO-101 URDF を、MacBook の
    ブラウザ(ローカルポート)で同時にプレビューするためのローカル HTTP サーバ。
    ブラウザ側(iphone/viewer/index.html)は three.js + urdf-loader で SO-101 URDF を
    描画し、関節 GUI スライダで姿勢を操作できる。セッションがあれば、収録シーンの
    深度マップから復元したカラー点群を重ねて表示する(= 人間収録シーンに SO-101 を
    「置き換えて」配置するプレビュー)。

配信エンドポイント:
    /                      → iphone/viewer/index.html(ビューア)
    /viewer/<path>         → ビューア静的ファイル
    /robot/<path>          → SO-101 URDF + meshes(--urdf のディレクトリ)
    /robot_urdf            → URDF のファイル名(JSON: {"urdf": "/robot/so101.urdf"})
    /session/<path>        → 変換済みセッションディレクトリ(任意)
    /pointcloud.json       → セッション 1 フレームの復元カラー点群(任意, numpy+cv2 必要)
    /config.json           → ビューア初期設定(robot_urdf, has_session 等)

使い方:
    # SO-101 のみプレビュー
    python -m iphone.preview_server --port 8723

    # 変換済みセッションも重ねてプレビュー
    python -m iphone.preview_server \
        --session ./data/grasp_almond/iphone/iphone_grasp_almond_000 \
        --urdf ~/SO-101/maniskill3_env/assets/robot/so101.urdf \
        --port 8723

依存:
    点群生成のみ numpy + opencv-python が必要(無ければ SO-101 だけ表示)。
====================================================================================================
"""

from __future__ import annotations

import os
import io
import re
import json
import time
import argparse
import threading
import webbrowser
import posixpath
from functools import partial
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

VIEWER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer")
DEFAULT_URDF = os.path.expanduser("~/SO-101/maniskill3_env/assets/robot/so101.urdf")


# ==================================================================
# 点群生成(セッション 1 フレームの深度 → カメラ frame のカラー点群)
# ==================================================================
def _resolve_rgb(frame_dir: str):
    """frame_dir 内の rgb.jpg を優先し、無ければ rgb.png を返す。どちらも無ければ None。"""
    for name in ("rgb.jpg", "rgb.png"):
        p = os.path.join(frame_dir, name)
        if os.path.isfile(p):
            return p
    return None


def _load_registration(session_dir: str):
    """so101_trajectory.json の registration(M, centroid, scale, offset)を読む。無ければ None。"""
    import numpy as np
    tpath = os.path.join(session_dir, "preprocess", "so101_trajectory.json")
    if not os.path.isfile(tpath):
        return None
    with open(tpath) as f:
        traj = json.load(f)
    reg = traj.get("registration")
    if reg is None:
        return None
    return {
        "M": np.array(reg["M"], dtype=np.float64),
        "centroid": np.array(reg["centroid"], dtype=np.float64),
        "scale": float(reg["scale"]),
        "offset": np.array(reg["offset"], dtype=np.float64),
    }


def build_pointcloud(session_dir: str, frame: int = 0, stride: int = 3,
                     max_points: int = 60000, max_depth_m: float = 3.0,
                     apply_reg: bool = False) -> dict:
    """
    session の指定フレームの depth.png(uint16 mm)+ rgb.png + k から
    カメラ frame のカラー点群を復元して返す。c2w=identity なので world=camera frame。

    apply_reg=True のときは so101_trajectory.json の registration(camera→robot base frame
    の相似変換 M/centroid/scale/offset)を点群にも適用し、SO-101 と同じ robot base frame に
    乗せて返す(= グリッパが収録シーン内の手位置を追う「重ね合わせ」表示用)。
    """
    import numpy as np
    import cv2

    meta_path = os.path.join(session_dir, "preprocess", "session_meta.json")
    with open(meta_path) as f:
        meta = json.load(f)
    k = np.array(meta["k"], dtype=np.float64).reshape(3, 3)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]

    frame_dir = os.path.join(session_dir, "preprocess", "all_data", f"{frame:05d}")
    rgb_path = _resolve_rgb(frame_dir)
    rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR) if rgb_path else None  # BGR
    dep = cv2.imread(os.path.join(frame_dir, "depth.png"), cv2.IMREAD_UNCHANGED)  # uint16 mm
    if rgb is None or dep is None:
        raise FileNotFoundError(f"{frame_dir} に rgb.(jpg|png) / depth.png がありません。")

    H, W = dep.shape[:2]
    us = np.arange(0, W, stride)
    vs = np.arange(0, H, stride)
    uu, vv = np.meshgrid(us, vs)
    z = dep[vv, uu].astype(np.float64) / 1000.0  # m
    valid = (z > 1e-3) & (z <= max_depth_m)

    uu, vv, z = uu[valid], vv[valid], z[valid]
    x = (uu - cx) * z / fx
    y = (vv - cy) * z / fy
    pts = np.stack([x, y, z], axis=-1)
    cols = rgb[vv, uu][:, ::-1] / 255.0  # BGR→RGB, 0..1

    # 上限までランダム間引き
    if len(pts) > max_points:
        idx = np.random.choice(len(pts), max_points, replace=False)
        pts, cols = pts[idx], cols[idx]

    frame_used = "camera"
    if apply_reg:
        reg = _load_registration(session_dir)
        if reg is not None:
            pts = (pts @ reg["M"].T - reg["centroid"]) * reg["scale"] + reg["offset"]
            frame_used = "robot"

    return {
        "frame": frame,
        "count": int(len(pts)),
        "wh": [int(W), int(H)],
        "frame_used": frame_used,
        # フラット配列(JS で Float32Array 化しやすい)
        "positions": pts.astype(np.float32).reshape(-1).tolist(),
        "colors": cols.astype(np.float32).reshape(-1).tolist(),
    }


# ==================================================================
# HTTP ハンドラ
# ==================================================================
class PreviewHandler(SimpleHTTPRequestHandler):
    # サーバ起動時に注入
    urdf_path: str = DEFAULT_URDF
    session_dir: str | None = None
    pc_frame: int = 0

    def _has_trajectory(self) -> bool:
        return self.session_dir is not None and os.path.isfile(
            os.path.join(self.session_dir, "preprocess", "so101_trajectory.json"))

    def log_message(self, fmt, *args):
        import sys
        sys.stderr.write("[req] %s\n" % (fmt % args))

    def _send_json(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, abspath: str):
        if not os.path.isfile(abspath):
            self.send_error(404, f"Not found: {abspath}")
            return
        ctype = self.guess_type(abspath)
        try:
            with open(abspath, "rb") as f:
                data = f.read()
        except OSError:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?", 1)[0]

        # --- API ---
        if path == "/config.json":
            return self._send_json({
                "robot_urdf": "/robot/" + os.path.basename(self.urdf_path),
                "has_session": self.session_dir is not None,
                "has_trajectory": self._has_trajectory(),
                "pc_frame": self.pc_frame,
            })

        if path == "/trajectory.json":
            if not self._has_trajectory():
                return self._send_json({"error": "no trajectory"}, code=404)
            tpath = os.path.join(self.session_dir, "preprocess", "so101_trajectory.json")
            return self._send_file(tpath)

        if path == "/pointcloud.json":
            if self.session_dir is None:
                return self._send_json({"error": "no session"}, code=404)
            q = dict(re.findall(r"(\w+)=([^&]+)", self.path.split("?", 1)[-1])) \
                if "?" in self.path else {}
            frame = int(q.get("frame", self.pc_frame))
            stride = int(q.get("stride", 3))
            max_points = int(q.get("max", 60000))
            apply_reg = q.get("apply_reg", "0") in ("1", "true", "True")
            try:
                return self._send_json(build_pointcloud(
                    self.session_dir, frame=frame, stride=stride,
                    max_points=max_points, apply_reg=apply_reg))
            except ImportError:
                return self._send_json(
                    {"error": "numpy/opencv 未導入のため点群を生成できません"}, code=501)
            except Exception as e:
                return self._send_json({"error": str(e)}, code=500)

        # --- 静的: robot(URDF + meshes)---
        if path.startswith("/robot/"):
            rel = path[len("/robot/"):]
            base = os.path.dirname(os.path.abspath(self.urdf_path))
            return self._send_file(os.path.normpath(os.path.join(base, rel)))

        # --- 静的: session ---
        if path.startswith("/session/"):
            if self.session_dir is None:
                return self.send_error(404, "no session")
            rel = path[len("/session/"):]
            return self._send_file(os.path.normpath(os.path.join(self.session_dir, rel)))

        # --- 静的: viewer ---
        if path == "/" or path == "":
            return self._send_file(os.path.join(VIEWER_DIR, "index.html"))
        if path.startswith("/viewer/"):
            rel = path[len("/viewer/"):]
            return self._send_file(os.path.normpath(os.path.join(VIEWER_DIR, rel)))

        # それ以外は viewer ディレクトリ基準
        return self._send_file(os.path.normpath(os.path.join(VIEWER_DIR, path.lstrip("/"))))


def run(urdf_path: str, session_dir: str | None, port: int,
        pc_frame: int = 0, open_browser: bool = True):
    PreviewHandler.urdf_path = os.path.abspath(os.path.expanduser(urdf_path))
    PreviewHandler.session_dir = os.path.abspath(session_dir) if session_dir else None
    PreviewHandler.pc_frame = pc_frame

    if not os.path.isfile(PreviewHandler.urdf_path):
        raise FileNotFoundError(
            f"URDF が見つかりません: {PreviewHandler.urdf_path}\n"
            f"--urdf で SO-101 の so101.urdf を指定してください。"
        )

    httpd = ThreadingHTTPServer(("127.0.0.1", port), PreviewHandler)
    url = f"http://127.0.0.1:{port}/"
    print(f"[preview] URDF    : {PreviewHandler.urdf_path}")
    print(f"[preview] session : {PreviewHandler.session_dir or '(なし)'}")
    print(f"[preview] serving : {url}")
    print("[preview] Ctrl+C で停止")

    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[preview] 停止しました。")
        httpd.shutdown()


def main():
    p = argparse.ArgumentParser(description="SO-101 URDF + Record3D セッション ブラウザプレビュー")
    p.add_argument("--urdf", default=DEFAULT_URDF, help="SO-101 so101.urdf のパス")
    p.add_argument("--session", default=None, help="変換済みセッションディレクトリ(任意)")
    p.add_argument("--port", type=int, default=8723, help="ローカルポート")
    p.add_argument("--frame", type=int, default=0, help="点群に使うフレーム番号")
    p.add_argument("--no-browser", action="store_false", dest="open_browser",
                   help="ブラウザ自動起動を抑制")
    args = p.parse_args()
    run(args.urdf, args.session, args.port, pc_frame=args.frame,
        open_browser=args.open_browser)


if __name__ == "__main__":
    main()
