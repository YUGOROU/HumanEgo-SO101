"""フレーム0の registration 適用カラー点群を preprocess/pointcloud.json に書き出す。

Space の three.js ビューア(SO-101 URDF + 点群)が `/api/pointcloud?sid=` で配信する
ための静的データ。raw repo には depth.png を push しないため、点群は Mac 側(depth が在る)
で事前計算してこの JSON にしておく必要がある。

build_pointcloud(preview_server) を流用。camera 固定前提で frame 0 のシーン点群を
robot base frame(registration 適用)へ載せる。viewer の fetchCloud は frame を変えても
この静的 JSON を受け取る(シーンはほぼ固定なので frame 0 で十分)。
"""
from __future__ import annotations

import argparse
import json
import os

from iphone.preview_server import build_pointcloud


def make_pointcloud_json(session_dir: str, frame: int = 0, stride: int = 4,
                         max_points: int = 25000, apply_reg: bool = True,
                         pos_dp: int = 4, col_dp: int = 3) -> str:
    """preprocess/pointcloud.json を生成しそのパスを返す。座標/色は丸めて軽量化。"""
    pc = build_pointcloud(session_dir, frame=frame, stride=stride,
                          max_points=max_points, apply_reg=apply_reg)
    pc["positions"] = [round(v, pos_dp) for v in pc["positions"]]
    pc["colors"] = [round(v, col_dp) for v in pc["colors"]]
    out = os.path.join(session_dir, "preprocess", "pointcloud.json")
    with open(out, "w") as f:
        json.dump(pc, f, separators=(",", ":"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="frame0 の registration 適用点群を pointcloud.json に保存")
    ap.add_argument("--session", required=True)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--max", type=int, default=25000)
    ap.add_argument("--no-reg", action="store_true", help="registration を適用しない(camera frame)")
    a = ap.parse_args()
    out = make_pointcloud_json(a.session, frame=a.frame, stride=a.stride,
                               max_points=a.max, apply_reg=not a.no_reg)
    size_kb = os.path.getsize(out) / 1024
    print(f"  [pointcloud] {out}  ({size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
