# -*- coding: utf-8 -*-
# @FileName: record3d_adapter.py

"""
====================================================================================================
Record3D → HumanEgo セッションディレクトリ変換アダプタ (record3d_adapter.py)
====================================================================================================

役割:
    iPhone 16 Pro + Record3D が出力する `.r3d` 録画ファイル(RGB + LiDAR 深度)を、
    HumanEgo の前処理パイプライン (RobotPreprocess / DepthLifter / MediaPipeHands) が
    そのまま消費できるセッションディレクトリ形式へ変換する。これは Aria の AriaCam
    ステージ(VRS → rgb + k + c2w)に対応する iPhone 側の入口。

収録運用 = 固定俯瞰(確定済み, Docs/aria_dependency_map.md §4.5):
    iPhone を三脚固定し SO-101 デプロイ用の俯瞰カメラと同位置で収録するため、
    カメラ姿勢は一定 → c2w = identity(カメラ frame = world frame)。よって Record3D
    metadata の per-frame poses(クォータニオン+並進)は使用しない。本アダプタが
    metadata から必要とするのは内部パラメータ K と fps のみ。

.r3d フォーマット(zip):
    metadata               : JSON。K(列優先 [fx,0,0,s,fy,0,x0,y0,1]), fps 等。
    rgbd/<i>.jpg           : RGB フレーム(録画解像度)。
    rgbd/<i>.depth         : LZFSE 圧縮 float32 深度マップ(メートル単位, 例 256x192)。
    rgbd/<i>.conf          : uint8 信頼度マップ(0-2, 深度と同解像度)。

生成物(DepthLifter / RobotPreprocess が要求する形式):
    <session_dir>/preprocess/session_meta.json
        {source_type:"iphone", fps, w, h, k(3x3), n_frames, dual_arm:false,
         cameras:{cam0:{k, w, h, c2w:identity}}}
    <session_dir>/preprocess/all_data/<idx:05d>/rgb.png    : RGB(作業解像度)
    <session_dir>/preprocess/all_data/<idx:05d>/depth.png  : uint16 深度(ミリメートル)
                                                              ※DepthLifter は uint16 mm を要求

解像度の扱い:
    DepthLifter は depth_m[v, u] を RGB 上の (u,v) 画素で参照するため、rgb.png /
    depth.png / k は同一解像度でなければならない。Record3D の K は RGB 解像度基準なので、
    既定では RGB 解像度を作業解像度とし、低解像 LiDAR 深度を RGB 解像度へ最近傍補間で
    アップサンプルする(検出/トラッキング品質を優先し、K の再スケールも不要)。
    --target で depth 解像度や任意 WxH に切替可能(その場合 K を再スケール)。

依存:
    pip install numpy opencv-python pyliblzfse   (liblzfse は .depth/.conf の伸長に必須)
====================================================================================================
"""

from __future__ import annotations

import os
import io
import json
import zipfile
import argparse
import multiprocessing as mp
import tempfile
import shutil
from typing import Dict, List, Optional, Tuple

import numpy as np


# ==================================================================
# 低レベルユーティリティ
# ==================================================================
def _decompress_lzfse(raw: bytes) -> bytes:
    """LZFSE 圧縮バイト列を伸長する。"""
    try:
        import liblzfse
    except ImportError as e:
        raise ImportError(
            "liblzfse が必要です。`pip install pyliblzfse` を実行してください "
            "(.depth / .conf の伸長に使用)。"
        ) from e
    return liblzfse.decompress(raw)


def _infer_depth_hw(n_floats: int, rgb_h: int, rgb_w: int) -> Tuple[int, int]:
    """
    深度マップの float 要素数と RGB アスペクト比から深度の (h, w) を推定する。
    iPhone の LiDAR 深度(例 256x192)は RGB と同じアスペクト比を持つため、
    w/h = rgb_w/rgb_h かつ w*h = n_floats を解いて求める。
    """
    if n_floats <= 0:
        raise ValueError("空の深度データです。")
    aspect = rgb_w / float(rgb_h)
    h = int(round((n_floats / aspect) ** 0.5))
    w = int(round(n_floats / h)) if h > 0 else 0
    if h * w != n_floats:
        # アスペクト比から外れる場合は既知の LiDAR 解像度候補で照合
        for cand_h, cand_w in [(192, 256), (256, 192), (240, 320), (320, 240),
                               (180, 240), (480, 640), (640, 480)]:
            if cand_h * cand_w == n_floats:
                return cand_h, cand_w
        raise ValueError(
            f"深度解像度を特定できません: n_floats={n_floats}, "
            f"rgb=({rgb_h}x{rgb_w})。--depth_hw H W で明示してください。"
        )
    return h, w


def _parse_intrinsics(meta: Dict) -> np.ndarray:
    """
    Record3D metadata から 3x3 内部パラメータ行列を取り出す。
    K は列優先で [fx, 0, 0, s, fy, 0, x0, y0, 1] の 9 要素。
    """
    k_flat = None
    for key in ("K", "intrinsicMatrix", "k"):
        if key in meta and meta[key] is not None:
            k_flat = np.array(meta[key], dtype=np.float64).reshape(-1)
            break
    if k_flat is None or k_flat.size != 9:
        raise KeyError(
            "metadata に内部パラメータ K(9要素)が見つかりません。"
            f"利用可能キー: {sorted(meta.keys())}"
        )
    # 列優先 flatten: index 0=fx, 3=s, 4=fy, 6=x0, 7=y0
    fx, s, x0 = k_flat[0], k_flat[3], k_flat[6]
    fy, y0 = k_flat[4], k_flat[7]
    return np.array([[fx, s, x0],
                     [0.0, fy, y0],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def _scale_intrinsics(k: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """解像度変更に合わせて K をスケールする(fx,cx を sx 倍, fy,cy を sy 倍)。"""
    k2 = k.copy()
    k2[0, 0] *= sx
    k2[0, 2] *= sx
    k2[1, 1] *= sy
    k2[1, 2] *= sy
    k2[0, 1] *= sx  # skew
    return k2


# ==================================================================
# .r3d 読み出し
# ==================================================================
class Record3DReader:
    """`.r3d`(zip)または展開済みディレクトリを読み出すリーダ。"""

    def __init__(self, r3d_path: str):
        self.r3d_path = r3d_path
        self._zip: Optional[zipfile.ZipFile] = None
        self._dir: Optional[str] = None

        if os.path.isdir(r3d_path):
            self._dir = r3d_path
        elif zipfile.is_zipfile(r3d_path):
            self._zip = zipfile.ZipFile(r3d_path, "r")
        else:
            raise FileNotFoundError(
                f"{r3d_path} は .r3d(zip)でも展開済みディレクトリでもありません。"
            )
        self._names = self._list_names()
        self.metadata = self._read_metadata()

    # -- 内部 I/O 抽象化(zip / dir 双方に対応) --
    def _list_names(self) -> List[str]:
        if self._zip is not None:
            return self._zip.namelist()
        names = []
        for root, _dirs, files in os.walk(self._dir):
            for f in files:
                rel = os.path.relpath(os.path.join(root, f), self._dir)
                names.append(rel.replace(os.sep, "/"))
        return names

    def _read_bytes(self, name: str) -> bytes:
        if self._zip is not None:
            return self._zip.read(name)
        with open(os.path.join(self._dir, name), "rb") as f:
            return f.read()

    def _read_metadata(self) -> Dict:
        cand = [n for n in self._names if os.path.basename(n) in ("metadata", "metadata.json")]
        if not cand:
            raise KeyError(f".r3d 内に metadata がありません。エントリ: {self._names[:20]}")
        raw = self._read_bytes(cand[0])
        return json.loads(raw.decode("utf-8"))

    def frame_indices(self) -> List[int]:
        """rgbd/<i>.jpg を走査してフレーム番号の昇順リストを返す。"""
        idxs = []
        for n in self._names:
            base = os.path.basename(n)
            if base.endswith(".jpg") and "rgbd" in n:
                stem = base[:-4]
                if stem.isdigit():
                    idxs.append(int(stem))
        return sorted(set(idxs))

    def _find(self, frame_i: int, ext: str) -> Optional[str]:
        target = f"{frame_i}{ext}"
        for n in self._names:
            if "rgbd" in n and os.path.basename(n) == target:
                return n
        return None

    def read_rgb(self, frame_i: int) -> np.ndarray:
        """RGB フレームを BGR ndarray(H,W,3)で返す。"""
        import cv2
        name = self._find(frame_i, ".jpg")
        if name is None:
            raise FileNotFoundError(f"rgbd/{frame_i}.jpg がありません。")
        buf = np.frombuffer(self._read_bytes(name), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)  # BGR
        if img is None:
            raise ValueError(f"frame {frame_i} の JPG をデコードできません。")
        return img

    def read_depth(self, frame_i: int, rgb_h: int, rgb_w: int,
                   depth_hw: Optional[Tuple[int, int]] = None) -> np.ndarray:
        """深度マップ(メートル, float32, H,W)を返す。"""
        name = self._find(frame_i, ".depth")
        if name is None:
            raise FileNotFoundError(f"rgbd/{frame_i}.depth がありません。")
        raw = _decompress_lzfse(self._read_bytes(name))
        arr = np.frombuffer(raw, dtype=np.float32)
        h, w = depth_hw if depth_hw else _infer_depth_hw(arr.size, rgb_h, rgb_w)
        return arr.reshape(h, w).copy()

    def read_conf(self, frame_i: int, h: int, w: int) -> Optional[np.ndarray]:
        """信頼度マップ(uint8 0-2, H,W)を返す。無ければ None。"""
        name = self._find(frame_i, ".conf")
        if name is None:
            return None
        raw = _decompress_lzfse(self._read_bytes(name))
        arr = np.frombuffer(raw, dtype=np.uint8)
        if arr.size != h * w:
            return None
        return arr.reshape(h, w).copy()

    def close(self):
        if self._zip is not None:
            self._zip.close()


# ==================================================================
# 1 フレーム変換(直列・並列で共有。並列時はプロセスごとに reader を初期化)
# ==================================================================
_WORKER: Dict = {}


def _frame_worker_init(r3d_path: str, params: Dict) -> None:
    """Pool プロセス初期化: reader と変換パラメータをプロセスローカルに持つ。"""
    _WORKER["reader"] = Record3DReader(r3d_path)
    _WORKER["p"] = params


def _frame_worker(task: Tuple[int, int]) -> int:
    """(out_idx, fi) の 1 フレームを読み→マスク→リサイズ→rgb/depth 書き出し。"""
    import cv2
    out_idx, fi = task
    r: Record3DReader = _WORKER["reader"]
    p: Dict = _WORKER["p"]

    rgb = r.read_rgb(fi)                                        # BGR
    depth_m = r.read_depth(fi, p["rgb_h"], p["rgb_w"], p["depth_hw"])
    conf = r.read_conf(fi, p["dep_h"], p["dep_w"])

    if conf is not None and p["min_conf"] > 0:
        depth_m = np.where(conf >= p["min_conf"], depth_m, 0.0)
    depth_m = np.where(np.isfinite(depth_m), depth_m, 0.0)
    if p["max_depth_m"] > 0:
        depth_m = np.where(depth_m <= p["max_depth_m"], depth_m, 0.0)

    out_w, out_h = p["out_w"], p["out_h"]
    if (rgb.shape[1], rgb.shape[0]) != (out_w, out_h):
        rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
    if (depth_m.shape[1], depth_m.shape[0]) != (out_w, out_h):
        depth_m = cv2.resize(depth_m, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    depth_mm = np.clip(depth_m * 1000.0, 0, 65535).astype(np.uint16)

    frame_dir = os.path.join(p["all_data_dir"], f"{out_idx:05d}")
    os.makedirs(frame_dir, exist_ok=True)
    if p["rgb_ext"] == "jpg":
        cv2.imwrite(os.path.join(frame_dir, "rgb.jpg"), rgb,
                    [cv2.IMWRITE_JPEG_QUALITY, p["jpeg_quality"]])
    else:
        cv2.imwrite(os.path.join(frame_dir, "rgb.png"), rgb)
    cv2.imwrite(os.path.join(frame_dir, "depth.png"), depth_mm)
    return out_idx


# ==================================================================
# 変換本体
# ==================================================================
def convert_r3d_to_session(
    r3d_path: str,
    session_dir: str,
    target: str = "rgb",
    min_conf: int = 1,
    max_depth_m: float = 3.0,
    depth_hw: Optional[Tuple[int, int]] = None,
    fps_override: Optional[float] = None,
    rgb_format: str = "jpg",
    jpeg_quality: int = 90,
    frame_stride: int = 1,
    workers: int = 0,
) -> Dict:
    """
    `.r3d` をセッションディレクトリへ変換する。

    Args:
        r3d_path:   .r3d ファイル or 展開済みディレクトリ。
        session_dir: 出力セッションディレクトリ(例 data/<task>/iphone/iphone_<task>_000)。
        target:     作業解像度。"rgb"(既定: RGB解像度・深度をアップサンプル) /
                    "depth"(深度解像度・RGBをダウンサンプル・K再スケール) /
                    "WxH"(任意, 例 "640x480")。
        min_conf:   この値未満の信頼度の深度画素を無効(0)にする(0=全採用, 1=低信頼除外)。
        max_depth_m: これを超える深度を無効(0)にする(俯瞰の天井/背景除去)。
        depth_hw:   深度解像度を (H, W) で明示(自動推定が外れる場合)。
        fps_override: metadata の fps を上書き。

    Returns:
        生成した session_meta(dict)。
    """
    import cv2

    reader = Record3DReader(r3d_path)
    meta = reader.metadata
    k_rgb = _parse_intrinsics(meta)
    fps = float(fps_override if fps_override is not None
                else meta.get("fps", meta.get("frameRate", 30)))

    frame_idxs = reader.frame_indices()
    if not frame_idxs:
        raise RuntimeError(f"{r3d_path} に RGB フレームが見つかりません。")

    # 出力先準備
    all_data_dir = os.path.join(session_dir, "preprocess", "all_data")
    os.makedirs(all_data_dir, exist_ok=True)

    # 先頭フレームで作業解像度と K を確定
    rgb0 = reader.read_rgb(frame_idxs[0])
    rgb_h, rgb_w = rgb0.shape[:2]
    dep0 = reader.read_depth(frame_idxs[0], rgb_h, rgb_w, depth_hw)
    dep_h, dep_w = dep0.shape
    if depth_hw is None:
        depth_hw = (dep_h, dep_w)

    if target == "rgb":
        out_w, out_h = rgb_w, rgb_h
        k_out = k_rgb.copy()
    elif target == "depth":
        out_w, out_h = dep_w, dep_h
        k_out = _scale_intrinsics(k_rgb, dep_w / rgb_w, dep_h / rgb_h)
    else:
        try:
            tw, th = target.lower().split("x")
            out_w, out_h = int(tw), int(th)
        except Exception as e:
            raise ValueError(f"--target は rgb / depth / WxH 形式: 受信値 '{target}'") from e
        k_out = _scale_intrinsics(k_rgb, out_w / rgb_w, out_h / rgb_h)

    print(f"[Record3DAdapter] frames={len(frame_idxs)}  rgb=({rgb_h}x{rgb_w})  "
          f"depth=({dep_h}x{dep_w})  target=({out_h}x{out_w})  fps={fps:.2f}")
    print(f"[Record3DAdapter] K(out)=\n{np.array2string(k_out, precision=2)}")

    # フレーム間引き(fps を 1/frame_stride に)
    frame_stride = max(1, int(frame_stride))
    if frame_stride > 1:
        frame_idxs = frame_idxs[::frame_stride]
        fps = fps / frame_stride

    rgb_ext = "jpg" if rgb_format.lower() in ("jpg", "jpeg") else "png"
    reader.close()  # 各フレームはワーカ側で reader を再構築して読む(並列安全)

    # 全フレーム共通の変換パラメータ(直列/並列で共有)
    params = {
        "rgb_h": rgb_h, "rgb_w": rgb_w, "dep_h": dep_h, "dep_w": dep_w,
        "depth_hw": depth_hw, "out_w": out_w, "out_h": out_h,
        "min_conf": min_conf, "max_depth_m": max_depth_m,
        "rgb_ext": rgb_ext, "jpeg_quality": int(jpeg_quality),
        "all_data_dir": all_data_dir,
    }
    tasks = list(enumerate(frame_idxs))
    written = 0
    nproc = (os.cpu_count() or 1) if workers in (0, None) else max(1, workers)
    if nproc > 1 and len(tasks) > 1:
        # spawn: macOS で cv2/numpy を子プロセスに安全に持ち込む
        ctx = mp.get_context("spawn")
        with ctx.Pool(nproc, initializer=_frame_worker_init,
                      initargs=(r3d_path, params)) as pool:
            for _ in pool.imap_unordered(_frame_worker, tasks, chunksize=4):
                written += 1
        print(f"[Record3DAdapter] 並列変換 {nproc} プロセス")
    else:
        _frame_worker_init(r3d_path, params)
        for t in tasks:
            _frame_worker(t)
            written += 1

    # session_meta.json(RobotPreprocess / DepthLifter が読む形式)
    k_list = k_out.tolist()
    session_meta = {
        "source_type": "iphone",
        "fps": fps,
        "w": out_w,
        "h": out_h,
        "k": k_list,
        "n_frames": written,
        "dual_arm": False,
        "cameras": {
            "cam0": {
                "k": k_list,
                "w": out_w,
                "h": out_h,
                "c2w": np.eye(4).tolist(),  # 固定俯瞰 → カメラ frame = world frame
            }
        },
        "_adapter": {
            "tool": "iphone.record3d_adapter",
            "target": target,
            "min_conf": min_conf,
            "max_depth_m": max_depth_m,
            "depth_native_hw": [dep_h, dep_w],
            "rgb_native_hw": [rgb_h, rgb_w],
            "rgb_format": rgb_ext,
            "frame_stride": frame_stride,
        },
    }
    # EgoCapture raw bundle が metadata に poses/transforms を含む場合は引き継ぐ
    # (将来のカメラ↔ロボット外部キャリブ用。現状は camera 固定で未使用)。
    ego = meta.get("_egocapture", {})
    if isinstance(ego, dict) and (ego.get("poses") or ego.get("transforms")):
        poses = ego.get("poses") or []
        transforms = ego.get("transforms") or []
        session_meta["_capture"] = {
            "poses": poses[::frame_stride] if poses else [],
            "transforms": transforms[::frame_stride] if transforms else [],
        }
    # LeRobot task ラベル(端末が付けた合成自然文)を session_meta へ引き継ぐ。
    # ingest._write_meta がこれを優先し、無ければ --task-label にフォールバック。
    if isinstance(ego, dict) and ego.get("task_label"):
        session_meta["task_label"] = ego["task_label"]
        if ego.get("modifier"):
            session_meta["skill_modifier"] = ego["modifier"]
    meta_path = os.path.join(session_dir, "preprocess", "session_meta.json")
    with open(meta_path, "w") as f:
        json.dump(session_meta, f, indent=2)

    print(f"[Record3DAdapter] {written} フレームを書き出し → {all_data_dir}")
    print(f"[Record3DAdapter] session_meta → {meta_path}")
    return session_meta


# ==================================================================
# CLI
# ==================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Record3D .r3d → HumanEgo セッションディレクトリ変換(固定俯瞰)。"
    )
    parser.add_argument("--r3d", required=True, help=".r3d ファイル or 展開済みディレクトリ")
    parser.add_argument("--out", required=True, help="出力セッションディレクトリ")
    parser.add_argument("--target", default="rgb",
                        help="作業解像度: rgb(既定) / depth / WxH(例 640x480)")
    parser.add_argument("--min_conf", type=int, default=1,
                        help="この信頼度未満の深度を無効化(0=全採用)")
    parser.add_argument("--max_depth_m", type=float, default=3.0,
                        help="この距離超の深度を無効化(m)")
    parser.add_argument("--depth_hw", type=int, nargs=2, default=None, metavar=("H", "W"),
                        help="深度解像度を明示(自動推定が外れる場合)")
    parser.add_argument("--fps", type=float, default=None, help="fps 上書き")
    parser.add_argument("--rgb_format", default="jpg", choices=["jpg", "png"],
                        help="RGB 保存形式(既定 jpg=軽量・高速 / png=可逆)")
    parser.add_argument("--jpeg_quality", type=int, default=90, help="JPEG 品質(0-100)")
    parser.add_argument("--frame_stride", type=int, default=1,
                        help="フレーム間引き(1=全, 2=1/2, 3=1/3。fps も連動)")
    parser.add_argument("--workers", type=int, default=0,
                        help="並列プロセス数(0=全コア, 1=直列)")
    args = parser.parse_args()

    convert_r3d_to_session(
        r3d_path=args.r3d,
        session_dir=args.out,
        target=args.target,
        min_conf=args.min_conf,
        max_depth_m=args.max_depth_m,
        depth_hw=tuple(args.depth_hw) if args.depth_hw else None,
        fps_override=args.fps,
        rgb_format=args.rgb_format,
        jpeg_quality=args.jpeg_quality,
        frame_stride=args.frame_stride,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()

# 例:
# python -m iphone.record3d_adapter --r3d ./recordings/grasp_almond_000.r3d \
#   --out ./data/grasp_almond/iphone/iphone_grasp_almond_000 --target rgb --min_conf 1
