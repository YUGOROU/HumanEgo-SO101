"""ZeroGPU(H200)で LaMa inpaint。腕マスクは CPU(MediaPipe)で先に作り、
GPU は LaMa の forward だけに使う(クォータ節約)。

ZeroGPU の 1 コール時間上限のため、マスク済みフレームをチャンク分割して
`@spaces.GPU(duration=...)` を複数回呼ぶ。
設計: Docs/HANDOFF_scaling_pipeline.md §6 / Phase C。
"""
from __future__ import annotations

import glob
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

try:
    import spaces  # HF ZeroGPU
except ImportError:  # ローカル検証用フォールバック(GPU 無し)
    class _Dummy:
        @staticmethod
        def GPU(*a, **k):
            def deco(fn):
                return fn
            return deco
    spaces = _Dummy()  # type: ignore

from arm_mask import build_landmarker, detect_mask

CHUNK_FRAMES = int(os.environ.get("LAMA_CHUNK_FRAMES", "300"))
GPU_DURATION = int(os.environ.get("LAMA_GPU_DURATION", "120"))  # 秒/チャンク


def _resolve_rgb(frame_dir: str):
    for name in ("rgb.jpg", "rgb.png"):
        p = os.path.join(frame_dir, name)
        if os.path.isfile(p):
            return p
    return None


@spaces.GPU(duration=GPU_DURATION)
def _lama_chunk(imgs_rgb: list[np.ndarray], masks: list[np.ndarray]) -> list[np.ndarray]:
    """1 チャンク分を GPU で LaMa inpaint。RGB(np HWC uint8) のリストを返す。"""
    from simple_lama_inpainting import SimpleLama
    lama = SimpleLama()  # cuda があれば自動で cuda
    out = []
    for img, m in zip(imgs_rgb, masks):
        res = lama(Image.fromarray(img), Image.fromarray(m))  # PIL RGB
        out.append(np.asarray(res.convert("RGB")))
    return out


def inpaint_session(session_dir: str | Path, dilate_px: int = 25,
                    out_quality: int = 90, log=print) -> dict:
    """session_dir/preprocess/all_data/*/rgb.* に対し rgb_WoArm.jpg を生成。

    手が写るフレームのみ GPU LaMa、手が無いフレームは原画コピー。
    返り値: 統計 dict。
    """
    session_dir = Path(session_dir)
    all_data = session_dir / "preprocess" / "all_data"
    frame_dirs = sorted(all_data.glob("[0-9]*"))
    if not frame_dirs:
        raise FileNotFoundError(f"all_data が空: {all_data}")

    # --- CPU: マスク生成 ---
    landmarker, mp = build_landmarker()
    to_inpaint = []   # (frame_dir, img_bgr, mask)
    copy_only = []    # (frame_dir, img_bgr)
    log(f"[inpaint] {len(frame_dirs)} フレームのマスクを生成中(CPU)...")
    for fd in frame_dirs:
        rp = _resolve_rgb(str(fd))
        if rp is None:
            continue
        img = cv2.imread(rp, cv2.IMREAD_COLOR)
        if img is None:
            continue
        mask, n_hands = detect_mask(landmarker, mp, img, dilate_px=dilate_px)
        if n_hands > 0:
            to_inpaint.append((fd, img, mask))
        else:
            copy_only.append((fd, img))
    landmarker.close()
    log(f"[inpaint] 手検出 {len(to_inpaint)} / コピーのみ {len(copy_only)}")

    # --- GPU: LaMa をチャンク分割 ---
    n_chunks = (len(to_inpaint) + CHUNK_FRAMES - 1) // max(CHUNK_FRAMES, 1)
    for ci in range(n_chunks):
        batch = to_inpaint[ci * CHUNK_FRAMES:(ci + 1) * CHUNK_FRAMES]
        imgs_rgb = [cv2.cvtColor(b[1], cv2.COLOR_BGR2RGB) for b in batch]
        masks = [b[2] for b in batch]
        log(f"[inpaint] GPU チャンク {ci + 1}/{n_chunks} ({len(batch)} frames)...")
        results = _lama_chunk(imgs_rgb, masks)
        for (fd, _, _), res_rgb in zip(batch, results):
            out = cv2.cvtColor(res_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(fd / "rgb_WoArm.jpg"), out,
                        [cv2.IMWRITE_JPEG_QUALITY, out_quality])

    # --- 手なしフレーム: 原画コピー ---
    for fd, img in copy_only:
        cv2.imwrite(str(fd / "rgb_WoArm.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, out_quality])

    return {"n_frames": len(frame_dirs), "n_inpainted": len(to_inpaint),
            "n_copied": len(copy_only), "n_chunks": n_chunks}
