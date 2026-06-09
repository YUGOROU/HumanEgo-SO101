# -*- coding: utf-8 -*-
# @FileName: diagnose_detection.py

"""
====================================================================================================
手検出失敗の原因切り分け (diagnose_detection.py)
====================================================================================================

役割:
    detect_rate が低いセッション(例: 実機料理3本で 0.26〜0.44)について、
    「どのフレームで・なぜ」検出が落ちているかをフレーム単位で分類し、
    タイムライン + 失敗フレームのコンタクトシートとして可視化する。

    extract_hand_trajectory と同じ検出器・同じ判定経路を踏み、失敗フレームを
    以下のカテゴリへ分類する:

      ok          : 採用 side の手が検出され深度も有効(= extract で valid になる)
      other_side  : 手は検出されたが採用 side ではない(handedness 取り違え/逆手のみ)
      no_hand     : production しきい値(min_conf=0.3)では手が 1 本も出ない
      low_conf    : no_hand のうち、しきい値を 0.05 に緩めると採用 side が出る
                    (= 検出器は見えているが confidence 不足。閾値/画質で回復可能)
      depth_fail  : 採用 side は検出されたが pinch/wrist とも深度が欠落

入力:
    <session>/preprocess/session_meta.json, all_data/<idx>/{rgb.jpg|rgb.png, depth.png}
    <session>/preprocess/hand_trajectory.json(採用 side を読む。無ければ --side 必須)

出力:
    <session>/preprocess/detect_diag.json   フレーム別分類 + サマリ
    <session>/preprocess/detect_diag.png    タイムライン + 失敗フレーム例(ランドマーク重畳)

使い方:
    .venv-iphone/bin/python -m iphone.diagnose_detection --session data/<session>
====================================================================================================
"""

from __future__ import annotations

import os
import json
import argparse
import logging
from collections import Counter
from pathlib import Path

import numpy as np

os.environ.setdefault("GLOG_minloglevel", "3")
logging.getLogger("absl").setLevel(logging.ERROR)

from iphone.extract_hand_trajectory import (  # noqa: E402
    MODEL_PATH, WRIST, THUMB_TIP, INDEX_TIP,
    _build_landmarker, _depth_at, resolve_rgb,
)

PROD_CONF = 0.3    # extract_hand_trajectory の既定 min_conf
LOOSE_CONF = 0.05  # 「検出器には見えているか」を測る緩いしきい値

CAT_COLORS = {
    "ok":         (0.20, 0.70, 0.30),
    "other_side": (0.95, 0.60, 0.10),
    "low_conf":   (0.85, 0.35, 0.75),
    "no_hand":    (0.85, 0.15, 0.15),
    "depth_fail": (0.25, 0.45, 0.95),
}


def _detect_hands(landmarker, mp, img_rgb: np.ndarray) -> list[dict]:
    """1 フレーム検出。[{label, score, landmarks(21x2 正規化)}] を返す。"""
    mpimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    res = landmarker.detect(mpimg)
    hands = []
    for hi, hlm in enumerate(res.hand_landmarks or []):
        hands.append({
            "label": res.handedness[hi][0].category_name,
            "score": float(res.handedness[hi][0].score),
            "lm": np.array([[p.x, p.y] for p in hlm], dtype=np.float64),
        })
    return hands


def _classify_frame(hands_prod: list[dict], hands_loose: list[dict],
                    side: str, dep_mm: np.ndarray, w: int, h: int) -> tuple[str, dict]:
    """フレーム 1 枚をカテゴリ分類。(category, 詳細 dict) を返す。"""
    chosen = [hd for hd in hands_prod if hd["label"] == side]
    if chosen:
        hd = max(chosen, key=lambda x: x["score"])
        # extract と同じ深度判定: pinch 中点 → ダメなら wrist
        tt, it = hd["lm"][THUMB_TIP], hd["lm"][INDEX_TIP]
        mid_u, mid_v = (tt[0] + it[0]) / 2 * w, (tt[1] + it[1]) / 2 * h
        z = _depth_at(dep_mm, mid_u, mid_v, win=5)
        if z <= 1e-3:
            z = _depth_at(dep_mm, hd["lm"][WRIST][0] * w, hd["lm"][WRIST][1] * h, win=8)
        if z <= 1e-3:
            return "depth_fail", {"score": hd["score"]}
        return "ok", {"score": hd["score"]}
    if hands_prod:
        return "other_side", {"labels": [f"{hd['label']}:{hd['score']:.2f}" for hd in hands_prod]}
    if any(hd["label"] == side for hd in hands_loose):
        best = max((hd for hd in hands_loose if hd["label"] == side), key=lambda x: x["score"])
        return "low_conf", {"score": best["score"]}
    return "no_hand", {}


def diagnose(session_dir: str, side: str | None = None, max_tiles: int = 12) -> dict:
    import cv2

    sdir = Path(session_dir)
    pp = sdir / "preprocess"
    meta = json.load(open(pp / "session_meta.json"))
    n_frames = int(meta["n_frames"])

    if side is None:
        try:
            side = json.load(open(pp / "hand_trajectory.json"))["side"]
        except (FileNotFoundError, KeyError):
            raise SystemExit("hand_trajectory.json が無い。--side left/right を指定してください。")

    lm_prod, mp = _build_landmarker(num_hands=2, min_conf=PROD_CONF)
    lm_loose, _ = _build_landmarker(num_hands=2, min_conf=LOOSE_CONF)

    cats: list[str] = []
    details: list[dict] = []
    fail_tiles: list[tuple[int, str, np.ndarray, list[dict]]] = []  # (idx, cat, img, hands)

    print(f"[diag] {sdir.name}: {n_frames} フレームを分類中 (side={side})...")
    for fi in range(n_frames):
        fdir = str(sdir / "preprocess" / "all_data" / f"{fi:05d}")
        rgb_path = resolve_rgb(fdir)
        dep = cv2.imread(os.path.join(fdir, "depth.png"), cv2.IMREAD_UNCHANGED)
        img = cv2.imread(rgb_path, cv2.IMREAD_COLOR) if rgb_path else None
        if img is None or dep is None:
            cats.append("no_hand"); details.append({"note": "frame 読込失敗"})
            continue
        h, w = img.shape[:2]
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        hands_prod = _detect_hands(lm_prod, mp, img_rgb)
        hands_loose = _detect_hands(lm_loose, mp, img_rgb)
        cat, det = _classify_frame(hands_prod, hands_loose, side, dep, w, h)
        cats.append(cat); details.append(det)
        if cat != "ok":
            fail_tiles.append((fi, cat, img_rgb, hands_loose))
    lm_prod.close(); lm_loose.close()

    counts = Counter(cats)
    summary = {
        "session": sdir.name,
        "side": side,
        "n_frames": n_frames,
        "counts": dict(counts),
        "detect_rate_prod": round(counts["ok"] / n_frames, 4) if n_frames else 0.0,
        # low_conf まで救えた場合の上限(深度は ok 前提の概算)
        "detect_rate_if_low_conf": round((counts["ok"] + counts["low_conf"]) / n_frames, 4)
        if n_frames else 0.0,
        "frames": [{"frame": i, "cat": c, **d} for i, (c, d) in enumerate(zip(cats, details))],
    }
    out_json = pp / "detect_diag.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, ensure_ascii=False)

    _render_report(sdir, cats, fail_tiles, side, counts, max_tiles)

    print(f"[diag] 分類: " + "  ".join(f"{k}={v}" for k, v in counts.most_common()))
    print(f"[diag] detect_rate: 現状 {summary['detect_rate_prod']:.2f} → "
          f"low_conf 回収時 {summary['detect_rate_if_low_conf']:.2f}")
    print(f"[diag] → {out_json} / detect_diag.png")
    return summary


def _render_report(sdir: Path, cats: list[str],
                   fail_tiles: list, side: str, counts: Counter, max_tiles: int) -> None:
    """タイムライン + 失敗フレーム例の PNG を preprocess/detect_diag.png へ。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    n = len(cats)
    # 失敗フレームを時間軸で均等サンプリング
    step = max(1, len(fail_tiles) // max_tiles) if fail_tiles else 1
    tiles = fail_tiles[::step][:max_tiles]

    ncols = 4
    nrows_tiles = (len(tiles) + ncols - 1) // ncols if tiles else 0
    fig = plt.figure(figsize=(14, 2.2 + 2.6 * nrows_tiles))
    gs = fig.add_gridspec(1 + nrows_tiles, ncols,
                          height_ratios=[0.45] + [1] * nrows_tiles)

    # --- タイムライン(カテゴリ別色帯) ---
    ax = fig.add_subplot(gs[0, :])
    strip = np.zeros((1, n, 3))
    for i, c in enumerate(cats):
        strip[0, i] = CAT_COLORS[c]
    ax.imshow(strip, aspect="auto", extent=(0, n, 0, 1))
    ax.set_yticks([])
    ax.set_xlabel("frame")
    ax.set_title(f"{sdir.name}  side={side}  " +
                 "  ".join(f"{k}={v}" for k, v in counts.most_common()))
    ax.legend(handles=[Patch(color=CAT_COLORS[k], label=k) for k in CAT_COLORS],
              loc="upper right", ncol=5, fontsize=8, framealpha=0.9)

    # --- 失敗フレーム例(緩い検出のランドマーク重畳) ---
    for ti, (fi, cat, img, hands) in enumerate(tiles):
        ax = fig.add_subplot(gs[1 + ti // ncols, ti % ncols])
        h, w = img.shape[:2]
        ax.imshow(img)
        for hd in hands:
            color = "lime" if hd["label"] == side else "orange"
            ax.scatter(hd["lm"][:, 0] * w, hd["lm"][:, 1] * h, s=4, c=color)
            wr = hd["lm"][WRIST]
            ax.text(wr[0] * w, wr[1] * h, f"{hd['label'][0]}:{hd['score']:.2f}",
                    color=color, fontsize=7)
        ax.set_title(f"#{fi}  {cat}", fontsize=9,
                     color="black" if cat != "no_hand" else "red")
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(sdir / "preprocess" / "detect_diag.png", dpi=110)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="手検出失敗のフレーム別原因分類 + 可視化")
    p.add_argument("--session", required=True, help="セッションディレクトリ")
    p.add_argument("--side", default=None, help="採用 side(省略時は hand_trajectory.json から)")
    p.add_argument("--max_tiles", type=int, default=12, help="コンタクトシートの失敗フレーム数")
    args = p.parse_args()
    diagnose(args.session, side=args.side, max_tiles=args.max_tiles)


if __name__ == "__main__":
    main()
