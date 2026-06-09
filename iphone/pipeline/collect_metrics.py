"""既存の hand_trajectory.json / so101_trajectory.json を集約し、contact sheet の
1 行になる metrics.json を生成する。

新規計算は qpos_jerk_max(軌道の暴れ検出)のみ。他は読み出すだけ。
設計: Docs/HANDOFF_scaling_pipeline.md §3.2。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

# contact sheet の赤バッジ判定しきい値(Docs/HANDOFF_scaling_pipeline.md §3.2)
# detect_rate は detect_span 内(手が初めて/最後に映った区間)で測る。
# 全フレームで測ると収録のリードイン/アウト(手がシーン外)に支配され、
# 検出器が健全でも 0.26〜0.44 に落ちる(実機料理3本の「壊滅」の正体)。
TH_DETECT_RATE = 0.85      # span 内手検出率がこれ未満で要注意
TH_IK_MEDIAN_MM = 8.0      # IK 誤差 median[mm]
TH_IK_P95_MM = 20.0        # IK 誤差 p95[mm]
TH_JERK = 0.6              # qpos 2 階差分 max[rad/frame^2]。経験的初期値(要調整)


def _load(session_dir: Path, name: str) -> dict[str, Any]:
    p = session_dir / "preprocess" / name
    if not p.exists():
        raise FileNotFoundError(f"{name} が無い: {p}")
    with p.open() as f:
        return json.load(f)


def compute_metrics(session_dir: str | Path) -> dict[str, Any]:
    """セッションディレクトリから metrics dict を組む。副作用なし。"""
    session_dir = Path(session_dir)
    hand = _load(session_dir, "hand_trajectory.json")
    so101 = _load(session_dir, "so101_trajectory.json")

    n_frames = int(so101["n_frames"])
    n_detected = int(hand.get("n_detected", 0))
    detect_rate = (n_detected / n_frames) if n_frames else 0.0
    detect_span = hand.get("detect_span", [0, n_frames - 1])
    span_len = int(detect_span[1]) - int(detect_span[0]) + 1
    detect_rate_span = (n_detected / span_len) if span_len > 0 else 0.0

    ik = so101.get("ik_pos_err_mm", {})
    reg = so101.get("registration", {})

    # grasp 分位(把持較正レンジの妥当性)
    grasp = np.array([fr["grasp"] for fr in so101["frames"] if fr.get("grasp") is not None],
                     dtype=float)
    grasp_p10 = float(np.percentile(grasp, 10)) if grasp.size else None
    grasp_p90 = float(np.percentile(grasp, 90)) if grasp.size else None

    # qpos_jerk_max: 検出区間内の qpos 2 階差分の最大絶対値(全関節横断)
    qpos = np.array([fr["qpos"] for fr in so101["frames"]], dtype=float)  # (N,6)
    lo, hi = int(detect_span[0]), int(detect_span[1])
    span = qpos[lo:hi + 1]
    if span.shape[0] >= 3:
        accel = np.diff(span, n=2, axis=0)          # (N-2, 6)
        qpos_jerk_max = float(np.max(np.abs(accel)))
    else:
        qpos_jerk_max = 0.0

    metrics: dict[str, Any] = {
        "session_id": session_dir.name,
        "n_frames": n_frames,
        "fps": float(so101.get("fps", 0.0)),
        "side": so101.get("side"),
        "detect_rate": round(detect_rate, 4),
        "detect_rate_span": round(detect_rate_span, 4),
        "detect_span": list(detect_span),
        "ik_err_median_mm": round(float(ik.get("median", 0.0)), 2),
        "ik_err_p95_mm": round(float(ik.get("p95", 0.0)), 2),
        "ik_err_max_mm": round(float(ik.get("max", 0.0)), 2),
        "grasp_p10": None if grasp_p10 is None else round(grasp_p10, 3),
        "grasp_p90": None if grasp_p90 is None else round(grasp_p90, 3),
        "reg_scale": round(float(reg.get("scale", 0.0)), 4),
        "reg_extent_m": round(float(reg.get("extent", 0.0)), 4),
        "qpos_jerk_max": round(qpos_jerk_max, 4),
    }

    # 赤バッジ flags
    flags: list[str] = []
    if detect_rate_span < TH_DETECT_RATE:
        flags.append(f"detect_rate_span {detect_rate_span:.2f}")
    if metrics["ik_err_median_mm"] > TH_IK_MEDIAN_MM:
        flags.append(f"ik_median {metrics['ik_err_median_mm']}mm")
    if metrics["ik_err_p95_mm"] > TH_IK_P95_MM:
        flags.append(f"ik_p95 {metrics['ik_err_p95_mm']}mm")
    if qpos_jerk_max > TH_JERK:
        flags.append(f"jerk {qpos_jerk_max:.2f}")
    metrics["flags"] = flags
    return metrics


def write_metrics(session_dir: str | Path) -> Path:
    """metrics.json を preprocess/ に書き出してパスを返す。"""
    session_dir = Path(session_dir)
    metrics = compute_metrics(session_dir)
    out = session_dir / "preprocess" / "metrics.json"
    with out.open("w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="metrics.json 生成(既存 JSON 集約)")
    p.add_argument("--session", required=True, help="セッションディレクトリ")
    args = p.parse_args()
    out = write_metrics(args.session)
    m = json.load(open(out))
    badge = ("⚠ " + ", ".join(m["flags"])) if m["flags"] else "✓ clean"
    print(f"[collect_metrics] → {out}")
    print(f"  detect_rate={m['detect_rate']} (span内={m['detect_rate_span']}) "
          f"ik_median={m['ik_err_median_mm']}mm "
          f"ik_p95={m['ik_err_p95_mm']}mm jerk={m['qpos_jerk_max']} | {badge}")


if __name__ == "__main__":
    main()
