"""inpaint 済みセッション → LeRobot dataset(1 episode)へ変換し push。

state[t]=qpos[t] / action[t]=qpos[t+1] / detect_span 内のみ採用 / 画像は rgb_WoArm。
設計: Docs/HANDOFF_scaling_pipeline.md §3.5 / §7 / Phase D。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

# 全セッション共通の固定解像度(共有 LeRobot dataset の features を揃えるため)
IMG_W = int(os.environ.get("LEROBOT_IMG_W", "640"))
IMG_H = int(os.environ.get("LEROBOT_IMG_H", "480"))
CAM_KEY = "observation.images.top"


def _load_json(p: Path) -> dict:
    with p.open() as f:
        return json.load(f)


def build_features(joint_names: list[str]) -> dict:
    # shape は tuple で渡す(lerobot の validate_frame が value.shape(tuple)と
    # 厳密比較するため。list だと (6,) != [6] で弾かれる)。
    return {
        CAM_KEY: {"dtype": "video", "shape": (IMG_H, IMG_W, 3),
                  "names": ["height", "width", "channel"]},
        "observation.state": {"dtype": "float32", "shape": (len(joint_names),),
                              "names": joint_names},
        "action": {"dtype": "float32", "shape": (len(joint_names),),
                   "names": joint_names},
    }


def _read_woarm(frame_dir: Path) -> np.ndarray | None:
    for name in ("rgb_WoArm.jpg", "rgb_WoArm.png"):
        p = frame_dir / name
        if p.is_file():
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                return None
            img = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return None


def load_or_create(repo_id: str, fps: int, features: dict, root: Path):
    """既存 hub dataset があれば読み、無ければ create。"""
    import shutil

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    try:
        ds = LeRobotDataset(repo_id, root=root)
        print(f"[lerobot] 既存 dataset を読み込み: {len(ds)} frames / {ds.num_episodes} ep")
        return ds
    except Exception as e:  # noqa: BLE001 — 未作成 or 空
        print(f"[lerobot] 新規 create({repo_id}): {type(e).__name__}")
        shutil.rmtree(root, ignore_errors=True)  # create は root 非存在を要求
        return LeRobotDataset.create(repo_id, fps=fps, features=features,
                                     robot_type="so101", root=root, use_videos=True)


def convert_and_push(session_dir: str | Path, repo_id: str,
                     private: bool = True, push: bool = True,
                     root: str | Path | None = None, frame_limit: int | None = None,
                     log=print) -> dict:
    session_dir = Path(session_dir)
    pp = session_dir / "preprocess"
    so101 = _load_json(pp / "so101_trajectory.json")
    meta_p = session_dir / "meta.json"
    task = (_load_json(meta_p).get("task_label") if meta_p.exists()
            else "manipulation")

    joint_names = so101.get("joint_names",
                            ["shoulder_pan", "shoulder_lift", "elbow_flex",
                             "wrist_flex", "wrist_roll", "gripper"])
    fps = int(round(float(so101.get("fps", 30.0))))
    frames = so101["frames"]
    qpos = np.array([fr["qpos"] for fr in frames], dtype=np.float32)  # (N,6)

    # detect_span 内のみ採用(手未検出フレームは IK が不正確)
    span = None
    mp_ = pp / "metrics.json"
    if mp_.exists():
        span = _load_json(mp_).get("detect_span")
    if not span:
        span = [0, len(frames) - 1]
    lo, hi = int(span[0]), int(span[1])
    if frame_limit is not None:
        hi = min(hi, lo + frame_limit - 1)

    root = Path(root) if root else Path("/tmp") / f"lerobot_{repo_id.split('/')[-1]}"
    features = build_features(joint_names)
    ds = load_or_create(repo_id, fps, features, root)

    all_data = pp / "all_data"
    n_added, n_skip = 0, 0
    for t in range(lo, hi + 1):
        fd = all_data / f"{t:05d}"
        img = _read_woarm(fd)
        if img is None:
            n_skip += 1
            continue
        state = qpos[t]
        action = qpos[t + 1] if t < hi else qpos[t]   # absolute joint target
        ds.add_frame({
            CAM_KEY: img,
            "observation.state": state,
            "action": action.astype(np.float32),
            "task": task,
        })
        n_added += 1
    ds.save_episode()
    log(f"[lerobot] episode 追加: {n_added} frames (skip {n_skip}) task='{task}'")

    if push:
        ds.push_to_hub(private=private)
        log(f"[lerobot] push_to_hub → {repo_id}")
    return {"n_added": n_added, "n_skip": n_skip, "span": [lo, hi], "task": task,
            "num_episodes": ds.num_episodes}
