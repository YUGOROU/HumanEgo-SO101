"""raw / lerobot repo と status.json の読み書き。status 更新は Lock で直列化。

設計: Docs/HANDOFF_scaling_pipeline.md §3.4 / §4.2。
"""
from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
import threading
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.utils import EntryNotFoundError

RAW_REPO = os.environ.get("RAW_REPO", "YUGOROU/humanego-so101-raw")
LEROBOT_REPO = os.environ.get("LEROBOT_REPO", "YUGOROU/humanego-so101-lerobot")
STATUS_FILE = "status.json"

_api = HfApi()
_lock = threading.Lock()


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def get_status() -> dict:
    try:
        p = hf_hub_download(RAW_REPO, STATUS_FILE, repo_type="dataset",
                            force_download=True)
        with open(p) as f:
            return json.load(f)
    except (EntryNotFoundError, FileNotFoundError):
        return {}


def _write_status(status: dict) -> None:
    tf = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(status, tf, indent=2, ensure_ascii=False)
    tf.close()
    _api.upload_file(path_or_fileobj=tf.name, path_in_repo=STATUS_FILE,
                     repo_id=RAW_REPO, repo_type="dataset",
                     commit_message="status update")
    os.unlink(tf.name)


def set_state(sid: str, state: str, **extra) -> dict:
    """status[sid].state を更新(read→update→commit を直列化)。"""
    with _lock:
        status = get_status()
        entry = status.get(sid, {})
        entry.update({"state": state, "updated_at": _now(), **extra})
        status[sid] = entry
        _write_status(status)
        return status


def list_by_state(state: str | None = None) -> list[tuple[str, dict]]:
    status = get_status()
    items = [(sid, e) for sid, e in status.items()
             if state is None or e.get("state") == state]
    return sorted(items)


def download_metrics(sid: str) -> dict:
    try:
        p = hf_hub_download(RAW_REPO, f"sessions/{sid}/preprocess/metrics.json",
                            repo_type="dataset")
        with open(p) as f:
            return json.load(f)
    except (EntryNotFoundError, FileNotFoundError):
        return {}


def download_overlay(sid: str) -> str | None:
    """overlay_*.mp4 を 1 本ダウンロードしてローカルパスを返す。"""
    files = _api.list_repo_files(RAW_REPO, repo_type="dataset")
    cand = [f for f in files
            if f.startswith(f"sessions/{sid}/preprocess/overlay_") and f.endswith(".mp4")]
    if not cand:
        return None
    return hf_hub_download(RAW_REPO, cand[0], repo_type="dataset")


def download_trajectory(sid: str) -> str | None:
    """so101_trajectory.json をローカルへ。three.js ビューア /api/trajectory 用。"""
    try:
        return hf_hub_download(RAW_REPO,
                               f"sessions/{sid}/preprocess/so101_trajectory.json",
                               repo_type="dataset")
    except (EntryNotFoundError, FileNotFoundError):
        return None


def download_pointcloud(sid: str) -> str | None:
    """pointcloud.json(frame0 registration 適用)をローカルへ。/api/pointcloud 用。"""
    try:
        return hf_hub_download(RAW_REPO,
                               f"sessions/{sid}/preprocess/pointcloud.json",
                               repo_type="dataset")
    except (EntryNotFoundError, FileNotFoundError):
        return None


def download_session(sid: str) -> Path:
    """セッション一式(rgb/so101/meta/metrics)をローカルへ。session_dir を返す。"""
    local = snapshot_download(RAW_REPO, repo_type="dataset",
                              allow_patterns=[f"sessions/{sid}/**"])
    return Path(local) / "sessions" / sid


def upload_woarm(sid: str, session_dir: str | Path) -> None:
    """生成した rgb_WoArm.jpg だけを raw repo へ書き戻す。"""
    _api.upload_folder(
        repo_id=RAW_REPO, repo_type="dataset",
        folder_path=str(session_dir),
        path_in_repo=f"sessions/{sid}",
        allow_patterns=["**/rgb_WoArm.jpg"],
        commit_message=f"inpaint woarm: {sid}",
    )
