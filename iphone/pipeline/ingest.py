"""Mac 側 ingest 連鎖ドライバ。

inbox/ の収録物を検出し、未処理のものを
  (入口: zip/dir はそのまま, .r3d だけ record3d_adapter)
  → extract_hand_trajectory → retarget_to_so101
  → render_overlay_video → collect_metrics
の順に処理し、結果を HF Dataset(raw repo)へ push、status.json に `new` で追記する。

入口(inbox に置くもの):
  - **`*.zip`(本命)**: EgoCaptureApp が端末で書き出すセッション zip。中身は既に
    `preprocess/all_data/<idx>/{rgb.jpg,depth.png}` + `session_meta.json` 形式なので
    **展開するだけ**(record3d_adapter は通さない)。
  - `<dir>/`(展開済みセッション): preprocess/session_meta.json を持つディレクトリ。そのまま使う。
  - `*.r3d`(レガシー): 市販 Record3D アプリの録画。record3d_adapter で形式変換する。

- CPU のみ。Claude 介入なし。`make ingest` から 1 コマンドで全未処理を処理。
- 冪等: 出力が既に在るステップは skip。status.json に居るセッションは upload skip。
- per-session try/except: 1 本失敗しても次へ進み、最後にサマリ。

設計: Docs/HANDOFF_scaling_pipeline.md §4.1 / §5 / Phase A。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
import tempfile
import traceback
import zipfile
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import EntryNotFoundError

REPO_DEFAULT = "YUGOROU/humanego-so101-raw"
STATUS_FILE = "status.json"
PY = sys.executable  # .venv-iphone/bin/python(本スクリプトを起動した interpreter)
ROOT = Path(__file__).resolve().parents[2]  # HumanEgo/


def _run(mod: str, *args: str) -> None:
    """iphone モジュールを `python -m` で実行。失敗は CalledProcessError。"""
    cmd = [PY, "-m", mod, *args]
    print(f"  $ {' '.join(cmd[2:])}")
    subprocess.run(cmd, check=True, cwd=ROOT)


def _sanitize(stem: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)


def _exists_overlay(session_dir: Path) -> bool:
    return any((session_dir / "preprocess").glob("overlay_*.mp4"))


def _find_session_root(base: Path) -> Path | None:
    """base 以下で preprocess/session_meta.json を持つディレクトリを探す。"""
    hit = next(base.rglob("preprocess/session_meta.json"), None)
    return hit.parent.parent if hit else None


def _find_raw_bundle_root(base: Path) -> Path | None:
    """base 以下で EgoCapture raw bundle(metadata.json + rgbd/)を持つ dir を探す。"""
    hit = next(base.rglob("metadata.json"), None)
    if hit and (hit.parent / "rgbd").is_dir():
        return hit.parent
    return None


def prepare_session(item: Path, data_dir: Path, frame_stride: int,
                    rgb_format: str) -> Path:
    """inbox の収録物(zip / dir / .r3d)を data/<session_id>/ のセッション形式へ。

    返り値: session_dir(冪等。既に session_meta.json があれば何もしない)。
    """
    session_id = _sanitize(item.stem if item.suffix else item.name)
    session_dir = data_dir / session_id
    pp = session_dir / "preprocess"
    if (pp / "session_meta.json").exists():
        print("  [skip] 入口(既に展開済み)")
        return session_dir

    suffix = item.suffix.lower()
    if suffix == ".r3d":
        # レガシー: 市販 Record3D の .r3d → record3d_adapter で形式変換
        _run("iphone.record3d_adapter", "--r3d", str(item), "--out", str(session_dir),
             "--rgb_format", rgb_format, "--frame_stride", str(frame_stride))
    elif suffix == ".zip":
        # EgoCaptureApp の zip。2 形態を判別:
        #  (a) 完成セッション(preprocess/session_meta.json)= 端末でオンデバイス変換した旧形式
        #      → 展開してコピーするだけ。
        #  (b) raw bundle(metadata.json + rgbd/<i>.{jpg,depth(LZFSE),conf})= 端末は生データのみ
        #      → record3d_adapter で並列変換(端末の発熱/時間を Mac へ移譲)。
        with tempfile.TemporaryDirectory() as td:
            with zipfile.ZipFile(item) as z:
                z.extractall(td)
            tdp = Path(td)
            root = _find_session_root(tdp)
            if root is not None:
                shutil.copytree(root, session_dir, dirs_exist_ok=True)
                print(f"  [unzip] {item.name} → {session_dir}(変換不要)")
            else:
                bundle = _find_raw_bundle_root(tdp)
                if bundle is None:
                    raise ValueError(
                        f"{item.name}: session_meta.json も raw bundle(metadata.json+rgbd/)も無い")
                ego = {}
                try:
                    ego = json.loads((bundle / "metadata.json").read_text()).get("_egocapture") or {}
                except Exception:  # noqa: BLE001
                    ego = {}
                _run("iphone.record3d_adapter",
                     "--r3d", str(bundle), "--out", str(session_dir),
                     "--target", str(ego.get("target", "rgb")),
                     "--min_conf", str(int(ego.get("min_conf", 1))),
                     "--max_depth_m", str(float(ego.get("max_depth_m", 3.0))),
                     "--frame_stride", str(int(ego.get("frame_stride", frame_stride))),
                     "--rgb_format", str(ego.get("rgb_format", rgb_format)),
                     "--workers", "0")
                print(f"  [convert] {item.name} → {session_dir}(record3d_adapter 並列変換)")
    elif item.is_dir():
        # 展開済みセッションディレクトリ
        root = _find_session_root(item) or (item if (item / "preprocess").exists() else None)
        if root is None:
            raise ValueError(f"{item.name}: preprocess/session_meta.json を持たないディレクトリ")
        if root.resolve() != session_dir.resolve():
            shutil.copytree(root, session_dir, dirs_exist_ok=True)
    else:
        raise ValueError(f"{item.name}: 未対応の入口(zip/dir/.r3d のいずれかを inbox に)")
    return session_dir


def process_chain(session_dir: Path, side: str) -> Path:
    """セッション形式の dir に対し extract→retarget→pointcloud→metrics(冪等)。"""
    pp = session_dir / "preprocess"

    # 2) extract_hand_trajectory
    if not (pp / "hand_trajectory.json").exists():
        _run("iphone.extract_hand_trajectory", "--session", str(session_dir), "--side", side)
    else:
        print("  [skip] extract_hand(既処理)")

    # 3) retarget_to_so101
    if not (pp / "so101_trajectory.json").exists():
        _run("iphone.retarget_to_so101", "--session", str(session_dir))
    else:
        print("  [skip] retarget(既処理)")

    # 4) pointcloud.json(Space の three.js ビューア用 registration 適用点群)
    #    旧 render_overlay_video(mp4)は three.js ビューアに置換したため生成しない。
    if not (pp / "pointcloud.json").exists():
        _run("iphone.render_pointcloud_json", "--session", str(session_dir))
    else:
        print("  [skip] pointcloud(既処理)")

    # 5) collect_metrics(常に再生成。安い)
    _run("iphone.pipeline.collect_metrics", "--session", str(session_dir))

    return session_dir


def _check_quality_gate(session_dir: Path) -> list[str]:
    """collect_metrics の赤バッジ flags を返す(空なら合格)。

    detect_rate < 0.85 等のセッションを「撮ったその場で」弾くための fail-fast ゲート。
    実機料理3本(detect_rate 0.26〜0.44)のような無駄撮りを構造的に防ぐ。
    flags の判定自体は collect_metrics.py のしきい値(単一の真実)に従う。
    """
    m = json.load(open(session_dir / "preprocess" / "metrics.json"))
    return list(m.get("flags", []))


def _write_meta(session_dir: Path, source: Path, task_label: str) -> dict:
    so101 = json.load(open(session_dir / "preprocess" / "so101_trajectory.json"))
    # 端末が付けた task ラベル(session_meta.task_label)を優先。無ければ --task-label。
    sm = {}
    try:
        sm = json.load(open(session_dir / "preprocess" / "session_meta.json"))
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    label = sm.get("task_label") or task_label
    meta = {
        "session_id": session_dir.name,
        "task_label": label,
        "skill_modifier": sm.get("skill_modifier"),
        "source": source.name,
        "fps": so101.get("fps"),
        "n_frames": so101.get("n_frames"),
        "side": so101.get("side"),
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    with open(session_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta


def _load_status(api: HfApi, repo: str) -> dict:
    try:
        p = hf_hub_download(repo, STATUS_FILE, repo_type="dataset")
        return json.load(open(p))
    except (EntryNotFoundError, FileNotFoundError):
        return {}


def upload_session(api: HfApi, repo: str, session_dir: Path, meta: dict,
                   include_depth: bool, status: dict) -> bool:
    """raw repo へ push し status を更新。既存なら skip。push したら True。"""
    sid = session_dir.name
    if sid in status:
        print(f"  [skip] upload({sid} は status.json に既存: {status[sid].get('state')})")
        return False

    ignore = None if include_depth else ["**/depth.png"]
    api.upload_folder(
        repo_id=repo, repo_type="dataset",
        folder_path=str(session_dir),
        path_in_repo=f"sessions/{sid}",
        ignore_patterns=ignore,
        commit_message=f"ingest {sid}",
    )
    status[sid] = {
        "state": "new",
        "task_label": meta.get("task_label"),
        "n_frames": meta.get("n_frames"),
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    tmp = session_dir.parent / f".status_{sid}.json"
    with open(tmp, "w") as f:
        json.dump(status, f, indent=2, ensure_ascii=False)
    api.upload_file(path_or_fileobj=str(tmp), path_in_repo=STATUS_FILE,
                    repo_id=repo, repo_type="dataset",
                    commit_message=f"status: +{sid} (new)")
    tmp.unlink(missing_ok=True)
    print(f"  [push] {sid} → {repo}/sessions/{sid}  (depth={'含む' if include_depth else '除外'})")
    return True


def _scan_inbox(inbox: Path) -> list[Path]:
    """inbox 直下の収録物(*.zip / *.r3d / セッションっぽい dir)を列挙。"""
    items = [*inbox.glob("*.zip"), *inbox.glob("*.r3d")]
    seen = {p.resolve() for p in items}
    for d in inbox.iterdir():
        if d.is_dir() and d.resolve() not in seen:
            items.append(d)
    return sorted(items)


def main() -> None:
    p = argparse.ArgumentParser(
        description="inbox の収録物(EgoCapture zip / dir / .r3d)を一括 ingest → raw repo へ push")
    p.add_argument("--inbox", default="inbox", help="収録物の投入ディレクトリ")
    p.add_argument("--data", default="data", help="処理済みセッション格納先")
    p.add_argument("--repo", default=REPO_DEFAULT, help="raw HF Dataset repo")
    p.add_argument("--task-label", default="pick almond and place in bowl")
    p.add_argument("--side", default="auto", help="採用する手: auto/left/right")
    p.add_argument("--frame-stride", type=int, default=1, help=".r3d 経路のみ有効(間引き)")
    p.add_argument("--rgb-format", default="jpg", choices=["jpg", "png"],
                   help=".r3d 経路のみ有効(zip は端末側設定に従う)")
    p.add_argument("--include-depth", action="store_true", help="depth.png も push(既定は除外)")
    p.add_argument("--no-upload", action="store_true", help="処理のみ。HF push しない")
    p.add_argument("--force", action="store_true",
                   help="品質ゲート(metrics flags)に引っかかっても upload する")
    args = p.parse_args()

    inbox = Path(args.inbox)
    data_dir = Path(args.data)
    data_dir.mkdir(exist_ok=True)
    items = _scan_inbox(inbox)
    if not items:
        print(f"[ingest] {inbox}/ に収録物(*.zip/*.r3d/dir)が無い。終了。")
        return

    api = status = None
    if not args.no_upload:
        api = HfApi()
        api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
        status = _load_status(api, args.repo)

    ok, skipped, flagged, failed = [], [], [], []
    for item in items:
        print(f"\n=== {item.name} ===")
        try:
            session_dir = prepare_session(item, data_dir, args.frame_stride, args.rgb_format)
            process_chain(session_dir, args.side)
            meta = _write_meta(session_dir, item, args.task_label)

            # 品質ゲート: 赤バッジ付きセッションは upload しない(--force で突破可)
            flags = _check_quality_gate(session_dir)
            if flags and not args.force:
                flagged.append((session_dir.name, flags))
                print(f"  [GATE] ⚠ 品質ゲート不合格: {', '.join(flags)}")
                print(f"         原因切り分け → {PY} -m iphone.diagnose_detection "
                      f"--session {session_dir}")
                continue
            if flags:
                print(f"  [GATE] ⚠ {', '.join(flags)} だが --force のため続行")

            if args.no_upload:
                skipped.append(session_dir.name)
            else:
                pushed = upload_session(api, args.repo, session_dir, meta,
                                        args.include_depth, status)
                (ok if pushed else skipped).append(session_dir.name)
        except Exception as e:  # noqa: BLE001 — per-session で握って次へ
            failed.append((item.name, str(e)))
            print(f"  [FAIL] {item.name}: {e}")
            traceback.print_exc()

    print("\n========== ingest サマリ ==========")
    print(f"  push: {len(ok)} {ok}")
    print(f"  skip: {len(skipped)} {skipped}")
    print(f"  gate: {len(flagged)} {[(s, f) for s, f in flagged]}")
    print(f"  fail: {len(failed)} {[f for f, _ in failed]}")
    if failed or flagged:
        sys.exit(1)


if __name__ == "__main__":
    main()
