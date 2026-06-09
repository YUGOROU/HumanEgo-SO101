"""HumanEgo QA Space — contact sheet で人が ✓/✗ → approved だけ GPU inpaint → LeRobot push。

ZeroGPU(H200)。介入点はこの UI の承認操作だけ。
設計: Docs/HANDOFF_scaling_pipeline.md(全体)。
"""
from __future__ import annotations

import traceback
from pathlib import Path

import gradio as gr
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import repo_state as rs
from inpaint_gpu import inpaint_session
from to_lerobot import convert_and_push

HERE = Path(__file__).parent
ROBOT_DIR = HERE / "robot"
VIEWER_DIR = HERE / "viewer"

METRIC_COLS = ["session", "task", "n_frames", "detect_rate",
               "ik_median_mm", "ik_p95_mm", "jerk", "flags"]


def _metric_row(sid: str, entry: dict) -> list:
    m = rs.download_metrics(sid)
    flags = ", ".join(m.get("flags", [])) or "✓ clean"
    return [sid, entry.get("task_label", ""), m.get("n_frames"),
            m.get("detect_rate"), m.get("ik_err_median_mm"),
            m.get("ik_err_p95_mm"), m.get("qpos_jerk_max"), flags]


def refresh():
    new = rs.list_by_state("new")
    rows = [_metric_row(sid, e) for sid, e in new]
    sids = [sid for sid, _ in new]
    status_counts = {}
    for _, e in rs.list_by_state():
        status_counts[e.get("state")] = status_counts.get(e.get("state"), 0) + 1
    summary = " / ".join(f"{k}:{v}" for k, v in sorted(status_counts.items())) or "(空)"
    return (
        rows,
        gr.update(choices=sids, value=[]),   # approve
        gr.update(choices=sids, value=[]),   # reject
        gr.update(choices=sids, value=(sids[0] if sids else None)),  # preview dropdown
        f"raw repo 状態: {summary}",
    )


def preview(sid: str):
    """選択セッションを three.js ビューア(/viewer)に iframe で表示する HTML を返す。"""
    if not sid:
        return "<div style='color:#888;padding:1em'>セッション未選択</div>"
    return (
        f"<iframe src='/viewer/index.html?sid={sid}' "
        "style='width:100%;height:560px;border:0;border-radius:8px;background:#1a1d22'>"
        "</iframe>"
    )


def apply(approve, reject):
    approve = approve or []
    reject = reject or []
    log = []

    def emit(msg):
        log.append(msg)
        return "\n".join(log)

    # --- reject ---
    for sid in reject:
        rs.set_state(sid, "rejected")
        yield emit(f"✗ rejected: {sid}")

    # --- approve: inpaint → woarm 書き戻し → LeRobot push ---
    for sid in approve:
        if sid in reject:
            continue
        try:
            rs.set_state(sid, "approved")
            yield emit(f"\n▶ {sid}: approved → ダウンロード中...")
            sdir = rs.download_session(sid)

            yield emit(f"  {sid}: GPU inpaint(LaMa)中...")
            stat = inpaint_session(sdir, log=lambda m: None)
            yield emit(f"  {sid}: inpaint {stat['n_inpainted']}/{stat['n_frames']} "
                       f"({stat['n_chunks']} GPU chunks)")
            rs.upload_woarm(sid, sdir)
            rs.set_state(sid, "inpainted")

            yield emit(f"  {sid}: LeRobot 変換 → push...")
            res = convert_and_push(sdir, rs.LEROBOT_REPO, log=lambda m: None)
            rs.set_state(sid, "done", lerobot_frames=res["n_added"],
                         lerobot_episodes=res["num_episodes"])
            yield emit(f"  ✓ done: {sid}  +{res['n_added']} frames "
                       f"(ep#{res['num_episodes']}, span {res['span']})")
        except Exception as e:  # noqa: BLE001
            rs.set_state(sid, "new", error=str(e))
            yield emit(f"  [FAIL] {sid}: {e}\n{traceback.format_exc()}")

    yield emit("\n=== 完了。Refresh で最新状態に ===")


with gr.Blocks(title="HumanEgo QA") as demo:
    gr.Markdown("# HumanEgo QA — contact sheet\n"
                "raw repo の `new` セッションを採否。✓ は GPU inpaint → LeRobot push まで自動。")
    summary = gr.Markdown("")
    refresh_btn = gr.Button("🔄 Refresh", variant="secondary")

    df = gr.Dataframe(headers=METRIC_COLS, label="contact sheet(new セッション)",
                      interactive=False, wrap=True)

    with gr.Row():
        with gr.Column():
            preview_dd = gr.Dropdown(label="プレビュー(SO-101 + 収録点群 / three.js)", choices=[])
            preview_vid = gr.HTML("<div style='color:#888;padding:1em'>セッション未選択</div>")
        with gr.Column():
            approve_cg = gr.CheckboxGroup(label="✓ approve(→ inpaint+push)", choices=[])
            reject_cg = gr.CheckboxGroup(label="✗ reject", choices=[])
            apply_btn = gr.Button("Apply（採用分を処理）", variant="primary")

    log_box = gr.Textbox(label="処理ログ", lines=14, max_lines=40)

    refresh_btn.click(refresh, outputs=[df, approve_cg, reject_cg, preview_dd, summary])
    demo.load(refresh, outputs=[df, approve_cg, reject_cg, preview_dd, summary])
    preview_dd.change(preview, inputs=preview_dd, outputs=preview_vid)
    apply_btn.click(apply, inputs=[approve_cg, reject_cg], outputs=log_box)

# ============================================================================
# three.js ビューア(/viewer)・URDF(/robot)・セッションデータ(/api/*)を配信するルート。
# HF Spaces の Gradio は SSR(Node proxy が 7860 を占有し Python は 7861)で動くため、
# 自前 uvicorn を 7860 に立てると衝突する。よって demo.launch() に SSR を任せ、起動後に
# 返ってくる FastAPI app へ下記ルートを「先頭挿入」して Gradio のキャッチオールより先に
# 評価させる。これで ZeroGPU の @spaces.GPU 検出(launch 経由)も維持される。
# ============================================================================
def api_config(sid: str = ""):
    has_traj = bool(sid) and rs.download_trajectory(sid) is not None
    has_pc = bool(sid) and rs.download_pointcloud(sid) is not None
    return {
        "robot_urdf": "/robot/so101.urdf",
        "has_trajectory": has_traj,
        "has_session": has_pc,   # viewer はこのフラグで点群ロードを判断
    }


def api_trajectory(sid: str = ""):
    p = rs.download_trajectory(sid)
    if not p:
        return JSONResponse({"error": "no trajectory"}, status_code=404)
    return FileResponse(p, media_type="application/json")


def api_pointcloud(sid: str = ""):
    p = rs.download_pointcloud(sid)
    if not p:
        return JSONResponse({"error": "no pointcloud"}, status_code=404)
    return FileResponse(p, media_type="application/json")


def _attach_routes(fastapi_app) -> None:
    """launch 後の FastAPI app に /api・/robot・/viewer を登録し、先頭へ移動して
    Gradio のキャッチオール(/{path})より優先させる。"""
    n0 = len(fastapi_app.router.routes)
    fastapi_app.add_api_route("/api/config", api_config, methods=["GET"])
    fastapi_app.add_api_route("/api/trajectory", api_trajectory, methods=["GET"])
    fastapi_app.add_api_route("/api/pointcloud", api_pointcloud, methods=["GET"])
    fastapi_app.mount("/robot", StaticFiles(directory=str(ROBOT_DIR)), name="robot")
    fastapi_app.mount("/viewer", StaticFiles(directory=str(VIEWER_DIR), html=True), name="viewer")
    added = fastapi_app.router.routes[n0:]
    del fastapi_app.router.routes[n0:]
    fastapi_app.router.routes[:0] = added


if __name__ == "__main__":
    import threading

    from huggingface_hub.constants import HF_HUB_CACHE

    demo.queue()
    fastapi_app, _, _ = demo.launch(
        server_name="0.0.0.0", server_port=7860,
        ssr_mode=False,            # SSR 無効化で Python が 7860 を直接持つ(構成を単純化)
        prevent_thread_lock=True,  # 起動後にルートを足すため即時 return させる
        allowed_paths=[HF_HUB_CACHE],
        show_error=True,
    )
    _attach_routes(fastapi_app)
    threading.Event().wait()  # メインスレッドを保持(サーバは別スレッドで稼働)
