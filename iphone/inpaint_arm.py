# -*- coding: utf-8 -*-
# @FileName: inpaint_arm.py

"""
====================================================================================================
人間の腕の除去 (inpaint_arm.py)  —  ACT 学習用「腕なし観測 rgb_WoArm」の生成
====================================================================================================

役割:
    iPhone セッションの各フレームから **人間の手・前腕** を検出してマスクを作り、inpaint で
    塗りつぶして除去した画像 `rgb_WoArm.<ext>` を生成する。これは HumanEgo がポリシー入力に使う
    `rgb_WoArm` 系画像(`Lama.py` が DINOSAM マスクから作る)の iPhone フォーク版で、マスク源を
    **Aria用 DINOSAM → MediaPipe Hands** に差し替えたもの。

    なぜ必要か(ACT への効き):
        学習時の観測に人間の腕が写ると、展開時(SO-101 の腕)との見た目差がポリシーの誤った
        手がかりになる(domain gap)。腕を消して両者を揃えることで転移しやすくなる。行動ラベル
        (関節 qpos)は retarget_to_so101.py が供給するので、残るギャップは RGB だけ → これで解消。

マスク方式(俯瞰一人称視点向け):
    MediaPipe Pose は俯瞰一人称では不安定(肩が画面外/低 visibility)なため不採用。
    代わりに MediaPipe Hands(両手, 検出堅牢)から:
        - 手 21 ランドマークの凸包(+ 膨張) = 手
        - 手首から「手の反対方向(=身体側)」へ画像端まで伸ばす台形ウェッジ = 前腕・袖
    を両手分 union してマスクとする。

inpaint バックエンド:
    - cv2 (既定): cv2.inpaint(Telea)。モデル不要・オフライン・即実行。机が比較的一様なので実用十分。
    - lama (任意): preprocess/Lama.py(LaMa ONNX)。高品質。要 onnxruntime + モデル(Vast.ai 推奨)。
      ※本モジュールは cv2 を実装。lama 連携は --backend lama を指定したとき preprocess.Lama を呼ぶ。

出力:
    <session>/preprocess/all_data/<idx>/rgb_WoArm.<ext>   (入力が jpg なら jpg, png なら png)
    --save_mask 時: 同 dir に mask_arm.png
    QA: <session>/preprocess/woarm_qa.png (原画|マスク|除去後 の代表フレーム比較)

依存: numpy, opencv-python, mediapipe(Tasks API: hand_landmarker.task)
====================================================================================================
"""

from __future__ import annotations

import os
import json
import argparse
import logging

import numpy as np

os.environ.setdefault("GLOG_minloglevel", "3")
logging.getLogger("absl").setLevel(logging.ERROR)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "models", "hand_landmarker.task")
WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP = 0, 5, 9, 13, 17


def _resolve_rgb(frame_dir: str):
    for name in ("rgb.jpg", "rgb.png"):
        p = os.path.join(frame_dir, name)
        if os.path.isfile(p):
            return p, name.split(".")[-1]
    return None, None


def _build_landmarker(num_hands: int = 2, min_conf: float = 0.3):
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"hand_landmarker.task が見つかりません: {MODEL_PATH}")
    opts = vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=num_hands,
        min_hand_detection_confidence=min_conf,
        min_hand_presence_confidence=min_conf,
        min_tracking_confidence=min_conf,
    )
    return vision.HandLandmarker.create_from_options(opts), mp


def _ray_to_border_len(px, py, dx, dy, W, H):
    """点(px,py)から方向(dx,dy)で画像端に達する正の距離 t。"""
    ts = []
    if dx > 1e-6:
        ts.append((W - 1 - px) / dx)
    elif dx < -1e-6:
        ts.append((0 - px) / dx)
    if dy > 1e-6:
        ts.append((H - 1 - py) / dy)
    elif dy < -1e-6:
        ts.append((0 - py) / dy)
    ts = [t for t in ts if t > 0]
    return min(ts) if ts else float(np.hypot(W, H))


def build_arm_mask(hands_landmarks_px, H, W, dilate_px=25, wedge_grow=1.9):
    """
    hands_landmarks_px: list of (21,2) 画素座標配列(検出された各手)。
    手凸包 + 手首→身体側の前腕ウェッジ を union した uint8 マスク(255=除去対象)。
    """
    import cv2
    mask = np.zeros((H, W), np.uint8)
    for lm in hands_landmarks_px:
        lm = np.asarray(lm, dtype=np.float32)
        # --- 手: 凸包 ---
        hull = cv2.convexHull(lm.astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 255)
        # --- 前腕ウェッジ ---
        wrist = lm[WRIST]
        palm = lm[[WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]].mean(axis=0)
        d = wrist - palm                      # 手→手首(=前腕)方向
        n = float(np.linalg.norm(d))
        if n < 1e-3:
            continue
        dirv = d / n
        perp = np.array([-dirv[1], dirv[0]])
        hand_w = float(np.linalg.norm(lm[INDEX_MCP] - lm[PINKY_MCP])) + 1e-3
        L = _ray_to_border_len(wrist[0], wrist[1], dirv[0], dirv[1], W, H)
        far = wrist + dirv * L
        hw0 = hand_w * 0.9                    # 手首側 半幅
        hwL = hand_w * wedge_grow             # 袖側 半幅(広がる)
        poly = np.array([
            wrist + perp * hw0, wrist - perp * hw0,
            far - perp * hwL, far + perp * hwL,
        ], dtype=np.int32)
        cv2.fillConvexPoly(mask, poly, 255)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        mask = cv2.dilate(mask, k)
    return mask


def inpaint_cv2(img_bgr, mask, radius=6):
    import cv2
    return cv2.inpaint(img_bgr, mask, radius, cv2.INPAINT_TELEA)


def process(session_dir, num_hands=2, min_conf=0.3, dilate_px=25,
            inpaint_radius=6, save_mask=False, backend="cv2", qa_frames=None,
            out_format="jpg"):
    import cv2

    meta = json.load(open(os.path.join(session_dir, "preprocess", "session_meta.json")))
    n = int(meta["n_frames"])
    all_data = os.path.join(session_dir, "preprocess", "all_data")
    landmarker, mp = _build_landmarker(num_hands=num_hands, min_conf=min_conf)

    qa_frames = qa_frames or []
    qa_rows = []
    n_masked = 0
    print(f"[woarm] {n} フレームを処理中 (backend={backend}) ...")
    for fi in range(n):
        fdir = os.path.join(all_data, f"{fi:05d}")
        rgb_path, ext = _resolve_rgb(fdir)
        if rgb_path is None:
            continue
        img = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        H, W = img.shape[:2]
        res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                         data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        hands_px = []
        if res.hand_landmarks:
            for hlm in res.hand_landmarks:
                hands_px.append([[p.x * W, p.y * H] for p in hlm])

        if hands_px:
            mask = build_arm_mask(hands_px, H, W, dilate_px=dilate_px)
            if backend == "cv2":
                out = inpaint_cv2(img, mask, radius=inpaint_radius)
            else:
                raise NotImplementedError(
                    "backend=lama は preprocess/Lama.py(ONNX, CUDA推奨)で実行してください。"
                    "本モジュールは cv2 を実装。")
            n_masked += 1
        else:
            mask = np.zeros((H, W), np.uint8)
            out = img  # 手が無いフレームは原画のまま(除去対象なし)

        oext = ext if out_format == "auto" else out_format
        out_name = f"rgb_WoArm.{oext}"
        if oext == "jpg":
            cv2.imwrite(os.path.join(fdir, out_name), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
        else:
            cv2.imwrite(os.path.join(fdir, out_name), out)
        if save_mask:
            cv2.imwrite(os.path.join(fdir, "mask_arm.png"), mask)

        if fi in qa_frames:
            mask3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            qa_rows.append(np.hstack([img, mask3, out]))

    landmarker.close()
    print(f"[woarm] 腕マスク適用 {n_masked}/{n} フレーム")

    if qa_rows:
        # 縮小して縦に積む
        rows = []
        for r in qa_rows:
            scale = 960.0 / r.shape[1]
            rows.append(cv2.resize(r, (960, int(r.shape[0] * scale))))
        qa = np.vstack(rows)
        qa_path = os.path.join(session_dir, "preprocess", "woarm_qa.png")
        cv2.imwrite(qa_path, qa)
        print(f"[woarm] QA(原画|マスク|除去後) → {qa_path}")
    print(f"[woarm] 完了。各フレームに rgb_WoArm.<ext> を生成。")


def main():
    p = argparse.ArgumentParser(description="人間の腕を除去して rgb_WoArm を生成(ACT観測用)")
    p.add_argument("--session", required=True)
    p.add_argument("--num_hands", type=int, default=2)
    p.add_argument("--min_conf", type=float, default=0.3)
    p.add_argument("--dilate_px", type=int, default=25, help="マスク膨張量[px]")
    p.add_argument("--inpaint_radius", type=int, default=6, help="cv2.inpaint 半径")
    p.add_argument("--backend", default="cv2", choices=["cv2", "lama"])
    p.add_argument("--save_mask", action="store_true", help="mask_arm.png も保存")
    p.add_argument("--out_format", default="jpg", choices=["jpg", "png", "auto"],
                   help="rgb_WoArm の保存形式(既定 jpg=軽量。auto=入力に合わせる)")
    p.add_argument("--qa_frames", type=int, nargs="*", default=[200, 475, 700],
                   help="QA 比較画像に使うフレーム番号")
    args = p.parse_args()
    process(args.session, num_hands=args.num_hands, min_conf=args.min_conf,
            dilate_px=args.dilate_px, inpaint_radius=args.inpaint_radius,
            save_mask=args.save_mask, backend=args.backend, qa_frames=args.qa_frames,
            out_format=args.out_format)


if __name__ == "__main__":
    main()
