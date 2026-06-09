# EgoCapture — 自作 ARKit 収録アプリ

HumanEgo フォーク(iPhone 16 Pro + SO-101 ゼロショット転移)用の収録アプリ。
**Record3D(有料)を置き換え**、RGB + LiDAR 深度 + 信頼度 + ARKit 6DoF 姿勢を取得して、
HumanEgo のセッション形式を端末上で**直接**書き出す。Python 変換・`pyliblzfse` は不要。

## なぜ自作か
従来は Record3D → `.r3d` → `record3d_adapter.py` の 3 段。本アプリは
`record3d_adapter.convert_r3d_to_session` と**同じ変換**(conf フィルタ → `max_depth`
クリップ → 深度を作業解像度へ最近傍アップサンプル → uint16 mm PNG、K スケール、
`session_meta.json` 生成)を Swift で行い、出力構造をバイト等価で再現する。
→ Mac は zip を展開するだけ。有料アプリ依存も LZFSE 依存も消える。

## 出力(`record3d_adapter` と同一)
```
iphone_<task>_<NNN>/preprocess/session_meta.json
iphone_<task>_<NNN>/preprocess/all_data/<idx:05d>/rgb.png    # 作業解像度 RGB
iphone_<task>_<NNN>/preprocess/all_data/<idx:05d>/depth.png  # uint16 mm(16bit gray PNG)
```
`session_meta.json`: `source_type:"iphone"`, `fps`, `w/h`, `k`(3x3), `n_frames`,
`dual_arm:false`, `cameras.cam0{k,w,h,c2w=identity}`。
固定俯瞰なので `c2w=identity`。per-frame 姿勢は `_capture.poses`(`[qx,qy,qz,qw,tx,ty,tz]`)/
`_capture.transforms`(camera→world 列優先 16)に保存(将来のキャリブ用)。

## ビルド
```bash
xcodegen generate          # EgoCapture.xcodeproj を生成
open EgoCapture.xcodeproj   # Signing → Team 選択 → 実機 Run(LiDAR 搭載機必須)
```

## ファイル構成
| ファイル | 役割 |
|---|---|
| `Sources/EgoCaptureApp.swift` | `@main` エントリ |
| `Sources/ContentView.swift` | 収録 UI(プレビュー / 俯瞰グリッド・傾き / 設定 / 進捗 / 共有) |
| `Sources/CaptureCoordinator.swift` | ARSession 駆動・収録制御・停止時 export 起動(`@MainActor`) |
| `Sources/SessionWriter.swift` | `RawFrameStore`(生データ退避)+ `exportSession`(セッション変換 + zip) |
| `Sources/Support.swift` | プレーンコピー / simd 平坦化 / 16bit PNG / zip / SwiftUI ブリッジ |
| `project.yml` | XcodeGen 定義(Bundle ID, Info.plist, 権限) |

## 設計メモ
- **互換の核**: ARKit `camera.intrinsics`(`simd_float3x3`)を列優先 flatten すると
  `[fx,0,0,0,fy,0,cx,cy,1]` で Record3D の K と同並び。RGB は `capturedImage` を
  回転せずネイティブ解像度で扱い K と整合。
- **収録/変換の分離**: 収録中は生データ(JPEG + 生 float32 深度 + 生 conf)を temp へ
  高速退避しフレーム落ちを防止。停止時に一括変換(進捗表示)。
- **解像度**: 既定 `rgb`(検出品質優先・深度をアップサンプル)/ `depth`(軽量・K 再スケール)。
- LiDAR 非搭載機は `sceneDepth` 非対応のため収録不可(UI で警告)。
