// EgoCaptureApp.swift
//
// HumanEgo フォーク用 iPhone 16 Pro 収録アプリ(自作 ARKit 版)。
// Record3D を置き換え、RGB + LiDAR 深度 + 信頼度 + カメラ姿勢を取得し、
// HumanEgo のセッション形式を「直接」書き出す:
//
//   iphone_<task>_<NNN>/preprocess/session_meta.json
//   iphone_<task>_<NNN>/preprocess/all_data/<idx:05d>/rgb.png
//   iphone_<task>_<NNN>/preprocess/all_data/<idx:05d>/depth.png   (uint16 mm)
//
// これにより Python の record3d_adapter.py / pyliblzfse は不要。Mac は zip を
// 展開して data/<task>/iphone/ に置くだけで DepthLifter / RobotPreprocess が通る。
// 出力は record3d_adapter.convert_r3d_to_session と同じ構造を Swift 側で再現する。
//
// 収録運用 = 固定俯瞰(Docs/aria_dependency_map.md §4.5)→ c2w = identity。

import SwiftUI

@main
struct EgoCaptureApp: App {
    var body: some Scene {
        WindowGroup {
            ContentView()
                .preferredColorScheme(.dark)
                .statusBarHidden(true)
        }
    }
}
