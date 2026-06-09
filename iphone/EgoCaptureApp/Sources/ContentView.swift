// ContentView.swift
//
// 収録 UI。ライブAR プレビュー + 固定俯瞰の再現補助(グリッド/傾き)+ 収録ボタン
// + 書き出し設定 + 進捗 + 共有シート(AirDrop / Files)。

import SwiftUI

struct ContentView: View {
    @StateObject private var coord = CaptureCoordinator()

    var body: some View {
        ZStack {
            ARViewContainer(coordinator: coord)
                .ignoresSafeArea()

            GridOverlay()
                .ignoresSafeArea()
                .allowsHitTesting(false)

            SafeZoneOverlay(active: coord.handInFrame, centered: coord.handCentered)
                .ignoresSafeArea()
                .allowsHitTesting(false)

            VStack {
                statusPanel
                Spacer()
                if coord.exporting {
                    exportPanel
                } else {
                    controlPanel
                }
            }
            .padding()
        }
        .sheet(isPresented: $coord.showShare) {
            if let url = coord.lastExportURL {
                ShareSheet(items: [url])
            }
        }
    }

    // MARK: 上部ステータス
    private var statusPanel: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Circle()
                    .fill(coord.hasDepth ? .green : .red)
                    .frame(width: 10, height: 10)
                Text(coord.hasDepth ? "LiDAR 深度 OK" : "深度なし")
                    .font(.caption).bold()
                Spacer()
                Text("RGB \(coord.rgbInfo) / D \(coord.depthInfo)")
                    .font(.caption2).monospaced()
            }
            HStack {
                Label(String(format: "pitch %.0f°", coord.pitchDeg), systemImage: "arrow.up.and.down")
                Label(String(format: "roll %.0f°", coord.rollDeg), systemImage: "arrow.left.and.right")
                Spacer()
                Text(tiltHint).foregroundStyle(tiltOK ? .green : .orange)
            }
            .font(.caption2).monospaced()
            HStack {
                Image(systemName: coord.handInFrame ? "hand.raised.fill" : "hand.raised.slash")
                    .foregroundStyle(coord.handInFrame ? (coord.handCentered ? .green : .orange) : .red)
                Text(coord.handInFrame
                     ? (coord.handCentered ? "手 枠内" : "手が端寄り → 中央へ")
                     : "手が枠外 → 画面内に")
                    .foregroundStyle(coord.handInFrame ? (coord.handCentered ? .green : .orange) : .red)
                if coord.isRecording {
                    Spacer()
                    Text(String(format: "手 %.0f%%", coord.liveCoverage * 100))
                        .monospaced()
                        .foregroundStyle(coverageColor(coord.liveCoverage))
                }
            }
            .font(.caption).bold()
            Text(coord.statusText).font(.caption2).foregroundStyle(.secondary)
        }
        .padding(10)
        .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 12))
        .foregroundStyle(.white)
    }

    // カバレッジ(手が映った割合)の色分け。Mac の detect_rate のオンデバイス代理。
    private func coverageColor(_ c: Double) -> Color {
        c >= 0.8 ? .green : (c >= 0.6 ? .orange : .red)
    }

    // 俯瞰(真下向き)= pitch が ±90° 付近、roll ≈ 0 を目安に。
    private var tiltOK: Bool { abs(abs(coord.pitchDeg) - 90) < 8 && abs(coord.rollDeg) < 5 }
    private var tiltHint: String { tiltOK ? "俯瞰OK" : "真下に向けて水平に" }

    // MARK: 書き出し設定 + 収録ボタン
    private var controlPanel: some View {
        VStack(spacing: 12) {
            HStack {
                Text("task").font(.caption).bold()
                TextField("task", text: $coord.taskName)
                    .textFieldStyle(.roundedBorder)
                    .autocorrectionDisabled()
                    .textInputAutocapitalization(.never)
                    .frame(maxWidth: 180)
                Spacer()
            }

            // 段階修飾(言語バケット)。SmolVLA の言語条件 task に "gently/normally/vigorously" を付与。
            HStack {
                Text("強度").font(.caption)
                Picker("", selection: $coord.settings.modifier) {
                    Text("なし").tag(SkillModifier.none)
                    Text("gently").tag(SkillModifier.gently)
                    Text("normally").tag(SkillModifier.normally)
                    Text("vigorously").tag(SkillModifier.vigorously)
                }.pickerStyle(.segmented)
            }
            Text("task = " + (coord.settings.modifier == .none
                              ? coord.taskName
                              : "\(coord.taskName) \(coord.settings.modifier.rawValue)"))
                .font(.caption2).foregroundStyle(.secondary)

            HStack {
                Text("解像度").font(.caption)
                Picker("", selection: $coord.settings.working) {
                    Text("RGB").tag(WorkingResolution.rgb)
                    Text("深度").tag(WorkingResolution.depth)
                }.pickerStyle(.segmented).frame(width: 140)
                Spacer()
                Text("min_conf").font(.caption)
                Picker("", selection: $coord.settings.minConf) {
                    Text("0").tag(0); Text("1").tag(1); Text("2").tag(2)
                }.pickerStyle(.segmented).frame(width: 110)
            }

            HStack {
                Text(String(format: "max_depth %.1fm", coord.settings.maxDepthM))
                    .font(.caption).monospaced().frame(width: 130, alignment: .leading)
                Slider(value: $coord.settings.maxDepthM, in: 0.5...5.0, step: 0.1)
            }

            // --- 高速化オプション(RGB形式 / 縮小 / fps間引き)---
            HStack {
                Text("RGB").font(.caption)
                Picker("", selection: $coord.settings.rgbFormat) {
                    Text("JPEG").tag(RGBFormat.jpeg)
                    Text("PNG").tag(RGBFormat.png)
                }.pickerStyle(.segmented).frame(width: 120)
                Spacer()
                Text("縮小").font(.caption)
                Picker("", selection: $coord.settings.scaleDiv) {
                    Text("1x").tag(1); Text("½").tag(2); Text("⅓").tag(3)
                }.pickerStyle(.segmented).frame(width: 120)
            }
            HStack {
                Text("fps間引き").font(.caption)
                Picker("", selection: $coord.settings.frameStride) {
                    Text("全").tag(1); Text("1/2").tag(2); Text("1/3").tag(3)
                }.pickerStyle(.segmented).frame(width: 150)
                Spacer()
            }
            if coord.settings.frameStride > 1 {
                Label("fps間引き中: 速い動作で手検出が落ちます。30fps(全)推奨",
                      systemImage: "exclamationmark.triangle.fill")
                    .font(.caption2).foregroundStyle(.orange)
            }

            // 変換場所: Mac(既定・高速低発熱) / 端末。端末側はraw bundleを送りMacが並列変換。
            HStack {
                Text("変換").font(.caption)
                Picker("", selection: $coord.settings.convertOnDevice) {
                    Text("Mac(速い)").tag(false)
                    Text("端末").tag(true)
                }.pickerStyle(.segmented).frame(width: 170)
                Spacer()
                Image(systemName: coord.settings.convertOnDevice ? "iphone" : "laptopcomputer")
                    .foregroundStyle(coord.settings.convertOnDevice ? .orange : .green)
            }

            // 前テイクのカバレッジ判定(停止直後・書き出し前後どちらでも残す)
            if let cov = coord.lastCoverage {
                HStack(spacing: 8) {
                    Image(systemName: cov >= 0.8 ? "checkmark.seal.fill"
                          : (cov >= 0.6 ? "exclamationmark.triangle.fill" : "xmark.seal.fill"))
                    Text(String(format: "前テイク 手カバレッジ %.0f%% — %@", cov * 100,
                                cov >= 0.8 ? "良" : (cov >= 0.6 ? "やや低" : "撮り直し推奨")))
                        .font(.caption).bold()
                }
                .foregroundStyle(coverageColor(cov))
            }

            HStack {
                Text("frames: \(coord.capturedCount)")
                    .font(.caption).monospaced()
                Spacer()
                recordButton
                Spacer()
                Color.clear.frame(width: 80)
            }
        }
        .padding(12)
        .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 16))
        .foregroundStyle(.white)
        .disabled(!coord.lidarAvailable)
    }

    private var recordButton: some View {
        Button {
            if coord.isRecording { coord.stopRecording() } else { coord.startRecording() }
        } label: {
            ZStack {
                Circle().stroke(.white, lineWidth: 4).frame(width: 72, height: 72)
                RoundedRectangle(cornerRadius: coord.isRecording ? 6 : 32)
                    .fill(.red)
                    .frame(width: coord.isRecording ? 30 : 58,
                           height: coord.isRecording ? 30 : 58)
                    .animation(.easeInOut(duration: 0.15), value: coord.isRecording)
            }
        }
        .buttonStyle(.plain)
    }

    // MARK: 書き出し進捗
    private var exportPanel: some View {
        VStack(spacing: 8) {
            ProgressView(value: Double(coord.exportProgress),
                         total: Double(max(coord.exportTotal, 1))) {
                Text("セッション書き出し中…").font(.caption).bold()
            } currentValueLabel: {
                Text("\(coord.exportProgress) / \(coord.exportTotal)").font(.caption2).monospaced()
            }
            .tint(.green)
        }
        .padding(14)
        .background(.black.opacity(0.6), in: RoundedRectangle(cornerRadius: 16))
        .foregroundStyle(.white)
    }
}

// MARK: - 俯瞰アライメント用グリッド
struct GridOverlay: View {
    var body: some View {
        GeometryReader { geo in
            Path { p in
                let w = geo.size.width, h = geo.size.height
                for i in 1..<3 {
                    let x = w * CGFloat(i) / 3
                    p.move(to: CGPoint(x: x, y: 0)); p.addLine(to: CGPoint(x: x, y: h))
                    let y = h * CGFloat(i) / 3
                    p.move(to: CGPoint(x: 0, y: y)); p.addLine(to: CGPoint(x: w, y: y))
                }
                // 中央クロス
                let cx = w / 2, cy = h / 2, s: CGFloat = 16
                p.move(to: CGPoint(x: cx - s, y: cy)); p.addLine(to: CGPoint(x: cx + s, y: cy))
                p.move(to: CGPoint(x: cx, y: cy - s)); p.addLine(to: CGPoint(x: cx, y: cy + s))
            }
            .stroke(.white.opacity(0.25), lineWidth: 1)
        }
    }
}

// MARK: - 中央セーフゾーン(操作はこの枠内で)
// 手検出=緑 / 端寄り=橙 / 未検出=赤。枠取り崩壊(手が枠外で MediaPipe detect_rate が落ちる)を
// 撮影中に防ぐためのコーチング枠。素のセンサ frame の端を避ける目安。
struct SafeZoneOverlay: View {
    let active: Bool      // 手を検出しているか
    let centered: Bool    // 中央寄りか

    private var color: Color { active ? (centered ? .green : .orange) : .red }

    var body: some View {
        GeometryReader { geo in
            let w = geo.size.width, h = geo.size.height
            let rect = CGRect(x: w * 0.15, y: h * 0.18, width: w * 0.70, height: h * 0.64)
            ZStack(alignment: .topLeading) {
                RoundedRectangle(cornerRadius: 14)
                    .stroke(color.opacity(0.9), style: StrokeStyle(lineWidth: 3, dash: [10, 6]))
                    .frame(width: rect.width, height: rect.height)
                    .position(x: rect.midX, y: rect.midY)
                Text(active ? (centered ? "操作OK" : "手を中央へ") : "操作はこの枠内で")
                    .font(.caption2).bold()
                    .padding(.horizontal, 8).padding(.vertical, 3)
                    .background(color.opacity(0.85), in: Capsule())
                    .foregroundStyle(.white)
                    .position(x: rect.midX, y: rect.minY - 12)
            }
        }
    }
}
