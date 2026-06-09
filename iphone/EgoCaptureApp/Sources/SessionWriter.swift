// SessionWriter.swift
//
// 収録中の生データ退避(RawFrameStore アクター)と、停止時の HumanEgo
// セッション形式への一括変換(exportSession)。
//
// exportSession は record3d_adapter.convert_r3d_to_session(record3d_adapter.py)
// と同じ出力を Swift で再現する:
//   - 既定 target=rgb: 作業解像度 = RGB 解像度、深度を最近傍でアップサンプル
//   - conf < min_conf / 非有限 / max_depth 超 の深度画素を 0 に
//   - depth_m * 1000 を uint16 mm にして depth.png(16bit gray)
//   - session_meta.json(source_type/k(3x3)/cameras.cam0.c2w=identity/dual_arm=false)

import Foundation
import CoreGraphics
import ImageIO

// MARK: - 設定

enum WorkingResolution: String, Sendable, CaseIterable {
    case rgb    // RGB 解像度(既定・検出品質優先、深度をアップサンプル)
    case depth  // 深度解像度(軽量、RGB をダウンサンプル)
}

/// RGB 画像の保存形式。jpeg は png の約 1/8 サイズ・エンコードも高速(既定)。
/// 深度は常に可逆の uint16 PNG。
enum RGBFormat: String, Sendable, CaseIterable {
    case jpeg   // rgb.jpg(非可逆・軽量・高速)
    case png    // rgb.png(可逆・大容量)
}

/// 連続スキルの段階修飾(言語バケット)。SmolVLA の言語条件 task 文字列へ合成する。
/// none = 修飾なし(単純タスク)。gently/normally/vigorously で強度勾配を張る。
enum SkillModifier: String, Sendable, CaseIterable {
    case none, gently, normally, vigorously
}

struct ExportSettings: Sendable {
    var working: WorkingResolution = .rgb
    var minConf: Int = 1          // この信頼度未満の深度を無効化(0=全採用)
    var maxDepthM: Float = 3.0    // この距離超の深度を無効化(俯瞰の天井/背景除去)
    // --- 高速化オプション ---
    var rgbFormat: RGBFormat = .jpeg  // RGB 保存形式(既定 jpeg)
    var jpegQuality: Double = 0.9     // JPEG 品質(0..1)
    var scaleDiv: Int = 1             // 作業解像度の縮小率(1=等倍, 2=1/2, 3=1/3)。K も連動スケール
    var frameStride: Int = 1          // フレーム間引き(1=全, 2=1/2, 3=1/3)。fps も連動
    // 変換場所: false=Mac(既定, 高速・低発熱。生データを LZFSE で固めて送り Mac が変換) /
    //           true=端末(従来。停止後に端末で session 形式へ変換)。
    var convertOnDevice: Bool = false
    // ACT/SmolVLA 用ラベル。modifier は段階修飾、taskLabel は base+modifier の合成自然文
    // (CaptureCoordinator が収録停止時に taskName から組み立てて入れる)。
    var modifier: SkillModifier = .none
    var taskLabel: String = ""
}

// MARK: - 収録中の生データ退避(アクター)

actor RawFrameStore {
    let tmpDir: URL
    private(set) var count = 0
    private(set) var rgbW = 0, rgbH = 0, depthW = 0, depthH = 0
    private(set) var fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0
    private var posesByIndex: [Int: [Float]] = [:]
    private var transformsByIndex: [Int: [Float]] = [:]

    init() throws {
        let base = FileManager.default.temporaryDirectory
            .appendingPathComponent("egocapture_raw_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        self.tmpDir = base
    }

    func append(_ f: RawFrame) {
        try? f.jpeg.write(to: tmpDir.appendingPathComponent("\(f.index).jpg"))
        try? f.depth.write(to: tmpDir.appendingPathComponent("\(f.index).depth"))
        if !f.conf.isEmpty {
            try? f.conf.write(to: tmpDir.appendingPathComponent("\(f.index).conf"))
        }
        // カメラ固定なので寸法・K は全フレーム共通(最初に来たもので確定)
        if rgbW == 0 {
            rgbW = f.rgbW; rgbH = f.rgbH; depthW = f.depthW; depthH = f.depthH
            fx = Double(f.intrinsics[0]); fy = Double(f.intrinsics[4])
            cx = Double(f.intrinsics[6]); cy = Double(f.intrinsics[7])
        }
        posesByIndex[f.index] = f.pose
        transformsByIndex[f.index] = f.transform
        count += 1
    }

    /// 停止時に export へ渡す不変スナップショット。
    func manifest(fps: Double) -> CaptureManifest {
        let keys = posesByIndex.keys.sorted()
        return CaptureManifest(
            tmpDirPath: tmpDir.path,
            count: count,
            rgbW: rgbW, rgbH: rgbH, depthW: depthW, depthH: depthH,
            fx: fx, fy: fy, cx: cx, cy: cy,
            fps: fps,
            poses: keys.map { posesByIndex[$0]! },
            transforms: keys.map { transformsByIndex[$0]! }
        )
    }

    func cleanup() {
        try? FileManager.default.removeItem(at: tmpDir)
    }
}

// MARK: - 深度の最近傍リサイズ

/// row-major float 配列を最近傍で (dstW, dstH) へリサイズ。
private func nearestResize(_ src: [Float], srcW: Int, srcH: Int,
                           dstW: Int, dstH: Int) -> [Float] {
    if srcW == dstW && srcH == dstH { return src }
    var out = [Float](repeating: 0, count: dstW * dstH)
    let sx = Double(srcW) / Double(dstW)
    let sy = Double(srcH) / Double(dstH)
    for y in 0..<dstH {
        let syi = min(srcH - 1, Int(Double(y) * sy))
        let srcRow = syi * srcW
        let dstRow = y * dstW
        for x in 0..<dstW {
            let sxi = min(srcW - 1, Int(Double(x) * sx))
            out[dstRow + x] = src[srcRow + sxi]
        }
    }
    return out
}

// MARK: - エクスポート本体

enum ExportError: Error { case noFrames, readFailed(Int), encodeFailed(Int) }

/// CaptureManifest(temp の生データ)→ HumanEgo セッション zip。
/// CPU 重め同期処理なので Task.detached から呼ぶこと。すべて Sendable 入力。
///
/// - Returns: 書き出した zip(`iphone_<task>_<NNN>.zip`)の URL。
func exportSession(manifest m: CaptureManifest,
                   settings: ExportSettings,
                   sessionName: String,
                   outDir: URL,
                   progress: @Sendable @escaping (Int) -> Void) throws -> URL {
    guard m.count > 0 else { throw ExportError.noFrames }

    let tmpDir = URL(fileURLWithPath: m.tmpDirPath)
    let fm = FileManager.default

    // 作業解像度と K のスケール(working モード基準)
    var baseW: Int, baseH: Int
    var kFx: Double, kFy: Double, kCx: Double, kCy: Double
    switch settings.working {
    case .rgb:
        baseW = m.rgbW; baseH = m.rgbH
        kFx = m.fx; kFy = m.fy; kCx = m.cx; kCy = m.cy
    case .depth:
        baseW = m.depthW; baseH = m.depthH
        let sx = Double(m.depthW) / Double(m.rgbW)
        let sy = Double(m.depthH) / Double(m.rgbH)
        kFx = m.fx * sx; kCx = m.cx * sx; kFy = m.fy * sy; kCy = m.cy * sy
    }
    // 縮小率を適用(K も連動)。等倍以外で高速化・軽量化。
    let div = max(1, settings.scaleDiv)
    let outW = max(1, baseW / div)
    let outH = max(1, baseH / div)
    if div > 1 {
        let rx = Double(outW) / Double(baseW), ry = Double(outH) / Double(baseH)
        kFx *= rx; kCx *= rx; kFy *= ry; kCy *= ry
    }

    // フレーム間引き(出力フレーム番号は 0..n-1 に振り直す)
    let frameStride = max(1, settings.frameStride)
    let srcIndices = Array(Swift.stride(from: 0, to: m.count, by: frameStride))
    let outFps = m.fps / Double(frameStride)

    // セッションディレクトリ構造を組む
    let sessionDir = outDir.appendingPathComponent(sessionName, isDirectory: true)
    if fm.fileExists(atPath: sessionDir.path) { try fm.removeItem(at: sessionDir) }
    let allData = sessionDir.appendingPathComponent("preprocess/all_data", isDirectory: true)
    try fm.createDirectory(at: allData, withIntermediateDirectories: true)

    let depthW = m.depthW, depthH = m.depthH
    let nDepth = depthW * depthH

    for (outIdx, i) in srcIndices.enumerated() {
        // --- 深度 ---
        let depthURL = tmpDir.appendingPathComponent("\(i).depth")
        guard let depthData = try? Data(contentsOf: depthURL),
              depthData.count == nDepth * MemoryLayout<Float32>.size else {
            throw ExportError.readFailed(i)
        }
        var depth = [Float](repeating: 0, count: nDepth)
        depth.withUnsafeMutableBytes { dst in
            _ = depthData.copyBytes(to: dst)
        }

        // --- 信頼度(任意)---
        if settings.minConf > 0,
           let confData = try? Data(contentsOf: tmpDir.appendingPathComponent("\(i).conf")),
           confData.count == nDepth {
            confData.withUnsafeBytes { (cptr: UnsafeRawBufferPointer) in
                let c = cptr.bindMemory(to: UInt8.self)
                for p in 0..<nDepth where Int(c[p]) < settings.minConf {
                    depth[p] = 0
                }
            }
        }

        // --- 非有限・遠景の無効化(深度解像度で実施)---
        for p in 0..<nDepth {
            let d = depth[p]
            if !d.isFinite || d <= 0 || (settings.maxDepthM > 0 && d > settings.maxDepthM) {
                depth[p] = 0
            }
        }

        // --- 作業解像度へ最近傍リサイズ → uint16 mm ---
        let resized = nearestResize(depth, srcW: depthW, srcH: depthH, dstW: outW, dstH: outH)
        var depthMM = [UInt16](repeating: 0, count: outW * outH)
        for p in 0..<resized.count {
            let mm = resized[p] * 1000.0
            depthMM[p] = mm <= 0 ? 0 : UInt16(min(65535.0, mm))
        }

        let frameDir = allData.appendingPathComponent(String(format: "%05d", outIdx), isDirectory: true)
        try fm.createDirectory(at: frameDir, withIntermediateDirectories: true)
        guard writeGray16PNG(depthMM, width: outW, height: outH,
                             to: frameDir.appendingPathComponent("depth.png")) else {
            throw ExportError.encodeFailed(i)
        }

        // --- RGB: 撮影 JPEG → CGImage → 作業解像度 → rgb.jpg / rgb.png ---
        let jpegURL = tmpDir.appendingPathComponent("\(i).jpg")
        guard let jpegData = try? Data(contentsOf: jpegURL),
              let srcImg = cgImage(from: jpegData) else {
            throw ExportError.readFailed(i)
        }
        guard let rgb = resizedRGB(srcImg, width: outW, height: outH) else {
            throw ExportError.encodeFailed(i)
        }
        let ok: Bool
        switch settings.rgbFormat {
        case .jpeg:
            ok = writeJPEG(rgb, quality: settings.jpegQuality,
                           to: frameDir.appendingPathComponent("rgb.jpg"))
        case .png:
            ok = writePNG(rgb, to: frameDir.appendingPathComponent("rgb.png"))
        }
        guard ok else { throw ExportError.encodeFailed(i) }

        progress(outIdx + 1)
    }

    // --- session_meta.json(record3d_adapter と同じ構造)---
    let k3x3: [[Double]] = [[kFx, 0, kCx], [0, kFy, kCy], [0, 0, 1]]
    let identity4: [[Double]] = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    // 間引き後に対応する姿勢列を選ぶ(poses/transforms は元 index 順)
    let outPoses = srcIndices.compactMap { $0 < m.poses.count ? m.poses[$0] : nil }
    let outTransforms = srcIndices.compactMap { $0 < m.transforms.count ? m.transforms[$0] : nil }
    var meta: [String: Any] = [
        "source_type": "iphone",
        "fps": outFps,
        "w": outW,
        "h": outH,
        "k": k3x3,
        "n_frames": srcIndices.count,
        "dual_arm": false,
        "cameras": [
            "cam0": [
                "k": k3x3,
                "w": outW,
                "h": outH,
                "c2w": identity4,   // 固定俯瞰 → カメラ frame = world frame
            ]
        ],
        "_capture": [
            "tool": "EgoCapture (ARKit)",
            "target": settings.working.rawValue,
            "min_conf": settings.minConf,
            "max_depth_m": settings.maxDepthM,
            "depth_native_hw": [depthH, depthW],
            "rgb_native_hw": [m.rgbH, m.rgbW],
            "rgb_format": settings.rgbFormat.rawValue,
            "scale_div": div,
            "frame_stride": frameStride,
            "poses": outPoses,          // 将来のキャリブ用([qx,qy,qz,qw,tx,ty,tz])
            "transforms": outTransforms, // camera→world 列優先 16 要素
        ],
    ]
    if !settings.taskLabel.isEmpty { meta["task_label"] = settings.taskLabel }
    let metaData = try JSONSerialization.data(withJSONObject: meta,
                                              options: [.prettyPrinted, .sortedKeys])
    let metaURL = sessionDir.appendingPathComponent("preprocess/session_meta.json")
    try metaData.write(to: metaURL)

    // --- zip 化 ---
    let zipURL = outDir.appendingPathComponent("\(sessionName).zip")
    try zipDirectory(sessionDir, to: zipURL)
    return zipURL
}

/// JPEG Data → CGImage
private func cgImage(from data: Data) -> CGImage? {
    guard let src = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
    return CGImageSourceCreateImageAtIndex(src, 0, nil)
}

// MARK: - raw bundle 書き出し(Mac で変換する高速・低発熱パス)
//
// 端末は重い深度アップサンプル/PNG化/RGB再エンコードをせず、収録中に作った JPEG と
// 生深度(LZFSE 圧縮)を Record3D 互換レイアウトで固めるだけ。Mac の ingest が
// record3d_adapter で並列変換する。停止後の処理が分→秒、発熱バーストも消える。
//
//   <name>/metadata.json                 K(列優先9) / fps / w / h / n_frames / _egocapture
//   <name>/rgbd/<i>.jpg                   収録時の JPEG をそのままコピー
//   <name>/rgbd/<i>.depth                生 float32(m) を LZFSE 圧縮(record3d_adapter が伸長)
//   <name>/rgbd/<i>.conf                 uint8 信頼度を LZFSE 圧縮(任意)
func exportRawBundle(manifest m: CaptureManifest,
                     settings: ExportSettings,
                     sessionName: String,
                     outDir: URL,
                     progress: @Sendable @escaping (Int) -> Void) throws -> URL {
    guard m.count > 0 else { throw ExportError.noFrames }
    let fm = FileManager.default
    let tmpDir = URL(fileURLWithPath: m.tmpDirPath)

    let bundleDir = outDir.appendingPathComponent(sessionName, isDirectory: true)
    if fm.fileExists(atPath: bundleDir.path) { try fm.removeItem(at: bundleDir) }
    let rgbd = bundleDir.appendingPathComponent("rgbd", isDirectory: true)
    try fm.createDirectory(at: rgbd, withIntermediateDirectories: true)

    for i in 0..<m.count {
        // RGB: 収録時 JPEG をコピー(再エンコードしない)
        let srcJpg = tmpDir.appendingPathComponent("\(i).jpg")
        try? fm.copyItem(at: srcJpg, to: rgbd.appendingPathComponent("\(i).jpg"))
        // depth: 生 float32 → LZFSE
        if let d = try? Data(contentsOf: tmpDir.appendingPathComponent("\(i).depth")) {
            let comp = try (d as NSData).compressed(using: .lzfse) as Data
            try comp.write(to: rgbd.appendingPathComponent("\(i).depth"))
        }
        // conf: uint8 → LZFSE(あれば)
        if let c = try? Data(contentsOf: tmpDir.appendingPathComponent("\(i).conf")), !c.isEmpty {
            let comp = try (c as NSData).compressed(using: .lzfse) as Data
            try comp.write(to: rgbd.appendingPathComponent("\(i).conf"))
        }
        progress(i + 1)
    }

    // metadata.json(record3d_adapter._parse_intrinsics は K[0]=fx,[4]=fy,[6]=cx,[7]=cy を読む)
    let kColMajor: [Double] = [m.fx, 0, 0, 0, m.fy, 0, m.cx, m.cy, 1]
    let metadata: [String: Any] = [
        "K": kColMajor,
        "fps": m.fps,
        "w": m.rgbW,
        "h": m.rgbH,
        "n_frames": m.count,
        // ingest がこれを読んで record3d_adapter の変換パラメータ + LeRobot task ラベルにする
        "_egocapture": [
            "tool": "EgoCapture (ARKit) raw",
            "target": settings.working.rawValue,   // rgb / depth
            "min_conf": settings.minConf,
            "max_depth_m": settings.maxDepthM,
            "rgb_format": settings.rgbFormat.rawValue,
            "frame_stride": settings.frameStride,
            "depth_native_hw": [m.depthH, m.depthW],
            "rgb_native_hw": [m.rgbH, m.rgbW],
            "task_label": settings.taskLabel,   // 合成自然文(例 "pick basil vigorously")
            "modifier": settings.modifier.rawValue,
            "poses": m.poses,           // [qx,qy,qz,qw,tx,ty,tz]
            "transforms": m.transforms, // camera→world 列優先 16
        ],
    ]
    let metaData = try JSONSerialization.data(withJSONObject: metadata,
                                              options: [.prettyPrinted])
    try metaData.write(to: bundleDir.appendingPathComponent("metadata.json"))

    let zipURL = outDir.appendingPathComponent("\(sessionName).zip")
    try zipDirectory(bundleDir, to: zipURL)
    return zipURL
}
