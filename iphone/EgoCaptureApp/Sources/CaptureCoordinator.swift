// CaptureCoordinator.swift
//
// ARSession を駆動し、ライブプレビュー用ステータスの更新と収録(生データ退避)
// → 停止時のセッション書き出しを統括する。delegate は main 上で呼ばれる前提
// (@MainActor)。重い変換は Task.detached + exportSession で別スレッドへ。

@preconcurrency import ARKit
import RealityKit
import CoreImage
import SwiftUI
import simd

@MainActor
final class CaptureCoordinator: NSObject, ObservableObject, ARSessionDelegate {

    // MARK: 公開ステータス(UI バインド)
    @Published var lidarAvailable = true
    @Published var hasDepth = false
    @Published var isRecording = false
    @Published var capturedCount = 0
    @Published var pitchDeg: Double = 0   // 俯瞰再現用の傾き
    @Published var rollDeg: Double = 0
    @Published var rgbInfo = "—"
    @Published var depthInfo = "—"
    @Published var statusText = "準備中…"
    @Published var taskName = "grasp_almond"

    // ライブ手検出(枠取りコーチング)
    @Published var handInFrame = false       // 直近 tick で手を検出したか
    @Published var handCentered = false      // 手が中央セーフゾーン内か(端寄り検知)
    @Published var liveCoverage: Double = 0  // 収録中の手検出率(0..1, ライブ更新)
    @Published var lastCoverage: Double? = nil   // 前テイクの最終カバレッジ(停止時確定)

    // 書き出し
    @Published var exporting = false
    @Published var exportProgress = 0
    @Published var exportTotal = 0
    @Published var lastExportURL: URL?
    @Published var showShare = false

    // 設定
    @Published var settings = ExportSettings()
    let targetFPS = 30

    // MARK: 内部状態
    private weak var arView: ARView?
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])
    private var store: RawFrameStore?
    private var frameIndex = 0
    private var lastCapturedTime: TimeInterval = 0
    private var currentSessionName = ""
    private let sessionsDir: URL

    // ライブ手検出の内部状態
    private let handDetector = HandPresenceDetector()
    private var lastHandDetectTime: TimeInterval = 0
    private let handDetectInterval: TimeInterval = 0.18   // ~5Hz
    private var recHandTicks = 0      // 収録中、手を検出した tick 数
    private var recTotalTicks = 0     // 収録中、検出を試行した tick 数
    // 中央セーフゾーン(正規化, top-left)。手がこの内側なら「中央寄り」とみなす。
    private let safeMargin: CGFloat = 0.15

    override init() {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        sessionsDir = docs.appendingPathComponent("EgoCaptureSessions", isDirectory: true)
        super.init()
        try? FileManager.default.createDirectory(at: sessionsDir, withIntermediateDirectories: true)
    }

    // MARK: AR セットアップ
    func attach(to view: ARView) {
        arView = view
        view.session.delegate = self
        startSession()
    }

    private func startSession() {
        guard ARWorldTrackingConfiguration.isSupported else {
            statusText = "この端末は ARKit 非対応です。"
            lidarAvailable = false
            return
        }
        let config = ARWorldTrackingConfiguration()
        config.worldAlignment = .gravity
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.smoothedSceneDepth) {
            config.frameSemantics.insert(.smoothedSceneDepth)
        } else if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            config.frameSemantics.insert(.sceneDepth)
        } else {
            lidarAvailable = false
            statusText = "LiDAR(sceneDepth)非対応の端末です。"
        }
        arView?.session.run(config, options: [.resetTracking, .removeExistingAnchors])
        statusText = lidarAvailable ? "プレビュー中。三脚で俯瞰固定してください。" : statusText
    }

    // MARK: 収録制御
    func startRecording() {
        guard lidarAvailable, !isRecording, !exporting else { return }
        do {
            store = try RawFrameStore()
        } catch {
            statusText = "一時領域の作成に失敗: \(error)"
            return
        }
        frameIndex = 0
        capturedCount = 0
        lastCapturedTime = 0
        recHandTicks = 0
        recTotalTicks = 0
        liveCoverage = 0
        lastCoverage = nil
        currentSessionName = nextSessionName(task: sanitizedTask)
        isRecording = true
        statusText = "収録中: \(currentSessionName)"
    }

    func stopRecording() {
        guard isRecording, let store else { return }
        isRecording = false
        lastCoverage = recTotalTicks > 0 ? Double(recHandTicks) / Double(recTotalTicks) : 0
        exporting = true
        exportProgress = 0
        exportTotal = capturedCount
        statusText = "書き出し中… (\(capturedCount) フレーム)"

        let fps = Double(targetFPS)
        var settings = self.settings
        // base(taskName) + 段階修飾 → LeRobot task 文字列を合成("none" は base のみ)
        let base = taskName.trimmingCharacters(in: .whitespaces)
        settings.taskLabel = settings.modifier == .none ? base : "\(base) \(settings.modifier.rawValue)"
        let name = currentSessionName
        let outDir = sessionsDir

        Task {
            let manifest = await store.manifest(fps: fps)
            do {
                let url = try await Task.detached(priority: .userInitiated) {
                    // 既定(convertOnDevice=false): raw bundle を固めるだけ(高速・低発熱)。Mac が変換。
                    // true: 従来どおり端末で session 形式へ変換。
                    let onProgress: @Sendable (Int) -> Void = { n in
                        Task { @MainActor in self.exportProgress = n }
                    }
                    return settings.convertOnDevice
                        ? try exportSession(manifest: manifest, settings: settings,
                                            sessionName: name, outDir: outDir, progress: onProgress)
                        : try exportRawBundle(manifest: manifest, settings: settings,
                                              sessionName: name, outDir: outDir, progress: onProgress)
                }.value
                await store.cleanup()
                self.store = nil
                self.lastExportURL = url
                self.exporting = false
                self.statusText = "完了: \(url.lastPathComponent) を共有できます。"
                self.showShare = true
            } catch {
                self.exporting = false
                self.statusText = "書き出し失敗: \(error)"
            }
        }
    }

    // MARK: ARSessionDelegate(main 上で呼ばれる)
    nonisolated func session(_ session: ARSession, didUpdate frame: ARFrame) {
        MainActor.assumeIsolated { self.handle(frame) }
    }

    nonisolated func session(_ session: ARSession, didFailWithError error: Error) {
        MainActor.assumeIsolated { self.statusText = "ARSession エラー: \(error.localizedDescription)" }
    }

    private func handle(_ frame: ARFrame) {
        let depth = frame.smoothedSceneDepth ?? frame.sceneDepth
        hasDepth = depth != nil

        // 俯瞰再現のための傾き(pitch=前後, roll=左右)
        let e = frame.camera.eulerAngles
        pitchDeg = Double(e.x) * 180 / .pi
        rollDeg = Double(e.z) * 180 / .pi

        let pb = frame.capturedImage
        rgbInfo = "\(CVPixelBufferGetWidth(pb))×\(CVPixelBufferGetHeight(pb))"
        if let d = depth?.depthMap {
            depthInfo = "\(CVPixelBufferGetWidth(d))×\(CVPixelBufferGetHeight(d))"
        }

        // ライブ手検出(~5Hz スロットル)。プレビュー時も収録時も枠取りをコーチする。
        if frame.timestamp - lastHandDetectTime >= handDetectInterval {
            lastHandDetectTime = frame.timestamp
            let (found, norm) = handDetector.detect(pb)
            handInFrame = found
            if let n = norm {
                handCentered = n.x > safeMargin && n.x < 1 - safeMargin
                    && n.y > safeMargin && n.y < 1 - safeMargin
            } else {
                handCentered = found   // 位置不明だが手はある→中央扱い(端寄り警告は出さない)
            }
            if isRecording {
                recTotalTicks += 1
                if found { recHandTicks += 1 }
                liveCoverage = recTotalTicks > 0 ? Double(recHandTicks) / Double(recTotalTicks) : 0
            }
        }

        guard isRecording, let depth, let store else { return }

        // fps スロットル
        let dt = 1.0 / Double(targetFPS)
        if frame.timestamp - lastCapturedTime < dt * 0.95 { return }
        lastCapturedTime = frame.timestamp

        guard let raw = makeRawFrame(frame: frame, depth: depth, index: frameIndex) else { return }
        frameIndex += 1
        capturedCount = frameIndex
        Task { await store.append(raw) }
    }

    private func makeRawFrame(frame: ARFrame, depth: ARDepthData, index: Int) -> RawFrame? {
        let pb = frame.capturedImage
        let ci = CIImage(cvPixelBuffer: pb)
        let opts: [CIImageRepresentationOption: Any] = [
            CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.95
        ]
        guard let jpeg = ciContext.jpegRepresentation(
            of: ci, colorSpace: CGColorSpaceCreateDeviceRGB(), options: opts) else { return nil }

        let depthData = copyFloat32Plane(depth.depthMap)
        let confData = depth.confidenceMap.map(copyUInt8Plane) ?? Data()

        return RawFrame(
            index: index,
            jpeg: jpeg,
            depth: depthData,
            conf: confData,
            rgbW: CVPixelBufferGetWidth(pb),
            rgbH: CVPixelBufferGetHeight(pb),
            depthW: CVPixelBufferGetWidth(depth.depthMap),
            depthH: CVPixelBufferGetHeight(depth.depthMap),
            intrinsics: columnMajor3x3(frame.camera.intrinsics),
            transform: columnMajor4x4(frame.camera.transform),
            pose: poseFromTransform(frame.camera.transform),
            timestamp: frame.timestamp
        )
    }

    // MARK: セッション名
    private var sanitizedTask: String {
        let t = taskName.trimmingCharacters(in: .whitespaces)
            .replacingOccurrences(of: " ", with: "_")
        return t.isEmpty ? "task" : t
    }

    /// data/<task>/iphone/iphone_<task>_NNN に合わせた次の連番名。
    private func nextSessionName(task: String) -> String {
        let prefix = "iphone_\(task)_"
        let existing = (try? FileManager.default.contentsOfDirectory(atPath: sessionsDir.path)) ?? []
        var maxN = -1
        for name in existing {
            let stem = (name as NSString).deletingPathExtension
            guard stem.hasPrefix(prefix), let n = Int(stem.dropFirst(prefix.count)) else { continue }
            maxN = max(maxN, n)
        }
        return prefix + String(format: "%03d", maxN + 1)
    }
}
