// Support.swift
//
// 低レベルユーティリティ:
//   - RawFrame / CaptureManifest(収録中に退避する 1 フレーム分のデータ)
//   - CVPixelBuffer のプレーンコピー(bytesPerRow パディング対応)
//   - simd 行列の平坦化、回転 → クォータニオン
//   - 16bit グレースケール PNG / RGB PNG 書き出し(ImageIO)
//   - フォルダ → zip(NSFileCoordinator .forUploading)
//   - SwiftUI ↔ UIKit ブリッジ(ARViewContainer / ShareSheet)

import Foundation
import ARKit
import RealityKit
import CoreImage
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import SwiftUI
import Vision
import simd

// MARK: - ライブ手検出(枠取りコーチング)

/// 収録中に「手が画面内に映っているか」をライブ判定する。VNDetectHumanHandPoseRequest を
/// 同期実行(~10-20ms)。Mac 側の MediaPipe detect_rate 崩壊(手が枠外)を、撮影中・撮影直後に
/// オンデバイスで検知して撮り直し判断を速くするのが目的。Vision の正規化座標は bottom-left
/// 原点なので top-left に直して返す。orientation は保存される rgb と同じ素のバッファ向き(.up)で
/// 評価し、MediaPipe が見る画像に揃える。
final class HandPresenceDetector {
    private let request: VNDetectHumanHandPoseRequest = {
        let r = VNDetectHumanHandPoseRequest()
        r.maximumHandCount = 2
        return r
    }()

    /// - Returns: (検出有無, 手中心の正規化座標 top-left 原点)。未検出は (false, nil)。
    func detect(_ pixelBuffer: CVPixelBuffer,
                orientation: CGImagePropertyOrientation = .up) -> (inFrame: Bool, norm: CGPoint?) {
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer,
                                            orientation: orientation, options: [:])
        guard (try? handler.perform([request])) != nil,
              let obs = request.results?.first else { return (false, nil) }
        let pts = ((try? obs.recognizedPoints(.all)) ?? [:]).values.filter { $0.confidence > 0.3 }
        guard !pts.isEmpty else { return (true, nil) }
        let cx = pts.map { $0.location.x }.reduce(0, +) / CGFloat(pts.count)
        let cy = pts.map { $0.location.y }.reduce(0, +) / CGFloat(pts.count)
        return (true, CGPoint(x: cx, y: 1 - cy))   // bottom-left → top-left
    }
}

// MARK: - 収録 1 フレーム(Sendable: アクター境界を越えて受け渡す)

/// 収録中に main で取り出し、RawFrameStore(アクター)へ渡す 1 フレーム分の生データ。
struct RawFrame: Sendable {
    let index: Int
    let jpeg: Data            // capturedImage を JPEG エンコードしたもの(作業解像度変換は停止時)
    let depth: Data           // 生 float32(メートル, row-major depthH×depthW)
    let conf: Data            // 生 uint8(0-2, depthH×depthW)空なら無し
    let rgbW: Int
    let rgbH: Int
    let depthW: Int
    let depthH: Int
    /// camera.intrinsics(RGB 解像度基準)を列優先で平坦化: [fx,0,0, 0,fy,0, cx,cy,1]
    let intrinsics: [Float]
    /// camera.transform(camera→world)列優先 16 要素
    let transform: [Float]
    /// [qx,qy,qz,qw, tx,ty,tz]
    let pose: [Float]
    let timestamp: Double
}

/// 停止時に RawFrameStore から取り出す、export に必要な不変スナップショット。
struct CaptureManifest: Sendable {
    let tmpDirPath: String
    let count: Int
    let rgbW: Int
    let rgbH: Int
    let depthW: Int
    let depthH: Int
    /// RGB 解像度基準の内部パラメータ
    let fx: Double
    let fy: Double
    let cx: Double
    let cy: Double
    let fps: Double
    let poses: [[Float]]
    let transforms: [[Float]]
}

// MARK: - CVPixelBuffer プレーンコピー

/// DepthFloat32 の単一プレーンを row-major float32 の Data へコピー(パディング除去)。
func copyFloat32Plane(_ pb: CVPixelBuffer) -> Data {
    CVPixelBufferLockBaseAddress(pb, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
    let w = CVPixelBufferGetWidth(pb)
    let h = CVPixelBufferGetHeight(pb)
    let bpr = CVPixelBufferGetBytesPerRow(pb)
    guard let base = CVPixelBufferGetBaseAddress(pb) else { return Data() }
    let rowBytes = w * MemoryLayout<Float32>.size
    var out = Data(count: rowBytes * h)
    out.withUnsafeMutableBytes { dst in
        let dstBase = dst.baseAddress!
        for y in 0..<h {
            memcpy(dstBase.advanced(by: y * rowBytes),
                   base.advanced(by: y * bpr),
                   rowBytes)
        }
    }
    return out
}

/// uint8 単一プレーン(信頼度マップ)を row-major Data へコピー。
func copyUInt8Plane(_ pb: CVPixelBuffer) -> Data {
    CVPixelBufferLockBaseAddress(pb, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
    let w = CVPixelBufferGetWidth(pb)
    let h = CVPixelBufferGetHeight(pb)
    let bpr = CVPixelBufferGetBytesPerRow(pb)
    guard let base = CVPixelBufferGetBaseAddress(pb) else { return Data() }
    var out = Data(count: w * h)
    out.withUnsafeMutableBytes { dst in
        let dstBase = dst.baseAddress!
        for y in 0..<h {
            memcpy(dstBase.advanced(by: y * w),
                   base.advanced(by: y * bpr),
                   w)
        }
    }
    return out
}

// MARK: - simd 平坦化

/// simd_float3x3 を列優先で平坦化 → [c0.x,c0.y,c0.z, c1..., c2...]
/// ARKit intrinsics は列が (fx,0,0)(0,fy,0)(cx,cy,1) なので
/// 結果は [fx,0,0, 0,fy,0, cx,cy,1] となり Record3D の K と同じ並び。
func columnMajor3x3(_ m: simd_float3x3) -> [Float] {
    [m.columns.0.x, m.columns.0.y, m.columns.0.z,
     m.columns.1.x, m.columns.1.y, m.columns.1.z,
     m.columns.2.x, m.columns.2.y, m.columns.2.z]
}

func columnMajor4x4(_ m: simd_float4x4) -> [Float] {
    [m.columns.0.x, m.columns.0.y, m.columns.0.z, m.columns.0.w,
     m.columns.1.x, m.columns.1.y, m.columns.1.z, m.columns.1.w,
     m.columns.2.x, m.columns.2.y, m.columns.2.z, m.columns.2.w,
     m.columns.3.x, m.columns.3.y, m.columns.3.z, m.columns.3.w]
}

/// transform(camera→world)から [qx,qy,qz,qw, tx,ty,tz]
func poseFromTransform(_ m: simd_float4x4) -> [Float] {
    let q = simd_quatf(m)
    let t = m.columns.3
    return [q.imag.x, q.imag.y, q.imag.z, q.real, t.x, t.y, t.z]
}

// MARK: - PNG 書き出し

/// 16bit グレースケール PNG を書き出す(uint16 値をそのまま深度 mm として保持)。
/// バッファは little-endian uint16。ImageIO が PNG 規格(big-endian sample)へ変換する。
@discardableResult
func writeGray16PNG(_ pixels: [UInt16], width: Int, height: Int, to url: URL) -> Bool {
    precondition(pixels.count == width * height)
    let cfData = pixels.withUnsafeBytes { Data($0) } as CFData
    guard let provider = CGDataProvider(data: cfData) else { return false }
    let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue
                                  | CGBitmapInfo.byteOrder16Little.rawValue)
    guard let cg = CGImage(width: width,
                           height: height,
                           bitsPerComponent: 16,
                           bitsPerPixel: 16,
                           bytesPerRow: width * 2,
                           space: CGColorSpaceCreateDeviceGray(),
                           bitmapInfo: bitmapInfo,
                           provider: provider,
                           decode: nil,
                           shouldInterpolate: false,
                           intent: .defaultIntent) else { return false }
    return writePNG(cg, to: url)
}

/// CGImage を PNG として書き出す。
@discardableResult
func writePNG(_ cg: CGImage, to url: URL) -> Bool {
    guard let dest = CGImageDestinationCreateWithURL(
        url as CFURL, UTType.png.identifier as CFString, 1, nil) else { return false }
    CGImageDestinationAddImage(dest, cg, nil)
    return CGImageDestinationFinalize(dest)
}

/// CGImage を JPEG として書き出す(quality 0..1)。PNG の約 1/8 サイズ・高速。
@discardableResult
func writeJPEG(_ cg: CGImage, quality: Double, to url: URL) -> Bool {
    guard let dest = CGImageDestinationCreateWithURL(
        url as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else { return false }
    let opts: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: quality]
    CGImageDestinationAddImage(dest, cg, opts as CFDictionary)
    return CGImageDestinationFinalize(dest)
}

/// CGImage を指定解像度へリサイズ(RGB, .high 補間)。等倍ならそのまま返す。
func resizedRGB(_ img: CGImage, width: Int, height: Int) -> CGImage? {
    if img.width == width && img.height == height { return img }
    let cs = CGColorSpaceCreateDeviceRGB()
    guard let ctx = CGContext(data: nil,
                              width: width,
                              height: height,
                              bitsPerComponent: 8,
                              bytesPerRow: 0,
                              space: cs,
                              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
    ctx.interpolationQuality = .high
    ctx.draw(img, in: CGRect(x: 0, y: 0, width: width, height: height))
    return ctx.makeImage()
}

// MARK: - フォルダ → zip

/// ディレクトリを zip 化して dest へコピー(NSFileCoordinator .forUploading)。
func zipDirectory(_ dir: URL, to dest: URL) throws {
    let coordinator = NSFileCoordinator()
    var coordErr: NSError?
    var thrown: Error?
    coordinator.coordinate(readingItemAt: dir, options: [.forUploading], error: &coordErr) { zipURL in
        do {
            if FileManager.default.fileExists(atPath: dest.path) {
                try FileManager.default.removeItem(at: dest)
            }
            try FileManager.default.copyItem(at: zipURL, to: dest)
        } catch { thrown = error }
    }
    if let e = coordErr { throw e }
    if let e = thrown { throw e }
}

// MARK: - SwiftUI ↔ UIKit ブリッジ

/// RealityKit ARView をライブプレビューとして表示し、coordinator に session を渡す。
struct ARViewContainer: UIViewRepresentable {
    let coordinator: CaptureCoordinator

    func makeUIView(context: Context) -> ARView {
        let view = ARView(frame: .zero,
                          cameraMode: .ar,
                          automaticallyConfigureSession: false)
        coordinator.attach(to: view)
        return view
    }

    func updateUIView(_ uiView: ARView, context: Context) {}
}

/// UIActivityViewController(AirDrop / Files 書き出し)
struct ShareSheet: UIViewControllerRepresentable {
    let items: [Any]
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }
    func updateUIViewController(_ vc: UIActivityViewController, context: Context) {}
}
