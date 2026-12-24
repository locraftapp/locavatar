import CoreGraphics
import Foundation
import ImageIO
import MLX

/// Pure Swift media I/O helpers (CoreGraphics/ImageIO for images, ffmpeg binary pipe for video/audio).
public enum MediaIO {
  public static func resolveFFmpeg() -> String {
    if let env = ProcessInfo.processInfo.environment["FFMPEG_PATH"],
       !env.isEmpty, FileManager.default.isExecutableFile(atPath: env) {
      return env
    }
    let sibling = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath()
      .deletingLastPathComponent().appendingPathComponent("ffmpeg").path
    if FileManager.default.isExecutableFile(atPath: sibling) {
      return sibling
    }
    for cand in ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"] {
      if FileManager.default.isExecutableFile(atPath: cand) { return cand }
    }
    return "ffmpeg"
  }

  public static func resolveFFprobe() -> String {
    let ff = resolveFFmpeg()
    if ff.hasSuffix("/ffmpeg") {
      let cand = String(ff.dropLast(6)) + "ffprobe"
      if FileManager.default.isExecutableFile(atPath: cand) { return cand }
    }
    let sibling = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath()
      .deletingLastPathComponent().appendingPathComponent("ffprobe").path
    if FileManager.default.isExecutableFile(atPath: sibling) {
      return sibling
    }
    for cand in ["/opt/homebrew/bin/ffprobe", "/usr/local/bin/ffprobe", "/usr/bin/ffprobe"] {
      if FileManager.default.isExecutableFile(atPath: cand) { return cand }
    }
    return "ffprobe"
  }

  /// Load image with EXIF orientation, white background alpha compositing, and resize to `(width, height)`.
  /// Returns interleaved RGB uint8 `[height * width * 3]`.
  public static func loadImageRGB24(url: URL, width: Int, height: Int, padWhiteKeepAspect: Bool = false) throws -> [UInt8] {
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else {
      throw LocAvatarError.message("Failed to open image: \(url.path)")
    }
    let opts: [CFString: Any] = [
      kCGImageSourceShouldCache: false,
      kCGImageSourceShouldAllowFloat: false,
    ]
    guard let cgImg = CGImageSourceCreateImageAtIndex(src, 0, opts as CFDictionary) else {
      throw LocAvatarError.message("Failed to decode image: \(url.path)")
    }

    // Handle EXIF orientation
    var orientation = 1
    if let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
       let ori = props[kCGImagePropertyOrientation] as? Int {
      orientation = ori
    }

    let oriented = applyEXIFOrientation(cgImg, orientation: orientation)
    var rgba = [UInt8](repeating: 255, count: width * height * 4)
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)

    guard let ctx = CGContext(
      data: &rgba,
      width: width,
      height: height,
      bitsPerComponent: 8,
      bytesPerRow: width * 4,
      space: colorSpace,
      bitmapInfo: bitmapInfo.rawValue
    ) else {
      throw LocAvatarError.message("Failed to create CGContext for \(url.path)")
    }

    ctx.interpolationQuality = .high
    // Fill white background (matches PIL RGBA -> white paste and pad_white)
    ctx.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
    ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))

    if padWhiteKeepAspect {
      let iw = Double(oriented.width)
      let ih = Double(oriented.height)
      let scale = min(Double(width) / max(iw, 1), Double(height) / max(ih, 1))
      let nw = iw * scale
      let nh = ih * scale
      let ox = (Double(width) - nw) * 0.5
      let oy = (Double(height) - nh) * 0.5
      ctx.draw(oriented, in: CGRect(x: ox, y: oy, width: nw, height: nh))
    } else {
      ctx.draw(oriented, in: CGRect(x: 0, y: 0, width: width, height: height))
    }

    var rgb = [UInt8](repeating: 0, count: width * height * 3)
    for i in 0..<(width * height) {
      rgb[i * 3 + 0] = rgba[i * 4 + 0]
      rgb[i * 3 + 1] = rgba[i * 4 + 1]
      rgb[i * 3 + 2] = rgba[i * 4 + 2]
    }
    return rgb
  }

  public static func loadImageRGBF32(url: URL, width: Int, height: Int, unitRange: Bool = true) throws -> MLXArray {
    let rgb = try loadImageRGB24(url: url, width: width, height: height, padWhiteKeepAspect: false)
    var floats = [Float](repeating: 0, count: rgb.count)
    if unitRange {
      let s: Float = 1.0 / 255.0
      for i in 0..<rgb.count { floats[i] = Float(rgb[i]) * s }
    } else {
      let s: Float = 1.0 / 127.5
      for i in 0..<rgb.count { floats[i] = Float(rgb[i]) * s - 1.0 }
    }
    return MLXArray(floats, [height, width, 3])
  }

  public static func resolvePortraitSize(url: URL, shortSide: Int, grid: Int = 32) throws -> (Int, Int) {
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
          let pxW = props[kCGImagePropertyPixelWidth] as? Int,
          let pxH = props[kCGImagePropertyPixelHeight] as? Int else {
      throw LocAvatarError.message("Failed to probe image dimensions: \(url.path)")
    }
    let ori = props[kCGImagePropertyOrientation] as? Int ?? 1
    let (iw, ih) = (ori >= 5 && ori <= 8) ? (pxH, pxW) : (pxW, pxH)
    if iw <= ih {
      let w = max(grid, Int((Double(shortSide) / Double(grid)).rounded()) * grid)
      let h = max(grid, Int(((Double(w) * Double(ih) / Double(iw)) / Double(grid)).rounded()) * grid)
      return (w, h)
    } else {
      let h = max(grid, Int((Double(shortSide) / Double(grid)).rounded()) * grid)
      let w = max(grid, Int(((Double(h) * Double(iw) / Double(ih)) / Double(grid)).rounded()) * grid)
      return (w, h)
    }
  }

  private static func applyEXIFOrientation(_ image: CGImage, orientation: Int) -> CGImage {
    if orientation <= 1 { return image }
    let w = image.width
    let h = image.height
    let swap = (orientation >= 5 && orientation <= 8)
    let outW = swap ? h : w
    let outH = swap ? w : h
    guard let cs = image.colorSpace ?? CGColorSpace(name: CGColorSpace.sRGB),
          let ctx = CGContext(
            data: nil, width: outW, height: outH, bitsPerComponent: 8, bytesPerRow: outW * 4,
            space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
          ) else { return image }
    switch orientation {
    case 2:
      ctx.translateBy(x: CGFloat(outW), y: 0); ctx.scaleBy(x: -1, y: 1)
    case 3:
      ctx.translateBy(x: CGFloat(outW), y: CGFloat(outH)); ctx.rotate(by: .pi)
    case 4:
      ctx.translateBy(x: 0, y: CGFloat(outH)); ctx.scaleBy(x: 1, y: -1)
    case 5:
      ctx.translateBy(x: CGFloat(outW), y: CGFloat(outH)); ctx.rotate(by: .pi / 2); ctx.scaleBy(x: 1, y: -1)
    case 6:
      ctx.translateBy(x: 0, y: CGFloat(outH)); ctx.rotate(by: -.pi / 2)
    case 7:
      ctx.translateBy(x: CGFloat(outW), y: 0); ctx.rotate(by: .pi / 2); ctx.scaleBy(x: -1, y: 1)
    case 8:
      ctx.translateBy(x: CGFloat(outW), y: 0); ctx.rotate(by: .pi / 2)
    default: break
    }
    ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
    return ctx.makeImage() ?? image
  }

  /// Decode video frames via ffmpeg to `[frames, height, width, 3]` raw uint8 bytes.
  public static func decodeVideoRGB24(url: URL, width: Int, height: Int, maxFrames: Int) throws -> (Data, Int) {
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: resolveFFmpeg())
    proc.arguments = [
      "-nostdin", "-v", "error", "-i", url.path,
      "-vf", "scale=\(width):\(height):flags=bicubic",
      "-frames:v", "\(maxFrames)",
      "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    proc.standardInput = FileHandle.nullDevice
    let outPipe = Pipe()
    proc.standardOutput = outPipe
    try proc.run()
    let data = outPipe.fileHandleForReading.readDataToEndOfFile()
    proc.waitUntilExit()
    guard proc.terminationStatus == 0 else {
      throw LocAvatarError.message("ffmpeg decode failed for \(url.path)")
    }
    let frameBytes = width * height * 3
    let nFrames = data.count / frameBytes
    guard nFrames > 0 else {
      throw LocAvatarError.message("No frames decoded from \(url.path)")
    }
    return (data.prefix(nFrames * frameBytes), nFrames)
  }

  /// Decode reference image padded on white background via ffmpeg (matches WearAct/Loxi reference loader).
  public static func decodeRefPadWhiteRGB24(url: URL, width: Int, height: Int) throws -> Data {
    let rgb = try loadImageRGB24(url: url, width: width, height: height, padWhiteKeepAspect: true)
    return Data(rgb)
  }

  /// Decode audio/video file to float32 `[channels, samples]` via ffmpeg.
  public static func loadAudioPCMF32(url: URL, sampleRate: Int = 48000, channels: Int = 2, duration: Double? = nil) throws -> ([[Float]], Int) {
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: resolveFFmpeg())
    var args = ["-nostdin", "-v", "error", "-i", url.path]
    if let d = duration {
      args += ["-t", String(format: "%.6f", d)]
    }
    args += ["-map", "0:a:0", "-ar", "\(sampleRate)", "-ac", "\(channels)", "-f", "f32le", "-"]
    proc.arguments = args
    proc.standardInput = FileHandle.nullDevice
    let outPipe = Pipe()
    proc.standardOutput = outPipe
    try proc.run()
    let data = outPipe.fileHandleForReading.readDataToEndOfFile()
    proc.waitUntilExit()
    guard proc.terminationStatus == 0 else {
      throw LocAvatarError.message("ffmpeg audio decode failed for \(url.path)")
    }
    let totalFloats = data.count / 4
    let nSamples = totalFloats / channels
    var ch = [[Float]](repeating: [Float](repeating: 0, count: nSamples), count: channels)
    data.withUnsafeBytes { raw in
      let ptr = raw.bindMemory(to: Float.self)
      for i in 0..<nSamples {
        for c in 0..<channels {
          ch[c][i] = ptr[i * channels + c]
        }
      }
    }
    return (ch, nSamples)
  }

  /// Write float32 `[channels][samples]` to WAV via ffmpeg.
  public static func writeWavF32(url: URL, pcm: [[Float]], sampleRate: Int = 32000) throws {
    try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    let channels = pcm.count
    let nSamples = pcm.first?.count ?? 0
    var interleaved = [Float](repeating: 0, count: nSamples * channels)
    for i in 0..<nSamples {
      for c in 0..<channels {
        interleaved[i * channels + c] = pcm[c][i]
      }
    }
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: resolveFFmpeg())
    proc.arguments = [
      "-y", "-v", "error",
      "-f", "f32le", "-ar", "\(sampleRate)", "-ac", "\(channels)",
      "-i", "pipe:0", "-c:a", "pcm_f32le", url.path,
    ]
    let inPipe = Pipe()
    proc.standardInput = inPipe
    try proc.run()
    let data = interleaved.withUnsafeBufferPointer { Data(buffer: $0) }
    inPipe.fileHandleForWriting.write(data)
    try? inPipe.fileHandleForWriting.close()
    proc.waitUntilExit()
    guard proc.terminationStatus == 0 else {
      throw LocAvatarError.message("ffmpeg wav write failed for \(url.path)")
    }
  }

  /// Encode raw RGB24 frames `[T * H * W * 3]` (+ optional audio) to H.264/AAC MP4 via ffmpeg.
  public static func writeMP4FromRGB24(
    rgbData: Data,
    width: Int,
    height: Int,
    fps: Double = 24.0,
    outputURL: URL,
    audioURL: URL? = nil,
    audioDelaySamples: Int = 0,
    audioMonoToStereo: Bool = false
  ) throws {
    try FileManager.default.createDirectory(at: outputURL.deletingLastPathComponent(), withIntermediateDirectories: true)
    let tmpURL = outputURL.deletingLastPathComponent().appendingPathComponent(outputURL.lastPathComponent + ".partial.mp4")
    var args = [
      "-y", "-v", "error",
      "-f", "rawvideo", "-pix_fmt", "rgb24",
      "-s", "\(width)x\(height)", "-r", String(format: "%.3f", fps),
      "-i", "pipe:0",
    ]
    if let aURL = audioURL {
      args += ["-i", aURL.path]
      var filters: [String] = []
      if audioMonoToStereo { filters.append("aformat=channel_layouts=stereo") }
      if audioDelaySamples > 0 { filters.append("adelay=\(audioDelaySamples)S:all=1") }
      if !filters.isEmpty { args += ["-af", filters.joined(separator: ",")] }
      args += ["-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-shortest"]
    }
    args += [
      "-c:v", "libx264", "-preset", "fast", "-crf", "18",
      "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmpURL.path,
    ]
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: resolveFFmpeg())
    proc.arguments = args
    let inPipe = Pipe()
    proc.standardInput = inPipe
    try proc.run()
    // Write in chunks to avoid pipe stalls
    let chunkSize = 4 * 1024 * 1024
    var offset = 0
    while offset < rgbData.count {
      let end = min(offset + chunkSize, rgbData.count)
      inPipe.fileHandleForWriting.write(rgbData.subdata(in: offset..<end))
      offset = end
    }
    try? inPipe.fileHandleForWriting.close()
    proc.waitUntilExit()
    guard proc.terminationStatus == 0 else {
      throw LocAvatarError.message("ffmpeg MP4 encode failed for \(outputURL.path)")
    }
    if FileManager.default.fileExists(atPath: outputURL.path) {
      try FileManager.default.removeItem(at: outputURL)
    }
    try FileManager.default.moveItem(at: tmpURL, to: outputURL)
  }

  /// Parse simple prompt or JSON timeline file into `[(start, end, text)]`.
  public static func parsePromptTimeline(
    prompt: String?,
    promptFile: URL?,
    duration: Double
  ) throws -> [(Double, Double, String)] {
    if let p = prompt, !p.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
      return [(0.0, duration, p.trimmingCharacters(in: .whitespacesAndNewlines))]
    }
    if let file = promptFile {
      let raw = try String(contentsOf: file, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)
      if raw.hasPrefix("{") || raw.hasPrefix("[") {
        let obj = try JSONSerialization.jsonObject(with: Data(raw.utf8))
        var entries: [[String: Any]] = []
        if let arr = obj as? [[String: Any]] {
          entries = arr
        } else if let dict = obj as? [String: Any] {
          if let segs = dict["segments"] as? [[String: Any]] {
            entries = segs
          } else if let tl = dict["timeline"] as? [[String: Any]] {
            entries = tl
          } else if let p = dict["prompt"] as? String {
            return [(0.0, duration, p)]
          }
        }
        var out: [(Double, Double, String)] = []
        for e in entries {
          let txt = (e["prompt"] as? String) ?? (e["text"] as? String) ?? ""
          if txt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { continue }
          let ts = (e["start"] as? NSNumber)?.doubleValue ?? (e["start_time"] as? NSNumber)?.doubleValue ?? 0.0
          let te = (e["end"] as? NSNumber)?.doubleValue ?? (e["end_time"] as? NSNumber)?.doubleValue ?? duration
          out.append((ts, te, txt.trimmingCharacters(in: .whitespacesAndNewlines)))
        }
        if !out.isEmpty { return out }
      }
      if !raw.isEmpty {
        return [(0.0, duration, raw)]
      }
    }
    return [(0.0, duration, "Locked tripod portrait. Keep the face centered at a constant size and the background still. Relaxed posture, with very small head movements, natural blinks and subtle breathing.")]
  }
}
