import CoreGraphics
import Foundation
import LocAvatarCore
import LocAvatarVideoVAE
import MLX

private func decodeLoxiVideoViaFFmpeg(url: URL, width: Int, height: Int, maxFrames: Int) throws -> (Data, Int) {
  let vf = "scale=\(width):\(height):force_original_aspect_ratio=increase:flags=bicubic,crop=\(width):\(height)"
  var args = ["-nostdin", "-v", "error", "-i", url.path, "-vf", vf]
  if maxFrames > 0 { args += ["-frames:v", "\(maxFrames)"] }
  args += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
  let proc = Process()
  proc.executableURL = URL(fileURLWithPath: MediaIO.resolveFFmpeg())
  proc.arguments = args
  proc.standardInput = FileHandle.nullDevice
  let outPipe = Pipe()
  proc.standardOutput = outPipe
  try proc.run()
  let data = outPipe.fileHandleForReading.readDataToEndOfFile()
  proc.waitUntilExit()
  guard proc.terminationStatus == 0 else {
    throw LocAvatarError.message("ffmpeg failed decoding \(url.path)")
  }
  let fb = width * height * 3
  let n = data.count / fb
  guard n > 0 else { throw LocAvatarError.message("ffmpeg returned 0 frames from \(url.path)") }
  return (data.prefix(n * fb), n)
}

/// Pure-Swift CoreGraphics high-quality resize + MLX GPU FidelityFX Contrast Adaptive Sharpening (CAS).
private func applyResizeAndCAS(_ rgbData: Data, frames: Int, inW: Int, inH: Int, outW: Int, outH: Int, cas: Float) -> Data {
  var working = rgbData
  if inW != outW || inH != outH {
    let inFB = inW * inH * 3
    let outFB = outW * outH * 3
    var resized = Data(capacity: frames * outFB)
    let cs = CGColorSpaceCreateDeviceRGB()
    var inRGBA = [UInt8](repeating: 255, count: inW * inH * 4)
    var outRGBA = [UInt8](repeating: 255, count: outW * outH * 4)
    var outRGB = [UInt8](repeating: 0, count: outFB)
    for fi in 0..<frames {
      let srcSlice = working.subdata(in: (fi * inFB)..<((fi + 1) * inFB))
      srcSlice.withUnsafeBytes { raw in
        let p = raw.bindMemory(to: UInt8.self)
        for px in 0..<(inW * inH) {
          inRGBA[px * 4 + 0] = p[px * 3 + 0]
          inRGBA[px * 4 + 1] = p[px * 3 + 1]
          inRGBA[px * 4 + 2] = p[px * 3 + 2]
          inRGBA[px * 4 + 3] = 255
        }
      }
      if let prov = CGDataProvider(data: Data(inRGBA) as CFData),
         let cgIn = CGImage(
           width: inW, height: inH, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: inW * 4,
           space: cs, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
           provider: prov, decode: nil, shouldInterpolate: true, intent: .defaultIntent
         ),
         let ctx = CGContext(
           data: &outRGBA, width: outW, height: outH, bitsPerComponent: 8, bytesPerRow: outW * 4,
           space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
         ) {
        ctx.interpolationQuality = .high
        ctx.draw(cgIn, in: CGRect(x: 0, y: 0, width: outW, height: outH))
        for px in 0..<(outW * outH) {
          outRGB[px * 3 + 0] = outRGBA[px * 4 + 0]
          outRGB[px * 3 + 1] = outRGBA[px * 4 + 1]
          outRGB[px * 3 + 2] = outRGBA[px * 4 + 2]
        }
        resized.append(contentsOf: outRGB)
      }
    }
    working = resized
  }

  if cas <= 1e-4 { return working }

  let img = MLXArray(working, [frames, outH, outW, 3], dtype: .uint8).asType(.float32) * (1.0 / 255.0)
  let p = padded(img, widths: [.init(0), .init(1), .init(1), .init(0)], mode: .edge)
  let h = outH, w = outW
  let c = p[0..., 1..<(h + 1), 1..<(w + 1), 0...]
  let nPx = p[0..., 0..<h, 1..<(w + 1), 0...]
  let sPx = p[0..., 2..<(h + 2), 1..<(w + 1), 0...]
  let wPx = p[0..., 1..<(h + 1), 0..<w, 0...]
  let ePx = p[0..., 1..<(h + 1), 2..<(w + 2), 0...]

  let mn = minimum(minimum(minimum(nPx, sPx), minimum(wPx, ePx)), c)
  let mxV = maximum(maximum(maximum(nPx, sPx), maximum(wPx, ePx)), c)
  let amp = sqrt(clip(minimum(mn, 1.0 - mxV) / maximum(mxV, MLXArray(Float(1e-5))), min: 0.0, max: 1.0))
  let peak: Float = -1.0 / (8.0 - 3.0 * min(max(cas, 0.0), 1.0))
  let weight = amp * peak
  let out = (c + weight * (nPx + sPx + wPx + ePx)) / (1.0 + 4.0 * weight)
  let outU8 = clip(round(out * 255.0), min: 0.0, max: 255.0).asType(.uint8)
  eval(outU8)
  return Data(outU8.asArray(UInt8.self))
}

private func resolveLoxiStage(_ requested: URL, stage: String) -> URL {
  if FileManager.default.fileExists(atPath: requested.path) && requested.lastPathComponent.lowercased().contains("mlx") {
    return requested
  }
  let dir = requested.deletingLastPathComponent()
  for name in ["loxi_\(stage)_mlx_int8_g64.safetensors", "loxi_\(stage)_mlx_int4_g64.safetensors"] {
    let cand = dir.appendingPathComponent(name)
    if FileManager.default.fileExists(atPath: cand.path) { return cand }
  }
  return requested
}

public func runLoxiCLI(args: [String]) throws {
  var highPath: String?
  var lowPath: String?
  var vaePath: String?
  var vaeEncPath: String?
  var vaeDecPath: String?
  var inputVideoPath: String?
  var refImagePath: String?
  var outMP4Path: String?
  var width = 480
  var height = 832
  var outWidth = 0
  var outHeight = 0
  var cas: Float = -1.0
  var maxFrames = 125
  var fps: Double = 24.0
  var seed: UInt64 = 43
  var quantBits = 8

  var i = 0
  while i < args.count {
    let a = args[i]
    func nextVal() -> String? { if i + 1 < args.count { i += 1; return args[i] }; return nil }
    switch a {
    case "--high": highPath = nextVal()
    case "--low": lowPath = nextVal()
    case "--vae": vaePath = nextVal()
    case "--vae-enc": vaeEncPath = nextVal()
    case "--vae-dec": vaeDecPath = nextVal()
    case "--input-video": inputVideoPath = nextVal()
    case "--ref-image": refImagePath = nextVal()
    case "--out-mp4": outMP4Path = nextVal()
    case "--width": width = Int(nextVal() ?? "") ?? width
    case "--height": height = Int(nextVal() ?? "") ?? height
    case "--out-width": outWidth = Int(nextVal() ?? "") ?? outWidth
    case "--out-height": outHeight = Int(nextVal() ?? "") ?? outHeight
    case "--cas": cas = Float(nextVal() ?? "") ?? cas
    case "--max-frames": maxFrames = Int(nextVal() ?? "") ?? maxFrames
    case "--fps": fps = Double(nextVal() ?? "") ?? fps
    case "--seed": seed = UInt64(nextVal() ?? "") ?? seed
    case "--quant-bits": quantBits = Int(nextVal() ?? "") ?? quantBits
    case "--warmup", "--active-segments": _ = nextVal()
    default: break
    }
    i += 1
  }

  let encP = vaeEncPath ?? vaePath
  let decP = vaeDecPath ?? vaePath
  guard let hiP = highPath, let loP = lowPath, let eP = encP, let dP = decP,
        let vidP = inputVideoPath, let refP = refImagePath else {
    throw LocAvatarError.message("Usage: loxi_native --high <ckpt> --low <ckpt> --vae-enc <enc> --vae-dec <dec> --input-video <mp4> --ref-image <png> [--out-mp4 <mp4>]")
  }

  let outW = outWidth > 0 ? outWidth : width
  let outH = outHeight > 0 ? outHeight : height
  if cas < 0.0 { cas = (outW != width || outH != height) ? 0.38 : 0.0 }
  let needPost = (outW != width) || (outH != height) || (cas > 1e-4)

  let latH = height / 8
  let latW = width / 8
  let highURL = resolveLoxiStage(URL(fileURLWithPath: hiP), stage: "high")
  let lowURL = resolveLoxiStage(URL(fileURLWithPath: loP), stage: "low")

  let tLoad0 = CFAbsoluteTimeGetCurrent()
  let dit = try LoxiDiTMLX(highURL: highURL, lowURL: lowURL, quantFP8Bits: quantBits)
  dit.prepare(latH: latH, latW: latW)
  let vae = try Wan21StreamingVAEMLX(encURL: URL(fileURLWithPath: eP), decURL: URL(fileURLWithPath: dP))

  var (vidData, origCount) = try decodeLoxiVideoViaFFmpeg(
    url: URL(fileURLWithPath: vidP), width: width, height: height, maxFrames: maxFrames
  )
  let refData = try MediaIO.decodeRefPadWhiteRGB24(url: URL(fileURLWithPath: refP), width: width, height: height)

  let totalLat = 1 + (origCount - 1) / 4
  let totalChunks = max(1, totalLat - 1)
  let outPixTotal = 5 + (totalChunks - 1) * 4
  let inFB = width * height * 3
  let outFB = outW * outH * 3

  if origCount < outPixTotal {
    let lastF = vidData.subdata(in: ((origCount - 1) * inFB)..<(origCount * inFB))
    for _ in 0..<(outPixTotal - origCount) { vidData.append(lastF) }
  }

  let loadS = CFAbsoluteTimeGetCurrent() - tLoad0
  let memGiB = Double(Memory.activeMemory) / Double(1 << 30)
  print(String(
    format: "[LOAD] %.2fs | active_mem=%.2f GiB | high=%@ | video=%dx%d->%dx%d (cas=%.2f) (%d frames -> %d chunks) | vae_dim=(%d,%d)",
    loadS, memGiB, highURL.lastPathComponent, width, height, outW, outH, cas, origCount, totalChunks, vae.encDim, vae.decDim
  ))
  fflush(stdout)

  var rng = SeededRNG(seed: seed)
  vae.clearAllCaches()
  dit.resetKVCache()
  let refLat = vae.encodeU8ToLatent(refData, frames: 1, height: height, width: width)
  vae.clearAllCaches()

  var outData = Data()
  outData.reserveCapacity(outPixTotal * outFB)
  var chunkStats: [(Int, Int, Double, Double, Double, Double)] = []
  var cursor = 0

  let t0All = CFAbsoluteTimeGetCurrent()
  for cid in 0..<totalChunks {
    let f = cid == 0 ? 2 : 1
    let tc0 = CFAbsoluteTimeGetCurrent()
    let condLat: MLXArray
    if cid == 0 {
      let c0 = vae.encodeU8ToLatent(vidData.subdata(in: 0..<inFB), frames: 1, height: height, width: width)
      let c1 = vae.encodeU8ToLatent(vidData.subdata(in: inFB..<(5 * inFB)), frames: 4, height: height, width: width)
      condLat = concatenated([c0, c1], axis: 1)
    } else {
      let pixStart = 1 + 4 * cid
      condLat = vae.encodeU8ToLatent(
        vidData.subdata(in: (pixStart * inFB)..<((pixStart + 4) * inFB)),
        frames: 4, height: height, width: width
      )
    }
    let tc1 = CFAbsoluteTimeGetCurrent()

    let n0 = rng.normalArray(shape: [16, f, latH, latW], dtype: .bfloat16)
    let eps4 = (0..<4).map { _ in rng.normalArray(shape: [16, f, latH, latW], dtype: .bfloat16) }
    let cleanLat = dit.runChunk(cid: cid, refLat: refLat, condLat: condLat, noise0: n0, epsSteps: eps4)
    let tc2 = CFAbsoluteTimeGetCurrent()

    var (decData, gotF) = vae.decodeLatentToU8(cleanLat)
    if needPost {
      decData = applyResizeAndCAS(decData, frames: gotF, inW: width, inH: height, outW: outW, outH: outH, cas: cas)
    }
    let ncopy = min(gotF, max(0, outPixTotal - cursor))
    if ncopy > 0 {
      outData.append(decData.prefix(ncopy * outFB))
    }
    let tc3 = CFAbsoluteTimeGetCurrent()

    let encMs = (tc1 - tc0) * 1000.0
    let ditMs = (tc2 - tc1) * 1000.0
    let decMs = (tc3 - tc2) * 1000.0
    let wallMs = (tc3 - tc0) * 1000.0
    chunkStats.append((cid, gotF, encMs, ditMs, decMs, wallMs))
    if cid < 6 || cid + 2 >= totalChunks {
      print(String(
        format: "  chunk %02d (%df): enc=%.1fms dit=%.1fms dec=%.1fms wall=%.1fms (%.2f fps)",
        cid, gotF, encMs, ditMs, decMs, wallMs, Double(gotF) * 1000.0 / max(wallMs, 1e-6)
      ))
      fflush(stdout)
    }
    cursor += gotF
    Memory.clearCache()
  }

  let totalS = CFAbsoluteTimeGetCurrent() - t0All
  if let mp4 = outMP4Path {
    try MediaIO.writeMP4FromRGB24(
      rgbData: outData.prefix(outPixTotal * outFB),
      width: outW, height: outH, fps: fps, outputURL: URL(fileURLWithPath: mp4)
    )
  }

  let steadyItems = chunkStats.filter { $0.0 >= 2 }
  let steady = steadyItems.isEmpty ? chunkStats : steadyItems
  let steadyFrames = steady.reduce(0) { $0 + $1.1 }
  let steadyMs = steady.reduce(0.0) { $0 + $1.5 }
  let steadyFps = Double(steadyFrames) * 1000.0 / max(steadyMs, 1e-6)
  let e2eFps = Double(outPixTotal) / max(totalS, 1e-6)
  let peakGiB = Double(Memory.peakMemory) / Double(1 << 30)

  let summary: [String: Any] = [
    "gpu": gpuDeviceName(),
    "engine": "pure_swift_mlx_apple_silicon",
    "vae_dim": [vae.encDim, vae.decDim],
    "width": outW,
    "height": outH,
    "infer_width": width,
    "infer_height": height,
    "cas": (Double(cas) * 100).rounded() / 100,
    "cuda_graph": false,
    "async_overlap": false,
    "frames": outPixTotal,
    "total_s": (totalS * 1000).rounded() / 1000,
    "e2e_fps": (e2eFps * 100).rounded() / 100,
    "steady_fps": (steadyFps * 100).rounded() / 100,
    "mean_steady_ms": ((steadyMs / Double(max(1, steady.count))) * 10).rounded() / 10,
    "vram_used_gib": (peakGiB * 100).rounded() / 100,
  ]
  let jsonData = try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
  print("\n=== LOXI-EDIT NATIVE C++/CUDA SUMMARY ===")
  print(String(data: jsonData, encoding: .utf8) ?? "{}")
  fflush(stdout)
}

/// Pure-Swift FP8 E4M3 -> MLX affine Q8/Q4 (`g64`) converter for Loxi-Edit.
public func runLoxiConvertCLI(args: [String]) throws {
  var srcPath: String?
  var outPath: String?
  var bits = 8
  var groupSize = 64
  var i = 0
  while i < args.count {
    let a = args[i]
    func nextVal() -> String? { if i + 1 < args.count { i += 1; return args[i] }; return nil }
    switch a {
    case "--src": srcPath = nextVal()
    case "--out": outPath = nextVal()
    case "--bits": bits = Int(nextVal() ?? "") ?? bits
    case "--group-size": groupSize = Int(nextVal() ?? "") ?? groupSize
    default: break
    }
    i += 1
  }
  guard let sP = srcPath, let oP = outPath else {
    throw LocAvatarError.message("Usage: loxi_convert_mlx --src <fp8.safetensors> --out <mlx.safetensors> [--bits 8|4] [--group-size 64]")
  }
  let t0 = CFAbsoluteTimeGetCurrent()
  let store = try CheckpointStore(url: URL(fileURLWithPath: sP))
  var fp8Prefixes = Set<String>()
  for k in store.keys where k.hasSuffix(".weight_scale") {
    fp8Prefixes.insert(String(k.dropLast(".weight_scale".count)))
  }
  var outArrays: [String: MLXArray] = [:]
  var qCount = 0
  for k in store.keys.sorted() {
    if k.hasSuffix(".weight_scale") { continue }
    if k.hasSuffix(".weight") {
      let pfx = String(k.dropLast(".weight".count))
      if fp8Prefixes.contains(pfx) {
        let (raw, shape) = try store.getUInt8Array(k)
        let (scArr, _) = try store.getFloat32Array("\(pfx).weight_scale")
        let w = dequantizeFP8E4M3ToMLX(rawBytes: raw, shape: shape, weightScale: scArr.first ?? 1.0, dtype: .bfloat16)
        if shape.count == 2 && shape[1] % groupSize == 0 {
          let (qw, qs, qb) = quantized(w, groupSize: groupSize, bits: bits)
          let qsB = qs.asType(.bfloat16)
          let qbB = qb!.asType(.bfloat16)
          eval(qw, qsB, qbB)
          outArrays["\(pfx).weight"] = qw
          outArrays["\(pfx).scales"] = qsB
          outArrays["\(pfx).biases"] = qbB
        } else {
          eval(w)
          outArrays[k] = w
        }
        qCount += 1
        if qCount % 30 == 0 { Memory.clearCache() }
        continue
      }
    }
    let sp = try store.spec(k)
    let targetDT: DType? = (sp.dtypeStr == "BF16" || sp.dtypeStr == "F32" || sp.dtypeStr == "F16") ? .bfloat16 : nil
    let arr = try store.getMLX(k, dtype: targetDT)
    eval(arr)
    outArrays[k] = arr
  }
  let outURL = URL(fileURLWithPath: oP)
  try saveSafetensors(arrays: outArrays, metadata: [
    "format": "locavatar_loxi_mlx",
    "quant_bits": "\(bits)",
    "quant_group_size": "\(groupSize)",
    "source": URL(fileURLWithPath: sP).lastPathComponent,
  ], to: outURL)
  let dt = CFAbsoluteTimeGetCurrent() - t0
  let sz = (try? FileManager.default.attributesOfItem(atPath: outURL.path)[.size] as? UInt64) ?? 0
  print(String(format: "[loxi-swift-convert] Wrote %@ (%.2f GiB, Q%d g%d) in %.1fs", oP, Double(sz) / Double(1 << 30), bits, groupSize, dt))
}
