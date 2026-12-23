import Foundation
import LocAvatarCore
import LocAvatarVideoVAE
import MLX

private func readVideoOrRefViaFFmpeg(url: URL, width: Int, height: Int, maxFrames: Int, padMode: Bool) throws -> (Data, Int) {
  let vf = padMode
    ? "scale=\(width):\(height):force_original_aspect_ratio=decrease,pad=\(width):\(height):(ow-iw)/2:(oh-ih)/2:black"
    : "scale=\(width):\(height):force_original_aspect_ratio=increase,crop=\(width):\(height)"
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
    throw LocAvatarError.message("ffmpeg failed reading \(url.path)")
  }
  let frameBytes = width * height * 3
  let n = data.count / frameBytes
  guard n > 0 else { throw LocAvatarError.message("ffmpeg returned 0 frames for \(url.path)") }
  return (data.prefix(n * frameBytes), n)
}

private func resolveWearActDiT(_ requested: URL) -> URL {
  if FileManager.default.fileExists(atPath: requested.path) && requested.lastPathComponent.lowercased().contains("mlx") {
    return requested
  }
  let dir = requested.deletingLastPathComponent()
  for name in ["wearact-480p-mlx-int4-g64.safetensors", "wearact-480p-mlx-int8-g64.safetensors"] {
    let cand = dir.appendingPathComponent(name)
    if FileManager.default.fileExists(atPath: cand.path) { return cand }
  }
  return requested
}

private func resolveWearActCond(_ requested: URL?, ditURL: URL) throws -> URL {
  if let r = requested, FileManager.default.fileExists(atPath: r.path) { return r }
  let dir = ditURL.deletingLastPathComponent()
  for cand in [
    dir.appendingPathComponent("default_cond.safetensors"),
    dir.appendingPathComponent("cond.safetensors"),
  ] {
    if FileManager.default.fileExists(atPath: cand.path) { return cand }
  }
  throw LocAvatarError.message("Missing WearAct condition file (--cond or default_cond.safetensors)")
}

public func runWearActCLI(args: [String]) throws {
  var ditPath: String?
  var vaeEncPath: String?
  var vaeDecPath: String?
  var condPath: String?
  var inputVideoPath: String?
  var refImagePath: String?
  var outMP4Path: String?
  var width = 480
  var height = 832
  var maxFrames = 125
  var fps: Double = 22.0
  var seed: UInt64 = 42
  var quantBits = 4

  var i = 0
  while i < args.count {
    let a = args[i]
    func nextVal() -> String? {
      if i + 1 < args.count { i += 1; return args[i] }
      return nil
    }
    switch a {
    case "--dit": ditPath = nextVal()
    case "--vae-enc": vaeEncPath = nextVal()
    case "--vae-dec": vaeDecPath = nextVal()
    case "--cond": condPath = nextVal()
    case "--input-video": inputVideoPath = nextVal()
    case "--ref-image": refImagePath = nextVal()
    case "--out-mp4": outMP4Path = nextVal()
    case "--width": width = Int(nextVal() ?? "") ?? width
    case "--height": height = Int(nextVal() ?? "") ?? height
    case "--max-frames": maxFrames = Int(nextVal() ?? "") ?? maxFrames
    case "--fps": fps = Double(nextVal() ?? "") ?? fps
    case "--seed": seed = UInt64(nextVal() ?? "") ?? seed
    case "--quant-bits": quantBits = Int(nextVal() ?? "") ?? quantBits
    case "--warmup": _ = nextVal()
    default: break
    }
    i += 1
  }

  guard let ditP = ditPath, let encP = vaeEncPath, let decP = vaeDecPath,
        let vidP = inputVideoPath, let refP = refImagePath else {
    throw LocAvatarError.message("Usage: wearact_native --dit <ckpt> --vae-enc <enc> --vae-dec <dec> --input-video <mp4> --ref-image <png> [--cond <safetensors>] [--out-mp4 <mp4>]")
  }

  let latH = height / 16
  let latW = width / 16
  let block = 2

  let ditURL = resolveWearActDiT(URL(fileURLWithPath: ditP))
  let condURL = try resolveWearActCond(condPath.map { URL(fileURLWithPath: $0) }, ditURL: ditURL)

  let tLoad0 = CFAbsoluteTimeGetCurrent()
  let dit = try WearActDiTMLX(ckptURL: ditURL, quantFP8Bits: quantBits)
  let vae = try Wan22StreamingVAEMLX(encoderURL: URL(fileURLWithPath: encP), decoderURL: URL(fileURLWithPath: decP))

  let condStore = try CheckpointStore(url: condURL)
  let promptEmbeds = try condStore.getMLX("prompt_embeds", dtype: .bfloat16)

  var (vidData, origCount) = try readVideoOrRefViaFFmpeg(
    url: URL(fileURLWithPath: vidP), width: width, height: height, maxFrames: maxFrames, padMode: false
  )
  let (refData, _) = try readVideoOrRefViaFFmpeg(
    url: URL(fileURLWithPath: refP), width: width, height: height, maxFrames: 1, padMode: true
  )

  let frameBytes = width * height * 3
  let padNeeded = origCount <= 5 ? (5 - origCount) : ((8 - ((origCount - 5) % 8)) % 8)
  if padNeeded > 0 {
    let lastFrame = vidData.subdata(in: ((origCount - 1) * frameBytes)..<(origCount * frameBytes))
    for _ in 0..<padNeeded { vidData.append(lastFrame) }
  }
  let totalPix = origCount + padNeeded
  let totalChunks = 1 + (totalPix - 5) / 8

  dit.prepare(latH: latH, latW: latW, numRefFrames: 1)
  dit.setPromptEmbeds(promptEmbeds)
  let loadS = CFAbsoluteTimeGetCurrent() - tLoad0
  let memGiB = Double(Memory.activeMemory) / Double(1 << 30)
  print(String(
    format: "[LOAD] %.2fs | active_mem=%.2f GiB | dit=%@ | video=%dx%d (%d frames -> %d chunks)",
    loadS, memGiB, ditURL.lastPathComponent, width, height, origCount, totalChunks
  ))
  fflush(stdout)

  var rng = SeededRNG(seed: seed)
  let stepsFirst = dit.schedule(firstChunk: true)
  let stepsSteady = dit.schedule(firstChunk: false)

  vae.clearAllCaches()
  dit.resetKVCache()
  let refLat = vae.encodeU8ToLatent(refData, frames: 1, height: height, width: width, firstChunk: true, useCache: false)
  dit.commitReference(refLat)
  vae.clearAllCaches()

  var outData = Data()
  outData.reserveCapacity(origCount * frameBytes)
  var chunkStats: [(Int, Int, Double, Double, Double, Double)] = []

  let t0All = CFAbsoluteTimeGetCurrent()
  var cursor = 0
  for ci in 0..<totalChunks {
    let isFirst = (ci == 0)
    let nPix = isFirst ? 5 : 8
    let validN = min(nPix, max(0, origCount - cursor))

    let tc0 = CFAbsoluteTimeGetCurrent()
    let sliceData = vidData.subdata(in: (cursor * frameBytes)..<((cursor + nPix) * frameBytes))
    let srcLat = vae.encodeU8ToLatent(sliceData, frames: nPix, height: height, width: width, firstChunk: isFirst, useCache: true)
    let tc1 = CFAbsoluteTimeGetCurrent()

    let steps = isFirst ? stepsFirst : stepsSteady
    let sf = 1 + ci * block
    var x = rng.normalArray(shape: [block, 48, latH, latW], dtype: .bfloat16)
    var clean = x
    for (si, ts) in steps.enumerated() {
      clean = dit.denoiseStep(noisyXFCHW: x, srcYFCHW: srcLat, timestep: ts, stepIdx: si)
      if si + 1 < steps.count {
        let nxtSigma = dit.sigmaForTimestep(steps[si + 1])
        let eps = rng.normalArray(shape: [block, 48, latH, latW], dtype: .float32)
        x = ((1.0 - nxtSigma) * clean.asType(.float32) + nxtSigma * eps).asType(.bfloat16)
      }
    }
    dit.commitChunk(clean, startFrame: sf)
    let tc2 = CFAbsoluteTimeGetCurrent()

    let (decData, decCount) = vae.decodeLatentToU8(clean)
    let keep = min(validN, decCount)
    if keep > 0 {
      outData.append(decData.prefix(keep * frameBytes))
    }
    let tc3 = CFAbsoluteTimeGetCurrent()

    let encMs = (tc1 - tc0) * 1000.0
    let ditMs = (tc2 - tc1) * 1000.0
    let decMs = (tc3 - tc2) * 1000.0
    let wallMs = (tc3 - tc0) * 1000.0
    chunkStats.append((ci, validN, encMs, ditMs, decMs, wallMs))
    if ci < 4 || ci + 2 >= totalChunks {
      print(String(
        format: "  chunk %02d (%df): enc=%.1fms dit=%.1fms dec=%.1fms wall=%.1fms (%.2f fps)",
        ci, validN, encMs, ditMs, decMs, wallMs, Double(validN) * 1000.0 / max(wallMs, 1e-6)
      ))
      fflush(stdout)
    }
    cursor += nPix
    Memory.clearCache()
  }

  let totalS = CFAbsoluteTimeGetCurrent() - t0All
  if let mp4 = outMP4Path {
    try MediaIO.writeMP4FromRGB24(
      rgbData: outData.prefix(origCount * frameBytes),
      width: width, height: height, fps: fps, outputURL: URL(fileURLWithPath: mp4)
    )
  }

  let steadySlice = chunkStats.count > 1 ? Array(chunkStats.dropFirst()) : chunkStats
  let steadyFrames = steadySlice.reduce(0) { $0 + $1.1 }
  let steadyMs = steadySlice.reduce(0.0) { $0 + $1.5 }
  let steadyFps = Double(steadyFrames) * 1000.0 / max(steadyMs, 1e-6)
  let e2eFps = Double(origCount) / max(totalS, 1e-6)
  let peakGiB = Double(Memory.peakMemory) / Double(1 << 30)

  let summary: [String: Any] = [
    "gpu": gpuDeviceName(),
    "engine": "pure_swift_mlx_apple_silicon",
    "async_overlap": false,
    "cuda_graph": false,
    "frames": origCount,
    "width": width,
    "height": height,
    "total_s": (totalS * 1000).rounded() / 1000,
    "e2e_fps": (e2eFps * 100).rounded() / 100,
    "steady_fps": (steadyFps * 100).rounded() / 100,
    "mean_steady_ms": ((steadyMs / Double(max(1, steadySlice.count))) * 10).rounded() / 10,
    "vram_used_gib": (peakGiB * 100).rounded() / 100,
  ]
  let jsonData = try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
  print("\n=== NATIVE C++/CUDA SUMMARY ===")
  print(String(data: jsonData, encoding: .utf8) ?? "{}")
  fflush(stdout)
}

/// Pure-Swift FP8 E4M3 -> MLX affine Q4/Q8 (`g64`) converter for WearAct-480p.
public func runWearActConvertCLI(args: [String]) throws {
  var srcPath: String?
  var outPath: String?
  var bits = 4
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
    throw LocAvatarError.message("Usage: wearact_convert_mlx --src <fp8.safetensors> --out <mlx.safetensors> [--bits 4|8] [--group-size 64]")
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
        if qCount % 30 == 0 {
          Memory.clearCache()
          logStderr("[wearact-swift-convert] quantized \(qCount)/\(fp8Prefixes.count) layers...")
        }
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
    "format": "locavatar_wearact_mlx",
    "quant_bits": "\(bits)",
    "quant_group_size": "\(groupSize)",
    "source": URL(fileURLWithPath: sP).lastPathComponent,
  ], to: outURL)
  let dt = CFAbsoluteTimeGetCurrent() - t0
  let sz = (try? FileManager.default.attributesOfItem(atPath: outURL.path)[.size] as? UInt64) ?? 0
  print(String(format: "[wearact-swift-convert] Wrote %@ (%.2f GiB, Q%d g%d) in %.1fs", oP, Double(sz) / Double(1 << 30), bits, groupSize, dt))
}
