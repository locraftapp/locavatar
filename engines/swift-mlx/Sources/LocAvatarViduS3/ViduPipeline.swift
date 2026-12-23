import Foundation
import LocAvatarCore
import LocAvatarVideoVAE
import MLX

public struct ViduS3Paths {
  public let backbone: URL
  public let refiner: URL
  public let t5gemma: URL
  public let wan22Encoder: URL
  public let lightvae: URL
  public let dac: URL
  public let wav2vec: URL
  public let nanovsr: URL?
}

public func resolveViduS3Paths(
  modelRoot: URL?,
  externalRoot: URL?,
  backboneOverride: URL?,
  refinerOverride: URL?,
  nanovsrOverride: URL?,
  preferQ4: Bool
) throws -> ViduS3Paths {
  let defaultLocal = URL(fileURLWithPath: "/Users/amadeuzou/Workspace/locraft/models/Vidu-S3")
  let defaultExternal = URL(fileURLWithPath: "/Volumes/BANQ/Workspace/locraft/model-release-20261120/Vidu-S3")
  let defaultExternal2 = URL(fileURLWithPath: "/Volumes/BANQ/Workspace/locraft/models/Vidu-S3")
  let roots = [modelRoot, externalRoot, defaultLocal, defaultExternal, defaultExternal2].compactMap { $0 }

  func find(_ rels: [String]) -> URL? {
    for r in roots {
      for rel in rels {
        let p = r.appendingPathComponent(rel)
        if FileManager.default.fileExists(atPath: p.path) {
          return p.standardizedFileURL
        }
      }
    }
    return nil
  }

  let bbRels = preferQ4 ? [
    "avatar-mini/backbone/mlx_int4_g64_folded",
    "avatar-mini/backbone/mlx_int8_g64_folded",
    "avatar-mini/backbone/mlx_int8_g64",
    "diffusion_models/vidu_s3_avatar_mini_backbone_mlx_int4",
    "diffusion_models/vidu_s3_avatar_mini_backbone_mlx_int8",
  ] : [
    "avatar-mini/backbone/mlx_int8_g64_folded",
    "avatar-mini/backbone/mlx_int8_g64",
    "avatar-mini/backbone/mlx_int4_g64_folded",
    "diffusion_models/vidu_s3_avatar_mini_backbone_mlx_int8",
    "diffusion_models/vidu_s3_avatar_mini_backbone_mlx_int4",
  ]

  let rfRels = preferQ4 ? [
    "refiner/avatar/mlx_int4_g64_folded",
    "refiner/avatar/mlx_int8_g64_folded",
    "refiner/avatar/quantized",
    "diffusion_models/vidu_s3_avatar_refiner_mlx_int4",
    "diffusion_models/vidu_s3_avatar_refiner_mlx_int8",
  ] : [
    "refiner/avatar/mlx_int8_g64_folded",
    "refiner/avatar/quantized",
    "refiner/avatar/mlx_int4_g64_folded",
    "diffusion_models/vidu_s3_avatar_refiner_mlx_int8",
    "diffusion_models/vidu_s3_avatar_refiner_mlx_int4",
  ]

  let backbone = backboneOverride?.standardizedFileURL ?? find(bbRels)
  let refiner = refinerOverride?.standardizedFileURL ?? find(rfRels)
  let t5gemma = find([
    "local/t5gemma-9b-9b-prefixlm-it-encoder-mlx-int4-g64",
    "text_encoders/t5gemma-9b-9b-prefixlm-it-encoder-mlx-int4-g64",
    "text_encoders/vidu_s3_t5gemma_9b_mlx_int4",
  ])
  let wan22 = find([
    "local/video_vae/vidu_s3_wan22_encoder_bf16.safetensors",
    "vae/vidu_s3_wan22_encoder_bf16.safetensors",
  ])
  let lightvae = find([
    "lightvae",
    "vae/vidu_s3_lightvae_decoder_pruned.safetensors",
  ])
  let dac = find([
    "audio_vae",
    "vae/vidu_s3_avatar_dac_fp32.safetensors",
  ])
  let wav2vec = find([
    "local/wav2vec",
    "audio_encoders/vidu_s3_wav2vec2_base_960h",
  ])
  let nanovsr = nanovsrOverride?.standardizedFileURL ?? find(["upscale_models/nanovsr_644k_x4.safetensors"])

  guard let bb = backbone, let rf = refiner, let t5 = t5gemma,
        let w22 = wan22, let lvae = lightvae, let dacU = dac, let w2v = wav2vec else {
    throw LocAvatarError.message("Missing Vidu-S3 MLX model components (searched \(roots.map { $0.path }))")
  }
  return ViduS3Paths(
    backbone: bb, refiner: rf, t5gemma: t5,
    wan22Encoder: w22, lightvae: lvae, dac: dacU, wav2vec: w2v, nanovsr: nanovsr
  )
}

private func safetensorsSizeGB(at url: URL) -> Double {
  var isDir: ObjCBool = false
  FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir)
  var bytes: Int64 = 0
  if isDir.boolValue {
    if let items = try? FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: [.fileSizeKey]) {
      for item in items where item.pathExtension == "safetensors" {
        if let sz = try? item.resourceValues(forKeys: [.fileSizeKey]).fileSize {
          bytes += Int64(sz)
        }
      }
    }
  } else if let sz = try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize {
    bytes = Int64(sz)
  }
  return Double(bytes) / 1e9
}

private func writeJSONLineStdout(_ dict: [String: Any]) throws {
  let data = try JSONSerialization.data(withJSONObject: dict)
  var line = data
  line.append(0x0A)
  FileHandle.standardOutput.write(line)
}

public func runViduS3Offline(
  paths: ViduS3Paths,
  imageURL: URL,
  audioURL: URL,
  outputMP4: URL,
  prompt: String?,
  promptFile: URL?,
  width: Int,
  height: Int,
  duration: Double,
  seed: UInt64,
  upscale: Int,
  exactDuration: Bool
) throws {
  guard width % 32 == 0, height % 32 == 0 else {
    throw LocAvatarError.message("Avatar size (\(width)x\(height)) must be multiples of 32")
  }
  guard abs(duration * 2.0 - (duration * 2.0).rounded()) < 1e-6, duration >= 0.5 else {
    throw LocAvatarError.message("Duration must be a positive multiple of 0.5 s")
  }

  Memory.peakMemory = 0
  let tTotal0 = CFAbsoluteTimeGetCurrent()
  let bbW = width / 2, bbH = height / 2
  let numBodyChunks = Int((duration * 2.0).rounded())
  let totalChunks = 1 + numBodyChunks

  let allSegments = try MediaIO.parsePromptTimeline(prompt: prompt, promptFile: promptFile, duration: duration)
  let filtered = allSegments.filter { $0.0 < duration }
  let segments = filtered.isEmpty ? [allSegments[0]] : filtered

  // Stage 1: Text Encoding (T5Gemma 9B Q4)
  let t1 = CFAbsoluteTimeGetCurrent()
  var segEmbeddings: [MLXArray] = []
  do {
    let t5 = try T5GemmaEncoderMLX(directory: paths.t5gemma)
    for (_, _, segText) in segments {
      segEmbeddings.append(try t5.encode(prompt: segText))
    }
  }
  Memory.clearCache()
  let textSec = CFAbsoluteTimeGetCurrent() - t1
  logStderr(String(format: "[vidu-s3-swift] stage=text_encode %.2fs (segments=%d, peak=%.2f GiB)", textSec, segEmbeddings.count, Double(Memory.peakMemory) / 1073741824.0))

  // Stage 2: Audio Encoding (DAC + Wav2Vec2)
  let t2 = CFAbsoluteTimeGetCurrent()
  let (audioPCM, _) = try MediaIO.loadAudioPCMF32(url: audioURL, sampleRate: 48000, channels: 2, duration: duration)
  let audioRef: MLXArray
  let speechCond: MLXArray
  do {
    let dac = try DacAudioEncoderMLX(url: paths.dac)
    let w2v = try Wav2Vec2EncoderMLX(directory: paths.wav2vec)
    (audioRef, speechCond) = try buildAvatarAudioFeatures(audioStereo48k: audioPCM, duration: duration, dac: dac, wav2vec: w2v)
  }
  Memory.clearCache()
  let audioSec = CFAbsoluteTimeGetCurrent() - t2
  logStderr(String(format: "[vidu-s3-swift] stage=audio_encode %.2fs shape=%@", audioSec, "\(audioRef.shape)"))

  // Stage 3: Portrait Image Encoding (Wan2.2 Encoder)
  let t3 = CFAbsoluteTimeGetCurrent()
  let sourceLatent: MLXArray
  let hrReference: MLXArray
  do {
    let wanEnc = try Wan22EncoderMLX(weightsURL: paths.wan22Encoder)
    let imgLR = try MediaIO.loadImageRGBF32(url: imageURL, width: bbW, height: bbH, unitRange: false)
    let imgHR = try MediaIO.loadImageRGBF32(url: imageURL, width: width, height: height, unitRange: false)
    sourceLatent = wanEnc.encodeSingleImage(imgLR)
    hrReference = wanEnc.encodeSingleImage(imgHR)
  }
  Memory.clearCache()
  let imgSec = CFAbsoluteTimeGetCurrent() - t3
  logStderr(String(format: "[vidu-s3-swift] stage=image_encode %.2fs lr=%@ hr=%@", imgSec, "\(sourceLatent.shape)", "\(hrReference.shape)"))

  // Stage 4: Backbone Generation
  let t4 = CFAbsoluteTimeGetCurrent()
  var backboneChunks: [MLXArray] = []
  var bbLoadSec = 0.0
  var bbInferSec = 0.0
  do {
    let backbone = try ViduS3BackboneMLX(checkpointURL: paths.backbone)
    bbLoadSec = CFAbsoluteTimeGetCurrent() - t4
    let t4i = CFAbsoluteTimeGetCurrent()
    for idx in 0..<totalChunks {
      let chunkTime = idx == 0 ? 0.0 : Double(idx - 1) * 0.5
      var segIdx = 0
      for (si, (ts, te, _)) in segments.enumerated() {
        if (ts <= chunkTime && chunkTime < te) || (si == segments.count - 1 && chunkTime >= ts) {
          segIdx = si
          break
        }
      }
      let req = BackboneRequestMLX(
        prompt: (idx == 0 || segments.count > 1) ? segEmbeddings[segIdx] : nil,
        audioRef: audioRef,
        speechCond: speechCond,
        resolution: (bbH, bbW),
        duration: duration,
        seed: seed,
        condVideoLatent: idx == 0 ? sourceLatent : nil,
        mode: idx == 0 ? "prefill" : "decode"
      )
      backboneChunks.append(try backbone.infer(req))
    }
    bbInferSec = CFAbsoluteTimeGetCurrent() - t4i
  }
  Memory.clearCache()
  logStderr(String(format: "[vidu-s3-swift] stage=backbone load=%.2fs infer=%.2fs (chunks=%d, peak=%.2f GiB)", bbLoadSec, bbInferSec, totalChunks, Double(Memory.peakMemory) / 1073741824.0))

  // Stage 5: Refiner + LightVAE Decode + NanoVSR
  let t5 = CFAbsoluteTimeGetCurrent()
  var rgbAll = Data()
  var totalDecodedFrames = 0
  var refinerSec = 0.0
  var decodeSec = 0.0
  var reencodeSec = 0.0
  var nanovsrSec = 0.0
  var outW = width
  var outH = height

  do {
    let refiner = try ViduS3RefinerMLX(checkpointURL: paths.refiner)
    let lightvae = try LightVAEDecoderMLX(url: paths.lightvae)
    let wanEnc = try Wan22EncoderMLX(weightsURL: paths.wan22Encoder)
    let vsr: NanoVSRMLX? = (upscale > 1 && paths.nanovsr != nil) ? try NanoVSRMLX(checkpointURL: paths.nanovsr!) : nil
    let rfLoadSec = CFAbsoluteTimeGetCurrent() - t5
    logStderr(String(format: "[vidu-s3-swift] stage=refiner_vae_load %.2fs", rfLoadSec))

    var windows: [MLXArray] = [concatenated([backboneChunks[0], backboneChunks[1]], axis: 2)]
    if backboneChunks.count > 2 {
      windows.append(contentsOf: backboneChunks[2...])
    }
    var reference = hrReference
    var start = 0

    for (wIdx, window) in windows.enumerated() {
      let audioStart = 8 + wIdx * 25
      let tr = CFAbsoluteTimeGetCurrent()
      let refined = try refiner.infer(
        videoLatent: window,
        audioRef: audioRef[0..., 0..., audioStart..<(audioStart + 25)],
        referenceLatent: reference,
        latentStart: start,
        seed: seed
      )
      refinerSec += CFAbsoluteTimeGetCurrent() - tr

      let td = CFAbsoluteTimeGetCurrent()
      var lastFrameF32: MLXArray? = nil
      for pos in 0..<refined.dim(2) {
        let framesF32 = lightvae.decodeStreamingChunk(refined[0..., 0..., pos..<(pos + 1), 0..., 0...])
        let fCount = framesF32.dim(0)
        lastFrameF32 = framesF32[fCount - 1]
        let u8 = clip(round((clip(framesF32, min: Float(-1.0), max: Float(1.0)) + Float(1.0)) * Float(127.5)), min: Float(0.0), max: Float(255.0)).asType(.uint8)
        eval(u8)
        rgbAll.append(contentsOf: u8.asArray(UInt8.self))
        totalDecodedFrames += fCount
      }
      decodeSec += CFAbsoluteTimeGetCurrent() - td

      if wIdx + 1 < windows.count, let lf = lastFrameF32 {
        let te = CFAbsoluteTimeGetCurrent()
        reference = wanEnc.encodeSingleImage(lf)
        reencodeSec += CFAbsoluteTimeGetCurrent() - te
      }
      start += window.dim(2)
    }

    let frameBytes = width * height * 3
    if exactDuration {
      let targetFrames = Int((duration * 24.0).rounded())
      if totalDecodedFrames == targetFrames + 1 {
        rgbAll = rgbAll.subdata(in: frameBytes..<rgbAll.count)
        totalDecodedFrames = targetFrames
      }
    }

    if let v = vsr, upscale > 1 {
      let tsr = CFAbsoluteTimeGetCurrent()
      rgbAll = try v.upscaleRGB24(rgbAll, frames: totalDecodedFrames, height: height, width: width, scale: upscale, windowSize: 15)
      nanovsrSec = CFAbsoluteTimeGetCurrent() - tsr
      outW = width * upscale
      outH = height * upscale
    }
  }
  Memory.clearCache()

  let tmpWav = outputMP4.deletingPathExtension().appendingPathExtension("audio.wav")
  try MediaIO.writeWavF32(url: tmpWav, pcm: audioPCM, sampleRate: 48000)
  let delaySamples = exactDuration ? 0 : 2000
  try MediaIO.writeMP4FromRGB24(
    rgbData: rgbAll, width: outW, height: outH, fps: 24.0,
    outputURL: outputMP4, audioURL: tmpWav, audioDelaySamples: delaySamples
  )
  try? FileManager.default.removeItem(at: tmpWav)

  let wall = CFAbsoluteTimeGetCurrent() - tTotal0
  let videoGen = bbInferSec + refinerSec + decodeSec + reencodeSec + nanovsrSec
  let peakGiB = Double(Memory.peakMemory) / 1073741824.0
  let report: [String: Any] = [
    "engine": "vidu-s3-swift-mlx",
    "base_size": [width, height],
    "output_size": [outW, outH],
    "upscale": upscale,
    "frames": totalDecodedFrames,
    "duration_s": duration,
    "video_gen_s": (videoGen * 1000).rounded() / 1000.0,
    "video_gen_fps": ((Double(totalDecodedFrames) / max(videoGen, 1e-6)) * 100).rounded() / 100.0,
    "total_wall_s": (wall * 1000).rounded() / 1000.0,
    "peak_gib": (peakGiB * 100).rounded() / 100.0,
    "output_mp4": outputMP4.path,
  ]
  if let jd = try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted]),
     let js = String(data: jd, encoding: .utf8) {
    print(js)
  }
}

public func runViduS3LiveWorker(
  paths: ViduS3Paths,
  imageURL: URL,
  prompt: String,
  width: Int,
  height: Int,
  upscale: Int
) throws {
  let useUpscale = (upscale > 1 && paths.nanovsr != nil)
  let outW = useUpscale ? width * upscale : width
  let outH = useUpscale ? height * upscale : height
  let bbW = width / 2, bbH = height / 2

  logStderr("[vidu-s3-swift-worker] Starting Vidu-S3 Swift MLX live worker: base=\(width)x\(height) out=\(outW)x\(outH) upscale=\(upscale)")

  // Pre-encode static portrait + prompt once, then release T5Gemma
  let defaultPromptEmb: MLXArray
  do {
    let t5 = try T5GemmaEncoderMLX(directory: paths.t5gemma)
    defaultPromptEmb = try t5.encode(prompt: prompt)
  }
  Memory.clearCache()

  let dac = try DacAudioEncoderMLX(url: paths.dac)
  let w2v = try Wav2Vec2EncoderMLX(directory: paths.wav2vec)
  let wanEnc = try Wan22EncoderMLX(weightsURL: paths.wan22Encoder)
  let imgLR = try MediaIO.loadImageRGBF32(url: imageURL, width: bbW, height: bbH, unitRange: false)
  let imgHR = try MediaIO.loadImageRGBF32(url: imageURL, width: width, height: height, unitRange: false)
  let sourceLatent = wanEnc.encodeSingleImage(imgLR)
  let hrReference = wanEnc.encodeSingleImage(imgHR)
  let lightvae = try LightVAEDecoderMLX(url: paths.lightvae)
  let vsr: NanoVSRMLX? = useUpscale ? try NanoVSRMLX(checkpointURL: paths.nanovsr!) : nil

  let bbSizeGB = safetensorsSizeGB(at: paths.backbone)
  let rfSizeGB = safetensorsSizeGB(at: paths.refiner)
  let coResident = (bbSizeGB + rfSizeGB) <= 14.5
  let residentBackbone: ViduS3BackboneMLX? = coResident ? try ViduS3BackboneMLX(checkpointURL: paths.backbone) : nil
  let residentRefiner: ViduS3RefinerMLX? = coResident ? try ViduS3RefinerMLX(checkpointURL: paths.refiner) : nil
  logStderr(String(format: "[vidu-s3-swift-worker] Ready (co_resident=%@, bb=%.1fGB, rf=%.1fGB)", coResident ? "true" : "false", bbSizeGB, rfSizeGB))

  try writeJSONLineStdout([
    "event": "ready",
    "width": outW,
    "height": outH,
    "fps": 24,
    "sample_rate": 48000,
    "channels": 2,
  ])

  while let rawLine = readLine(strippingNewline: true) {
    let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
    if line.isEmpty { continue }
    guard let req = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else {
      continue
    }
    let cmd = (req["cmd"] as? String) ?? (req["command"] as? String) ?? "generate"
    if ["quit", "exit", "shutdown"].contains(cmd) { break }
    if req["cancel"] != nil { continue }

    let reqID: Any = req["id"] ?? ""
    let audioPathStr = req["audio"] as? String
    let quiet = ((req["quiet"] as? Bool) ?? false) || (audioPathStr == nil) || (audioPathStr?.isEmpty == true)
    var duration = (req["duration"] as? NSNumber)?.doubleValue ?? 0.0
    let seedRaw = (req["seed"] as? NSNumber)?.int64Value ?? 42
    let seed = UInt64(bitPattern: seedRaw)

    let t0 = CFAbsoluteTimeGetCurrent()
    let pcm: [[Float]]
    if quiet {
      duration = max(0.5, (((duration > 0 ? duration : 1.0) * 2.0).rounded()) / 2.0)
      let nSamp = Int((duration * 48000.0).rounded())
      pcm = [[Float](repeating: 0, count: nSamp), [Float](repeating: 0, count: nSamp)]
    } else {
      let aURL = URL(fileURLWithPath: audioPathStr!)
      let (loaded, nSamp) = try MediaIO.loadAudioPCMF32(url: aURL, sampleRate: 48000, channels: 2, duration: duration > 0 ? duration : nil)
      pcm = loaded
      if duration <= 0 {
        duration = max(0.5, ceil((Double(nSamp) / 48000.0) * 2.0) / 2.0)
      } else {
        duration = max(0.5, (duration * 2.0).rounded() / 2.0)
      }
    }

    let (audioRef, speechCond) = try buildAvatarAudioFeatures(audioStereo48k: pcm, duration: duration, dac: dac, wav2vec: w2v)

    var bbChunks: [MLXArray] = []
    do {
      let bb = try residentBackbone ?? ViduS3BackboneMLX(checkpointURL: paths.backbone)
      bb.reset()
      let totalChunks = 1 + Int((duration * 2.0).rounded())
      for idx in 0..<totalChunks {
        let bbReq = BackboneRequestMLX(
          prompt: idx == 0 ? defaultPromptEmb : nil,
          audioRef: audioRef,
          speechCond: speechCond,
          resolution: (bbH, bbW),
          duration: duration,
          seed: seed,
          condVideoLatent: idx == 0 ? sourceLatent : nil,
          mode: idx == 0 ? "prefill" : "decode"
        )
        bbChunks.append(try bb.infer(bbReq))
      }
    }
    if residentBackbone == nil { Memory.clearCache() }

    let nTargetFrames = Int((duration * 24.0).rounded())
    let totalSamples = nTargetFrames * 2000
    var pcmS16 = [Int16](repeating: 0, count: totalSamples * 2)
    let ch0 = pcm.first ?? []
    let ch1 = pcm.count > 1 ? pcm[1] : ch0
    let copyN = min(totalSamples, ch0.count)
    for i in 0..<copyN {
      let l = max(-32768.0, min(32767.0, (Double(ch0[i]) * 32767.0).rounded()))
      let r = max(-32768.0, min(32767.0, (Double(i < ch1.count ? ch1[i] : ch0[i]) * 32767.0).rounded()))
      pcmS16[i * 2 + 0] = Int16(l).littleEndian
      pcmS16[i * 2 + 1] = Int16(r).littleEndian
    }

    var emitted = 0
    do {
      let rf = try residentRefiner ?? ViduS3RefinerMLX(checkpointURL: paths.refiner)
      rf.reset()
      lightvae.resetStream()
      var windows: [MLXArray] = [concatenated([bbChunks[0], bbChunks[1]], axis: 2)]
      if bbChunks.count > 2 { windows.append(contentsOf: bbChunks[2...]) }
      var reference = hrReference
      var start = 0
      let baseFrameBytes = width * height * 3

      for (wIdx, window) in windows.enumerated() {
        let audioStart = 8 + wIdx * 25
        let refined = try rf.infer(
          videoLatent: window,
          audioRef: audioRef[0..., 0..., audioStart..<(audioStart + 25)],
          referenceLatent: reference,
          latentStart: start,
          seed: seed
        )
        var winRGB = Data()
        var winFrames = 0
        var lastF: MLXArray? = nil
        for pos in 0..<refined.dim(2) {
          let f32 = lightvae.decodeStreamingChunk(refined[0..., 0..., pos..<(pos + 1), 0..., 0...])
          let fc = f32.dim(0)
          lastF = f32[fc - 1]
          let u8 = clip(round((clip(f32, min: Float(-1.0), max: Float(1.0)) + Float(1.0)) * Float(127.5)), min: Float(0.0), max: Float(255.0)).asType(.uint8)
          eval(u8)
          winRGB.append(contentsOf: u8.asArray(UInt8.self))
          winFrames += fc
        }
        if wIdx == 0 && winFrames > 1 {
          winRGB = winRGB.subdata(in: baseFrameBytes..<winRGB.count)
          winFrames -= 1
        }
        let rem = nTargetFrames - emitted
        if rem <= 0 { break }
        if winFrames > rem {
          winRGB = winRGB.subdata(in: 0..<(rem * baseFrameBytes))
          winFrames = rem
        }
        if let v = vsr, upscale > 1 {
          winRGB = try v.upscaleRGB24(winRGB, frames: winFrames, height: height, width: width, scale: upscale, windowSize: 15)
        }
        let pcmStart = emitted * 2000 * 2
        let pcmEnd = (emitted + winFrames) * 2000 * 2
        let pcmSlice = Array(pcmS16[pcmStart..<pcmEnd])
        let pcmBytes = pcmSlice.withUnsafeBufferPointer { Data(buffer: $0) }
        try writeJSONLineStdout([
          "event": "frames",
          "id": reqID,
          "count": winFrames,
          "width": outW,
          "height": outH,
          "rgb_bytes": winRGB.count,
          "pcm_bytes": pcmBytes.count,
        ])
        FileHandle.standardOutput.write(winRGB)
        FileHandle.standardOutput.write(pcmBytes)
        emitted += winFrames
        if wIdx + 1 < windows.count, let lf = lastF {
          reference = wanEnc.encodeSingleImage(lf)
        }
        start += window.dim(2)
      }
    }
    if residentRefiner == nil { Memory.clearCache() }

    let dt = CFAbsoluteTimeGetCurrent() - t0
    try writeJSONLineStdout([
      "event": "done",
      "id": reqID,
      "frames": emitted,
      "seconds": (dt * 1000).rounded() / 1000.0,
    ])
  }
}

public func runViduGenerateCLI(args: [String]) throws {
  var modelRoot: URL? = nil
  var externalRoot: URL? = nil
  var backbone: URL? = nil
  var refiner: URL? = nil
  var nanovsr: URL? = nil
  var preferQ4 = false
  var image: URL? = nil
  var audio: URL? = nil
  var prompt: String? = nil
  var promptFile: URL? = nil
  var avatarW: Int? = nil
  var avatarH: Int? = nil
  var shortSide = 288
  var duration = 5.0
  var exactDuration = true
  var seed: UInt64 = 42
  var upscale = 2
  var output: URL? = nil
  var liveWorker = false

  var i = 0
  while i < args.count {
    let a = args[i]
    switch a {
    case "--model-root": i += 1; modelRoot = URL(fileURLWithPath: args[i])
    case "--external-root": i += 1; externalRoot = URL(fileURLWithPath: args[i])
    case "--backbone": i += 1; backbone = URL(fileURLWithPath: args[i])
    case "--refiner": i += 1; refiner = URL(fileURLWithPath: args[i])
    case "--nanovsr": i += 1; nanovsr = URL(fileURLWithPath: args[i])
    case "--prefer-q4": preferQ4 = true
    case "--image": i += 1; image = URL(fileURLWithPath: args[i])
    case "--audio": i += 1; audio = URL(fileURLWithPath: args[i])
    case "--prompt": i += 1; prompt = args[i]
    case "--prompt-file": i += 1; promptFile = URL(fileURLWithPath: args[i])
    case "--avatar-size":
      i += 1; avatarW = Int(args[i])
      i += 1; avatarH = Int(args[i])
    case "--short-side": i += 1; shortSide = Int(args[i]) ?? 288
    case "--duration": i += 1; duration = Double(args[i]) ?? 5.0
    case "--exact-duration": exactDuration = true
    case "--no-exact-duration": exactDuration = false
    case "--seed": i += 1; seed = UInt64(args[i]) ?? 42
    case "--upscale": i += 1; upscale = Int(args[i]) ?? 2
    case "--output": i += 1; output = URL(fileURLWithPath: args[i])
    case "--live-worker": liveWorker = true
    case "--benchmark", "--keep-resident": break
    case "--cpu-threads", "--weight-cache": i += 1
    default: break
    }
    i += 1
  }

  guard let imgURL = image else {
    throw LocAvatarError.message("vidu_generate requires --image")
  }
  let paths = try resolveViduS3Paths(
    modelRoot: modelRoot, externalRoot: externalRoot,
    backboneOverride: backbone, refinerOverride: refiner,
    nanovsrOverride: nanovsr, preferQ4: preferQ4
  )
  let width: Int
  let height: Int
  if let w = avatarW, let h = avatarH {
    width = w; height = h
  } else {
    (width, height) = try MediaIO.resolvePortraitSize(url: imgURL, shortSide: shortSide, grid: 32)
  }

  if liveWorker {
    let promptText = prompt ?? "Locked tripod portrait. Relaxed posture, natural blinks and subtle breathing."
    try runViduS3LiveWorker(paths: paths, imageURL: imgURL, prompt: promptText, width: width, height: height, upscale: upscale)
    return
  }

  guard let audURL = audio, let outURL = output else {
    throw LocAvatarError.message("vidu_generate offline mode requires --audio and --output")
  }
  try runViduS3Offline(
    paths: paths, imageURL: imgURL, audioURL: audURL, outputMP4: outURL,
    prompt: prompt, promptFile: promptFile, width: width, height: height,
    duration: duration, seed: seed, upscale: upscale, exactDuration: exactDuration
  )
}
