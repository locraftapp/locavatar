import CryptoKit
import Foundation
import ImageIO
import LocAvatarCore
import MLX

public let officialRefA2VGlobalPrompt = """
subject_definitions:
<Picture 1> serves as the visual and shot-planning reference for [Shot 1], establishing a vertical close-up portrait of <Subject 1> facing the camera; it is not a literal video frame.
<Subject 1> is defined as the person in <Picture 1>, maintaining identical facial features, hair, clothing, and indoor background.
<Audio 1> is the complete source audio reused 1:1 as the target video's complete final audio track; it is a real human speaking clearly.

summary:
[reference generation + audio reuse] A vertical close-up frames <Subject 1> in the fixed composition, with <Picture 1> directing visual staging and composition while maintaining the unchanged 1:1 playback of <Audio 1>.

retention_analysis:
<Picture 1> (shot-planning reference for [Shot 1]): fully_preserved - the framing, subject placement, background and lighting remain consistent; it is not a literal frame.
<Subject 1> (appears in [Shot 1]): fully_preserved - facial identity, hair, outfit and accessories remain consistent.
<Audio 1>: fully_copy - the entire source signal, including its layers, order, and timing, is the complete unchanged final track, with no sound added, removed, replaced, or redesigned.

detailed_description:
[Shot 1] Static Shot. A clean vertical close-up portrait from eye level. <Subject 1> faces the camera with relaxed posture, natural eye contact, subtle breathing, and natural blinks. The composition, lighting, and background from <Picture 1> remain steady and clean.

overall_soundscape:
The complete synchronized target soundtrack is kept unchanged as the final audio track, preserving the entire original signal with no added, removed, or redesigned sound.

non_diegetic_music:
N/A
"""

public let officialRefA2VMotionPrompt =
  "[Shot 1] Static Shot. A clean vertical close-up frames <Subject 1> facing the camera. "
  + "<Subject 1> maintains natural eye contact, subtle breathing, natural blinks, and accurate lip-sync matching <Audio 1>."

public struct H3Paths {
  public let dit: URL
  public let textEncoder: URL
  public let tokenizer: URL?
  public let conditionVAE: URL
  public let videoVAE: URL
  public let audioVAE: URL
  public let nanovsr: URL?
}

public func resolveH3Paths(
  modelRoot: URL?,
  ditOverride: URL?,
  nanovsrOverride: URL?,
  vaeKind: String = "fast8"
) throws -> H3Paths {
  let root = (modelRoot ?? URL(fileURLWithPath: "/Volumes/BANQ/Workspace/locraft/models/H3-Realita")).standardizedFileURL
  let defaultNanoVSR1 = URL(fileURLWithPath: "/Volumes/BANQ/Workspace/locraft/model-release-20261120/Vidu-S3/upscale_models/nanovsr_644k_x4.safetensors")
  let defaultNanoVSR2 = URL(fileURLWithPath: "/Users/amadeuzou/Workspace/locraft/models/Vidu-S3/upscale_models/nanovsr_644k_x4.safetensors")

  func firstFile(_ cands: [URL]) -> URL? {
    for u in cands {
      if FileManager.default.fileExists(atPath: u.path) { return u.standardizedFileURL }
    }
    return nil
  }

  let dit = ditOverride?.standardizedFileURL ?? firstFile([
    root.appendingPathComponent("diffusion_models/minimax_h3_sensenova_realita_v1_mlx_int4.safetensors"),
    root.appendingPathComponent("diffusion_models/minimax_h3_sensenova_realita_v1_mlx_int8.safetensors"),
  ])
  let textEnc = firstFile([
    root.appendingPathComponent("text_encoders/qwen3vl_32b_minimax_h3_mlx_int4.safetensors"),
  ])
  let tokenizer = firstFile([
    root.appendingPathComponent("tokenizer/tokenizer.json"),
  ])
  let condVAE = firstFile([
    root.appendingPathComponent("vae/minimax_h3_video_vae_fp16.safetensors"),
  ])
  let fast8VAE = firstFile([
    root.appendingPathComponent("vae/minimax_h3_video_vae_fast8_bf16.safetensors"),
    root.appendingPathComponent("vae/fast-8L/decoder.safetensors"),
  ])
  let videoVAE = (vaeKind == "fast8" && fast8VAE != nil) ? fast8VAE : condVAE
  let audioVAE = firstFile([
    root.appendingPathComponent("vae/minimax_h3_audio_vae_bf16.safetensors"),
    root.appendingPathComponent("vae/minimax_h3_audio_vae_fp32.safetensors"),
  ])
  let nanovsr = nanovsrOverride?.standardizedFileURL ?? firstFile([
    root.appendingPathComponent("upscale_models/nanovsr_644k_x4.safetensors"),
    defaultNanoVSR1,
    defaultNanoVSR2,
  ])

  guard let d = dit, let te = textEnc, let cv = condVAE, let vv = videoVAE, let av = audioVAE else {
    throw LocAvatarError.message("Missing H3 MLX model components under \(root.path)")
  }
  return H3Paths(dit: d, textEncoder: te, tokenizer: tokenizer, conditionVAE: cv, videoVAE: vv, audioVAE: av, nanovsr: nanovsr)
}

private func h3NoiseSchedule(steps: Int, shift: Double, schedule: String) -> [Double] {
  let points = (schedule == "picked50") ? 50 : (steps + 1)
  let step = -1.0 / Double(points - 1)
  var result: [Double] = []
  for i in 0..<points {
    if schedule == "picked50" && ![0, 16, 33, 49].contains(i) { continue }
    let base = (i < points / 2) ? (1.0 + step * Double(i)) : (-step * Double(points - 1 - i))
    result.append(shift * base / (1.0 + (shift - 1.0) * base))
  }
  return result
}

private func temporalPositionGrid(numLatentFrames: Int, origin: Double = 0.0) -> [Double] {
  var out: [Double] = []
  out.reserveCapacity(numLatentFrames)
  var cur = origin
  for i in 0..<numLatentFrames {
    out.append(cur)
    cur += (5.0 / 3.0) * (i % 5 == 0 ? 1.0 : 4.0)
  }
  return out
}

private func ceilBoundary(_ v: Double) -> Int {
  let nearest = v.rounded()
  if abs(v - nearest) <= 1e-9 { return Int(nearest) }
  return Int(ceil(v))
}

private struct H3ChunkSpec {
  let frameStart: Int
  let frameEnd: Int
  let audioStart: Int
  let audioEnd: Int
  let videoFrames: Int
}

private func buildH3ChunkSpecs(numLatentFrames: Int, numAudioLatents: Int, chunkSize: Int = 5) -> [H3ChunkSpec] {
  let rel = temporalPositionGrid(numLatentFrames: numLatentFrames, origin: 0.0)
  var specs: [H3ChunkSpec] = []
  var fs = 0, asIdx = 0
  while fs < numLatentFrames {
    let fe = min(fs + chunkSize, numLatentFrames)
    let ae = (fe == numLatentFrames) ? numAudioLatents : min(ceilBoundary(rel[fe]), numAudioLatents)
    let lt = fe - fs
    let nb = (lt + 4) / 5
    specs.append(H3ChunkSpec(frameStart: fs, frameEnd: fe, audioStart: asIdx, audioEnd: ae, videoFrames: 4 * lt - 3 * nb))
    fs = fe
    asIdx = ae
  }
  return specs
}

private func buildH3ChunkPositions(spec: H3ChunkSpec, lh: Int, lw: Int, origin: Double, timeShift: Double) -> MLXArray {
  let lt = spec.frameEnd - spec.frameStart
  let ph = lh / 2, pw = lw / 2
  let nv = lt * ph * pw
  let at = spec.audioEnd - spec.audioStart
  let na = 2 * at
  var pos = [Float](repeating: 0, count: (nv + na) * 3)
  let area = sqrt(Double(lh * lw))
  let yCoords = (0..<ph).map { Float(((1.0 - Double(lh) / area) * 0.5 + Double($0) * 2.0 / area) * 32.0) }
  let xCoords = (0..<pw).map { Float(((1.0 - Double(lw) / area) * 0.5 + Double($0) * 2.0 / area) * 32.0) }
  let ftimes = temporalPositionGrid(numLatentFrames: spec.frameEnd, origin: origin)

  var row = 0
  for f in spec.frameStart..<spec.frameEnd {
    let tval = Float(ftimes[f] + timeShift)
    for y in 0..<ph {
      for x in 0..<pw {
        pos[row * 3 + 0] = tval
        pos[row * 3 + 1] = yCoords[y]
        pos[row * 3 + 2] = xCoords[x]
        row += 1
      }
    }
  }
  let low = xCoords.first ?? 0.0
  let high = xCoords.last ?? 0.0
  for ch in 0..<2 {
    let xVal = (ch == 1) ? high : low
    for a in spec.audioStart..<spec.audioEnd {
      pos[row * 3 + 0] = Float(origin + Double(a) + timeShift)
      pos[row * 3 + 1] = 0.0
      pos[row * 3 + 2] = xVal
      row += 1
    }
  }
  return MLXArray(pos, [nv + na, 3])
}

private func alignH3Frames(_ frames: Int) -> Int {
  if frames < 22 { return 22 }
  let rem = (frames - 5) % 17
  return rem == 0 ? frames : frames + (17 - rem)
}

private func referenceCanvas(imageURL: URL, maxPixels: Int = 262144) throws -> (Int, Int) {
  guard let src = CGImageSourceCreateWithURL(imageURL as CFURL, nil),
        let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
        let pxW = props[kCGImagePropertyPixelWidth] as? Int,
        let pxH = props[kCGImagePropertyPixelHeight] as? Int else {
    throw LocAvatarError.message("Failed to probe image dimensions: \(imageURL.path)")
  }
  let ori = props[kCGImagePropertyOrientation] as? Int ?? 1
  let (iw, ih) = (ori >= 5 && ori <= 8) ? (pxH, pxW) : (pxW, pxH)
  let scale = min(1.0, sqrt(Double(maxPixels) / Double(max(iw * ih, 1))))
  let w = max(32, Int((Double(iw) * scale / 32.0).rounded()) * 32)
  let h = max(32, Int((Double(ih) * scale / 32.0).rounded()) * 32)
  return (w, h)
}

private func sha256FileHex(_ url: URL) throws -> String {
  let data = try Data(contentsOf: url, options: .mappedIfSafe)
  let digest = SHA256.hash(data: data)
  return digest.map { String(format: "%02x", $0) }.joined()
}

private func sha256StringHex(_ s: String) -> String {
  let digest = SHA256.hash(data: Data(s.utf8))
  return digest.map { String(format: "%02x", $0) }.joined()
}

public struct H3Conditions {
  public let refImgLatent: MLXArray
  public let refAudLatent: MLXArray?
  public let globalEmb: MLXArray
  public let globalTags: [Int]
  public let motionEmb: MLXArray?
  public let motionTags: [Int]
}

/// Persistent Pure-Swift MLX SenseNova-Realita-V1.0 (H3) session supporting offline & live streaming.
public final class H3RealitaSessionMLX {
  public let paths: H3Paths
  public let conditionCacheDir: URL?
  public let upscale: Int
  public let vaeTileSize: Int

  private var dit: H3TransformerMLX? = nil
  private var vaeDec: H3VideoVAEDecoderMLX? = nil
  private var audioVAE: H3AudioVAEMLX? = nil
  private var vsr: NanoVSRMLX? = nil
  private var memCondCache: [String: H3Conditions] = [:]

  public init(paths: H3Paths, conditionCacheDir: URL? = nil, upscale: Int = 2, vaeTileSize: Int = 16) {
    self.paths = paths
    self.conditionCacheDir = conditionCacheDir
    self.upscale = upscale
    self.vaeTileSize = vaeTileSize
    Memory.cacheLimit = 512 * 1024 * 1024
  }

  public func ensureDiTLoaded() throws -> Double {
    if dit != nil { return 0.0 }
    let t0 = CFAbsoluteTimeGetCurrent()
    dit = try H3TransformerMLX(weightsURL: paths.dit)
    return CFAbsoluteTimeGetCurrent() - t0
  }

  public func ensureDecodersLoaded(needAudio: Bool = false) throws -> Double {
    let t0 = CFAbsoluteTimeGetCurrent()
    if vaeDec == nil {
      vaeDec = try H3VideoVAEDecoderMLX(weightsURL: paths.videoVAE, tileSize: vaeTileSize)
    }
    if needAudio && audioVAE == nil {
      audioVAE = try H3AudioVAEMLX(weightsURL: paths.audioVAE)
    }
    if upscale > 1, let nPath = paths.nanovsr, vsr == nil {
      vsr = try NanoVSRMLX(checkpointURL: nPath)
    }
    return CFAbsoluteTimeGetCurrent() - t0
  }

  public func prepareConditions(
    imageURL: URL,
    prompt: String,
    motionPrompt: String? = nil,
    referenceAudioURL: URL? = nil,
    seed: UInt64 = 42,
    visualCondTimestep: Float = 0.999,
    referenceMaxPixels: Int = 262144
  ) throws -> (H3Conditions, Double, Bool) {
    var keyInput = try sha256FileHex(imageURL) + "|" + prompt + "|" + (motionPrompt ?? "")
    if let ra = referenceAudioURL { keyInput += "|" + (try sha256FileHex(ra)) }
    keyInput += ":\(seed):\(visualCondTimestep):\(referenceMaxPixels)"
    let key = String(sha256StringHex(keyInput).prefix(24))

    if let hit = memCondCache[key] {
      return (hit, 0.0, true)
    }

    let diskFile = conditionCacheDir?.appendingPathComponent("\(key).safetensors")
    if let df = diskFile, FileManager.default.fileExists(atPath: df.path) {
      let t0 = CFAbsoluteTimeGetCurrent()
      let (arrs, _) = try CheckpointStore.loadAllFast(url: df)
      let gTags = arrs["global_tags"]!.asType(.int32)
      eval(gTags)
      var mTags: [Int] = []
      if let mt = arrs["motion_tags"] {
        let mtI = mt.asType(.int32)
        eval(mtI)
        mTags = mtI.asArray(Int32.self).map { Int($0) }
      }
      let cond = H3Conditions(
        refImgLatent: arrs["ref_img_latent"]!.asType(.float32),
        refAudLatent: arrs["ref_aud_latent"]?.asType(.float32),
        globalEmb: arrs["global_emb"]!.asType(.float32),
        globalTags: gTags.asArray(Int32.self).map { Int($0) },
        motionEmb: arrs["motion_emb"]?.asType(.float32),
        motionTags: mTags
      )
      memCondCache[key] = cond
      return (cond, CFAbsoluteTimeGetCurrent() - t0, true)
    }

    let t0 = CFAbsoluteTimeGetCurrent()
    let (refW, refH) = try referenceCanvas(imageURL: imageURL, maxPixels: referenceMaxPixels)
    let refRGB = try MediaIO.loadImageRGBF32(url: imageURL, width: refW, height: refH, unitRange: true)

    var refImgLatent: MLXArray
    do {
      let vaeEnc = try H3VideoVAEEncoderMLX(weightsURL: paths.conditionVAE)
      refImgLatent = try vaeEnc.encodeImage(refRGB)
    }
    Memory.clearCache()

    var rng = SeededRNG(seed: seed)
    let noise = rng.normalArray(shape: refImgLatent.shape, dtype: .float32)
    refImgLatent = (visualCondTimestep * refImgLatent + (Float(1.0) - visualCondTimestep) * noise).asType(.float32)
    eval(refImgLatent)

    var refAudLatent: MLXArray? = nil
    if let raURL = referenceAudioURL {
      let (pcmRef, _) = try MediaIO.loadAudioPCMF32(url: raURL, sampleRate: 32000, channels: 2, duration: 30.0)
      let avae = try audioVAE ?? H3AudioVAEMLX(weightsURL: paths.audioVAE)
      refAudLatent = try avae.encode(pcmRef).asType(.float32)
    }

    let globalEmb: MLXArray
    let gTags: [Int]
    var motionEmb: MLXArray? = nil
    var mTags: [Int] = []
    do {
      let qwen = try Qwen3VLEncoderMLX(weightsURL: paths.textEncoder, tokenizerURL: paths.tokenizer)
      let (gIDs, gt, gSpans, gPos) = try qwen.buildRefPromptInputs(
        promptText: prompt, refImageUnit: refRGB, hasRefAudio: (referenceAudioURL != nil)
      )
      gTags = gt
      globalEmb = try qwen.encodeText(tokenIDs: gIDs, visualSpans: gSpans, positions3D: gPos)
      if let mp = motionPrompt, !mp.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
        let mIDs = qwen.tokenizer.encode(text: mp.trimmingCharacters(in: .whitespacesAndNewlines), addSpecialTokens: false)
        mTags = Array(repeating: 1, count: mIDs.count)
        motionEmb = try qwen.encodeText(tokenIDs: mIDs)
      }
    }
    Memory.clearCache()

    let cond = H3Conditions(
      refImgLatent: refImgLatent, refAudLatent: refAudLatent,
      globalEmb: globalEmb, globalTags: gTags,
      motionEmb: motionEmb, motionTags: mTags
    )
    memCondCache[key] = cond

    if let df = diskFile {
      var saveDict: [String: MLXArray] = [
        "ref_img_latent": refImgLatent,
        "global_emb": globalEmb,
        "global_tags": MLXArray(gTags.map { Int32($0) }),
      ]
      if let ra = refAudLatent { saveDict["ref_aud_latent"] = ra }
      if let me = motionEmb {
        saveDict["motion_emb"] = me
        saveDict["motion_tags"] = MLXArray(mTags.map { Int32($0) })
      }
      try saveSafetensors(arrays: saveDict, to: df)
    }
    return (cond, CFAbsoluteTimeGetCurrent() - t0, false)
  }

  public func generate(
    imageURL: URL,
    width: Int,
    height: Int,
    frames: Int,
    drivingAudioURL: URL? = nil,
    referenceAudioURL: URL? = nil,
    prompt: String? = nil,
    motionPrompt: String? = nil,
    steps: Int = 4,
    schedule: String = "euler",
    sampler: String = "renoise",
    videoShift: Double = 5.0,
    audioShift: Double = 3.0,
    seed: UInt64 = 42,
    reuseLastStepKV: Bool = false,
    kvBits: Int = 0,
    onChunkRGB: ((Int, Data, Int) throws -> Void)? = nil
  ) throws -> (Data, Int, [[Float]]?, [String: Any]) {
    guard width % 32 == 0, height % 32 == 0 else {
      throw LocAvatarError.message("H3 dimensions (\(width)x\(height)) must be multiples of 32")
    }
    let alignedFrames = alignH3Frames(frames)
    let totalLT = ((alignedFrames - 5) / 17) * 5 + 2
    let totalAT = Int((Double(alignedFrames) / 24.0 * 40.0).rounded())
    let lh = height / 16, lw = width / 16
    let specs = buildH3ChunkSpecs(numLatentFrames: totalLT, numAudioLatents: totalAT, chunkSize: 5)
    let numChunks = specs.count
    let resolvedKVBits = [4, 8, 16].contains(kvBits) ? kvBits : ((width * height > 384 * 640) ? 4 : 8)

    let promptText = prompt ?? officialRefA2VGlobalPrompt
    let motionText = motionPrompt ?? (drivingAudioURL != nil ? officialRefA2VMotionPrompt : nil)
    let drivingAudio = (drivingAudioURL != nil)

    Memory.peakMemory = 0
    let tWall0 = CFAbsoluteTimeGetCurrent()

    let (cond, condSec, condHit) = try prepareConditions(
      imageURL: imageURL, prompt: promptText, motionPrompt: motionText,
      referenceAudioURL: referenceAudioURL, seed: seed
    )
    logStderr(String(format: "[h3-swift] stage=cond %.2fs (cache_hit=%@)", condSec, condHit ? "true" : "false"))

    // 2. Encode driving audio BEFORE loading DiT
    var drivingAudioLatent: MLXArray? = nil
    var sourcePCM: [[Float]]? = nil
    var drivingAudioSec = 0.0
    if let daURL = drivingAudioURL {
      let ta0 = CFAbsoluteTimeGetCurrent()
      let rawSamples = Int(ceil(Double(alignedFrames) / 24.0 * 32000.0))
      let targetSamples = ((rawSamples + 799) / 800) * 800
      let (pcm, nSamp) = try MediaIO.loadAudioPCMF32(url: daURL, sampleRate: 32000, channels: 2, duration: Double(alignedFrames) / 24.0)
      var paddedPCM = [[Float](repeating: 0, count: targetSamples), [Float](repeating: 0, count: targetSamples)]
      let copyN = min(nSamp, targetSamples)
      for i in 0..<copyN {
        paddedPCM[0][i] = pcm[0][i]
        paddedPCM[1][i] = pcm.count > 1 ? pcm[1][i] : pcm[0][i]
      }
      sourcePCM = paddedPCM
      do {
        let avae = try audioVAE ?? H3AudioVAEMLX(weightsURL: paths.audioVAE)
        drivingAudioLatent = try avae.encode(paddedPCM)
      }
      if audioVAE == nil { Memory.clearCache() }
      drivingAudioSec = CFAbsoluteTimeGetCurrent() - ta0
    }

    // 3. Load DiT + Video Decoder/SR
    let ditLoadSec = try ensureDiTLoaded()
    let decLoadSec = try ensureDecodersLoaded(needAudio: false)
    guard let dit = self.dit, let vaeDec = self.vaeDec else {
      throw LocAvatarError.message("Failed to initialize H3 DiT/VAE")
    }
    logStderr(String(format: "[h3-swift] stage=load dit=%.2fs dec=%.2fs kv_bits=%d active=%.2f GiB",
                     ditLoadSec, decLoadSec, resolvedKVBits, Double(Memory.activeMemory) / 1073741824.0))

    // 4. Refine text & Prefill KV cache
    let tPre0 = CFAbsoluteTimeGetCurrent()
    let globalRefined: MLXArray
    let motionRefined: MLXArray?
    if let me = cond.motionEmb {
      let pair = try dit.refineTextBatch([cond.globalEmb, me])
      globalRefined = pair[0]; motionRefined = pair[1]
    } else {
      globalRefined = try dit.refineTextBatch([cond.globalEmb])[0]
      motionRefined = nil
    }

    let kvCache = H3KVCacheMLX(numBlocks: dit.numBlocks, kvBits: resolvedKVBits)
    let nGlobal = globalRefined.dim(0)
    var gPosVals = [Float](repeating: 0, count: nGlobal * 3)
    for i in 0..<nGlobal { gPosVals[i * 3] = Float(i) }
    let globalPos = MLXArray(gPosVals, [nGlobal, 3])
    dit.prefillKV(hiddenIn: globalRefined, timesteps: [1.0], modRows: cond.globalTags,
                  positions: globalPos, prefixPositions: nil, cache: kvCache,
                  entryKey: "global", prefixKeys: [], persist: true)

    let refImgLat = cond.refImgLatent
    let refImgH = refImgLat.dim(1), refImgW = refImgLat.dim(2)
    let refVEmb = dit.embedVideoPatches(refImgLat)
    let nRefV = refVEmb.dim(0)
    var nRefA = 0
    let refHidden: MLXArray
    if let ra = cond.refAudLatent {
      let refAEmb = dit.embedAudioPatches(ra)
      nRefA = refAEmb.dim(0)
      refHidden = concatenated([refVEmb, refAEmb], axis: 0)
    } else {
      refHidden = refVEmb
    }

    var refPosVals = [Float](repeating: 0, count: (nRefV + nRefA) * 3)
    let ca = sqrt(Double(refImgH * refImgW))
    let ry = (0..<(refImgH / 2)).map { Float(((1.0 - Double(refImgH) / ca) * 0.5 + Double($0) * 2.0 / ca) * 32.0) }
    let rx = (0..<(refImgW / 2)).map { Float(((1.0 - Double(refImgW) / ca) * 0.5 + Double($0) * 2.0 / ca) * 32.0) }
    var rRow = 0
    for y in 0..<(refImgH / 2) {
      for x in 0..<(refImgW / 2) {
        refPosVals[rRow * 3 + 0] = Float(nGlobal)
        refPosVals[rRow * 3 + 1] = ry[y]
        refPosVals[rRow * 3 + 2] = rx[x]
        rRow += 1
      }
    }
    if nRefA > 0, let ra = cond.refAudLatent {
      let ta = sqrt(Double(lh * lw))
      let lowX = Float(((1.0 - Double(lw) / ta) * 0.5) * 32.0)
      let highX = Float(((1.0 - Double(lw) / ta) * 0.5 + Double(lw / 2 - 1) * 2.0 / ta) * 32.0)
      let rat = ra.dim(1)
      for a in 0..<rat {
        let tv = Float(nGlobal + 1 + a)
        refPosVals[(nRefV + a) * 3 + 0] = tv
        refPosVals[(nRefV + a) * 3 + 2] = lowX
        refPosVals[(nRefV + rat + a) * 3 + 0] = tv
        refPosVals[(nRefV + rat + a) * 3 + 2] = highX
      }
    }
    let refPos = MLXArray(refPosVals, [nRefV + nRefA, 3])
    let refTimesteps = nRefA > 0 ? [0.999, 1.0] : [0.999]
    let refModRows = Array(repeating: 0, count: nRefV) + Array(repeating: 5, count: nRefA)
    dit.prefillKV(hiddenIn: refHidden, timesteps: refTimesteps, modRows: refModRows,
                  positions: refPos, prefixPositions: globalPos, cache: kvCache,
                  entryKey: "reference", prefixKeys: ["global"], persist: true)

    let hasMotion = (motionRefined != nil && motionRefined!.dim(0) > 0)
    let prefGRPos = concatenated([globalPos, refPos], axis: 0)
    let prefGRPPos: MLXArray
    if hasMotion, let mr = motionRefined {
      let nm = mr.dim(0)
      var mpVals = [Float](repeating: 0, count: nm * 3)
      for i in 0..<nm { mpVals[i * 3] = Float(i) + 20000.0 }
      let motionPos = MLXArray(mpVals, [nm, 3])
      dit.prefillKV(hiddenIn: mr, timesteps: [1.0], modRows: cond.motionTags,
                    positions: motionPos, prefixPositions: prefGRPos, cache: kvCache,
                    entryKey: "prompt", prefixKeys: ["global", "reference"], persist: true)
      prefGRPPos = concatenated([prefGRPos, motionPos], axis: 0)
    } else {
      prefGRPPos = prefGRPos
    }

    kvCache.mergeEntries(srcKeys: ["global", "reference"], dstKey: "prefix_gr", eraseSources: true)
    if hasMotion {
      kvCache.mergeEntries(srcKeys: ["prefix_gr", "prompt"], dstKey: "prefix_grp", eraseSources: false)
      kvCache.eraseEntry("prompt")
    }
    let prefillSec = CFAbsoluteTimeGetCurrent() - tPre0

    // 5. Streaming 17-frame chunk loop
    let sv = h3NoiseSchedule(steps: steps, shift: videoShift, schedule: schedule)
    let sa = h3NoiseSchedule(steps: steps, shift: audioShift, schedule: schedule)
    let renoise = (sampler == "renoise")
    let sinkChunkNum = 1
    let latestChunkNum = 2
    let audioLatestChunkNum = 7
    let maxRopeOffset = 7
    let mediaOrigin = 30000.0
    let ftimesAll = temporalPositionGrid(numLatentFrames: totalLT, origin: mediaOrigin)

    func ropeShiftFor(_ chunkIdx: Int, curIdx: Int) -> Double {
      if chunkIdx < sinkChunkNum || curIdx <= maxRopeOffset { return 0.0 }
      return ftimesAll[specs[maxRopeOffset].frameStart] - ftimesAll[specs[curIdx].frameStart]
    }

    var rng = SeededRNG(seed: seed)
    var renoiseRNG = SeededRNG(seed: seed ^ 0x9E37_79B9_7F4A_7C15)

    var chunkVideoList: [MLXArray] = []
    var chunkAudioList: [MLXArray] = []
    let vaeWindows = max(1, (alignedFrames - 5) / 17)
    var vaeWinIdx = 0
    var vaeEmitted = 0
    var vaeOverlap: MLXArray? = nil
    var fullRGBData = Data()
    var totalRGBFrames = 0

    var totalDenoiseSec = 0.0
    var totalKVCommitSec = 0.0
    var totalVAESec = 0.0
    var totalNanoVSRSec = 0.0
    var ttffSec = 0.0
    let loopT0 = CFAbsoluteTimeGetCurrent()

    for (c, sp) in specs.enumerated() {
      let clt = sp.frameEnd - sp.frameStart
      let cat = sp.audioEnd - sp.audioStart

      var fullHist = Set<Int>()
      for i in 0..<min(c, sinkChunkNum) { fullHist.insert(i) }
      for i in max(0, c - latestChunkNum + 1)..<c { fullHist.insert(i) }
      var audHist = Set<Int>()
      for i in max(0, c - audioLatestChunkNum + 1)..<c { audHist.insert(i) }
      let unionHist = Array(fullHist.union(audHist)).sorted()

      var cleanKeys = ["prefix_gr"]
      var cleanPosParts: [MLXArray] = [prefGRPos]
      var noisyKeys = [hasMotion ? "prefix_grp" : "prefix_gr"]
      var noisyPosParts: [MLXArray] = [prefGRPPos]

      for hi in unionHist {
        let isFull = fullHist.contains(hi)
        let kname = isFull ? "chunk_\(hi)" : "audio_chunk_\(hi)"
        var hpos = buildH3ChunkPositions(spec: specs[hi], lh: lh, lw: lw, origin: mediaOrigin, timeShift: ropeShiftFor(hi, curIdx: c))
        if !isFull {
          let hnv = (specs[hi].frameEnd - specs[hi].frameStart) * (lh / 2) * (lw / 2)
          hpos = hpos[hnv...]
        }
        cleanKeys.append(kname); cleanPosParts.append(hpos)
        noisyKeys.append(kname); noisyPosParts.append(hpos)
      }

      let cleanPrefixPos = concatenated(cleanPosParts, axis: 0)
      let noisyPrefixPos = concatenated(noisyPosParts, axis: 0)
      let chunkPos = buildH3ChunkPositions(spec: sp, lh: lh, lw: lw, origin: mediaOrigin, timeShift: ropeShiftFor(c, curIdx: c))

      var devV = rng.normalArray(shape: [clt, lh, lw, 24], dtype: .float32)
      var devA: MLXArray
      if drivingAudio, let dal = drivingAudioLatent {
        devA = dal[0..., sp.audioStart..<sp.audioEnd, 0...].asType(.float32)
      } else {
        devA = rng.normalArray(shape: [2, cat, 32], dtype: .float32)
      }

      let dt0 = CFAbsoluteTimeGetCurrent()
      let canPersistRoped = (numChunks <= maxRopeOffset + 1) || (c == 0)
      for s in 0..<steps {
        let persistNow = reuseLastStepKV && (c + 1 < numChunks) && (s == steps - 1)
        let (velVOpt, velAOpt) = dit.forwardChunkKV(
          chunkVideo: devV, chunkAudio: devA,
          videoT: 1.0 - sv[s],
          audioT: drivingAudio ? 1.0 : (1.0 - sa[s]),
          chunkPositions: chunkPos, prefixPositions: noisyPrefixPos,
          cache: kvCache, entryKey: persistNow ? "chunk_\(c)" : "noisy",
          prefixKeys: noisyKeys, persist: persistNow, cleanOnly: false,
          persistRoped: persistNow ? canPersistRoped : false
        )
        let velV = velVOpt!, velA = velAOpt!
        if renoise {
          let x0V = devV + Float(sv[s]) * velV
          if sv[s + 1] > 0.0 {
            let epsV = renoiseRNG.normalArray(shape: devV.shape, dtype: .float32)
            devV = Float(1.0 - sv[s + 1]) * x0V + Float(sv[s + 1]) * epsV
          } else {
            devV = x0V
          }
          if !drivingAudio {
            let x0A = devA + Float(sa[s]) * velA
            if sa[s + 1] > 0.0 {
              let epsA = renoiseRNG.normalArray(shape: devA.shape, dtype: .float32)
              devA = Float(1.0 - sa[s + 1]) * x0A + Float(sa[s + 1]) * epsA
            } else {
              devA = x0A
            }
          }
        } else {
          devV = devV + Float(sv[s] - sv[s + 1]) * velV
          if !drivingAudio {
            devA = devA + Float(sa[s] - sa[s + 1]) * velA
          }
        }
        eval(devV, devA)
      }
      let denoiseSec = CFAbsoluteTimeGetCurrent() - dt0
      totalDenoiseSec += denoiseSec

      var kvCommitSec = 0.0
      if c + 1 < numChunks {
        let kt0 = CFAbsoluteTimeGetCurrent()
        if !reuseLastStepKV {
          _ = dit.forwardChunkKV(
            chunkVideo: devV, chunkAudio: devA, videoT: 1.0, audioT: 1.0,
            chunkPositions: chunkPos, prefixPositions: cleanPrefixPos,
            cache: kvCache, entryKey: "chunk_\(c)", prefixKeys: cleanKeys,
            persist: true, cleanOnly: true, persistRoped: canPersistRoped
          )
        }
        let nxt = c + 1
        var keepFull = Set<Int>()
        for i in 0..<min(nxt, sinkChunkNum) { keepFull.insert(i) }
        for i in max(0, nxt - latestChunkNum + 1)..<nxt { keepFull.insert(i) }
        var keepAud = Set<Int>()
        for i in max(0, nxt - audioLatestChunkNum + 1)..<nxt where !keepFull.contains(i) { keepAud.insert(i) }
        for i in 0..<nxt {
          let ck = "chunk_\(i)", ak = "audio_chunk_\(i)"
          if kvCache.hasEntry(ck) && !keepFull.contains(i) {
            if keepAud.contains(i) {
              let inv = (specs[i].frameEnd - specs[i].frameStart) * (lh / 2) * (lw / 2)
              let ina = 2 * (specs[i].audioEnd - specs[i].audioStart)
              kvCache.keepAudioSlice(srcKey: ck, dstKey: ak, videoRows: inv, audioRows: ina)
            } else {
              kvCache.eraseEntry(ck)
            }
          }
          if kvCache.hasEntry(ak) && !keepAud.contains(i) {
            kvCache.eraseEntry(ak)
          }
        }
        kvCommitSec = CFAbsoluteTimeGetCurrent() - kt0
        totalKVCommitSec += kvCommitSec
      }

      chunkVideoList.append(devV)
      chunkAudioList.append(devA)
      let allVidSoFar = chunkVideoList.count > 1 ? concatenated(chunkVideoList, axis: 0) : chunkVideoList[0]

      var chunkVAESec = 0.0
      var chunkSRSec = 0.0
      while vaeWinIdx < vaeWindows {
        let needEnd = min(vaeWinIdx * 5 + 7, totalLT)
        if sp.frameEnd < needEnd { break }
        var winParts: [MLXArray] = []
        for j in 0..<7 {
          let fIdx = min(vaeWinIdx * 5 + j, allVidSoFar.dim(0) - 1)
          winParts.append(allVidSoFar[fIdx..<(fIdx + 1)])
        }
        let win7 = concatenated(winParts, axis: 0)
        let isLastWin = (vaeWinIdx == vaeWindows - 1)
        let tv0 = CFAbsoluteTimeGetCurrent()
        var (rgbData, rgbCount, nextOv) = vaeDec.decodeStreamingWindowRGB24(
          window7: win7, overlap: vaeOverlap, isLast: isLastWin, maxFrames: alignedFrames - vaeEmitted
        )
        vaeOverlap = nextOv
        let vDt = CFAbsoluteTimeGetCurrent() - tv0
        chunkVAESec += vDt; totalVAESec += vDt

        if let v = vsr, upscale > 1 {
          let tsr0 = CFAbsoluteTimeGetCurrent()
          rgbData = try v.upscaleRGB24(rgbData, frames: rgbCount, height: height, width: width, scale: upscale, windowSize: 15)
          let sDt = CFAbsoluteTimeGetCurrent() - tsr0
          chunkSRSec += sDt; totalNanoVSRSec += sDt
        }

        if ttffSec == 0.0 {
          ttffSec = prefillSec + (CFAbsoluteTimeGetCurrent() - loopT0)
        }
        if let cb = onChunkRGB {
          try cb(vaeWinIdx, rgbData, rgbCount)
        }
        fullRGBData.append(rgbData)
        totalRGBFrames += rgbCount
        vaeEmitted += rgbCount
        vaeWinIdx += 1
      }

      Memory.clearCache()
      logStderr(String(format: "[h3-swift] chunk=%d frames=%d denoise=%.2fs kv=%.2fs vae=%.2fs sr=%.2fs active=%.2f GiB",
                       c, vaeEmitted, denoiseSec, kvCommitSec, chunkVAESec, chunkSRSec, Double(Memory.activeMemory) / 1073741824.0))
    }

    kvCache.clear()
    Memory.clearCache()

    let outW = (vsr != nil && upscale > 1) ? width * upscale : width
    let outH = (vsr != nil && upscale > 1) ? height * upscale : height
    let finalFrames = min(frames, totalRGBFrames)
    let trimmedRGB = fullRGBData.prefix(finalFrames * outW * outH * 3)

    var audioOut32k: [[Float]]? = sourcePCM
    if !drivingAudio {
      let allAud = chunkAudioList.count > 1 ? concatenated(chunkAudioList, axis: 1) : chunkAudioList[0]
      let avaeDec = try audioVAE ?? H3AudioVAEMLX(weightsURL: paths.audioVAE)
      audioOut32k = try avaeDec.decode(allAud)
    }

    let videoGenSec = prefillSec + totalDenoiseSec + totalKVCommitSec + totalVAESec + totalNanoVSRSec
    let wallSec = CFAbsoluteTimeGetCurrent() - tWall0
    let peakGiB = Double(Memory.peakMemory) / 1073741824.0
    let report: [String: Any] = [
      "engine": "h3-realita-swift-mlx",
      "mode": drivingAudio ? "refa2v" : "refa2va",
      "base_size": [width, height],
      "output_size": [outW, outH],
      "upscale": upscale,
      "kv_bits": resolvedKVBits,
      "frames": finalFrames,
      "aligned_frames": alignedFrames,
      "chunks": numChunks,
      "steps": steps,
      "driving_audio_encode_s": (drivingAudioSec * 1000).rounded() / 1000.0,
      "ttff_s": (ttffSec * 1000).rounded() / 1000.0,
      "video_gen_s": (videoGenSec * 1000).rounded() / 1000.0,
      "video_gen_fps": ((Double(finalFrames) / max(videoGenSec, 1e-6)) * 100).rounded() / 100.0,
      "total_wall_s": (wallSec * 1000).rounded() / 1000.0,
      "peak_memory_gib": (peakGiB * 100).rounded() / 100.0,
    ]
    return (Data(trimmedRGB), finalFrames, audioOut32k, report)
  }
}

private func writeJSONLineStdoutH3(_ dict: [String: Any]) throws {
  let data = try JSONSerialization.data(withJSONObject: dict)
  var line = data
  line.append(0x0A)
  FileHandle.standardOutput.write(line)
}

public func runH3GenerateCLI(args: [String]) throws {
  var models: URL? = nil
  var dit: URL? = nil
  var nanovsr: URL? = nil
  var vaeKind = "fast8"
  var image: URL? = nil
  var drivingAudio: URL? = nil
  var referenceAudio: URL? = nil
  var prompt: String? = nil
  var motionPrompt: String? = nil
  var width = 0, height = 0, shortSide = 288
  var frames = 90, steps = 4
  var schedule = "euler", sampler = "renoise"
  var videoShift = 5.0, audioShift = 3.0
  var seed: UInt64 = 42, upscale = 2, kvBits = 0
  var reuseLastStepKV = false
  var condCache: URL? = nil
  var output: URL? = nil

  var i = 0
  while i < args.count {
    switch args[i] {
    case "--models", "--model-root": i += 1; models = URL(fileURLWithPath: args[i])
    case "--dit": i += 1; dit = URL(fileURLWithPath: args[i])
    case "--nanovsr": i += 1; nanovsr = URL(fileURLWithPath: args[i])
    case "--vae": i += 1; vaeKind = args[i]
    case "--image": i += 1; image = URL(fileURLWithPath: args[i])
    case "--driving-audio": i += 1; drivingAudio = URL(fileURLWithPath: args[i])
    case "--reference-audio": i += 1; referenceAudio = URL(fileURLWithPath: args[i])
    case "--prompt": i += 1; prompt = args[i]
    case "--motion-prompt": i += 1; motionPrompt = args[i]
    case "--width": i += 1; width = Int(args[i]) ?? 0
    case "--height": i += 1; height = Int(args[i]) ?? 0
    case "--short-side": i += 1; shortSide = Int(args[i]) ?? 288
    case "--frames": i += 1; frames = Int(args[i]) ?? 90
    case "--steps": i += 1; steps = Int(args[i]) ?? 4
    case "--schedule": i += 1; schedule = args[i]
    case "--sampler": i += 1; sampler = args[i]
    case "--video-shift": i += 1; videoShift = Double(args[i]) ?? 5.0
    case "--audio-shift": i += 1; audioShift = Double(args[i]) ?? 3.0
    case "--seed": i += 1; seed = UInt64(args[i]) ?? 42
    case "--upscale": i += 1; upscale = Int(args[i]) ?? 2
    case "--kv-bits": i += 1; kvBits = Int(args[i]) ?? 0
    case "--reuse-last-step-kv": reuseLastStepKV = true
    case "--condition-cache": i += 1; condCache = URL(fileURLWithPath: args[i])
    case "--output": i += 1; output = URL(fileURLWithPath: args[i])
    default: break
    }
    i += 1
  }

  guard let imgURL = image, let outURL = output else {
    throw LocAvatarError.message("h3_generate requires --image and --output")
  }
  let paths = try resolveH3Paths(modelRoot: models, ditOverride: dit, nanovsrOverride: nanovsr, vaeKind: vaeKind)
  if width <= 0 || height <= 0 {
    (width, height) = try MediaIO.resolvePortraitSize(url: imgURL, shortSide: shortSide, grid: 32)
  }
  let session = H3RealitaSessionMLX(paths: paths, conditionCacheDir: condCache, upscale: upscale)
  let (rgbData, _, audio32k, report) = try session.generate(
    imageURL: imgURL, width: width, height: height, frames: frames,
    drivingAudioURL: drivingAudio, referenceAudioURL: referenceAudio,
    prompt: prompt, motionPrompt: motionPrompt, steps: steps,
    schedule: schedule, sampler: sampler, videoShift: videoShift, audioShift: audioShift,
    seed: seed, reuseLastStepKV: reuseLastStepKV, kvBits: kvBits
  )
  let outSize = report["output_size"] as! [Int]
  var tmpWav: URL? = nil
  if let pcm = audio32k {
    let wURL = outURL.deletingPathExtension().appendingPathExtension("audio.wav")
    try MediaIO.writeWavF32(url: wURL, pcm: pcm, sampleRate: 32000)
    tmpWav = wURL
  }
  try MediaIO.writeMP4FromRGB24(
    rgbData: rgbData, width: outSize[0], height: outSize[1], fps: 24.0,
    outputURL: outURL, audioURL: tmpWav
  )
  if let w = tmpWav { try? FileManager.default.removeItem(at: w) }

  var fullReport = report
  fullReport["output_mp4"] = outURL.path
  if let jd = try? JSONSerialization.data(withJSONObject: fullReport, options: [.prettyPrinted]),
     let js = String(data: jd, encoding: .utf8) {
    print(js)
  }
}

public func runH3LiveWorkerCLI(args: [String]) throws {
  var models: URL? = nil
  var dit: URL? = nil
  var image: URL? = nil
  var avatarW = 288, avatarH = 480
  var nanovsr: URL? = nil
  var upscale = 2
  var outputDir: URL? = nil
  var prompt: String? = nil
  var steps = 4
  var reuseLastStepKV = false

  var i = 0
  while i < args.count {
    switch args[i] {
    case "--live-worker": break
    case "--model-root", "--models": i += 1; models = URL(fileURLWithPath: args[i])
    case "--dit": i += 1; dit = URL(fileURLWithPath: args[i])
    case "--image": i += 1; image = URL(fileURLWithPath: args[i])
    case "--avatar-size":
      i += 1; avatarW = Int(args[i]) ?? 288
      i += 1; avatarH = Int(args[i]) ?? 480
    case "--nanovsr": i += 1; nanovsr = URL(fileURLWithPath: args[i])
    case "--upscale": i += 1; upscale = Int(args[i]) ?? 2
    case "--output": i += 1; outputDir = URL(fileURLWithPath: args[i])
    case "--prompt": i += 1; prompt = args[i]
    case "--steps": i += 1; steps = Int(args[i]) ?? 4
    case "--reuse-last-step-kv": reuseLastStepKV = true
    default: break
    }
    i += 1
  }

  guard let imgURL = image else {
    throw LocAvatarError.message("h3_live_worker requires --image")
  }
  let paths = try resolveH3Paths(modelRoot: models, ditOverride: dit, nanovsrOverride: nanovsr)
  let useSR = (upscale > 1 && paths.nanovsr != nil)
  let outW = useSR ? avatarW * upscale : avatarW
  let outH = useSR ? avatarH * upscale : avatarH
  let cacheDir = outputDir?.appendingPathComponent("h3_cond_cache")
  let session = H3RealitaSessionMLX(paths: paths, conditionCacheDir: cacheDir, upscale: useSR ? upscale : 1)

  logStderr("[h3-swift-live-worker] Warming H3 Swift MLX live worker: base=\(avatarW)x\(avatarH) out=\(outW)x\(outH)")
  _ = try session.prepareConditions(
    imageURL: imgURL,
    prompt: prompt ?? officialRefA2VGlobalPrompt,
    motionPrompt: officialRefA2VMotionPrompt,
    seed: 42
  )
  _ = try session.ensureDiTLoaded()
  _ = try session.ensureDecodersLoaded(needAudio: false)
  logStderr("[h3-swift-live-worker] Ready")

  let fps = 24
  let pcmRate = 48000
  let pcmSamplesPerFrame = pcmRate / fps // 2000
  let maxWindowFrames = 12

  try writeJSONLineStdoutH3([
    "event": "ready", "width": outW, "height": outH,
    "fps": fps, "sample_rate": pcmRate, "channels": 2,
  ])

  while let rawLine = readLine(strippingNewline: true) {
    let line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
    if line.isEmpty { continue }
    guard let req = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else { continue }
    let cmd = (req["cmd"] as? String) ?? (req["command"] as? String) ?? "generate"
    if ["quit", "exit", "shutdown"].contains(cmd) { break }
    if req["cancel"] != nil { continue }

    let reqID: Any = req["id"] ?? ""
    let audioStr = req["audio"] as? String
    let quiet = ((req["quiet"] as? Bool) ?? false) || (audioStr == nil) || (audioStr?.isEmpty == true)
    var duration = (req["duration"] as? NSNumber)?.doubleValue ?? 0.0
    let seedRaw = (req["seed"] as? NSNumber)?.int64Value ?? 42
    let seed = UInt64(bitPattern: seedRaw)

    let t0 = CFAbsoluteTimeGetCurrent()
    let pcm48k: [[Float]]
    let audioURL: URL
    if quiet {
      duration = max(1.0, duration > 0 ? duration : 3.0)
      let n48 = Int((duration * Double(pcmRate)).rounded())
      pcm48k = [[Float](repeating: 0, count: n48), [Float](repeating: 0, count: n48)]
      let n32 = Int((duration * 32000.0).rounded())
      let silentDir = outputDir ?? URL(fileURLWithPath: NSTemporaryDirectory())
      let silentWav = silentDir.appendingPathComponent("h3_silent_\(reqID).wav")
      try MediaIO.writeWavF32(url: silentWav, pcm: [[Float](repeating: 0, count: n32), [Float](repeating: 0, count: n32)], sampleRate: 32000)
      audioURL = silentWav
    } else {
      audioURL = URL(fileURLWithPath: audioStr!)
      let (loaded, nSamp) = try MediaIO.loadAudioPCMF32(url: audioURL, sampleRate: pcmRate, channels: 2, duration: duration > 0 ? duration : nil)
      pcm48k = loaded
      if duration <= 0 {
        duration = max(1.0, Double(nSamp) / Double(pcmRate))
      }
    }
    let targetFrames = max(22, Int((duration * Double(fps)).rounded()))

    let ch0 = pcm48k.first ?? []
    let ch1 = pcm48k.count > 1 ? pcm48k[1] : ch0
    var pcmS16 = [Int16](repeating: 0, count: ch0.count * 2)
    for idx in 0..<ch0.count {
      let l = max(-32768.0, min(32767.0, (Double(ch0[idx]) * 32767.0).rounded()))
      let r = max(-32768.0, min(32767.0, (Double(idx < ch1.count ? ch1[idx] : ch0[idx]) * 32767.0).rounded()))
      pcmS16[idx * 2 + 0] = Int16(l).littleEndian
      pcmS16[idx * 2 + 1] = Int16(r).littleEndian
    }

    var emitted = 0
    let frameBytes = outW * outH * 3

    _ = try session.generate(
      imageURL: imgURL, width: avatarW, height: avatarH, frames: targetFrames,
      drivingAudioURL: audioURL, prompt: prompt, steps: steps, seed: seed,
      reuseLastStepKV: reuseLastStepKV,
      onChunkRGB: { _, rgbData, rgbCount in
        let rem = targetFrames - emitted
        if rem <= 0 { return }
        let usable = min(rgbCount, rem)
        var pos = 0
        while pos < usable {
          let cnt = min(maxWindowFrames, usable - pos)
          let subRGB = rgbData.subdata(in: (pos * frameBytes)..<((pos + cnt) * frameBytes))
          let sStart = emitted * pcmSamplesPerFrame
          var pcmBuf = [Int16](repeating: 0, count: cnt * pcmSamplesPerFrame * 2)
          let totalStereo = pcmS16.count / 2
          if sStart < totalStereo {
            let avail = min(totalStereo - sStart, cnt * pcmSamplesPerFrame)
            for k in 0..<(avail * 2) {
              pcmBuf[k] = pcmS16[sStart * 2 + k]
            }
          }
          let pcmBytes = pcmBuf.withUnsafeBufferPointer { Data(buffer: $0) }
          try writeJSONLineStdoutH3([
            "event": "frames", "id": reqID, "count": cnt,
            "width": outW, "height": outH,
            "rgb_bytes": subRGB.count, "pcm_bytes": pcmBytes.count,
          ])
          FileHandle.standardOutput.write(subRGB)
          FileHandle.standardOutput.write(pcmBytes)
          emitted += cnt
          pos += cnt
        }
      }
    )

    let dt = CFAbsoluteTimeGetCurrent() - t0
    try writeJSONLineStdoutH3([
      "event": "done", "id": reqID, "frames": emitted, "seconds": (dt * 1000).rounded() / 1000.0,
    ])
  }
}
