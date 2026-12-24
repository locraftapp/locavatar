import Foundation
import LocAvatarCore
import MLX
import MLXFast
import MLXNN

public let viduHeadAudio = 8
public let viduBodyAudio = 25
public let viduBodyFrames = 3

public struct RotaryPhasesMLX {
  public let cos: MLXArray   // [N, dim/2] float32
  public let sin: MLXArray   // [N, dim/2] float32
  public let widths: [Int]
}

public struct KVMLX {
  public let key: MLXArray   // [N, H, D] bf16
  public let value: MLXArray // [N, H, D] bf16
}

public struct ChunkKVMLX {
  public let video: [KVMLX]
  public let audio: [KVMLX]
}

public struct ConditionsMLX {
  public let reference: KVMLX?
  public let audio: KVMLX
  public let caption: KVMLX
}

public func makeRotaryPhases(positions: [MLXArray], widths: [Int], mode: String) -> RotaryPhasesMLX {
  var tables: [MLXArray] = []
  tables.reserveCapacity(widths.count)
  for (pos, width) in zip(positions, widths) {
    let pair = MLXArray(0..<(width / 2)).asType(.float32)
    let freq: MLXArray
    if mode == "exp2" {
      freq = pow(MLXArray(Float(2.0)), (Float(-16.0) * pair) * Float(1.0 / Double(width)))
    } else if mode == "exp" {
      freq = exp((Float(-2.0) * pair) * Float(log(256.0) / Double(width)))
    } else {
      freq = pow(MLXArray(Float(256.0)), (Float(-2.0) * pair) * Float(1.0 / Double(width)))
    }
    tables.append(pos.expandedDimensions(axis: 1) * freq.expandedDimensions(axis: 0))
  }
  let angle = concatenated(tables, axis: -1)
  return RotaryPhasesMLX(cos: cos(angle), sin: sin(angle), widths: widths)
}

public func videoRotaryMLX(
  grids: [(Int, Int, Int)],
  start: Int,
  headDim: Int,
  mode: String = "exp2",
  pinned: Bool = false
) -> RotaryPhasesMLX {
  let widths = [headDim / 4, 3 * headDim / 8, 3 * headDim / 8]
  var tList: [MLXArray] = []
  var hList: [MLXArray] = []
  var wList: [MLXArray] = []
  var cur = start
  for (frames, height, width) in grids {
    let total = frames * height * width
    if total == 0 { cur += frames; continue }
    let tok = MLXArray(0..<total).asType(.int32)
    let fPos = pinned ? MLXArray.zeros([total], dtype: .int32) : (floorDivide(tok, height * width) + Int32(cur))
    let hPos = floorDivide(tok, width) % Int32(height)
    let wPos = tok % Int32(width)
    tList.append(fPos.asType(.float32))
    hList.append(hPos.asType(.float32))
    wList.append(wPos.asType(.float32))
    cur += frames
  }
  let axes = [tList, hList, wList].map { list -> MLXArray in
    list.isEmpty ? MLXArray.zeros([0], dtype: .float32) : concatenated(list, axis: 0)
  }
  return makeRotaryPhases(positions: axes, widths: widths, mode: mode)
}

public func temporalRotaryMLX(
  start: Int,
  length: Int,
  dim: Int,
  mode: String = "exp2",
  interpolation: Double = 1.0
) -> RotaryPhasesMLX {
  let pos: MLXArray
  if length <= 0 {
    pos = MLXArray.zeros([0], dtype: .float32)
  } else {
    pos = MLXArray(start..<(start + length)).asType(.float32) * Float(1.0 / interpolation)
  }
  return makeRotaryPhases(positions: [pos], widths: [dim], mode: mode)
}

public func applyRotaryMLX(_ x: MLXArray, phases: RotaryPhasesMLX) -> MLXArray {
  let xf = x.asType(.float32)
  let outDT = x.dtype
  let cosAll = phases.cos
  let sinAll = phases.sin
  let widths = phases.widths

  if x.ndim == 3 && x.dim(-1) == 128 {
    let c = cosAll.expandedDimensions(axis: 1)
    let s = sinAll.expandedDimensions(axis: 1)
    if widths == [32, 48, 48] {
      let l0 = xf[0..., 0..., 0..<16] * c[0..., 0..., 0..<16] - xf[0..., 0..., 16..<32] * s[0..., 0..., 0..<16]
      let r0 = xf[0..., 0..., 16..<32] * c[0..., 0..., 0..<16] + xf[0..., 0..., 0..<16] * s[0..., 0..., 0..<16]
      let l1 = xf[0..., 0..., 32..<56] * c[0..., 0..., 16..<40] - xf[0..., 0..., 56..<80] * s[0..., 0..., 16..<40]
      let r1 = xf[0..., 0..., 56..<80] * c[0..., 0..., 16..<40] + xf[0..., 0..., 32..<56] * s[0..., 0..., 16..<40]
      let l2 = xf[0..., 0..., 80..<104] * c[0..., 0..., 40..<64] - xf[0..., 0..., 104..<128] * s[0..., 0..., 40..<64]
      let r2 = xf[0..., 0..., 104..<128] * c[0..., 0..., 40..<64] + xf[0..., 0..., 80..<104] * s[0..., 0..., 40..<64]
      return concatenated([l0, r0, l1, r1, l2, r2], axis: -1).asType(outDT)
    } else if widths == [32] {
      let l0 = xf[0..., 0..., 0..<16] * c - xf[0..., 0..., 16..<32] * s
      let r0 = xf[0..., 0..., 16..<32] * c + xf[0..., 0..., 0..<16] * s
      return concatenated([l0.asType(outDT), r0.asType(outDT), x[0..., 0..., 32...]], axis: -1)
    }
  }

  var pieces: [MLXArray] = []
  var offset = 0
  for width in widths {
    let half = width / 2
    let first = xf[.ellipsis, offset..<(offset + half)]
    let second = xf[.ellipsis, (offset + half)..<(offset + width)]
    var c = cosAll[0..., (offset / 2)..<(offset / 2 + half)]
    var s = sinAll[0..., (offset / 2)..<(offset / 2 + half)]
    if x.ndim == 3 {
      c = c.expandedDimensions(axis: 1)
      s = s.expandedDimensions(axis: 1)
    } else if x.ndim == 4 {
      c = c.expandedDimensions(axes: [0, 1])
      s = s.expandedDimensions(axes: [0, 1])
    }
    pieces.append((first * c - second * s).asType(outDT))
    pieces.append((second * c + first * s).asType(outDT))
    offset += width
  }
  if offset < x.dim(-1) {
    pieces.append(x[.ellipsis, offset...].asType(outDT))
  }
  return concatenated(pieces, axis: -1)
}

@inline(__always)
public func viduSwigluAct(_ h: MLXArray) -> MLXArray {
  let half = h.dim(-1) / 2
  let gate = h[.ellipsis, 0..<half].asType(.float32)
  let up = h[.ellipsis, half...].asType(.float32)
  return (siluExact(gate) * up).asType(h.dtype)
}

@inline(__always)
public func viduRMSRes(_ x: MLXArray, branch: MLXArray, gate: MLXArray) -> MLXArray {
  x + MLXFast.rmsNorm(branch, weight: gate.asType(branch.dtype), eps: 1e-6)
}

@inline(__always)
public func viduRMSNorm(_ x: MLXArray, weight: MLXArray, eps: Float = 1e-6) -> MLXArray {
  MLXFast.rmsNorm(x, weight: weight.asType(x.dtype), eps: eps)
}

public func viduTimestepEmbedding(
  t: Double,
  lin1: MLXLinearLayer,
  lin2: MLXLinearLayer,
  fp32Silu: Bool = true
) -> MLXArray {
  let idx = MLXArray(0..<128).asType(.float32)
  let freq = exp(Float(-log(10000.0)) * idx / Float(128.0))
  let phase = Float(t * 1000.0) * freq
  let feat = concatenated([cos(phase), sin(phase)], axis: -1).expandedDimensions(axis: 0).asType(.bfloat16)
  var h = lin1(feat)
  h = fp32Silu ? siluExact(h.asType(.float32)).asType(.bfloat16) : siluExact(h)
  return lin2(h)
}

private func evalBackboneAdamod(tEmb: MLXArray, modProj: MLXLinearLayer) -> MLXArray {
  let h = siluExact(tEmb.asType(.float32)).asType(.bfloat16)
  let out = modProj(h).reshaped([4, -1])
  let s0 = Float(1.0) + out[0]
  let g0 = tanh(out[1])
  let s1 = Float(1.0) + out[2]
  let g1 = tanh(out[3])
  return stacked([s0, g0, s1, g1], axis: 0)
}

private final class BackboneBlockMLX {
  let last: Bool
  let heads: Int
  let headDim: Int

  let xQKV: MLXLinearLayer
  let aQKV: MLXLinearLayer
  let cQKV: MLXLinearLayer
  let xProj: MLXLinearLayer
  let aProj: MLXLinearLayer
  let cProj: MLXLinearLayer?

  let qLN: MLXArray
  let kLN: MLXArray
  let aQLN: MLXArray
  let aKLN: MLXArray
  let cQLN: MLXArray
  let cKLN: MLXArray
  let rEmbed: MLXArray?

  let xFC1: MLXLinearLayer
  let xFC2: MLXLinearLayer
  let aFC1: MLXLinearLayer
  let aFC2: MLXLinearLayer
  let cFC1: MLXLinearLayer?
  let cFC2: MLXLinearLayer?

  let xMod: MLXArray // [4, 4, hidden] bf16
  let aMod: MLXArray // [4, hidden] bf16
  let cMod: MLXArray // [4, hidden] bf16

  init(
    store: CheckpointStore,
    idx: Int,
    heads: Int,
    headDim: Int,
    last: Bool,
    tEmbs: [MLXArray]?,
    bits: Int,
    groupSize: Int
  ) throws {
    self.last = last
    self.heads = heads
    self.headDim = headDim
    let p = "vidu_blocks.\(idx)"

    self.xQKV = try loadLinearFromStore(store, prefix: "\(p).self_attention.x_qkv", defaultBits: bits, defaultGroupSize: groupSize)
    self.aQKV = try loadLinearFromStore(store, prefix: "\(p).self_attention.a_qkv", defaultBits: bits, defaultGroupSize: groupSize)
    self.cQKV = try loadLinearFromStore(store, prefix: "\(p).self_attention.c_qkv", defaultBits: bits, defaultGroupSize: groupSize)
    self.xProj = try loadLinearFromStore(store, prefix: "\(p).self_attention.x_proj", defaultBits: bits, defaultGroupSize: groupSize)
    self.aProj = try loadLinearFromStore(store, prefix: "\(p).self_attention.a_proj", defaultBits: bits, defaultGroupSize: groupSize)
    self.cProj = last ? nil : try loadLinearFromStore(store, prefix: "\(p).self_attention.c_proj", defaultBits: bits, defaultGroupSize: groupSize)

    self.qLN = try store.getMLX("\(p).self_attention.q_layernorm.weight", dtype: .bfloat16)
    self.kLN = try store.getMLX("\(p).self_attention.k_layernorm.weight", dtype: .bfloat16)
    self.aQLN = try store.getMLX("\(p).self_attention.a_q_layernorm.weight", dtype: .bfloat16)
    self.aKLN = try store.getMLX("\(p).self_attention.a_k_layernorm.weight", dtype: .bfloat16)
    self.cQLN = try store.getMLX("\(p).self_attention.c_q_layernorm.weight", dtype: .bfloat16)
    self.cKLN = try store.getMLX("\(p).self_attention.c_k_layernorm.weight", dtype: .bfloat16)
    self.rEmbed = store.contains("\(p).self_attention.r_embed.weight")
      ? try store.getMLX("\(p).self_attention.r_embed.weight", dtype: .bfloat16) : nil

    self.xFC1 = try loadLinearFromStore(store, prefix: "\(p).x_mlp.linear_fc1", defaultBits: bits, defaultGroupSize: groupSize)
    self.xFC2 = try loadLinearFromStore(store, prefix: "\(p).x_mlp.linear_fc2", defaultBits: bits, defaultGroupSize: groupSize)
    self.aFC1 = try loadLinearFromStore(store, prefix: "\(p).a_mlp.linear_fc1", defaultBits: bits, defaultGroupSize: groupSize)
    self.aFC2 = try loadLinearFromStore(store, prefix: "\(p).a_mlp.linear_fc2", defaultBits: bits, defaultGroupSize: groupSize)
    self.cFC1 = last ? nil : try loadLinearFromStore(store, prefix: "\(p).c_mlp.linear_fc1", defaultBits: bits, defaultGroupSize: groupSize)
    self.cFC2 = last ? nil : try loadLinearFromStore(store, prefix: "\(p).c_mlp.linear_fc2", defaultBits: bits, defaultGroupSize: groupSize)

    if store.contains("\(p).x_modulation") {
      self.xMod = try store.getMLX("\(p).x_modulation", dtype: .bfloat16)
      self.aMod = try store.getMLX("\(p).a_modulation", dtype: .bfloat16)
      self.cMod = try store.getMLX("\(p).c_modulation", dtype: .bfloat16)
    } else {
      guard let embs = tEmbs else {
        throw LocAvatarError.message("Missing timestep embeddings for AdaLN folding at block \(idx)")
      }
      let xm = try loadLinearFromStore(store, prefix: "\(p).x_adamod.modulate_proj", defaultBits: bits, defaultGroupSize: groupSize)
      self.xMod = stacked(embs.map { evalBackboneAdamod(tEmb: $0, modProj: xm) }, axis: 0)
      eval(self.xMod)
      let am = try loadLinearFromStore(store, prefix: "\(p).a_adamod.modulate_proj", defaultBits: bits, defaultGroupSize: groupSize)
      self.aMod = evalBackboneAdamod(tEmb: embs[0], modProj: am)
      eval(self.aMod)
      let cm = try loadLinearFromStore(store, prefix: "\(p).c_adamod.modulate_proj", defaultBits: bits, defaultGroupSize: groupSize)
      self.cMod = evalBackboneAdamod(tEmb: embs[0], modProj: cm)
      eval(self.cMod)
    }

    eval(
      xQKV.weight, aQKV.weight, cQKV.weight,
      xProj.weight, aProj.weight,
      xFC1.weight, xFC2.weight,
      aFC1.weight, aFC2.weight,
      xMod, aMod, cMod
    )
  }

  private static func sdpaNHD(q: MLXArray, k: MLXArray, v: MLXArray) -> MLXArray {
    let q4 = q.transposed(1, 0, 2).expandedDimensions(axis: 0)
    let k4 = k.transposed(1, 0, 2).expandedDimensions(axis: 0)
    let v4 = v.transposed(1, 0, 2).expandedDimensions(axis: 0)
    let scale = Float(1.0 / sqrt(Double(q.dim(-1))))
    let out = MLXFast.scaledDotProductAttention(queries: q4, keys: k4, values: v4, scale: scale, mask: nil)
    let out3 = out[0].transposed(1, 0, 2)
    return out3.reshaped([out3.dim(0), -1])
  }

  func prepareConditions(
    caption captionIn: MLXArray,
    audio audioIn: MLXArray,
    audioHistory: [KVMLX],
    audioRope: RotaryPhasesMLX,
    audioHistoryRope: RotaryPhasesMLX
  ) -> (MLXArray, MLXArray, ConditionsMLX, KVMLX) {
    let cs = cMod[0], cg = cMod[1], cms = cMod[2], cmg = cMod[3]
    let aas = aMod[0], ag = aMod[1], ams = aMod[2], amg = aMod[3]

    let cIn = viduRMSNorm(captionIn, weight: cs)
    let aIn = viduRMSNorm(audioIn, weight: aas)

    let cqkv = cQKV(cIn).reshaped([-1, heads, 3, headDim])
    let cq = viduRMSNorm(cqkv[0..., 0..., 0, 0...], weight: cQLN)
    let ck = viduRMSNorm(cqkv[0..., 0..., 1, 0...], weight: cKLN)
    let cv = cqkv[0..., 0..., 2, 0...]

    var captionOut: MLXArray? = nil
    if let cp = cProj {
      captionOut = cp(Self.sdpaNHD(q: cq, k: ck, v: cv))
    }

    let aqkv = aQKV(aIn).reshaped([-1, heads, 3, headDim])
    var aq = viduRMSNorm(aqkv[0..., 0..., 0, 0...], weight: aQLN)
    var ak = viduRMSNorm(aqkv[0..., 0..., 1, 0...], weight: aKLN)
    let av = aqkv[0..., 0..., 2, 0...]
    let rawAudio = KVMLX(key: ak, value: av)

    aq = applyRotaryMLX(aq, phases: audioRope)
    ak = applyRotaryMLX(ak, phases: audioRope)
    let audioKV = KVMLX(key: ak, value: av)

    var kParts: [MLXArray] = []
    var vParts: [MLXArray] = []
    if !audioHistory.isEmpty {
      let hk = concatenated(audioHistory.map { $0.key }, axis: 0)
      let hv = concatenated(audioHistory.map { $0.value }, axis: 0)
      kParts.append(applyRotaryMLX(hk, phases: audioHistoryRope))
      vParts.append(hv)
    }
    kParts.append(ak); kParts.append(ck)
    vParts.append(av); vParts.append(cv)
    let audioOut = aProj(Self.sdpaNHD(q: aq, k: concatenated(kParts, axis: 0), v: concatenated(vParts, axis: 0)))

    var caption = captionIn
    if let fc1 = cFC1, let fc2 = cFC2, let co = captionOut {
      caption = viduRMSRes(caption, branch: co, gate: cg)
      caption = viduRMSRes(caption, branch: fc2(viduSwigluAct(fc1(viduRMSNorm(caption, weight: cms)))), gate: cmg)
    }

    var audio = viduRMSRes(audioIn, branch: audioOut, gate: ag)
    audio = viduRMSRes(audio, branch: aFC2(viduSwigluAct(aFC1(viduRMSNorm(audio, weight: ams)))), gate: amg)

    return (caption, audio, ConditionsMLX(reference: nil, audio: audioKV, caption: KVMLX(key: ck, value: cv)), rawAudio)
  }

  func forwardVideo(
    video videoIn: MLXArray,
    step: Int,
    cond: ConditionsMLX,
    videoHistory: [KVMLX],
    videoRope: RotaryPhasesMLX,
    historyRope: RotaryPhasesMLX
  ) -> (MLXArray, KVMLX) {
    let scale = xMod[step, 0]
    let gate = xMod[step, 1]
    let mlpScale = xMod[step, 2]
    let mlpGate = xMod[step, 3]

    let vIn = viduRMSNorm(videoIn, weight: scale)
    let qkv = xQKV(vIn).reshaped([-1, heads, 3, headDim])
    var q = viduRMSNorm(qkv[0..., 0..., 0, 0...], weight: qLN)
    var k = viduRMSNorm(qkv[0..., 0..., 1, 0...], weight: kLN)
    let v = qkv[0..., 0..., 2, 0...]
    let current = KVMLX(key: k, value: v)

    q = applyRotaryMLX(q, phases: videoRope)
    k = applyRotaryMLX(k, phases: videoRope)
    let ident: MLXArray? = rEmbed != nil ? rEmbed![0] : nil
    if let id = ident {
      q = q + id
      k = k + id
    }

    var kParts: [MLXArray] = []
    var vParts: [MLXArray] = []
    if let ref = cond.reference {
      kParts.append(ref.key); vParts.append(ref.value)
    }
    if !videoHistory.isEmpty {
      var hk = concatenated(videoHistory.map { $0.key }, axis: 0)
      let hv = concatenated(videoHistory.map { $0.value }, axis: 0)
      hk = applyRotaryMLX(hk, phases: historyRope)
      if let id = ident { hk = hk + id }
      kParts.append(hk)
      vParts.append(hv)
    }
    kParts.append(k); kParts.append(cond.audio.key); kParts.append(cond.caption.key)
    vParts.append(v); vParts.append(cond.audio.value); vParts.append(cond.caption.value)

    let attnOut = xProj(Self.sdpaNHD(q: q, k: concatenated(kParts, axis: 0), v: concatenated(vParts, axis: 0)))
    var video = viduRMSRes(videoIn, branch: attnOut, gate: gate)
    video = viduRMSRes(video, branch: xFC2(viduSwigluAct(xFC1(viduRMSNorm(video, weight: mlpScale)))), gate: mlpGate)
    return (video, current)
  }
}

public struct BackboneRequestMLX {
  public let prompt: MLXArray?           // [1, L, 3584] bf16
  public let audioRef: MLXArray          // [1, 64, Ta]
  public let speechCond: MLXArray        // [1, 768, Ta]
  public let resolution: (Int, Int)      // (backboneH, backboneW)
  public let duration: Double
  public let seed: UInt64
  public let condVideoLatent: MLXArray?  // [1, 48, 1, H/16, W/16]
  public let mode: String                // "prefill" or "decode"

  public init(
    prompt: MLXArray?,
    audioRef: MLXArray,
    speechCond: MLXArray,
    resolution: (Int, Int),
    duration: Double,
    seed: UInt64 = 42,
    condVideoLatent: MLXArray? = nil,
    mode: String = "prefill"
  ) {
    self.prompt = prompt
    self.audioRef = audioRef
    self.speechCond = speechCond
    self.resolution = resolution
    self.duration = duration
    self.seed = seed
    self.condVideoLatent = condVideoLatent
    self.mode = mode
  }
}

/// Pure-Swift MLX Vidu-S3 Avatar Mini 24-Layer Dense Backbone with AdaLN folding & GPU KV cache.
public final class ViduS3BackboneMLX {
  public let hiddenSize: Int
  public let videoChannels: Int
  public let numHeads: Int
  public let headDim: Int
  public let numLayers: Int
  public let ropeInterp: Double
  public let timesteps: [Double] = [0.0, 0.75, 0.953125, 1.0]
  public let sinkChunks = 2
  public let windowChunks = 5
  public let sinkClean = true

  private let patchEmbedLin: MLXLinearLayer
  private let patchEmbedLN: MLXArray
  private let aEmbedLin: MLXLinearLayer
  private let aEmbedLN: MLXArray
  private let cYProj: MLXLinearLayer
  private let finalLin: MLXLinearLayer
  private let finalScale: MLXArray
  private let blocks: [BackboneBlockMLX]

  private var cache: [ChunkKVMLX] = []
  private var chunkIndex: Int = 0
  private var grid: (Int, Int)? = nil
  private var cachedCaption: MLXArray? = nil
  private var rng: SeededRNG? = nil

  public init(checkpointURL: URL) throws {
    var isDir: ObjCBool = false
    FileManager.default.fileExists(atPath: checkpointURL.path, isDirectory: &isDir)
    let cfgURL = isDir.boolValue
      ? checkpointURL.appendingPathComponent("config.json")
      : checkpointURL.deletingPathExtension().appendingPathExtension("json")
    let cfgData = try Data(contentsOf: cfgURL)
    guard let cfg = try JSONSerialization.jsonObject(with: cfgData) as? [String: Any] else {
      throw LocAvatarError.message("Invalid Backbone config.json at \(cfgURL.path)")
    }
    self.hiddenSize = (cfg["hidden_size"] as? Int) ?? 4096
    self.videoChannels = (cfg["video_channels"] as? Int) ?? 48
    self.numHeads = (cfg["num_attention_heads"] as? Int) ?? 32
    self.headDim = hiddenSize / numHeads
    self.numLayers = (cfg["num_layers"] as? Int) ?? 24
    self.ropeInterp = (cfg["rope_interpolate_factor"] as? Double) ?? 1.0
    let qcfg = cfg["quantization"] as? [String: Any] ?? [:]
    let bits = (qcfg["bits"] as? Int) ?? 8
    let groupSize = (qcfg["group_size"] as? Int) ?? 64

    let store = try CheckpointStore(url: checkpointURL)
    self.patchEmbedLin = try loadLinearFromStore(store, prefix: "patch_embed.0", defaultBits: bits, defaultGroupSize: groupSize)
    self.patchEmbedLN = try store.getMLX("patch_embed.1.weight", dtype: .float32)
    self.aEmbedLin = try loadLinearFromStore(store, prefix: "a_embed.0", defaultBits: bits, defaultGroupSize: groupSize)
    self.aEmbedLN = try store.getMLX("a_embed.1.weight", dtype: .float32)
    self.cYProj = try loadLinearFromStore(store, prefix: "c_embed.y_proj", defaultBits: bits, defaultGroupSize: groupSize)
    self.finalLin = try loadLinearFromStore(store, prefix: "final_layer.linear", defaultBits: bits, defaultGroupSize: groupSize)

    var tEmbs: [MLXArray]? = nil
    if store.contains("final_layer.scale") {
      self.finalScale = try store.getMLX("final_layer.scale", dtype: .bfloat16)
    } else {
      let tl1 = try loadLinearFromStore(store, prefix: "timestep_embed.linear1", defaultBits: bits, defaultGroupSize: groupSize)
      let tl2 = try loadLinearFromStore(store, prefix: "timestep_embed.linear2", defaultBits: bits, defaultGroupSize: groupSize)
      let embs = timesteps.map { viduTimestepEmbedding(t: $0, lin1: tl1, lin2: tl2, fp32Silu: true) }
      eval(embs)
      tEmbs = embs
      let flMod = try loadLinearFromStore(store, prefix: "final_layer.adaln_modulation.1", defaultBits: bits, defaultGroupSize: groupSize)
      self.finalScale = concatenated(embs.map { Float(1.0) + flMod(siluExact($0.asType(.float32)).asType(.bfloat16)) }, axis: 0)
      eval(self.finalScale)
    }

    var blks: [BackboneBlockMLX] = []
    blks.reserveCapacity(numLayers)
    for i in 0..<numLayers {
      blks.append(try BackboneBlockMLX(
        store: store, idx: i, heads: numHeads, headDim: headDim,
        last: (i == numLayers - 1), tEmbs: tEmbs, bits: bits, groupSize: groupSize
      ))
    }
    self.blocks = blks
    Memory.clearCache()
    reset()
  }

  public func reset() {
    cache = []
    chunkIndex = 0
    grid = nil
    cachedCaption = nil
    rng = nil
  }

  private func prepareAudioSlice(_ audioRef: MLXArray, _ speechCond: MLXArray, chunk: Int) -> (MLXArray, MLXArray) {
    let start = chunk == 0 ? 0 : viduHeadAudio + (chunk - 1) * viduBodyAudio
    let count = chunk == 0 ? viduHeadAudio : viduBodyAudio
    let dac = audioRef[0, 0..., start..<(start + count)].transposed(1, 0).asType(.bfloat16)
    let sp = speechCond[0, 0..., start..<(start + count)].transposed(1, 0).asType(.bfloat16)
    return (dac, concatenated([dac, sp], axis: -1))
  }

  private func forwardVideo(
    videoTokens: MLXArray,
    step: Int,
    conditions: [ConditionsMLX],
    cache: [ChunkKVMLX],
    videoRope: RotaryPhasesMLX,
    historyRope: RotaryPhasesMLX,
    write: Bool
  ) -> (MLXArray?, [KVMLX]?) {
    var h = viduRMSNorm(patchEmbedLin(videoTokens), weight: patchEmbedLN)
    var newVideo: [KVMLX]? = write ? [] : nil
    for (i, block) in blocks.enumerated() {
      let histI = cache.map { $0.video[i] }
      let (hNext, kv) = block.forwardVideo(
        video: h, step: step, cond: conditions[i],
        videoHistory: histI, videoRope: videoRope, historyRope: historyRope
      )
      h = hNext
      if write { newVideo?.append(kv) }
    }
    if step == 0 {
      if let nv = newVideo {
        eval(nv.flatMap { [$0.key, $0.value] })
      }
      return (nil, newVideo)
    }
    let vel = finalLin(viduRMSNorm(h, weight: finalScale[step])).asType(.float32)
    if let nv = newVideo {
      var toEval: [MLXArray] = [vel]
      for kv in nv { toEval.append(kv.key); toEval.append(kv.value) }
      eval(toEval)
    } else {
      eval(vel)
    }
    return (vel, newVideo)
  }

  /// Run one prefill or 3-latent-frame decode chunk. Returns `[1, 48, F, lh, lw]` float32.
  public func infer(_ req: BackboneRequestMLX) throws -> MLXArray {
    let prefill = (req.mode == "prefill")
    let curGrid: (Int, Int)
    let chunk: Int
    let frames: Int
    var curCache: [ChunkKVMLX]

    if prefill {
      guard let head = req.condVideoLatent else {
        throw LocAvatarError.message("Prefill requires condVideoLatent")
      }
      curGrid = (req.resolution.0 / 16, req.resolution.1 / 16)
      guard head.shape == [1, videoChannels, 1, curGrid.0, curGrid.1] else {
        throw LocAvatarError.message("Expected head latent [1, \(videoChannels), 1, \(curGrid.0), \(curGrid.1)], got \(head.shape)")
      }
      self.rng = SeededRNG(seed: req.seed)
      chunk = 0
      frames = 1
      curCache = []
    } else {
      guard let g = self.grid, self.rng != nil else {
        throw LocAvatarError.message("Decode called before prefill")
      }
      curGrid = g
      chunk = self.chunkIndex
      frames = viduBodyFrames
      curCache = self.cache
    }

    guard let caption = (req.prompt != nil ? req.prompt![0].asType(.bfloat16) : cachedCaption) else {
      throw LocAvatarError.message("Missing caption embedding")
    }
    let (dac, audio) = prepareAudioSlice(req.audioRef, req.speechCond, chunk: chunk)

    let (lh, lw) = curGrid
    let historyFrames = curCache.reduce(0) { $0 + $1.video[0].key.dim(0) } / (lh * lw)
    let historyAudio = curCache.reduce(0) { $0 + $1.audio[0].key.dim(0) }

    let historyRope = videoRotaryMLX(grids: [(historyFrames, lh, lw)], start: 0, headDim: headDim, mode: "exp2")
    let videoRope = videoRotaryMLX(grids: [(frames, lh, lw)], start: historyFrames, headDim: headDim, mode: "exp2")
    let audioRope = temporalRotaryMLX(start: historyAudio, length: dac.dim(0), dim: headDim / 4, mode: "exp2", interpolation: ropeInterp)
    let audioHistoryRope = temporalRotaryMLX(start: 0, length: historyAudio, dim: headDim / 4, mode: "exp2", interpolation: ropeInterp)

    var captionTokens = cYProj(caption)
    var audioTokens = viduRMSNorm(aEmbedLin(audio), weight: aEmbedLN)
    var conditions: [ConditionsMLX] = []
    var newAudio: [KVMLX] = []
    conditions.reserveCapacity(numLayers)
    newAudio.reserveCapacity(numLayers)
    for (i, block) in blocks.enumerated() {
      let histA = curCache.map { $0.audio[i] }
      let (cNext, aNext, cond, rawA) = block.prepareConditions(
        caption: captionTokens, audio: audioTokens,
        audioHistory: histA, audioRope: audioRope, audioHistoryRope: audioHistoryRope
      )
      captionTokens = cNext
      audioTokens = aNext
      conditions.append(cond)
      newAudio.append(rawA)
    }
    eval(newAudio.flatMap { [$0.key, $0.value] })

    let videoOut: MLXArray
    var newVideo: [KVMLX]? = nil
    if prefill {
      let head = req.condVideoLatent!
      let headTok = head[0, 0..., 0, 0..., 0...].reshaped([videoChannels, -1]).transposed(1, 0).asType(.bfloat16)
      let (_, nv) = forwardVideo(
        videoTokens: headTok, step: 0, conditions: conditions, cache: curCache,
        videoRope: videoRope, historyRope: historyRope, write: true
      )
      newVideo = nv
      videoOut = headTok.asType(.float32)
    } else {
      var video = rng!.normalArray(shape: [frames * lh * lw, videoChannels], dtype: .float32)
      let cleanSink = sinkClean && (chunk < sinkChunks)
      for step in stride(from: timesteps.count - 1, through: 1, by: -1) {
        let sT = timesteps[step - 1]
        let tT = timesteps[step]
        let (velOpt, maybeKV) = forwardVideo(
          videoTokens: video.asType(.bfloat16), step: step, conditions: conditions, cache: curCache,
          videoRope: videoRope, historyRope: historyRope, write: (!cleanSink && step == 1)
        )
        video = video + velOpt! * Float(sT - tT)
        if let kv = maybeKV { newVideo = kv }
      }
      if cleanSink {
        let (_, nv) = forwardVideo(
          videoTokens: video.asType(.bfloat16), step: 0, conditions: conditions, cache: curCache,
          videoRope: videoRope, historyRope: historyRope, write: true
        )
        newVideo = nv
      }
      videoOut = video
    }

    guard let nvFinal = newVideo else {
      throw LocAvatarError.message("Backbone failed to produce KV cache")
    }
    curCache.append(ChunkKVMLX(video: nvFinal, audio: newAudio))
    if curCache.count > sinkChunks + windowChunks {
      curCache = Array(curCache.prefix(sinkChunks)) + Array(curCache.suffix(windowChunks))
    }
    self.cache = curCache
    self.chunkIndex = chunk + 1
    self.grid = curGrid
    self.cachedCaption = caption

    let out = videoOut.reshaped([frames, lh, lw, videoChannels]).transposed(3, 0, 1, 2).expandedDimensions(axis: 0)
    eval(out)
    return out
  }
}
