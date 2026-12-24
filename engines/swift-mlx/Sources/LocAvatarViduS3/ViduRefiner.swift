import CryptoKit
import Foundation
import LocAvatarCore
import MLX
import MLXFast
import MLXNN

private func groupNorm3DBTHWC(
  _ x: MLXArray,
  weight: MLXArray,
  bias: MLXArray,
  numGroups: Int = 32,
  eps: Float = 1e-5
) -> MLXArray {
  let b = x.dim(0), t = x.dim(1), h = x.dim(2), w = x.dim(3), c = x.dim(4)
  let cpg = c / numGroups
  let xf = x.asType(.float32).reshaped([b, t, h, w, numGroups, cpg])
  let mean = xf.mean(axes: [1, 2, 3, 5], keepDims: true)
  let diff = xf - mean
  let varVal = (diff * diff).mean(axes: [1, 2, 3, 5], keepDims: true)
  let y = (diff * rsqrt(varVal + eps)).reshaped([b, t, h, w, c])
  return (y * weight.asType(.float32) + bias.asType(.float32)).asType(x.dtype)
}

private func bilinear2xBTHWC(_ x: MLXArray) -> MLXArray {
  let h = x.dim(2), w = x.dim(3)
  let oh = h * 2, ow = w * 2

  func axisInterp(_ src: MLXArray, inLen: Int, outLen: Int, axis: Int) -> MLXArray {
    let coords = (MLXArray(0..<outLen).asType(.float32) + Float(0.5)) * Float(inLen) / Float(outLen) - Float(0.5)
    let lo = clip(floor(coords).asType(.int32), min: 0, max: inLen - 1)
    let hi = clip(lo + Int32(1), min: 0, max: inLen - 1)
    var shape = [1, 1, 1, 1, 1]
    shape[axis] = outLen
    let alpha = clip(coords - lo.asType(.float32), min: Float(0.0), max: Float(1.0)).reshaped(shape)
    let vLo = take(src, lo, axis: axis)
    let vHi = take(src, hi, axis: axis)
    return vLo + (vHi - vLo) * alpha
  }

  let y = axisInterp(x, inLen: h, outLen: oh, axis: 2)
  return axisInterp(y, inLen: w, outLen: ow, axis: 3)
}

private final class UpscaleBlockMLX {
  let c1W: MLXArray, c1B: MLXArray
  let n1W: MLXArray, n1B: MLXArray
  let c2W: MLXArray, c2B: MLXArray
  let n2W: MLXArray, n2B: MLXArray

  init(store: CheckpointStore, prefix: String) throws {
    self.c1W = try store.getMLX("\(prefix).conv1.weight", dtype: .float32).transposed(0, 2, 3, 4, 1)
    self.c1B = try store.getMLX("\(prefix).conv1.bias", dtype: .float32)
    self.n1W = try store.getMLX("\(prefix).norm1.weight", dtype: .float32)
    self.n1B = try store.getMLX("\(prefix).norm1.bias", dtype: .float32)
    self.c2W = try store.getMLX("\(prefix).conv2.weight", dtype: .float32).transposed(0, 2, 3, 4, 1)
    self.c2B = try store.getMLX("\(prefix).conv2.bias", dtype: .float32)
    self.n2W = try store.getMLX("\(prefix).norm2.weight", dtype: .float32)
    self.n2B = try store.getMLX("\(prefix).norm2.bias", dtype: .float32)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    var h = conv3d(x, c1W, stride: IntOrTriple(1), padding: IntOrTriple((1, 1, 1))) + c1B
    h = siluExact(groupNorm3DBTHWC(h, weight: n1W, bias: n1B))
    h = conv3d(h, c2W, stride: IntOrTriple(1), padding: IntOrTriple((1, 1, 1))) + c2B
    h = groupNorm3DBTHWC(h, weight: n2W, bias: n2B)
    return siluExact(x + h)
  }
}

private final class LatentUpscalerMLX {
  let initW: MLXArray, initB: MLXArray
  let initNW: MLXArray, initNB: MLXArray
  let resBlocks: [UpscaleBlockMLX]
  let upW: MLXArray, upB: MLXArray
  let postBlocks: [UpscaleBlockMLX]
  let finalW: MLXArray, finalB: MLXArray

  init(store: CheckpointStore, numBlocks: Int) throws {
    let p = "upscaler"
    self.initW = try store.getMLX("\(p).initial_conv.weight", dtype: .float32).transposed(0, 2, 3, 4, 1)
    self.initB = try store.getMLX("\(p).initial_conv.bias", dtype: .float32)
    self.initNW = try store.getMLX("\(p).initial_norm.weight", dtype: .float32)
    self.initNB = try store.getMLX("\(p).initial_norm.bias", dtype: .float32)
    self.resBlocks = try (0..<numBlocks).map { try UpscaleBlockMLX(store: store, prefix: "\(p).res_blocks.\($0)") }
    self.upW = try store.getMLX("\(p).upsampler.conv.weight", dtype: .float32).transposed(0, 2, 3, 1)
    self.upB = try store.getMLX("\(p).upsampler.conv.bias", dtype: .float32)
    self.postBlocks = try (0..<numBlocks).map { try UpscaleBlockMLX(store: store, prefix: "\(p).post_upsample_res_blocks.\($0)") }
    self.finalW = try store.getMLX("\(p).final_conv.weight", dtype: .float32).transposed(0, 2, 3, 4, 1)
    self.finalB = try store.getMLX("\(p).final_conv.bias", dtype: .float32)
  }

  func callAsFunction(_ xBCTHW: MLXArray) -> MLXArray {
    let x = xBCTHW.asType(.float32).transposed(0, 2, 3, 4, 1)
    var h = conv3d(x, initW, stride: IntOrTriple(1), padding: IntOrTriple((1, 1, 1))) + initB
    h = siluExact(groupNorm3DBTHWC(h, weight: initNW, bias: initNB))
    for blk in resBlocks { h = blk(h) }
    let b = h.dim(0), t = h.dim(1), lh = h.dim(2), lw = h.dim(3), c = h.dim(4)
    var h2 = conv2d(h.reshaped([b * t, lh, lw, c]), upW, stride: 1, padding: 1) + upB
    h2 = h2.reshaped([b * t, lh, lw, c, 2, 2]).transposed(0, 1, 4, 2, 5, 3).reshaped([b, t, lh * 2, lw * 2, c])
    for blk in postBlocks { h2 = blk(h2) }
    let out = conv3d(h2, finalW, stride: IntOrTriple(1), padding: IntOrTriple((1, 1, 1))) + finalB + bilinear2xBTHWC(x)
    return out.transposed(0, 4, 1, 2, 3)
  }
}

@inline(__always)
private func refinerModSplit(_ x: MLXArray, m0: MLXArray, m1: MLXArray, nRef: Int) -> MLXArray {
  concatenated([
    MLXFast.rmsNorm(x[0..<nRef], weight: m0.asType(x.dtype), eps: 1e-6),
    MLXFast.rmsNorm(x[nRef...], weight: m1.asType(x.dtype), eps: 1e-6),
  ], axis: 0)
}

@inline(__always)
private func refinerResSplit(_ x: MLXArray, branch: MLXArray, g0: MLXArray, g1: MLXArray, nRef: Int) -> MLXArray {
  let delta = concatenated([
    MLXFast.rmsNorm(branch[0..<nRef], weight: g0.asType(branch.dtype), eps: 1e-6),
    MLXFast.rmsNorm(branch[nRef...], weight: g1.asType(branch.dtype), eps: 1e-6),
  ], axis: 0)
  return x + delta
}

private func evalRefinerAdamod(tEmb: MLXArray, modProj: MLXLinearLayer) -> MLXArray {
  let out = modProj(siluExact(tEmb)).reshaped([4, -1])
  let s0 = out[0].asType(.float32) + Float(1.0)
  let g0 = tanh(out[1]).asType(.float32)
  let s1 = out[2].asType(.float32) + Float(1.0)
  let g1 = tanh(out[3]).asType(.float32)
  return stacked([s0, g0, s1, g1], axis: 0)
}

private final class RefinerBlockMLX {
  let heads: Int
  let headDim: Int
  let xQKV: MLXLinearLayer
  let xProj: MLXLinearLayer
  let aQKV: MLXLinearLayer
  let aProj: MLXLinearLayer
  let qLN: MLXArray
  let kLN: MLXArray
  let aQLN: MLXArray
  let aKLN: MLXArray
  let xFC1: MLXLinearLayer
  let xFC2: MLXLinearLayer
  let aFC1: MLXLinearLayer
  let aFC2: MLXLinearLayer
  let xMod: MLXArray // [2, 4, hidden] bf16
  let aMod: MLXArray // [4, hidden] bf16

  init(
    store: CheckpointStore,
    idx: Int,
    heads: Int,
    headDim: Int,
    tEmbs: [MLXArray]?,
    bits: Int,
    groupSize: Int
  ) throws {
    self.heads = heads
    self.headDim = headDim
    let p = "vidu_blocks.\(idx)"

    self.xQKV = try loadLinearFromStore(store, prefix: "\(p).self_attention.x_qkv", defaultBits: bits, defaultGroupSize: groupSize)
    self.xProj = try loadLinearFromStore(store, prefix: "\(p).self_attention.x_proj", defaultBits: bits, defaultGroupSize: groupSize)
    self.aQKV = try loadLinearFromStore(store, prefix: "\(p).self_attention.a_qkv", defaultBits: bits, defaultGroupSize: groupSize)
    self.aProj = try loadLinearFromStore(store, prefix: "\(p).self_attention.a_proj", defaultBits: bits, defaultGroupSize: groupSize)

    self.qLN = try store.getMLX("\(p).self_attention.q_layernorm.weight", dtype: .bfloat16)
    self.kLN = try store.getMLX("\(p).self_attention.k_layernorm.weight", dtype: .bfloat16)
    self.aQLN = try store.getMLX("\(p).self_attention.a_q_layernorm.weight", dtype: .bfloat16)
    self.aKLN = try store.getMLX("\(p).self_attention.a_k_layernorm.weight", dtype: .bfloat16)

    self.xFC1 = try loadLinearFromStore(store, prefix: "\(p).x_mlp.linear_fc1", defaultBits: bits, defaultGroupSize: 128)
    self.xFC2 = try loadLinearFromStore(store, prefix: "\(p).x_mlp.linear_fc2", defaultBits: bits, defaultGroupSize: groupSize)
    self.aFC1 = try loadLinearFromStore(store, prefix: "\(p).a_mlp.linear_fc1", defaultBits: bits, defaultGroupSize: 128)
    self.aFC2 = try loadLinearFromStore(store, prefix: "\(p).a_mlp.linear_fc2", defaultBits: bits, defaultGroupSize: groupSize)

    if store.contains("\(p).x_modulation") {
      self.xMod = try store.getMLX("\(p).x_modulation", dtype: .bfloat16)
      self.aMod = try store.getMLX("\(p).a_modulation", dtype: .bfloat16)
    } else {
      guard let embs = tEmbs else {
        throw LocAvatarError.message("Missing refiner tEmbs at block \(idx)")
      }
      let xm = try loadLinearFromStore(store, prefix: "\(p).x_adamod.modulate_proj", defaultBits: bits, defaultGroupSize: groupSize)
      self.xMod = stacked(embs.map { evalRefinerAdamod(tEmb: $0, modProj: xm) }, axis: 0).asType(.bfloat16)
      eval(self.xMod)
      let am = try loadLinearFromStore(store, prefix: "\(p).a_adamod.modulate_proj", defaultBits: bits, defaultGroupSize: groupSize)
      self.aMod = evalRefinerAdamod(tEmb: embs[0], modProj: am).asType(.bfloat16)
      eval(self.aMod)
    }

    eval(
      xQKV.weight, xProj.weight, aQKV.weight, aProj.weight,
      xFC1.weight, xFC2.weight, aFC1.weight, aFC2.weight,
      xMod, aMod
    )
  }

  func callAsFunction(
    video videoIn: MLXArray,
    audio audioIn: MLXArray,
    nRef: Int,
    videoRope: RotaryPhasesMLX,
    audioRope: RotaryPhasesMLX
  ) -> (MLXArray, MLXArray) {
    let vIn = refinerModSplit(videoIn, m0: xMod[0, 0], m1: xMod[1, 0], nRef: nRef)
    let aIn = viduRMSNorm(audioIn, weight: aMod[0])

    let nv = vIn.dim(0)
    let qkv = xQKV(vIn).reshaped([nv, heads, 3, headDim])
    let q = applyRotaryMLX(viduRMSNorm(qkv[0..., 0..., 0, 0...], weight: qLN), phases: videoRope)
    let k = applyRotaryMLX(viduRMSNorm(qkv[0..., 0..., 1, 0...], weight: kLN), phases: videoRope)
    let v = qkv[0..., 0..., 2, 0...]

    let na = aIn.dim(0)
    let aqkv = aQKV(aIn).reshaped([na, heads, 3, headDim])
    let aq = applyRotaryMLX(viduRMSNorm(aqkv[0..., 0..., 0, 0...], weight: aQLN), phases: audioRope)
    let ak = applyRotaryMLX(viduRMSNorm(aqkv[0..., 0..., 1, 0...], weight: aKLN), phases: audioRope)
    let av = aqkv[0..., 0..., 2, 0...]

    let qAll = concatenated([q, aq], axis: 0).transposed(1, 0, 2).expandedDimensions(axis: 0)
    let kAll = concatenated([k, ak], axis: 0).transposed(1, 0, 2).expandedDimensions(axis: 0)
    let vAll = concatenated([v, av], axis: 0).transposed(1, 0, 2).expandedDimensions(axis: 0)
    let scale = Float(1.0 / sqrt(Double(headDim)))
    let out = MLXFast.scaledDotProductAttention(queries: qAll, keys: kAll, values: vAll, scale: scale, mask: nil)
    let outFlat = out[0].transposed(1, 0, 2).reshaped([nv + na, -1])

    let vx = xProj(outFlat[0..<nv])
    let ax = aProj(outFlat[nv...])

    var video = refinerResSplit(videoIn, branch: vx, g0: xMod[0, 1], g1: xMod[1, 1], nRef: nRef)
    let vMlpIn = refinerModSplit(video, m0: xMod[0, 2], m1: xMod[1, 2], nRef: nRef)
    video = refinerResSplit(video, branch: xFC2(viduSwigluAct(xFC1(vMlpIn))), g0: xMod[0, 3], g1: xMod[1, 3], nRef: nRef)

    var audio = viduRMSRes(audioIn, branch: ax, gate: aMod[1])
    audio = viduRMSRes(audio, branch: aFC2(viduSwigluAct(aFC1(viduRMSNorm(audio, weight: aMod[2])))), gate: aMod[3])
    return (video, audio)
  }
}

/// Pure-Swift MLX Vidu-S3 Avatar Dense Refiner (2x LatentUpscaler + 24L DiT with AdaLN folding).
public final class ViduS3RefinerMLX {
  public let hiddenSize: Int
  public let videoChannels: Int
  public let numHeads: Int
  public let headDim: Int
  public let numLayers: Int
  public let ropeInterp: Double

  private let patchEmbedLin: MLXLinearLayer
  private let patchEmbedLN: MLXArray
  private let aEmbedLin: MLXLinearLayer
  private let aEmbedLN: MLXArray
  private let finalLin: MLXLinearLayer
  private let upscaler: LatentUpscalerMLX
  private let finalScale: MLXArray
  private let blocks: [RefinerBlockMLX]

  private var previousLR: MLXArray? = nil
  private var dacTail: MLXArray? = nil
  private var nextStart: Int = 0

  public init(checkpointURL: URL) throws {
    var isDir: ObjCBool = false
    FileManager.default.fileExists(atPath: checkpointURL.path, isDirectory: &isDir)
    let cfgURL = isDir.boolValue
      ? checkpointURL.appendingPathComponent("config.json")
      : checkpointURL.deletingPathExtension().appendingPathExtension("json")
    let cfgData = try Data(contentsOf: cfgURL)
    guard let cfg = try JSONSerialization.jsonObject(with: cfgData) as? [String: Any] else {
      throw LocAvatarError.message("Invalid Refiner config.json at \(cfgURL.path)")
    }
    self.hiddenSize = (cfg["hidden_size"] as? Int) ?? 4096
    self.videoChannels = (cfg["video_channels"] as? Int) ?? 48
    self.numHeads = (cfg["num_attention_heads"] as? Int) ?? 32
    self.headDim = hiddenSize / numHeads
    self.numLayers = (cfg["num_layers"] as? Int) ?? 24
    self.ropeInterp = (cfg["rope_interpolate_factor"] as? Double) ?? 1.0
    let upscalerBlocks = (cfg["upscaler_blocks"] as? Int) ?? 4
    let qcfg = cfg["quantization"] as? [String: Any] ?? [:]
    let bits = (qcfg["bits"] as? Int) ?? 8
    let groupSize = (qcfg["group_size"] as? Int) ?? 64

    let store = try CheckpointStore(url: checkpointURL)
    self.patchEmbedLin = try loadLinearFromStore(store, prefix: "patch_embed.0", defaultBits: bits, defaultGroupSize: groupSize)
    self.patchEmbedLN = try store.getMLX("patch_embed.1.weight", dtype: .float32)
    self.aEmbedLin = try loadLinearFromStore(store, prefix: "a_embed.0", defaultBits: bits, defaultGroupSize: groupSize)
    self.aEmbedLN = try store.getMLX("a_embed.1.weight", dtype: .float32)
    self.finalLin = try loadLinearFromStore(store, prefix: "final_layer.linear", defaultBits: bits, defaultGroupSize: groupSize)
    self.upscaler = try LatentUpscalerMLX(store: store, numBlocks: upscalerBlocks)

    var tEmbs: [MLXArray]? = nil
    if store.contains("final_layer.scale") {
      self.finalScale = try store.getMLX("final_layer.scale", dtype: .float32)
    } else {
      let tl1 = try loadLinearFromStore(store, prefix: "timestep_embed.linear1", defaultBits: bits, defaultGroupSize: groupSize)
      let tl2 = try loadLinearFromStore(store, prefix: "timestep_embed.linear2", defaultBits: bits, defaultGroupSize: groupSize)
      let embs = [0.0, 0.5].map { viduTimestepEmbedding(t: $0, lin1: tl1, lin2: tl2, fp32Silu: false) }
      eval(embs)
      tEmbs = embs
      let flMod = try loadLinearFromStore(store, prefix: "final_layer.adaln_modulation.1", defaultBits: bits, defaultGroupSize: groupSize)
      self.finalScale = concatenated(embs.map { Float(1.0) + flMod(siluExact($0)).asType(.float32) }, axis: 0)
      eval(self.finalScale)
    }

    var blks: [RefinerBlockMLX] = []
    blks.reserveCapacity(numLayers)
    for i in 0..<numLayers {
      blks.append(try RefinerBlockMLX(
        store: store, idx: i, heads: numHeads, headDim: headDim,
        tEmbs: tEmbs, bits: bits, groupSize: groupSize
      ))
    }
    self.blocks = blks
    Memory.clearCache()
    reset()
  }

  public func reset() {
    previousLR = nil
    dacTail = nil
    nextStart = 0
  }

  /// Refine one backbone window to 2x latent resolution `[1, 48, T_out, 2*lh, 2*lw]`.
  public func infer(
    videoLatent: MLXArray,
    audioRef: MLXArray,
    referenceLatent: MLXArray,
    latentStart: Int,
    seed: UInt64 = 42
  ) throws -> MLXArray {
    let first = (previousLR == nil)
    guard latentStart == nextStart else {
      throw LocAvatarError.message("Expected latent_start=\(nextStart), got \(latentStart)")
    }
    let video = videoLatent.asType(.float32)
    let frames = video.dim(2)
    let dac = audioRef.asType(.bfloat16)
    let audio = (dacTail == nil) ? dac : concatenated([dacTail!, dac], axis: -1)
    let window = first ? video : concatenated([previousLR!, video], axis: 2)
    let firstNew = latentStart + (first ? 1 : 0)

    let state = upscaler(window) // [1, 48, T_win, 2*lh, 2*lw]
    let refF = referenceLatent.asType(.float32)
    let newFrames = state[0..., 0..., 1..., 0..., 0...]

    var noisyParts: [MLXArray] = []
    for offset in 0..<newFrames.dim(2) {
      let keyStr = "astra-windowed-refiner-v1:\(seed):\(firstNew + offset)"
      let digest = SHA256.hash(data: Data(keyStr.utf8))
      var rawU64: UInt64 = 0
      for (bi, byte) in digest.prefix(8).enumerated() {
        rawU64 |= UInt64(byte) << (bi * 8)
      }
      let noiseSeed = rawU64 & 0x7FFF_FFFF_FFFF_FFFF
      var frameRNG = SeededRNG(seed: noiseSeed)
      let frame = newFrames[0, 0..., offset, 0..., 0...]
      let noise = frameRNG.normalArray(shape: frame.shape, dtype: .float32)
      noisyParts.append(Float(0.5) * frame + Float(0.5) * noise)
    }
    let noisyStack = stacked(noisyParts, axis: 1).expandedDimensions(axis: 0) // [1, 48, T_new, H, W]
    let stateIn = concatenated([refF, noisyStack], axis: 2)

    let fTot = stateIn.dim(2), hHR = stateIn.dim(3), wHR = stateIn.dim(4)
    let videoRope = videoRotaryMLX(grids: [(fTot, hHR, wHR)], start: 0, headDim: headDim, mode: "exp")
    let audioRope = temporalRotaryMLX(start: 0, length: audio.dim(-1), dim: headDim / 4, mode: "exp", interpolation: ropeInterp)
    let nRef = hHR * wHR

    var vTok = stateIn[0].transposed(1, 2, 3, 0).reshaped([-1, videoChannels]).asType(.bfloat16)
    vTok = viduRMSNorm(patchEmbedLin(vTok), weight: patchEmbedLN)
    var aTok = audio[0].transposed(1, 0).asType(.bfloat16)
    aTok = viduRMSNorm(aEmbedLin(aTok), weight: aEmbedLN)

    for block in blocks {
      let (vn, an) = block(video: vTok, audio: aTok, nRef: nRef, videoRope: videoRope, audioRope: audioRope)
      vTok = vn
      aTok = an
    }

    let fs0 = finalScale[0].asType(vTok.dtype)
    let fs1 = finalScale[1].asType(vTok.dtype)
    var vel = finalLin(refinerModSplit(vTok, m0: fs0, m1: fs1, nRef: nRef))
    vel = vel.asType(.float32).reshaped([fTot, hHR, wHR, videoChannels]).transposed(3, 0, 1, 2).expandedDimensions(axis: 0)

    let refinedNew = noisyStack - Float(0.5) * vel[0..., 0..., 1..., 0..., 0...]
    let out = first ? concatenated([refF, refinedNew], axis: 2) : refinedNew

    let lastFIdx = video.dim(2) - 1
    self.previousLR = video[0..., 0..., lastFIdx..<(lastFIdx + 1), 0..., 0...]
    let dacLen = dac.dim(-1)
    self.dacTail = dac[.ellipsis, max(0, dacLen - 2)...]
    self.nextStart = latentStart + frames
    eval(out, previousLR!, dacTail!)
    return out
  }
}
