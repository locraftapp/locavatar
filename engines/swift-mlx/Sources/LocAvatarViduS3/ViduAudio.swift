import Foundation
import LocAvatarCore
import MLX
import MLXFast
import MLXNN

private func resolveWeightNormConv1D(
  _ store: CheckpointStore,
  prefix: String,
  dim: Int = 0
) throws -> (MLXArray, MLXArray?) {
  let bias: MLXArray? = store.contains("\(prefix).bias") ? try store.getMLX("\(prefix).bias", dtype: .float32) : nil
  let wg: MLXArray
  let wv: MLXArray
  if store.contains("\(prefix).weight_g") {
    wg = try store.getMLX("\(prefix).weight_g", dtype: .float32)
    wv = try store.getMLX("\(prefix).weight_v", dtype: .float32)
  } else if store.contains("\(prefix).parametrizations.weight.original0") {
    wg = try store.getMLX("\(prefix).parametrizations.weight.original0", dtype: .float32)
    wv = try store.getMLX("\(prefix).parametrizations.weight.original1", dtype: .float32)
  } else {
    let w = try store.getMLX("\(prefix).weight", dtype: .float32)
    return (w.transposed(0, 2, 1), bias)
  }
  let axes = (0..<wv.ndim).filter { $0 != dim }
  let norm = sqrt((wv * wv).sum(axes: axes, keepDims: true) + Float(1e-12))
  let w = wg * (wv / norm)
  return (w.transposed(0, 2, 1), bias)
}

@inline(__always)
private func conv1dNLC(
  _ x: MLXArray,
  weight wOKI: MLXArray,
  bias: MLXArray?,
  stride: Int = 1,
  padding: Int = 0,
  dilation: Int = 1,
  groups: Int = 1
) -> MLXArray {
  let y = conv1d(x, wOKI, stride: stride, padding: padding, dilation: dilation, groups: groups)
  if let b = bias { return y + b }
  return y
}

@inline(__always)
private func snake1dNLC(_ x: MLXArray, alpha: MLXArray) -> MLXArray {
  let s = sin(alpha * x)
  return x + (s * s) / (alpha + Float(1e-9))
}

/// Pure-Swift MLX 48 kHz DAC Audio VAE encoder (`[1, 2, L] -> [1, 64, L/960]`).
public final class DacAudioEncoderMLX {
  private struct ResUnit {
    let dil: Int
    let a0: MLXArray
    let c1W: MLXArray
    let c1B: MLXArray?
    let a2: MLXArray
    let c3W: MLXArray
    let c3B: MLXArray?
  }

  private struct Stage {
    let stride: Int
    let resUnits: [ResUnit]
    let aDown: MLXArray
    let cDownW: MLXArray
    let cDownB: MLXArray?
  }

  public let sampleRate: Int
  public let downsamplingRatio: Int
  public let latentDim: Int
  private let normLatents: Bool
  private let latentsMean: MLXArray?
  private let latentsStd: MLXArray?
  private let wInW: MLXArray
  private let wInB: MLXArray?
  private let stages: [Stage]
  private let aFinal: MLXArray
  private let cFinalW: MLXArray
  private let cFinalB: MLXArray?
  private let cProjW: MLXArray
  private let cProjB: MLXArray?

  public init(url: URL) throws {
    var isDir: ObjCBool = false
    FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir)
    let cfgURL = isDir.boolValue ? url.appendingPathComponent("config.json") : url.deletingLastPathComponent().appendingPathComponent("config.json")
    let weightsURL = isDir.boolValue ? url.appendingPathComponent("model.safetensors") : url

    let cfgData = try Data(contentsOf: cfgURL)
    guard let cfg = try JSONSerialization.jsonObject(with: cfgData) as? [String: Any] else {
      throw LocAvatarError.message("Invalid DAC config.json at \(cfgURL.path)")
    }
    self.sampleRate = (cfg["sample_rate"] as? Int) ?? 48000
    self.downsamplingRatio = (cfg["downsampling_ratio"] as? Int) ?? 960
    self.latentDim = (cfg["latent_dim"] as? Int) ?? 64
    self.normLatents = (cfg["norm_latents"] as? Bool) ?? true
    let encCfg = cfg["encoder"] as? [String: Any] ?? [:]
    let strides = (encCfg["strides"] as? [Int]) ?? [2, 4, 8, 15]

    if normLatents,
       let meanVals = (cfg["latents_mean"] as? [NSNumber])?.map({ $0.floatValue }),
       let varVals = (cfg["latents_var"] as? [NSNumber])?.map({ $0.floatValue }) {
      self.latentsMean = MLXArray(meanVals, [1, 1, meanVals.count])
      self.latentsStd = sqrt(MLXArray(varVals, [1, 1, varVals.count]))
    } else {
      self.latentsMean = nil
      self.latentsStd = nil
    }

    let store = try CheckpointStore(url: weightsURL)
    let (w0, b0) = try resolveWeightNormConv1D(store, prefix: "encoder.encoder.block.0")
    self.wInW = w0
    self.wInB = b0

    var stList: [Stage] = []
    for (idx, stride) in strides.enumerated() {
      let base = "encoder.encoder.block.\(idx + 1).block"
      var rus: [ResUnit] = []
      for (ruIdx, dil) in [1, 3, 9].enumerated() {
        let rb = "\(base).\(ruIdx).block"
        let a0 = try store.getMLX("\(rb).0.alpha", dtype: .float32).reshaped([1, 1, -1])
        let (c1W, c1B) = try resolveWeightNormConv1D(store, prefix: "\(rb).1")
        let a2 = try store.getMLX("\(rb).2.alpha", dtype: .float32).reshaped([1, 1, -1])
        let (c3W, c3B) = try resolveWeightNormConv1D(store, prefix: "\(rb).3")
        rus.append(ResUnit(dil: dil, a0: a0, c1W: c1W, c1B: c1B, a2: a2, c3W: c3W, c3B: c3B))
      }
      let aDown = try store.getMLX("\(base).3.alpha", dtype: .float32).reshaped([1, 1, -1])
      let (cdW, cdB) = try resolveWeightNormConv1D(store, prefix: "\(base).4")
      stList.append(Stage(stride: stride, resUnits: rus, aDown: aDown, cDownW: cdW, cDownB: cdB))
    }
    self.stages = stList
    let finalIdx = strides.count + 1
    self.aFinal = try store.getMLX("encoder.encoder.block.\(finalIdx).alpha", dtype: .float32).reshaped([1, 1, -1])
    let (cfW, cfB) = try resolveWeightNormConv1D(store, prefix: "encoder.encoder.block.\(finalIdx + 1)")
    self.cFinalW = cfW
    self.cFinalB = cfB
    let (cpW, cpB) = try resolveWeightNormConv1D(store, prefix: "encoder.proj_out")
    self.cProjW = cpW
    self.cProjB = cpB
    eval(wInW, aFinal, cFinalW, cProjW)
  }

  /// Encode `[1, 2, L]` float32 waveform -> `[1, 64, L // 960]` float32 latents.
  public func encode(_ audioBCL: MLXArray) -> MLXArray {
    var x = audioBCL.asType(.float32)
    if x.ndim == 2 { x = x.expandedDimensions(axis: 0) }
    var h = x.transposed(0, 2, 1) // [B, L, C]
    h = conv1dNLC(h, weight: wInW, bias: wInB, stride: 1, padding: 3)
    for st in stages {
      for ru in st.resUnits {
        let pad = ((7 - 1) * ru.dil) / 2
        var y = snake1dNLC(h, alpha: ru.a0)
        y = conv1dNLC(y, weight: ru.c1W, bias: ru.c1B, stride: 1, padding: pad, dilation: ru.dil)
        y = snake1dNLC(y, alpha: ru.a2)
        y = conv1dNLC(y, weight: ru.c3W, bias: ru.c3B, stride: 1, padding: 0)
        let trim = (h.dim(1) - y.dim(1)) / 2
        if trim > 0 {
          h = h[0..., trim..<(h.dim(1) - trim), 0...]
        }
        h = h + y
      }
      h = snake1dNLC(h, alpha: st.aDown)
      let padDown = (st.stride + 1) / 2
      h = conv1dNLC(h, weight: st.cDownW, bias: st.cDownB, stride: st.stride, padding: padDown)
    }
    h = snake1dNLC(h, alpha: aFinal)
    h = conv1dNLC(h, weight: cFinalW, bias: cFinalB, stride: 1, padding: 1)
    h = conv1dNLC(h, weight: cProjW, bias: cProjB, stride: 1, padding: 0)
    var lat = h[0..., 0..., 0..<latentDim]
    if normLatents, let lm = latentsMean, let ls = latentsStd {
      lat = (lat - lm) / ls
    }
    let out = lat.transposed(0, 2, 1)
    eval(out)
    return out
  }
}

private func gcdInt(_ a: Int, _ b: Int) -> Int {
  var x = abs(a), y = abs(b)
  while y != 0 { let t = x % y; x = y; y = t }
  return max(x, 1)
}

/// Windowed-sinc resampler matching `audio_mlx.py::sinc_resample_np` exactly in pure Swift MLX.
public func sincResampleMLX(
  _ waveform: MLXArray,
  origFreq: Int,
  newFreq: Int,
  lowpassFilterWidth: Int = 6,
  rolloff: Double = 0.99
) -> MLXArray {
  let x = waveform.asType(.float32)
  if origFreq == newFreq { return x }
  let g = gcdInt(origFreq, newFreq)
  let origF = origFreq / g
  let newF = newFreq / g
  let inShape = x.shape
  let length = inShape.last!
  let batch = x.size / length
  var work = x.reshaped([batch, length, 1])

  let baseFreq = Double(min(origF, newF)) * rolloff
  let width = Int(ceil(Double(lowpassFilterWidth) * Double(origF) / baseFreq))
  let kLen = 2 * width + origF
  var kernels = [Float](repeating: 0, count: newF * kLen)
  let pi = Double.pi
  let scale = baseFreq / Double(origF)
  for r in 0..<newF {
    let t0 = Double(-r) / Double(newF)
    for c in 0..<kLen {
      let idx = Double(c - width)
      var t = (t0 + idx / Double(origF)) * baseFreq
      if t < -Double(lowpassFilterWidth) { t = -Double(lowpassFilterWidth) }
      if t > Double(lowpassFilterWidth) { t = Double(lowpassFilterWidth) }
      let cw = cos(t * pi / Double(lowpassFilterWidth) / 2.0)
      let window = cw * cw
      let tPi = t * pi
      let sinc = (tPi == 0.0) ? 1.0 : (sin(tPi) / tPi)
      kernels[r * kLen + c] = Float(sinc * window * scale)
    }
  }
  let kMLX = MLXArray(kernels, [newF, kLen, 1])
  work = padded(work, widths: [IntOrPair(0), IntOrPair((width, width + origF)), IntOrPair(0)])
  var resampled = conv1d(work, kMLX, stride: origF) // [batch, L_out, newF]
  resampled = resampled.reshaped([batch, -1])
  let targetLen = Int(ceil(Double(newF * length) / Double(origF)))
  resampled = resampled[0..., 0..<targetLen]
  var outShape = Array(inShape.dropLast())
  outShape.append(targetLen)
  let out = resampled.reshaped(outShape)
  eval(out)
  return out
}

private func featureOutputLen(_ numSamples: Int, convKernel: [Int], convStride: [Int]) -> Int {
  var length = numSamples
  for (k, s) in zip(convKernel, convStride) {
    length = (length - k) / s + 1
  }
  return max(length, 0)
}

/// Pure-Swift MLX Wav2Vec2-base-960h encoder (`[1, 2, L]@48kHz -> [1, T_50Hz, 768]`).
public final class Wav2Vec2EncoderMLX {
  private struct FeatConv {
    let w: MLXArray
    let b: MLXArray?
    let gnW: MLXArray?
    let gnB: MLXArray?
    let stride: Int
  }

  private struct EncLayer {
    let qW: MLXArray, qB: MLXArray
    let kW: MLXArray, kB: MLXArray
    let vW: MLXArray, vB: MLXArray
    let oW: MLXArray, oB: MLXArray
    let ln1W: MLXArray, ln1B: MLXArray
    let ff1W: MLXArray, ff1B: MLXArray
    let ff2W: MLXArray, ff2B: MLXArray
    let ln2W: MLXArray, ln2B: MLXArray
  }

  private let convKernel: [Int]
  private let convStride: [Int]
  private let numLayers: Int
  private let numHeads: Int
  private let hiddenSize: Int
  private let headDim: Int
  private let lnEps: Float
  private let posGroups: Int
  private let posKernel: Int
  private let doStableLN: Bool

  private let featConvs: [FeatConv]
  private let fpLnW: MLXArray, fpLnB: MLXArray
  private let fpW: MLXArray, fpB: MLXArray
  private let posW: MLXArray, posB: MLXArray?
  private let encLnW: MLXArray, encLnB: MLXArray
  private let layers: [EncLayer]

  public init(directory: URL) throws {
    let cfgData = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    guard let cfg = try JSONSerialization.jsonObject(with: cfgData) as? [String: Any] else {
      throw LocAvatarError.message("Invalid Wav2Vec2 config.json at \(directory.path)")
    }
    self.convKernel = (cfg["conv_kernel"] as? [Int]) ?? [10, 3, 3, 3, 3, 2, 2]
    self.convStride = (cfg["conv_stride"] as? [Int]) ?? [5, 2, 2, 2, 2, 2, 2]
    self.numLayers = (cfg["num_hidden_layers"] as? Int) ?? 12
    self.numHeads = (cfg["num_attention_heads"] as? Int) ?? 12
    self.hiddenSize = (cfg["hidden_size"] as? Int) ?? 768
    self.headDim = hiddenSize / numHeads
    self.lnEps = Float((cfg["layer_norm_eps"] as? Double) ?? 1e-5)
    self.posGroups = (cfg["num_conv_pos_embedding_groups"] as? Int) ?? 16
    self.posKernel = (cfg["num_conv_pos_embeddings"] as? Int) ?? 128
    self.doStableLN = (cfg["do_stable_layer_norm"] as? Bool) ?? false

    var weightsURL = directory.appendingPathComponent("model.safetensors")
    if !FileManager.default.fileExists(atPath: weightsURL.path) {
      let items = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
      guard let first = items.filter({ $0.pathExtension == "safetensors" }).sorted(by: { $0.lastPathComponent < $1.lastPathComponent }).first else {
        throw LocAvatarError.message("No safetensors found in \(directory.path)")
      }
      weightsURL = first
    }

    let store = try CheckpointStore(url: weightsURL)
    var fcs: [FeatConv] = []
    for i in 0..<convKernel.count {
      let w = try store.getMLX("wav2vec2.feature_extractor.conv_layers.\(i).conv.weight", dtype: .float32).transposed(0, 2, 1)
      let bKey = "wav2vec2.feature_extractor.conv_layers.\(i).conv.bias"
      let b: MLXArray? = store.contains(bKey) ? try store.getMLX(bKey, dtype: .float32) : nil
      let gnWKey = "wav2vec2.feature_extractor.conv_layers.\(i).layer_norm.weight"
      let gnBKey = "wav2vec2.feature_extractor.conv_layers.\(i).layer_norm.bias"
      let gnW: MLXArray? = store.contains(gnWKey) ? try store.getMLX(gnWKey, dtype: .float32) : nil
      let gnB: MLXArray? = store.contains(gnBKey) ? try store.getMLX(gnBKey, dtype: .float32) : nil
      fcs.append(FeatConv(w: w, b: b, gnW: gnW, gnB: gnB, stride: convStride[i]))
    }
    self.featConvs = fcs
    self.fpLnW = try store.getMLX("wav2vec2.feature_projection.layer_norm.weight", dtype: .float32)
    self.fpLnB = try store.getMLX("wav2vec2.feature_projection.layer_norm.bias", dtype: .float32)
    self.fpW = try store.getMLX("wav2vec2.feature_projection.projection.weight", dtype: .float32)
    self.fpB = try store.getMLX("wav2vec2.feature_projection.projection.bias", dtype: .float32)
    let (pw, pb) = try resolveWeightNormConv1D(store, prefix: "wav2vec2.encoder.pos_conv_embed.conv", dim: 2)
    self.posW = pw
    self.posB = pb
    self.encLnW = try store.getMLX("wav2vec2.encoder.layer_norm.weight", dtype: .float32)
    self.encLnB = try store.getMLX("wav2vec2.encoder.layer_norm.bias", dtype: .float32)

    var lyrs: [EncLayer] = []
    for i in 0..<numLayers {
      let lp = "wav2vec2.encoder.layers.\(i)"
      lyrs.append(EncLayer(
        qW: try store.getMLX("\(lp).attention.q_proj.weight", dtype: .float32),
        qB: try store.getMLX("\(lp).attention.q_proj.bias", dtype: .float32),
        kW: try store.getMLX("\(lp).attention.k_proj.weight", dtype: .float32),
        kB: try store.getMLX("\(lp).attention.k_proj.bias", dtype: .float32),
        vW: try store.getMLX("\(lp).attention.v_proj.weight", dtype: .float32),
        vB: try store.getMLX("\(lp).attention.v_proj.bias", dtype: .float32),
        oW: try store.getMLX("\(lp).attention.out_proj.weight", dtype: .float32),
        oB: try store.getMLX("\(lp).attention.out_proj.bias", dtype: .float32),
        ln1W: try store.getMLX("\(lp).layer_norm.weight", dtype: .float32),
        ln1B: try store.getMLX("\(lp).layer_norm.bias", dtype: .float32),
        ff1W: try store.getMLX("\(lp).feed_forward.intermediate_dense.weight", dtype: .float32),
        ff1B: try store.getMLX("\(lp).feed_forward.intermediate_dense.bias", dtype: .float32),
        ff2W: try store.getMLX("\(lp).feed_forward.output_dense.weight", dtype: .float32),
        ff2B: try store.getMLX("\(lp).feed_forward.output_dense.bias", dtype: .float32),
        ln2W: try store.getMLX("\(lp).final_layer_norm.weight", dtype: .float32),
        ln2B: try store.getMLX("\(lp).final_layer_norm.bias", dtype: .float32)
      ))
    }
    self.layers = lyrs
    eval(fpW, posW, encLnW)
  }

  /// Encode `[1, C, L]` or `[C, L]` float32 waveform -> `[1, targetLen, 768]` float32.
  public func encode(_ waveform: MLXArray, sampleRate: Int = 48000) -> MLXArray {
    let w = waveform.asType(.float32)
    let mono: MLXArray
    if w.ndim == 3 {
      mono = w.mean(axis: 1) // [B, L]
    } else if w.ndim == 2 {
      mono = w.mean(axis: 0, keepDims: true)
    } else {
      mono = w.expandedDimensions(axis: 0)
    }
    let targetLen = max(1, Int((Double(mono.dim(-1)) / Double(sampleRate) * 50.0).rounded()))
    var audio = sincResampleMLX(mono, origFreq: sampleRate, newFreq: 16000)

    let curLen = featureOutputLen(audio.dim(-1), convKernel: convKernel, convStride: convStride)
    if curLen < targetLen {
      var lo = audio.dim(-1)
      let s0 = convStride[0]
      var hi = lo + (targetLen - curLen) * s0
      while featureOutputLen(hi, convKernel: convKernel, convStride: convStride) < targetLen {
        hi += s0
      }
      while lo + 1 < hi {
        let mid = (lo + hi) / 2
        if featureOutputLen(mid, convKernel: convKernel, convStride: convStride) >= targetLen {
          hi = mid
        } else {
          lo = mid
        }
      }
      audio = padded(audio, widths: [IntOrPair(0), IntOrPair((0, hi - audio.dim(-1)))])
    }

    // Zero-mean unit-variance normalization
    let m = audio.mean(axis: -1, keepDims: true)
    let diff = audio - m
    let v = (diff * diff).mean(axis: -1, keepDims: true)
    audio = diff * rsqrt(v + Float(1e-7))

    var h = audio.expandedDimensions(axis: -1) // [B, L, 1]
    for fc in featConvs {
      h = conv1dNLC(h, weight: fc.w, bias: fc.b, stride: fc.stride, padding: 0)
      if let gnW = fc.gnW, let gnB = fc.gnB {
        let gm = h.mean(axis: 1, keepDims: true)
        let gd = h - gm
        let gv = (gd * gd).mean(axis: 1, keepDims: true)
        h = gd * rsqrt(gv + Float(1e-5)) * gnW.reshaped([1, 1, -1]) + gnB.reshaped([1, 1, -1])
      }
      h = MLXNN.gelu(h)
    }

    h = MLXFast.layerNorm(h, weight: fpLnW, bias: fpLnB, eps: lnEps)
    h = matmul(h, fpW.T) + fpB

    let pad = posKernel / 2
    var pos = conv1dNLC(h, weight: posW, bias: posB, stride: 1, padding: pad, groups: posGroups)
    if posKernel % 2 == 0 {
      pos = pos[0..., 0..<(pos.dim(1) - 1), 0...]
    }
    h = h + MLXNN.gelu(pos)

    if !doStableLN {
      h = MLXFast.layerNorm(h, weight: encLnW, bias: encLnB, eps: lnEps)
    }

    let bsz = h.dim(0), seqLen = h.dim(1)
    let scale = Float(1.0 / sqrt(Double(headDim)))
    for lyr in layers {
      var residual = h
      if doStableLN {
        h = MLXFast.layerNorm(h, weight: lyr.ln1W, bias: lyr.ln1B, eps: lnEps)
      }
      let q = (matmul(h, lyr.qW.T) + lyr.qB).reshaped([bsz, seqLen, numHeads, headDim]).transposed(0, 2, 1, 3)
      let k = (matmul(h, lyr.kW.T) + lyr.kB).reshaped([bsz, seqLen, numHeads, headDim]).transposed(0, 2, 1, 3)
      let v = (matmul(h, lyr.vW.T) + lyr.vB).reshaped([bsz, seqLen, numHeads, headDim]).transposed(0, 2, 1, 3)
      var attn = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: scale, mask: nil)
      attn = attn.transposed(0, 2, 1, 3).reshaped([bsz, seqLen, hiddenSize])
      h = residual + (matmul(attn, lyr.oW.T) + lyr.oB)
      if !doStableLN {
        h = MLXFast.layerNorm(h, weight: lyr.ln1W, bias: lyr.ln1B, eps: lnEps)
      }

      residual = h
      if doStableLN {
        h = MLXFast.layerNorm(h, weight: lyr.ln2W, bias: lyr.ln2B, eps: lnEps)
      }
      let ff = matmul(MLXNN.gelu(matmul(h, lyr.ff1W.T) + lyr.ff1B), lyr.ff2W.T) + lyr.ff2B
      h = residual + ff
      if !doStableLN {
        h = MLXFast.layerNorm(h, weight: lyr.ln2W, bias: lyr.ln2B, eps: lnEps)
      }
    }

    if doStableLN {
      h = MLXFast.layerNorm(h, weight: encLnW, bias: encLnB, eps: lnEps)
    }

    let out = h[0..., 0..<targetLen, 0...]
    eval(out)
    return out
  }
}

/// Build `(audioRef [1, 64, 8+50*dur], speechCond [1, 768, 8+50*dur])` in pure Swift MLX.
public func buildAvatarAudioFeatures(
  audioStereo48k: [[Float]],
  duration: Double,
  dac: DacAudioEncoderMLX,
  wav2vec: Wav2Vec2EncoderMLX
) throws -> (MLXArray, MLXArray) {
  if abs(duration * 2.0 - (duration * 2.0).rounded()) > 1e-6 {
    throw LocAvatarError.message("Avatar duration must be a multiple of 0.5 s")
  }
  let sr = 48000
  let chunkSamples = 24000
  let chunkTokens = 25
  let stride = 960

  let targetRaw = max(1, Int((duration * Double(sr)).rounded()))
  let target = ((targetRaw + chunkSamples - 1) / chunkSamples) * chunkSamples

  let ch0 = audioStereo48k.first ?? []
  let ch1 = audioStereo48k.count > 1 ? audioStereo48k[1] : ch0
  var bodyFlat = [Float](repeating: 0, count: 2 * target)
  let copyN = min(target, ch0.count)
  for i in 0..<copyN {
    bodyFlat[i] = max(-1.0, min(1.0, ch0[i]))
    bodyFlat[target + i] = max(-1.0, min(1.0, i < ch1.count ? ch1[i] : ch0[i]))
  }
  let body = MLXArray(bodyFlat, [1, 2, target])
  let head = MLXArray.zeros([1, 2, 8000], dtype: .float32)
  let headLat = dac.encode(head)

  let totalBodyTokens = target / stride
  var pieces: [MLXArray] = [headLat]
  let overlap = 5
  var start = 0
  while start < totalBodyTokens {
    let stop = min(start + chunkTokens, totalBodyTokens)
    let left = max(0, (start - overlap) * stride)
    let right = min(target, (stop + overlap) * stride)
    let lat = dac.encode(body[0..., 0..., left..<right])
    let drop = start - left / stride
    pieces.append(lat[0..., 0..., drop..<(drop + (stop - start))])
    start = stop
  }
  let audioRef = concatenated(pieces, axis: 2)

  let fullWav = concatenated([head, body], axis: 2)
  let speech = wav2vec.encode(fullWav, sampleRate: sr).transposed(0, 2, 1)
  guard audioRef.dim(-1) == speech.dim(-1) else {
    throw LocAvatarError.message("DAC (\(audioRef.dim(-1))) != Wav2Vec2 (\(speech.dim(-1)))")
  }
  eval(audioRef, speech)
  return (audioRef, speech)
}
