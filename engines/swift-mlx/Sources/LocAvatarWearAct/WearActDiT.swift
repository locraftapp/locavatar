import Foundation
import LocAvatarCore
import MLX
import MLXFast
import MLXNN

public struct WearActDiTConfig {
  public let dim = 3072
  public let ffnDim = 14336
  public let numHeads = 24
  public let headDim = 128
  public let numLayers = 30
  public let inDim = 48
  public let outDim = 48
  public let freqDim = 256
  public let textDim = 4096
  public let textLen = 512
  public let localAttnSize = 4
  public let numFramePerBlock = 2
  public let timestepShift: Double = 5.0
  public let pinFirstChunk = true
  public init() {}
}

@inline(__always)
public func layerNormAffine(_ x: MLXArray, w: MLXArray, b: MLXArray, eps: Float = 1e-6) -> MLXArray {
  let xf = x.asType(.float32)
  let mean = xf.mean(axis: -1, keepDims: true)
  let diff = xf - mean
  let varVal = (diff * diff).mean(axis: -1, keepDims: true)
  let xn = diff * rsqrt(varVal + eps)
  return (xn * w.asType(.float32) + b.asType(.float32)).asType(x.dtype)
}

@inline(__always)
public func rmsNormFull(_ x: MLXArray, w: MLXArray, eps: Float = 1e-6) -> MLXArray {
  let xf = x.asType(.float32)
  let rms = rsqrt((xf * xf).mean(axis: -1, keepDims: true) + eps)
  return (xf * rms * w.asType(.float32)).asType(x.dtype)
}

@inline(__always)
public func applyRopeInterleaved(_ xSHD: MLXArray, cosS64: MLXArray, sinS64: MLXArray) -> MLXArray {
  let s = xSHD.dim(0), h = xSHD.dim(1), d = xSHD.dim(2)
  let xf = xSHD.asType(.float32).reshaped([s, h, d / 2, 2])
  let x0 = xf[0..., 0..., 0..., 0]
  let x1 = xf[0..., 0..., 0..., 1]
  let cs = cosS64.reshaped([s, 1, d / 2])
  let sn = sinS64.reshaped([s, 1, d / 2])
  let o0 = x0 * cs - x1 * sn
  let o1 = x0 * sn + x1 * cs
  return stacked([o0, o1], axis: -1).reshaped([s, h, d]).asType(xSHD.dtype)
}

@inline(__always)
private func patchify1x2x2FCHW(_ latFCHW: MLXArray) -> MLXArray {
  let f = latFCHW.dim(0), c = latFCHW.dim(1), h = latFCHW.dim(2), w = latFCHW.dim(3)
  let hp = h / 2, wp = w / 2
  return latFCHW.reshaped([f, c, hp, 2, wp, 2])
    .transposed(0, 2, 4, 1, 3, 5)
    .reshaped([f * hp * wp, c * 4])
}

@inline(__always)
private func unpatchify1x2x2FCHW(_ headOut: MLXArray, f: Int, c: Int, latH: Int, latW: Int) -> MLXArray {
  let hp = latH / 2, wp = latW / 2
  return headOut.reshaped([f, hp, wp, 2, 2, c])
    .transposed(0, 5, 1, 3, 2, 4)
    .reshaped([f, c, latH, latW])
}

private final class WearActBlock {
  let modulation: MLXArray
  let norm3W: MLXArray
  let norm3B: MLXArray
  let saNormQ: MLXArray
  let saNormK: MLXArray
  let caNormQ: MLXArray
  let caNormK: MLXArray
  let saQKV: MLXLinearLayer
  let saO: MLXLinearLayer
  let caQ: MLXLinearLayer
  let caK: MLXLinearLayer
  let caV: MLXLinearLayer
  let caO: MLXLinearLayer
  let ffn0: MLXLinearLayer
  let ffn2: MLXLinearLayer

  init(store: CheckpointStore, idx: Int, dtype: DType, quantFP8Bits: Int?) throws {
    let p = "model.blocks.\(idx)"
    self.modulation = try store.getMLX("\(p).modulation", dtype: dtype).reshaped([6, -1])
    self.norm3W = try store.getMLX("\(p).norm3.weight", dtype: dtype).reshaped([-1])
    self.norm3B = try store.getMLX("\(p).norm3.bias", dtype: dtype).reshaped([-1])
    self.saNormQ = try store.getMLX("\(p).self_attn.norm_q.weight", dtype: dtype).reshaped([-1])
    self.saNormK = try store.getMLX("\(p).self_attn.norm_k.weight", dtype: dtype).reshaped([-1])
    self.caNormQ = try store.getMLX("\(p).cross_attn.norm_q.weight", dtype: dtype).reshaped([-1])
    self.caNormK = try store.getMLX("\(p).cross_attn.norm_k.weight", dtype: dtype).reshaped([-1])

    self.saQKV = try loadLinearFromStore(store, prefix: "\(p).self_attn.qkv", dtype: dtype, quantizeFP8OnLoadBits: quantFP8Bits)
    self.saO = try loadLinearFromStore(store, prefix: "\(p).self_attn.o", dtype: dtype, quantizeFP8OnLoadBits: quantFP8Bits)
    self.caQ = try loadLinearFromStore(store, prefix: "\(p).cross_attn.q", dtype: dtype, quantizeFP8OnLoadBits: quantFP8Bits)
    self.caK = try loadLinearFromStore(store, prefix: "\(p).cross_attn.k", dtype: dtype, quantizeFP8OnLoadBits: nil)
    self.caV = try loadLinearFromStore(store, prefix: "\(p).cross_attn.v", dtype: dtype, quantizeFP8OnLoadBits: nil)
    self.caO = try loadLinearFromStore(store, prefix: "\(p).cross_attn.o", dtype: dtype, quantizeFP8OnLoadBits: quantFP8Bits)
    self.ffn0 = try loadLinearFromStore(store, prefix: "\(p).ffn.0", dtype: dtype, quantizeFP8OnLoadBits: quantFP8Bits)
    self.ffn2 = try loadLinearFromStore(store, prefix: "\(p).ffn.2", dtype: dtype, quantizeFP8OnLoadBits: quantFP8Bits)
  }
}

/// Pure-Swift MLX WearAct-480p Causal DiT (Wan2.2-TI2V-5B based).
public final class WearActDiTMLX {
  public let cfg: WearActDiTConfig
  public let dtype: DType
  public let ckptURL: URL

  private var schedSigmas: [Double] = []
  private var schedTimesteps: [Double] = []

  private let patchEmbed: MLXLinearLayer
  private let textEmb0: MLXLinearLayer
  private let textEmb2: MLXLinearLayer
  private let timeEmb0: MLXLinearLayer
  private let timeEmb2: MLXLinearLayer
  private let timeProj: MLXLinearLayer
  private let headLinear: MLXLinearLayer
  private let headMod: MLXArray
  private let blocks: [WearActBlock]

  private var timeCache: [Int: (MLXArray, MLXArray)] = [:]

  private var latH = 0
  private var latW = 0
  private var hP = 0
  private var wP = 0
  private var frameSeqlen = 0
  private var numRef = 0
  private var sinkTokens = 0
  private var physicalCacheFrames = 0
  private var physicalCacheTokens = 0
  private var localEndTokens = 0
  private var globalEndTokens = 0

  private var ropeCos: MLXArray? = nil
  private var ropeSin: MLXArray? = nil
  private var kvK: [MLXArray?] = []
  private var kvV: [MLXArray?] = []
  private var kvKRopedCache: [MLXArray?] = []
  private var caKCache: [MLXArray] = []
  private var caVCache: [MLXArray] = []

  public init(ckptURL: URL, cfg: WearActDiTConfig = WearActDiTConfig(), dtype: DType = .bfloat16, quantFP8Bits: Int? = 4) throws {
    self.cfg = cfg
    self.dtype = dtype
    self.ckptURL = ckptURL

    // Build FlowMatchScheduler tables (shift = 5.0)
    let n = 1000
    let shift = cfg.timestepShift
    schedSigmas.reserveCapacity(n)
    schedTimesteps.reserveCapacity(n)
    for i in 0..<n {
      let s = 1.0 - Double(i) / Double(n)
      let shifted = (shift * s) / (1.0 + (shift - 1.0) * s)
      schedSigmas.append(shifted)
      schedTimesteps.append(shifted * 1000.0)
    }

    let store = try CheckpointStore(url: ckptURL)
    self.patchEmbed = try loadLinearFromStore(store, prefix: "model.patch_embedding", dtype: dtype)
    self.textEmb0 = try loadLinearFromStore(store, prefix: "model.text_embedding.0", dtype: dtype)
    self.textEmb2 = try loadLinearFromStore(store, prefix: "model.text_embedding.2", dtype: dtype)
    self.timeEmb0 = try loadLinearFromStore(store, prefix: "model.time_embedding.0", dtype: dtype)
    self.timeEmb2 = try loadLinearFromStore(store, prefix: "model.time_embedding.2", dtype: dtype)
    self.timeProj = try loadLinearFromStore(store, prefix: "model.time_projection.1", dtype: dtype)
    self.headLinear = try loadLinearFromStore(store, prefix: "model.head.head", dtype: dtype)
    self.headMod = try store.getMLX("model.head.modulation", dtype: dtype).reshaped([2, -1])

    var blks: [WearActBlock] = []
    blks.reserveCapacity(cfg.numLayers)
    for i in 0..<cfg.numLayers {
      blks.append(try WearActBlock(store: store, idx: i, dtype: dtype, quantFP8Bits: quantFP8Bits))
    }
    self.blocks = blks

    precomputeTimeEmbeddings()
    eval(headMod)
  }

  public func sigmaForTimestep(_ timestep: Int) -> Float {
    let target = Double(timestep)
    var bestIdx = 0
    var bestDist = abs(schedTimesteps[0] - target)
    for i in 1..<schedTimesteps.count {
      let d = abs(schedTimesteps[i] - target)
      if d < bestDist {
        bestDist = d
        bestIdx = i
      }
    }
    return Float(schedSigmas[bestIdx])
  }

  public func schedule(firstChunk: Bool) -> [Int] {
    let raw = firstChunk ? [1000, 750, 500, 250] : [1000, 500]
    return raw.map { t in
      let idx = 1000 - t
      let val = (idx >= 0 && idx < schedTimesteps.count) ? schedTimesteps[idx] : 0.0
      return Int(val)
    }
  }

  private func precomputeTimeEmbeddings() {
    var tsList = [0, 250, 500, 750, 1000]
    for t in schedule(firstChunk: true) + schedule(firstChunk: false) {
      if !tsList.contains(t) { tsList.append(t) }
    }
    let half = cfg.freqDim / 2
    var inv = [Double](repeating: 0, count: half)
    for i in 0..<half {
      inv[i] = pow(10000.0, -Double(i) / Double(half))
    }
    var sinRows = [Float](repeating: 0, count: tsList.count * cfg.freqDim)
    for (r, t) in tsList.enumerated() {
      let tf = Double(t)
      for i in 0..<half {
        let ang = tf * inv[i]
        sinRows[r * cfg.freqDim + i] = Float(cos(ang))
        sinRows[r * cfg.freqDim + half + i] = Float(sin(ang))
      }
    }
    let tSin = MLXArray(sinRows, [tsList.count, cfg.freqDim]).asType(dtype)
    let h1 = siluExact(timeEmb0(tSin))
    let emb = timeEmb2(h1)
    let proj = timeProj(siluExact(emb)).reshaped([tsList.count, 6, cfg.dim])
    eval(emb, proj)
    for (idx, t) in tsList.enumerated() {
      timeCache[t] = (emb[idx], proj[idx])
    }
  }

  private func buildRopeTable(maxF: Int) {
    let cT = 22, cH = 21, cW = 21
    let dT = 44.0, dH = 42.0, dW = 42.0
    var ft = [Double](repeating: 0, count: cT)
    var fh = [Double](repeating: 0, count: cH)
    var fw = [Double](repeating: 0, count: cW)
    for i in 0..<cT { ft[i] = 1.0 / pow(10000.0, 2.0 * Double(i) / dT) }
    for i in 0..<cH { fh[i] = 1.0 / pow(10000.0, 2.0 * Double(i) / dH) }
    for i in 0..<cW { fw[i] = 1.0 / pow(10000.0, 2.0 * Double(i) / dW) }

    let totalTok = maxF * frameSeqlen
    var cosBuf = [Float](repeating: 0, count: totalTok * 64)
    var sinBuf = [Float](repeating: 0, count: totalTok * 64)
    var pos = 0
    for f in 0..<maxF {
      let fp = Double(f - numRef)
      for y in 0..<hP {
        let yp = Double(y)
        for x in 0..<wP {
          let xp = Double(x)
          let base = pos * 64
          for i in 0..<cT {
            let a = fp * ft[i]
            cosBuf[base + i] = Float(cos(a)); sinBuf[base + i] = Float(sin(a))
          }
          for i in 0..<cH {
            let a = yp * fh[i]
            cosBuf[base + cT + i] = Float(cos(a)); sinBuf[base + cT + i] = Float(sin(a))
          }
          for i in 0..<cW {
            let a = xp * fw[i]
            cosBuf[base + cT + cH + i] = Float(cos(a)); sinBuf[base + cT + cH + i] = Float(sin(a))
          }
          pos += 1
        }
      }
    }
    let cArr = MLXArray(cosBuf, [totalTok, 64])
    let sArr = MLXArray(sinBuf, [totalTok, 64])
    eval(cArr, sArr)
    self.ropeCos = cArr
    self.ropeSin = sArr
  }

  public func prepare(latH: Int, latW: Int, numRefFrames: Int = 1) {
    if self.latH == latH && self.latW == latW && self.numRef == numRefFrames && ropeCos != nil {
      resetKVCache()
      return
    }
    self.latH = latH
    self.latW = latW
    self.hP = latH / 2
    self.wP = latW / 2
    self.frameSeqlen = hP * wP
    self.numRef = numRefFrames
    let pin = cfg.pinFirstChunk ? cfg.numFramePerBlock : 0
    self.sinkTokens = (numRef + pin) * frameSeqlen
    self.physicalCacheFrames = numRef + pin + cfg.localAttnSize
    self.physicalCacheTokens = physicalCacheFrames * frameSeqlen
    buildRopeTable(maxF: physicalCacheFrames + 2 * cfg.numFramePerBlock + 4)
    resetKVCache()
  }

  public func resetKVCache() {
    localEndTokens = 0
    globalEndTokens = 0
    kvK = Array(repeating: nil, count: cfg.numLayers)
    kvV = Array(repeating: nil, count: cfg.numLayers)
    kvKRopedCache = Array(repeating: nil, count: cfg.numLayers)
  }

  public func setPromptEmbeds(_ promptEmbeds: MLXArray) {
    var x = promptEmbeds.asType(dtype)
    if x.ndim == 3 { x = x[0] }
    let ctx = textEmb2(geluApprox(textEmb0(x)))
    let tLen = ctx.dim(0)
    caKCache = []
    caVCache = []
    caKCache.reserveCapacity(cfg.numLayers)
    caVCache.reserveCapacity(cfg.numLayers)
    for blk in blocks {
      let k = rmsNormFull(blk.caK(ctx), w: blk.caNormK)
        .reshaped([1, tLen, cfg.numHeads, cfg.headDim]).transposed(0, 2, 1, 3)
      let v = blk.caV(ctx)
        .reshaped([1, tLen, cfg.numHeads, cfg.headDim]).transposed(0, 2, 1, 3)
      caKCache.append(k)
      caVCache.append(v)
    }
    eval(caKCache + caVCache)
  }

  private func runBlock(
    li: Int,
    x: MLXArray,
    eFrame: MLXArray,
    cosQ: MLXArray,
    sinQ: MLXArray,
    isCommit: Bool,
    stepIdx: Int,
    rollCache: Bool,
    numEvicted: Int
  ) -> MLXArray {
    let b = blocks[li]
    let c = cfg.dim
    let nh = cfg.numHeads, hd = cfg.headDim
    let fl = frameSeqlen
    let s = x.dim(0)
    let numF = s / fl
    let scaleAttn = 1.0 / sqrtf(Float(hd))

    let mod = eFrame + b.modulation.reshaped([1, 6, c])
    var xf = x.reshaped([numF, fl, c])
    let h1 = (layerNormNoAffine(xf) * (1.0 + mod[0..., 1..<2, 0...]) + mod[0..., 0..<1, 0...]).reshaped([s, c])

    let qkv = b.saQKV(h1)
    let splits = split(qkv, parts: 3, axis: -1)
    let qN = rmsNormFull(splits[0], w: b.saNormQ).reshaped([s, nh, hd])
    let kN = rmsNormFull(splits[1], w: b.saNormK).reshaped([s, nh, hd])
    let vSHD = splits[2].reshaped([s, nh, hd])

    let qRoped = applyRopeInterleaved(qN, cosS64: cosQ, sinS64: sinQ)
    let kCurRoped = applyRopeInterleaved(kN, cosS64: cosQ, sinS64: sinQ)

    let qBHSD = qRoped.reshaped([1, s, nh, hd]).transposed(0, 2, 1, 3)
    let kBHSD: MLXArray
    let vBHSD: MLXArray

    if isCommit {
      if let prevK = kvK[li], let prevV = kvV[li] {
        if rollCache {
          let keepStart = sinkTokens + numEvicted
          kvK[li] = concatenated([prevK[0..<sinkTokens], prevK[keepStart..<localEndTokens], kN], axis: 0)
          kvV[li] = concatenated([prevV[0..<sinkTokens], prevV[keepStart..<localEndTokens], vSHD], axis: 0)
        } else {
          kvK[li] = concatenated([prevK, kN], axis: 0)
          kvV[li] = concatenated([prevV, vSHD], axis: 0)
        }
      } else {
        kvK[li] = kN
        kvV[li] = vSHD
      }
      kvKRopedCache[li] = nil
      if li == cfg.numLayers - 1 { return x }
      kBHSD = kCurRoped.reshaped([1, s, nh, hd]).transposed(0, 2, 1, 3)
      vBHSD = vSHD.reshaped([1, s, nh, hd]).transposed(0, 2, 1, 3)
    } else {
      let cachedTok = localEndTokens
      let kAll: MLXArray
      let vAll: MLXArray
      if cachedTok > 0, let ck = kvK[li], let cv = kvV[li] {
        if stepIdx == 0 || kvKRopedCache[li] == nil {
          kvKRopedCache[li] = applyRopeInterleaved(ck, cosS64: ropeCos![0..<cachedTok], sinS64: ropeSin![0..<cachedTok])
        }
        kAll = concatenated([kvKRopedCache[li]!, kCurRoped], axis: 0)
        vAll = concatenated([cv, vSHD], axis: 0)
      } else {
        kAll = kCurRoped
        vAll = vSHD
      }
      let sK = kAll.dim(0)
      kBHSD = kAll.reshaped([1, sK, nh, hd]).transposed(0, 2, 1, 3)
      vBHSD = vAll.reshaped([1, sK, nh, hd]).transposed(0, 2, 1, 3)
    }

    let saOut = MLXFast.scaledDotProductAttention(queries: qBHSD, keys: kBHSD, values: vBHSD, scale: scaleAttn, mask: nil)
      .transposed(0, 2, 1, 3).reshaped([s, c])
    xf = xf + b.saO(saOut).reshaped([numF, fl, c]) * mod[0..., 2..<3, 0...]

    // Cross-attention
    let xLN3 = layerNormAffine(xf.reshaped([s, c]), w: b.norm3W, b: b.norm3B)
    let caQ = rmsNormFull(b.caQ(xLN3), w: b.caNormQ).reshaped([1, s, nh, hd]).transposed(0, 2, 1, 3)
    let caOut = MLXFast.scaledDotProductAttention(queries: caQ, keys: caKCache[li], values: caVCache[li], scale: scaleAttn, mask: nil)
      .transposed(0, 2, 1, 3).reshaped([s, c])
    xf = xf + b.caO(caOut).reshaped([numF, fl, c])

    // FFN
    let h2 = (layerNormNoAffine(xf) * (1.0 + mod[0..., 4..<5, 0...]) + mod[0..., 3..<4, 0...]).reshaped([s, c])
    let ffnOut = b.ffn2(geluApprox(b.ffn0(h2))).reshaped([numF, fl, c])
    xf = xf + ffnOut * mod[0..., 5..<6, 0...]
    return xf.reshaped([s, c])
  }

  public func commitReference(_ refLatentFCHW: MLXArray) {
    commitFrames(refLatentFCHW, rollCache: false)
    let s = numRef * frameSeqlen
    localEndTokens += s
    globalEndTokens += s
  }

  public func commitChunk(_ cleanXFCHW: MLXArray, startFrame: Int) {
    let s = cfg.numFramePerBlock * frameSeqlen
    let roll = (localEndTokens + s) > physicalCacheTokens
    commitFrames(cleanXFCHW, rollCache: roll)
    globalEndTokens = (startFrame + cfg.numFramePerBlock) * frameSeqlen
    localEndTokens = roll ? physicalCacheTokens : (localEndTokens + s)
  }

  private func commitFrames(_ cleanXFCHW: MLXArray, rollCache: Bool) {
    let numFrames = cleanXFCHW.dim(0)
    let s = numFrames * frameSeqlen
    var x = patchEmbed(patchify1x2x2FCHW(cleanXFCHW.asType(dtype)))
    let (_, eZeroProj) = timeCache[0]!
    let eFrame = broadcast(eZeroProj.reshaped([1, 6, cfg.dim]), to: [numFrames, 6, cfg.dim])
    let cosQ = ropeCos![0..<s]
    let sinQ = ropeSin![0..<s]
    let numEvicted = rollCache ? (localEndTokens + s - physicalCacheTokens) : 0
    for li in 0..<cfg.numLayers {
      x = runBlock(
        li: li, x: x, eFrame: eFrame, cosQ: cosQ, sinQ: sinQ,
        isCommit: true, stepIdx: 0, rollCache: rollCache, numEvicted: numEvicted
      )
    }
    eval(kvK.compactMap { $0 } + kvV.compactMap { $0 })
  }

  public func denoiseStep(noisyXFCHW: MLXArray, srcYFCHW: MLXArray, timestep: Int, stepIdx: Int) -> MLXArray {
    let blk = cfg.numFramePerBlock
    let fl = frameSeqlen
    let blkTok = blk * fl

    let pNoisy = patchify1x2x2FCHW(noisyXFCHW.asType(dtype))
    let pSrc = patchify1x2x2FCHW(srcYFCHW.asType(dtype))
    var x = patchEmbed(concatenated([pNoisy, pSrc], axis: 0))

    let (eNoisyHead, eNoisyProj) = timeCache[timestep]!
    let (_, eZeroProj) = timeCache[0]!
    let eFrame = concatenated([
      broadcast(eNoisyProj.reshaped([1, 6, cfg.dim]), to: [blk, 6, cfg.dim]),
      broadcast(eZeroProj.reshaped([1, 6, cfg.dim]), to: [blk, 6, cfg.dim]),
    ], axis: 0)

    let cachedFrames = localEndTokens / fl
    let off = cachedFrames * fl
    let cSeg = ropeCos![off..<(off + blkTok)]
    let sSeg = ropeSin![off..<(off + blkTok)]
    let cosCur = concatenated([cSeg, cSeg], axis: 0)
    let sinCur = concatenated([sSeg, sSeg], axis: 0)

    for li in 0..<cfg.numLayers {
      x = runBlock(
        li: li, x: x, eFrame: eFrame, cosQ: cosCur, sinQ: sinCur,
        isCommit: false, stepIdx: stepIdx, rollCache: false, numEvicted: 0
      )
    }

    let xNoisy = x[0..<blkTok].reshaped([blk, fl, cfg.dim])
    let xn = layerNormNoAffine(xNoisy)
    let e0 = (headMod[0] + eNoisyHead).reshaped([1, 1, cfg.dim])
    let e1 = (headMod[1] + eNoisyHead).reshaped([1, 1, cfg.dim])
    let hIn = (xn * (1.0 + e1) + e0).reshaped([blkTok, cfg.dim])
    let headOut = headLinear(hIn)
    let flow = unpatchify1x2x2FCHW(headOut, f: blk, c: cfg.outDim, latH: latH, latW: latW)
    let sigmaT = sigmaForTimestep(timestep)
    let x0 = (noisyXFCHW.asType(.float32) - sigmaT * flow.asType(.float32)).asType(dtype)
    eval(x0)
    return x0
  }
}
