import Foundation
import LocAvatarCore
import LocAvatarWearAct
import MLX
import MLXFast
import MLXNN

private let kLoxiDim = 1536
private let kLoxiNumHeads = 12
private let kLoxiHeadDim = 128
private let kLoxiNumLayers = 30
private let kLoxiOutDim = 16
private let kLoxiFreqDim = 256
private let kLoxiTextLen = 512
private let kLoxiTimesteps: [Double] = [1000.0, 937.5, 833.3333, 625.0, 0.0]

@inline(__always)
private func patchify1x2x2CFHW(_ latCFHW: MLXArray) -> MLXArray {
  let c = latCFHW.dim(0), f = latCFHW.dim(1), h = latCFHW.dim(2), w = latCFHW.dim(3)
  let hp = h / 2, wp = w / 2
  return latCFHW.reshaped([c, f, hp, 2, wp, 2])
    .transposed(1, 2, 4, 0, 3, 5)
    .reshaped([f * hp * wp, c * 4])
}

@inline(__always)
private func unpatchify1x2x2CFHW(_ headOut: MLXArray, c: Int, f: Int, latH: Int, latW: Int) -> MLXArray {
  let hp = latH / 2, wp = latW / 2
  return headOut.reshaped([f, hp, wp, 2, 2, c])
    .transposed(5, 0, 1, 3, 2, 4)
    .reshaped([c, f, latH, latW])
}

private final class LoxiBlock {
  let saQKV: MLXLinearLayer
  let saO: MLXLinearLayer
  let saNormQ: MLXArray
  let saNormK: MLXArray
  let caQ: MLXLinearLayer
  let caO: MLXLinearLayer
  let caNormQ: MLXArray
  let caKBHSD: MLXArray
  let caVBHSD: MLXArray
  let caMask: MLXArray?
  let norm3W: MLXArray
  let norm3B: MLXArray
  let ffn0: MLXLinearLayer
  let ffn2: MLXLinearLayer
  let modulation: MLXArray

  init(store: CheckpointStore, idx: Int, dtype: DType, quantFP8Bits: Int?) throws {
    let p = "blocks.\(idx)"
    self.saQKV = try loadLinearFromStore(store, prefix: "\(p).self_attn.qkv", dtype: dtype, quantizeFP8OnLoadBits: quantFP8Bits)
    self.saO = try loadLinearFromStore(store, prefix: "\(p).self_attn.o", dtype: dtype, quantizeFP8OnLoadBits: quantFP8Bits)
    self.saNormQ = try store.getMLX("\(p).self_attn.norm_q.weight", dtype: dtype).reshaped([-1])
    self.saNormK = try store.getMLX("\(p).self_attn.norm_k.weight", dtype: dtype).reshaped([-1])

    self.caQ = try loadLinearFromStore(store, prefix: "\(p).cross_attn.q", dtype: dtype, quantizeFP8OnLoadBits: quantFP8Bits)
    self.caO = try loadLinearFromStore(store, prefix: "\(p).cross_attn.o", dtype: dtype, quantizeFP8OnLoadBits: quantFP8Bits)
    self.caNormQ = try store.getMLX("\(p).cross_attn.norm_q.weight", dtype: dtype).reshaped([-1])

    // Lossless compression of trailing identical cross-attn text padding tokens
    let kFull = try store.getMLX("\(p).cross_attn.k_cache", dtype: dtype)
    let vFull = try store.getMLX("\(p).cross_attn.v_cache", dtype: dtype)
    let (kF32, kShape) = try store.getFloat32Array("\(p).cross_attn.k_cache")
    let (vF32, _) = try store.getFloat32Array("\(p).cross_attn.v_cache")

    var maskArr: MLXArray? = nil
    if kShape.count == 2 && kShape[0] == kLoxiTextLen && kShape[1] == kLoxiDim {
      var u = kLoxiTextLen - 1
      let lastOff = (kLoxiTextLen - 1) * kLoxiDim
      while u > 0 {
        let prevOff = (u - 1) * kLoxiDim
        var same = true
        for j in 0..<kLoxiDim {
          if kF32[prevOff + j] != kF32[lastOff + j] || vF32[prevOff + j] != vF32[lastOff + j] {
            same = false
            break
          }
        }
        if !same { break }
        u -= 1
      }
      let nUnique = u + 1
      if nUnique <= 64 {
        let padLogW = Float(log(Double(kLoxiTextLen - u)))
        self.caKBHSD = kFull[0..<nUnique].reshaped([1, nUnique, kLoxiNumHeads, kLoxiHeadDim]).transposed(0, 2, 1, 3)
        self.caVBHSD = vFull[0..<nUnique].reshaped([1, nUnique, kLoxiNumHeads, kLoxiHeadDim]).transposed(0, 2, 1, 3)
        var mBuf = [Float](repeating: 0, count: nUnique)
        mBuf[nUnique - 1] = padLogW
        maskArr = MLXArray(mBuf, [1, 1, 1, nUnique]).asType(dtype)
      } else {
        self.caKBHSD = kFull.reshaped([1, kLoxiTextLen, kLoxiNumHeads, kLoxiHeadDim]).transposed(0, 2, 1, 3)
        self.caVBHSD = vFull.reshaped([1, kLoxiTextLen, kLoxiNumHeads, kLoxiHeadDim]).transposed(0, 2, 1, 3)
      }
    } else {
      let tLen = kFull.dim(0)
      self.caKBHSD = kFull.reshaped([1, tLen, kLoxiNumHeads, kLoxiHeadDim]).transposed(0, 2, 1, 3)
      self.caVBHSD = vFull.reshaped([1, tLen, kLoxiNumHeads, kLoxiHeadDim]).transposed(0, 2, 1, 3)
    }
    self.caMask = maskArr

    self.norm3W = try store.getMLX("\(p).norm3.weight", dtype: dtype).reshaped([-1])
    self.norm3B = try store.getMLX("\(p).norm3.bias", dtype: dtype).reshaped([-1])
    self.ffn0 = try loadLinearFromStore(store, prefix: "\(p).ffn.0", dtype: dtype, quantizeFP8OnLoadBits: quantFP8Bits)
    self.ffn2 = try loadLinearFromStore(store, prefix: "\(p).ffn.2", dtype: dtype, quantizeFP8OnLoadBits: quantFP8Bits)
    self.modulation = try store.getMLX("\(p).modulation", dtype: dtype).reshaped([6, kLoxiDim])
  }
}

private final class LoxiStageModel {
  let patchEmbed: MLXLinearLayer
  let headLinear: MLXLinearLayer
  let headMod: MLXArray
  let blocks: [LoxiBlock]
  let eHead: (MLXArray, MLXArray)
  let eProj: (MLXArray, MLXArray)

  init(url: URL, timesteps: (Double, Double), dtype: DType, quantFP8Bits: Int?) throws {
    let store = try CheckpointStore(url: url)
    self.patchEmbed = try loadLinearFromStore(store, prefix: "patch_embedding", dtype: dtype)
    let timeEmb0 = try loadLinearFromStore(store, prefix: "time_embedding.0", dtype: dtype)
    let timeEmb2 = try loadLinearFromStore(store, prefix: "time_embedding.2", dtype: dtype)
    let timeProj = try loadLinearFromStore(store, prefix: "time_projection.1", dtype: dtype)
    self.headLinear = try loadLinearFromStore(store, prefix: "head.head", dtype: dtype)
    self.headMod = try store.getMLX("head.modulation", dtype: dtype).reshaped([2, kLoxiDim])
    var blks: [LoxiBlock] = []
    blks.reserveCapacity(kLoxiNumLayers)
    for i in 0..<kLoxiNumLayers {
      blks.append(try LoxiBlock(store: store, idx: i, dtype: dtype, quantFP8Bits: quantFP8Bits))
    }
    self.blocks = blks

    let half = kLoxiFreqDim / 2
    var sinRows = [Float](repeating: 0, count: 2 * kLoxiFreqDim)
    for (r, t) in [timesteps.0, timesteps.1].enumerated() {
      for i in 0..<half {
        let ang = t * pow(10000.0, -Double(i) / Double(half))
        sinRows[r * kLoxiFreqDim + i] = Float(cos(ang))
        sinRows[r * kLoxiFreqDim + half + i] = Float(sin(ang))
      }
    }
    let tSin = MLXArray(sinRows, [2, kLoxiFreqDim]).asType(dtype)
    let emb = timeEmb2(siluExact(timeEmb0(tSin)))
    let proj = timeProj(siluExact(emb)).reshaped([2, 6, kLoxiDim])
    eval(emb, proj, headMod)
    self.eHead = (emb[0], emb[1])
    self.eProj = (proj[0], proj[1])
  }
}

/// Pure-Swift MLX Loxi-Edit Dual-Expert Causal DiT (Wan2.1 1.3B High + Low Noise).
public final class LoxiDiTMLX {
  public let dtype: DType
  private let high: LoxiStageModel
  private let low: LoxiStageModel

  private var latH = 0
  private var latW = 0
  private var hP = 0
  private var wP = 0
  private var frameLen = 0
  private var ropeTbl: [(MLXArray, MLXArray, MLXArray, MLXArray)] = []

  private var sharedK: [[MLXArray?]] = []
  private var sharedV: [[MLXArray?]] = []
  private var sinkEvenK: [[MLXArray?]] = []
  private var sinkEvenV: [[MLXArray?]] = []
  private var sinkOddV: [[MLXArray?]] = []

  public init(highURL: URL, lowURL: URL, dtype: DType = .bfloat16, quantFP8Bits: Int? = 8) throws {
    self.dtype = dtype
    self.high = try LoxiStageModel(url: highURL, timesteps: (kLoxiTimesteps[0], kLoxiTimesteps[1]), dtype: dtype, quantFP8Bits: quantFP8Bits)
    self.low = try LoxiStageModel(url: lowURL, timesteps: (kLoxiTimesteps[2], kLoxiTimesteps[3]), dtype: dtype, quantFP8Bits: quantFP8Bits)
    resetKVCache()
  }

  private func buildRopeTables() {
    let cT = 22, cH = 21, cW = 21, cTot = 64
    let dT = 44.0, dH = 42.0, dW = 42.0, dFull = 128.0
    var ft = [Double](repeating: 0, count: cT)
    var fh = [Double](repeating: 0, count: cH)
    var fw = [Double](repeating: 0, count: cW)
    var fid = [Double](repeating: 0, count: cTot)
    for i in 0..<cT { ft[i] = 1.0 / pow(10000.0, 2.0 * Double(i) / dT) }
    for i in 0..<cH { fh[i] = 1.0 / pow(10000.0, 2.0 * Double(i) / dH) }
    for i in 0..<cW { fw[i] = 1.0 / pow(10000.0, 2.0 * Double(i) / dW) }
    for i in 0..<cTot { fid[i] = 1.0 / pow(10000.0, 2.0 * Double(i) / dFull) }

    func packFrames(_ specs: [(Int, Int)]) -> (MLXArray, MLXArray) {
      let nTok = specs.count * frameLen
      var cosBuf = [Float](repeating: 0, count: nTok * cTot)
      var sinBuf = [Float](repeating: 0, count: nTok * cTot)
      var tok = 0
      for (tIdx, vidId) in specs {
        let tf = Double(tIdx), vf = Double(vidId)
        for y in 0..<hP {
          let yf = Double(y)
          for x in 0..<wP {
            let xf = Double(x)
            let base = tok * cTot
            for i in 0..<cT {
              let a = tf * ft[i] + vf * fid[i]
              cosBuf[base + i] = Float(cos(a)); sinBuf[base + i] = Float(sin(a))
            }
            for i in 0..<cH {
              let a = yf * fh[i] + vf * fid[cT + i]
              cosBuf[base + cT + i] = Float(cos(a)); sinBuf[base + cT + i] = Float(sin(a))
            }
            for i in 0..<cW {
              let a = xf * fw[i] + vf * fid[cT + cH + i]
              cosBuf[base + cT + cH + i] = Float(cos(a)); sinBuf[base + cT + cH + i] = Float(sin(a))
            }
            tok += 1
          }
        }
      }
      let cArr = MLXArray(cosBuf, [nTok, cTot])
      let sArr = MLXArray(sinBuf, [nTok, cTot])
      eval(cArr, sArr)
      return (cArr, sArr)
    }

    ropeTbl = []
    let (c0, s0) = packFrames([(0, 2), (0, 0), (1, 0), (0, 1), (1, 1)])
    ropeTbl.append((c0, s0, c0, s0))
    for ri in 1...5 {
      let (cq, sq) = packFrames([(ri, 0), (ri, 1)])
      var kSpecs = [(0, 2)]
      for t in 0...ri { kSpecs.append((t, 0)) }
      kSpecs.append((ri, 1))
      let (ck, sk) = packFrames(kSpecs)
      ropeTbl.append((cq, sq, ck, sk))
    }
    ropeTbl.append(ropeTbl[5])
  }

  public func prepare(latH: Int, latW: Int) {
    if self.latH == latH && self.latW == latW && !ropeTbl.isEmpty {
      resetKVCache()
      return
    }
    self.latH = latH
    self.latW = latW
    self.hP = latH / 2
    self.wP = latW / 2
    self.frameLen = hP * wP
    buildRopeTables()
    resetKVCache()
  }

  public func resetKVCache() {
    sharedK = [Array(repeating: nil, count: kLoxiNumLayers), Array(repeating: nil, count: kLoxiNumLayers)]
    sharedV = [Array(repeating: nil, count: kLoxiNumLayers), Array(repeating: nil, count: kLoxiNumLayers)]
    sinkEvenK = [Array(repeating: nil, count: kLoxiNumLayers), Array(repeating: nil, count: kLoxiNumLayers)]
    sinkEvenV = [Array(repeating: nil, count: kLoxiNumLayers), Array(repeating: nil, count: kLoxiNumLayers)]
    sinkOddV = [Array(repeating: nil, count: kLoxiNumLayers), Array(repeating: nil, count: kLoxiNumLayers)]
  }

  private func forwardStep(stepIdx: Int, startIdx: Int, fTotal: Int, inputCFHW: MLXArray) -> MLXArray {
    let mdl = stepIdx < 2 ? high : low
    let subTi = stepIdx & 1
    let stage = stepIdx >> 1
    let isEven = (subTi == 0)

    let eHead = isEven ? mdl.eHead.0 : mdl.eHead.1
    let e6 = isEven ? mdl.eProj.0 : mdl.eProj.1
    let fl = frameLen
    let sinkTok = 2 * fl
    let sQ = fTotal * fl
    let (cosQ, sinQ, cosK, sinK) = ropeTbl[min(startIdx, 6)]
    let scaleAttn = 1.0 / sqrtf(Float(kLoxiHeadDim))

    var x = mdl.patchEmbed(patchify1x2x2CFHW(inputCFHW.asType(dtype)))

    for li in 0..<kLoxiNumLayers {
      let b = mdl.blocks[li]
      let mod = e6 + b.modulation

      let h1 = layerNormNoAffine(x) * (1.0 + mod[1..<2]) + mod[0..<1]
      let qkv = b.saQKV(h1)
      let splits = split(qkv, parts: 3, axis: -1)
      let qN = rmsNormFull(splits[0], w: b.saNormQ).reshaped([sQ, kLoxiNumHeads, kLoxiHeadDim])
      let kN = rmsNormFull(splits[1], w: b.saNormK).reshaped([sQ, kLoxiNumHeads, kLoxiHeadDim])
      let vN = splits[2].reshaped([sQ, kLoxiNumHeads, kLoxiHeadDim])

      let qRoped = applyRopeInterleaved(qN, cosS64: cosQ, sinS64: sinQ)
      let kRoped: MLXArray
      let vAttn: MLXArray

      if startIdx == 0 {
        kRoped = applyRopeInterleaved(kN, cosS64: cosK, sinS64: sinK)
        if isEven {
          sinkEvenK[stage][li] = kRoped[0..<sinkTok]
          sinkEvenV[stage][li] = vN[0..<sinkTok]
        } else {
          sharedK[stage][li] = concatenated([kRoped[0..<sinkTok], kN[sinkTok..<(3 * fl)]], axis: 0)
          sinkOddV[stage][li] = vN[0..<sinkTok]
          sharedV[stage][li] = concatenated([vN[0..<sinkTok], vN[sinkTok..<(3 * fl)]], axis: 0)
        }
        vAttn = vN
      } else if startIdx >= 6 {
        let sk = sharedK[stage][li]!
        let sv = sharedV[stage][li]!
        let skNew: MLXArray
        let svNew: MLXArray
        let sinkK: MLXArray
        let sinkV: MLXArray
        if isEven {
          skNew = concatenated([sk[0..<sinkTok], sk[(3 * fl)..<(7 * fl)], kN], axis: 0)
          svNew = concatenated([sv[0..<sinkTok], sv[(3 * fl)..<(7 * fl)], vN], axis: 0)
          sharedK[stage][li] = skNew
          sharedV[stage][li] = svNew
          sinkK = sinkEvenK[stage][li]!
          sinkV = sinkEvenV[stage][li]!
        } else {
          skNew = concatenated([sk[0..<(6 * fl)], kN], axis: 0)
          svNew = concatenated([sv[0..<(6 * fl)], vN], axis: 0)
          sharedK[stage][li] = skNew
          sharedV[stage][li] = svNew
          sinkK = skNew[0..<sinkTok]
          sinkV = sinkOddV[stage][li]!
        }
        let tailKRoped = applyRopeInterleaved(skNew[sinkTok...], cosS64: cosK[sinkTok...], sinS64: sinK[sinkTok...])
        kRoped = concatenated([sinkK, tailKRoped], axis: 0)
        vAttn = concatenated([sinkV, svNew[sinkTok...]], axis: 0)
      } else {
        let sk = sharedK[stage][li]!
        let sv = sharedV[stage][li]!
        let prefixTok = (1 + startIdx) * fl
        let skNew = concatenated([sk[0..<prefixTok], kN], axis: 0)
        let svNew = concatenated([sv[0..<prefixTok], vN], axis: 0)
        sharedK[stage][li] = skNew
        sharedV[stage][li] = svNew
        let sinkK = isEven ? sinkEvenK[stage][li]! : skNew[0..<sinkTok]
        let sinkV = isEven ? sinkEvenV[stage][li]! : sinkOddV[stage][li]!
        let tailKRoped = applyRopeInterleaved(skNew[sinkTok...], cosS64: cosK[sinkTok...], sinS64: sinK[sinkTok...])
        kRoped = concatenated([sinkK, tailKRoped], axis: 0)
        vAttn = concatenated([sinkV, svNew[sinkTok...]], axis: 0)
      }

      let sK = kRoped.dim(0)
      let qBHSD = qRoped.reshaped([1, sQ, kLoxiNumHeads, kLoxiHeadDim]).transposed(0, 2, 1, 3)
      let kBHSD = kRoped.reshaped([1, sK, kLoxiNumHeads, kLoxiHeadDim]).transposed(0, 2, 1, 3)
      let vBHSD = vAttn.reshaped([1, sK, kLoxiNumHeads, kLoxiHeadDim]).transposed(0, 2, 1, 3)
      let saOut = MLXFast.scaledDotProductAttention(queries: qBHSD, keys: kBHSD, values: vBHSD, scale: scaleAttn, mask: nil)
        .transposed(0, 2, 1, 3).reshaped([sQ, kLoxiDim])
      x = x + b.saO(saOut) * mod[2..<3]

      // Cross-attention
      let xLN3 = layerNormAffine(x, w: b.norm3W, b: b.norm3B)
      let caQ = rmsNormFull(b.caQ(xLN3), w: b.caNormQ).reshaped([1, sQ, kLoxiNumHeads, kLoxiHeadDim]).transposed(0, 2, 1, 3)
      let caOut = MLXFast.scaledDotProductAttention(queries: caQ, keys: b.caKBHSD, values: b.caVBHSD, scale: scaleAttn, mask: b.caMask)
        .transposed(0, 2, 1, 3).reshaped([sQ, kLoxiDim])
      x = x + b.caO(caOut)

      // FFN
      let h2 = layerNormNoAffine(x) * (1.0 + mod[4..<5]) + mod[3..<4]
      x = x + b.ffn2(geluApprox(b.ffn0(h2))) * mod[5..<6]
    }

    let xn = layerNormNoAffine(x)
    let eh = eHead.reshaped([1, kLoxiDim])
    let hIn = xn * (1.0 + (mdl.headMod[1..<2] + eh)) + (mdl.headMod[0..<1] + eh)
    let headOut = mdl.headLinear(hIn)
    let npred = unpatchify1x2x2CFHW(headOut, c: kLoxiOutDim, f: fTotal, latH: latH, latW: latW)
    eval(npred)
    return npred
  }

  public func runChunk(cid: Int, refLat: MLXArray, condLat: MLXArray, noise0: MLXArray, epsSteps: [MLXArray]) -> MLXArray {
    let startIdx = cid == 0 ? 0 : min(cid + 1, 6)
    let f = cid == 0 ? 2 : 1
    let fTotal = cid == 0 ? 5 : 2
    var latCur = noise0.asType(dtype)

    for i in 0..<4 {
      let inp: MLXArray
      let latOff: Int
      if cid == 0 {
        inp = concatenated([refLat, latCur, condLat], axis: 1)
        latOff = 1
      } else {
        inp = concatenated([latCur, condLat], axis: 1)
        latOff = 0
      }
      let npredFull = forwardStep(stepIdx: i, startIdx: startIdx, fTotal: fTotal, inputCFHW: inp)
      let npred = npredFull[0..., latOff..<(latOff + f), 0..., 0...]

      let sigma = Float(kLoxiTimesteps[i] / 1000.0)
      let sigmaNext = Float(kLoxiTimesteps[i + 1] / 1000.0)
      let x0 = latCur.asType(.float32) - npred.asType(.float32) * sigma
      if sigmaNext > 0.0 {
        latCur = ((1.0 - sigmaNext) * x0 + sigmaNext * epsSteps[i].asType(.float32)).asType(dtype)
      } else {
        latCur = x0.asType(dtype)
      }
    }
    eval(latCur)
    return latCur
  }
}
