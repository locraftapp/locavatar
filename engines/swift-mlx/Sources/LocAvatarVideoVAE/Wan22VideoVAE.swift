import Foundation
import LocAvatarCore
import MLX
import MLXNN

public let wan22MeanValues: [Float] = [
  -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
  -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
  -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
  -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
  -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
  0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
]

public let wan22StdValues: [Float] = [
  0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
  0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
  0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
  0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
  0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
  0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
]

public final class Wan22EncoderMLX {
  public struct DownLevel {
    public let outDim: Int
    public let tFlag: Bool
    public let sFlag: Bool
    public let blocks: [ResBlock3D]
    public let rConv: Conv2DBTHWC?
    public let rTime: CausalConv3D?
  }

  public let dtype: DType
  public let mean: MLXArray
  public let invStd: MLXArray
  public let conv1In: CausalConv3D
  public let downs: [DownLevel]
  public let mid0: ResBlock3D
  public let midAttn: AttnBlock3D
  public let mid2: ResBlock3D
  public let headG: MLXArray
  public let headConv: CausalConv3D
  public let quantConv: CausalConv3D

  public init(weightsURL: URL, dtype: DType = .bfloat16) throws {
    self.dtype = dtype
    let (allW, _) = try CheckpointStore.loadAllFast(url: weightsURL)
    func getW(_ key: String) throws -> MLXArray {
      guard let w = allW[key] else {
        throw LocAvatarError.message("Missing Wan2.2 encoder key: \(key)")
      }
      return w.asType(dtype)
    }

    self.mean = MLXArray(wan22MeanValues, [1, 1, 1, 1, 48])
    self.invStd = (1.0 / MLXArray(wan22StdValues, [1, 1, 1, 1, 48]))

    self.conv1In = CausalConv3D(
      weightOITHW: try getW("encoder.conv1.weight"),
      bias: try getW("encoder.conv1.bias"),
      padding: (1, 1, 1)
    )

    let dimMult = [1, 2, 4, 4]
    let dims = ([1] + dimMult).map { 160 * $0 }
    let tDown = [false, true, true]
    var levels: [DownLevel] = []
    for i in 0..<dimMult.count {
      let inD = dims[i]
      let outD = dims[i + 1]
      let tFlag = i < tDown.count ? tDown[i] : false
      let sFlag = i != dimMult.count - 1
      var blocks: [ResBlock3D] = []
      var curD = inD
      for j in 0..<2 {
        let pfx = "encoder.downsamples.\(i).downsamples.\(j)"
        blocks.append(try ResBlock3D(getW: getW, prefix: pfx, hasShortcut: curD != outD))
        curD = outD
      }
      var rConv: Conv2DBTHWC? = nil
      var rTime: CausalConv3D? = nil
      if sFlag {
        let rp = "encoder.downsamples.\(i).downsamples.2"
        rConv = Conv2DBTHWC(
          weightOIHW: try getW("\(rp).resample.1.weight"),
          bias: try getW("\(rp).resample.1.bias"),
          stride: (2, 2),
          padMode: .asym
        )
        if tFlag {
          rTime = CausalConv3D(
            weightOITHW: try getW("\(rp).time_conv.weight"),
            bias: try getW("\(rp).time_conv.bias"),
            stride: (2, 1, 1),
            padding: (0, 0, 0)
          )
        }
      }
      levels.append(DownLevel(outDim: outD, tFlag: tFlag, sFlag: sFlag, blocks: blocks, rConv: rConv, rTime: rTime))
    }
    self.downs = levels
    self.mid0 = try ResBlock3D(getW: getW, prefix: "encoder.middle.0", hasShortcut: false)
    self.midAttn = try AttnBlock3D(getW: getW, prefix: "encoder.middle.1")
    self.mid2 = try ResBlock3D(getW: getW, prefix: "encoder.middle.2", hasShortcut: false)
    self.headG = try getW("encoder.head.0.gamma").reshaped([-1])
    self.headConv = CausalConv3D(
      weightOITHW: try getW("encoder.head.2.weight"),
      bias: try getW("encoder.head.2.bias"),
      padding: (1, 1, 1)
    )
    self.quantConv = CausalConv3D(
      weightOITHW: try getW("conv1.weight"),
      bias: try getW("conv1.bias"),
      padding: (0, 0, 0)
    )
    eval(headG, mean, invStd)
  }

  /// Encode `[H, W, 3]` float32 in `[-1, 1]` -> normalized `[1, 48, 1, H/16, W/16]` float32.
  public func encodeSingleImage(_ imageHWCNeg1To1: MLXArray) -> MLXArray {
    var x = imageHWCNeg1To1.asType(dtype)
    if x.ndim == 3 {
      x = x.reshaped([1, 1, x.dim(0), x.dim(1), x.dim(2)])
    } else if x.ndim == 4 {
      x = x.reshaped([x.dim(0), 1, x.dim(1), x.dim(2), x.dim(3)])
    }
    x = patchify2xBTHWC(x)
    var h = conv1In(x)
    var noCache: [VAECacheSlot]? = nil
    var dummyIdx = 0
    for lvl in downs {
      let shortcut = avgDown3D(h, outChannels: lvl.outDim, factorT: lvl.tFlag ? 2 : 1, factorS: lvl.sFlag ? 2 : 1)
      for blk in lvl.blocks {
        h = blk.call(h, featCache: &noCache, featIdx: &dummyIdx)
      }
      if let rc = lvl.rConv {
        h = rc(h)
      }
      h = h + shortcut
    }
    h = mid0.call(h, featCache: &noCache, featIdx: &dummyIdx)
    h = midAttn(h)
    h = mid2.call(h, featCache: &noCache, featIdx: &dummyIdx)
    h = headConv(siluExact(rmsNormChannel(h, gamma: headG)))
    h = quantConv(h)
    let mu = h[0..., 0..., 0..., 0..., 0..<48].asType(.float32)
    let lat = (mu - mean) * invStd
    let out = lat.transposed(0, 4, 1, 2, 3)
    eval(out)
    return out
  }
}

public final class LightVAEDecoderMLX {
  public struct UpLevel {
    public let outDim: Int
    public let tFlag: Bool
    public let uFlag: Bool
    public let blocks: [ResBlock3D]
    public let rConv: Conv2DBTHWC?
    public let rTime: CausalConv3D?
  }

  public let dtype: DType
  public let mean: MLXArray
  public let std: MLXArray
  public let conv2: CausalConv3D
  public let decConv1: CausalConv3D
  public let mid0: ResBlock3D
  public let midAttn: AttnBlock3D
  public let mid2: ResBlock3D
  public let ups: [UpLevel]
  public let headG: MLXArray
  public let headConv: CausalConv3D

  private let numCacheSlots: Int
  private var featCache: [VAECacheSlot] = []
  private var firstChunk: Bool = true

  public init(url: URL, dtype: DType = .bfloat16) throws {
    self.dtype = dtype
    var isDir: ObjCBool = false
    FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir)
    let ckptURL = isDir.boolValue ? url.appendingPathComponent("decoder.safetensors") : url
    let cfgURL = (isDir.boolValue ? url : url.deletingLastPathComponent()).appendingPathComponent("config.json")

    var useEma = true
    var pruningRate = 0.75
    if let cfgData = try? Data(contentsOf: cfgURL),
       let cfgObj = try? JSONSerialization.jsonObject(with: cfgData) as? [String: Any] {
      if let ue = cfgObj["use_ema"] as? Bool { useEma = ue }
      if let pr = cfgObj["pruning_rate"] as? Double { pruningRate = pr }
    }
    let decDim = max(1, Int((256.0 * (1.0 - pruningRate)).rounded()))

    let (allW, _) = try CheckpointStore.loadAllFast(url: ckptURL)
    func loadW(_ prefix: String, _ key: String) throws -> MLXArray {
      let full = "ae.student.\(prefix).\(key)"
      let ema = "model_ema." + full.replacingOccurrences(of: ".", with: "")
      if useEma, let w = allW[ema] { return w.asType(dtype) }
      if let w = allW[full] { return w.asType(dtype) }
      let direct = "\(prefix).\(key)"
      if let w = allW[direct] { return w.asType(dtype) }
      throw LocAvatarError.message("Missing LightVAE key \(full) / \(direct)")
    }

    self.mean = MLXArray(wan22MeanValues, [1, 1, 1, 1, 48])
    self.std = MLXArray(wan22StdValues, [1, 1, 1, 1, 48])

    self.conv2 = CausalConv3D(weightOITHW: try loadW("conv2", "weight"), bias: try loadW("conv2", "bias"), padding: (0, 0, 0))
    self.decConv1 = CausalConv3D(weightOITHW: try loadW("decoder", "conv1.weight"), bias: try loadW("decoder", "conv1.bias"), padding: (1, 1, 1))
    self.mid0 = try ResBlock3D(getW: { try loadW("decoder", $0) }, prefix: "middle.0", hasShortcut: false)
    self.midAttn = try AttnBlock3D(getW: { try loadW("decoder", $0) }, prefix: "middle.1")
    self.mid2 = try ResBlock3D(getW: { try loadW("decoder", $0) }, prefix: "middle.2", hasShortcut: false)

    let dimMult = [1, 2, 4, 4]
    let dims = ([dimMult.last!] + dimMult.reversed()).map { decDim * $0 }
    let tUp = [true, true, false]
    var upLevels: [UpLevel] = []
    var slots = 1 + 4 + 1
    for i in 0..<dimMult.count {
      let inD = dims[i]
      let outD = dims[i + 1]
      let tFlag = i < tUp.count ? tUp[i] : false
      let uFlag = i != dimMult.count - 1
      var blocks: [ResBlock3D] = []
      var curD = inD
      for j in 0..<3 {
        let pfx = "upsamples.\(i).upsamples.\(j)"
        blocks.append(try ResBlock3D(getW: { try loadW("decoder", $0) }, prefix: pfx, hasShortcut: curD != outD))
        curD = outD
      }
      var rConv: Conv2DBTHWC? = nil
      var rTime: CausalConv3D? = nil
      if uFlag {
        let rp = "upsamples.\(i).upsamples.3"
        rConv = Conv2DBTHWC(
          weightOIHW: try loadW("decoder", "\(rp).resample.1.weight"),
          bias: try loadW("decoder", "\(rp).resample.1.bias"),
          padMode: .same
        )
        if tFlag {
          rTime = CausalConv3D(
            weightOITHW: try loadW("decoder", "\(rp).time_conv.weight"),
            bias: try loadW("decoder", "\(rp).time_conv.bias"),
            padding: (1, 0, 0)
          )
        }
      }
      slots += 6 + (tFlag && uFlag ? 1 : 0)
      upLevels.append(UpLevel(outDim: outD, tFlag: tFlag, uFlag: uFlag, blocks: blocks, rConv: rConv, rTime: rTime))
    }
    self.ups = upLevels
    self.headG = try loadW("decoder", "head.0.gamma").reshaped([-1])
    self.headConv = CausalConv3D(
      weightOITHW: try loadW("decoder", "head.2.weight"),
      bias: try loadW("decoder", "head.2.bias"),
      padding: (1, 1, 1)
    )
    self.numCacheSlots = slots
    eval(headG, mean, std)
    resetStream()
  }

  public func resetStream() {
    featCache = Array(repeating: .empty, count: numCacheSlots)
    firstChunk = true
  }

  /// Decode `[1, 48, 1, h, w]` -> `[T_out, H, W, 3]` float32 in `[-1, 1]`.
  public func decodeStreamingChunk(_ zBCTHW: MLXArray) -> MLXArray {
    var z = zBCTHW.asType(.float32).transposed(0, 2, 3, 4, 1)
    z = (z * std + mean).asType(dtype)
    var x = conv2(z)

    var fcOpt: [VAECacheSlot]? = featCache
    var featIdx = 0
    let isFirst = firstChunk

    x = cacheConv3D(decConv1, x, featCache: &fcOpt, featIdx: &featIdx)
    x = mid0.call(x, featCache: &fcOpt, featIdx: &featIdx)
    x = midAttn(x)
    x = mid2.call(x, featCache: &fcOpt, featIdx: &featIdx)

    for lvl in ups {
      let xIn = x
      for blk in lvl.blocks {
        x = blk.call(x, featCache: &fcOpt, featIdx: &featIdx)
      }
      if lvl.uFlag {
        if lvl.tFlag, let rTime = lvl.rTime {
          let idx = featIdx
          var fc = fcOpt!
          switch fc[idx] {
          case .empty:
            fc[idx] = .rep
            fcOpt = fc
            featIdx += 1
          case .rep:
            let tLen = x.dim(1)
            let tailStart = max(0, tLen - vaeCacheT)
            var cacheX = x[0..., tailStart..., 0..., 0..., 0...]
            if cacheX.dim(1) < 2 {
              cacheX = concatenated([zeros(like: cacheX), cacheX], axis: 1)
            }
            x = rTime(x)
            fc[idx] = .tensor(cacheX)
            fcOpt = fc
            featIdx += 1
            let b = x.dim(0), t = x.dim(1), h = x.dim(2), w = x.dim(3), c2 = x.dim(4)
            let c = c2 / 2
            x = x.reshaped([b, t, h, w, 2, c]).transposed(0, 1, 4, 2, 3, 5).reshaped([b, t * 2, h, w, c])
          case .tensor(let prev):
            let tLen = x.dim(1)
            let tailStart = max(0, tLen - vaeCacheT)
            var cacheX = x[0..., tailStart..., 0..., 0..., 0...]
            if cacheX.dim(1) < 2 {
              let pt = prev.dim(1)
              cacheX = concatenated([prev[0..., (pt - 1)..., 0..., 0..., 0...], cacheX], axis: 1)
            }
            x = rTime(x, cacheX: prev)
            fc[idx] = .tensor(cacheX)
            fcOpt = fc
            featIdx += 1
            let b = x.dim(0), t = x.dim(1), h = x.dim(2), w = x.dim(3), c2 = x.dim(4)
            let c = c2 / 2
            x = x.reshaped([b, t, h, w, 2, c]).transposed(0, 1, 4, 2, 3, 5).reshaped([b, t * 2, h, w, c])
          }
        }
        x = nearest2xBTHWC(x)
        if let rc = lvl.rConv { x = rc(x) }
        x = x + dupUp3D(xIn, outChannels: lvl.outDim, factorT: lvl.tFlag ? 2 : 1, factorS: 2, firstChunk: isFirst)
      }
    }

    x = siluExact(rmsNormChannel(x, gamma: headG))
    x = cacheConv3D(headConv, x, featCache: &fcOpt, featIdx: &featIdx)
    x = unpatchify2xBTHWC(x)
    featCache = fcOpt!
    firstChunk = false
    let out = x[0].asType(.float32)
    eval(out)
    return out
  }
}

/// Streaming Wan2.2 Causal VAE Encoder + LightVAE 64-ch Decoder (WearAct-480p).
public final class Wan22StreamingVAEMLX {
  public let dtype: DType
  public let encoder: Wan22EncoderMLX
  public let decoder: LightVAEDecoderMLX

  private let numEncConvSlots = 1 + 4 * 4 + 4 + 1
  private var encFeatCache: [VAECacheSlot] = []
  private var encTimeCache: [MLXArray?] = []

  public init(encoderURL: URL, decoderURL: URL, dtype: DType = .bfloat16) throws {
    self.dtype = dtype
    self.encoder = try Wan22EncoderMLX(weightsURL: encoderURL, dtype: dtype)
    self.decoder = try LightVAEDecoderMLX(url: decoderURL, dtype: dtype)
    clearAllCaches()
  }

  public func clearEncoderCache() {
    encFeatCache = Array(repeating: .empty, count: numEncConvSlots)
    encTimeCache = Array(repeating: nil, count: encoder.downs.count)
  }

  public func clearDecoderCache() {
    decoder.resetStream()
  }

  public func clearAllCaches() {
    clearEncoderCache()
    clearDecoderCache()
  }

  private func runEncoderSlice(_ sliceBTHWC: MLXArray, useCache: Bool) -> MLXArray {
    var fcOpt: [VAECacheSlot]? = useCache ? encFeatCache : nil
    var featIdx = 0

    var h = cacheConv3D(encoder.conv1In, sliceBTHWC, featCache: &fcOpt, featIdx: &featIdx)
    for (lvlIdx, lvl) in encoder.downs.enumerated() {
      let levelIn = h
      for blk in lvl.blocks {
        h = blk.call(h, featCache: &fcOpt, featIdx: &featIdx)
      }
      if lvl.sFlag, let rConv = lvl.rConv {
        h = rConv(h)
        if lvl.tFlag, let rTime = lvl.rTime {
          if !useCache {
            if h.dim(1) > 1 { h = rTime(h) }
          } else {
            let tLen = h.dim(1)
            let lastFrame = h[0..., (tLen - 1)..., 0..., 0..., 0...]
            if let prev = encTimeCache[lvlIdx] {
              let hCat = concatenated([prev, h], axis: 1)
              encTimeCache[lvlIdx] = lastFrame
              h = rTime(hCat)
            } else {
              encTimeCache[lvlIdx] = lastFrame
            }
          }
        }
      }
      let shortcut = avgDown3D(levelIn, outChannels: lvl.outDim, factorT: lvl.tFlag ? 2 : 1, factorS: lvl.sFlag ? 2 : 1)
      h = h + shortcut
    }
    h = encoder.mid0.call(h, featCache: &fcOpt, featIdx: &featIdx)
    h = encoder.midAttn(h)
    h = encoder.mid2.call(h, featCache: &fcOpt, featIdx: &featIdx)
    h = siluExact(rmsNormChannel(h, gamma: encoder.headG))
    h = cacheConv3D(encoder.headConv, h, featCache: &fcOpt, featIdx: &featIdx)
    if useCache, let updated = fcOpt {
      encFeatCache = updated
    }
    return h
  }

  /// Encode `[T, H, W, 3]` raw uint8 RGB24 bytes -> `[T_lat, 48, H/16, W/16]` bfloat16 (FCHW).
  public func encodeU8ToLatent(_ rgbData: Data, frames: Int, height: Int, width: Int, firstChunk: Bool, useCache: Bool) -> MLXArray {
    if !useCache { clearEncoderCache() }
    let arrU8 = MLXArray(rgbData, [1, frames, height, width, 3], dtype: .uint8)
    let x = (arrU8.asType(.float32) * (2.0 / 255.0) - 1.0).asType(dtype)
    let patched = patchify2xBTHWC(x)

    let iters = firstChunk ? (1 + (frames - 1) / 4) : (frames / 4)
    var slices: [MLXArray] = []
    slices.reserveCapacity(iters)
    for i in 0..<iters {
      let t0 = firstChunk ? (i == 0 ? 0 : 1 + 4 * (i - 1)) : (4 * i)
      let dt = (firstChunk && i == 0) ? 1 : 4
      let sl = patched[0..., t0..<(t0 + dt), 0..., 0..., 0...]
      slices.append(runEncoderSlice(sl, useCache: useCache))
    }

    let allLat96 = concatenated(slices, axis: 1)
    let conv1Out = encoder.quantConv(allLat96)
    let mu = conv1Out[0..., 0..., 0..., 0..., 0..<48].asType(.float32)
    let normed = (mu - encoder.mean) * encoder.invStd
    let out = normed[0].transposed(0, 3, 1, 2).asType(dtype)
    eval(out)
    if !useCache { clearEncoderCache() }
    return out
  }

  /// Decode `[F_lat, 48, H_lat, W_lat]` -> `(Data, frameCount)` uint8 RGB24.
  public func decodeLatentToU8(_ latentFCHW: MLXArray) -> (Data, Int) {
    let fLat = latentFCHW.dim(0)
    var outData = Data()
    var totalFrames = 0
    for i in 0..<fLat {
      let z = latentFCHW[i..<(i + 1)].transposed(1, 0, 2, 3)
        .reshaped([1, latentFCHW.dim(1), 1, latentFCHW.dim(2), latentFCHW.dim(3)])
      let decF32 = decoder.decodeStreamingChunk(z)
      let u8 = clip(round((decF32 + 1.0) * 127.5), min: 0.0, max: 255.0).asType(.uint8)
      eval(u8)
      totalFrames += u8.dim(0)
      outData.append(contentsOf: u8.asArray(UInt8.self))
    }
    return (outData, totalFrames)
  }
}
