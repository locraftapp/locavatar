import Foundation
import LocAvatarCore
import MLX
import MLXNN

public let wan21MeanValues: [Float] = [
  -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
  0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
]

public let wan21StdValues: [Float] = [
  2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
  3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
]

private final class Wan21Downsample {
  let temporal: Bool
  let resample: Conv2DBTHWC
  let timeConv: CausalConv3D?

  init(getW: (String) throws -> MLXArray, prefix: String, temporal: Bool) throws {
    self.temporal = temporal
    self.resample = Conv2DBTHWC(
      weightOIHW: try getW("\(prefix).resample.1.weight"),
      bias: try getW("\(prefix).resample.1.bias"),
      stride: (2, 2),
      padMode: .asym
    )
    if temporal {
      self.timeConv = CausalConv3D(
        weightOITHW: try getW("\(prefix).time_conv.weight"),
        bias: try getW("\(prefix).time_conv.bias"),
        stride: (2, 1, 1),
        padding: (0, 0, 0)
      )
    } else {
      self.timeConv = nil
    }
  }

  func call(_ x: MLXArray, featCache: inout [VAECacheSlot]?, featIdx: inout Int) -> MLXArray {
    let y = resample(x)
    guard temporal, let tc = timeConv, var fc = featCache else { return y }
    let idx = featIdx
    featIdx += 1
    let tLen = y.dim(1)
    let lastFrame = y[0..., (tLen - 1)..., 0..., 0..., 0...]
    if case .tensor(let prev) = fc[idx] {
      let pt = prev.dim(1)
      let yCat = concatenated([prev[0..., (pt - 1)..., 0..., 0..., 0...], y], axis: 1)
      fc[idx] = .tensor(lastFrame)
      featCache = fc
      return tc(yCat)
    } else {
      fc[idx] = .tensor(lastFrame)
      featCache = fc
      return y
    }
  }
}

private final class Wan21Upsample {
  let temporal: Bool
  let resample: Conv2DBTHWC
  let timeConv: CausalConv3D?

  init(getW: (String) throws -> MLXArray, prefix: String, temporal: Bool) throws {
    self.temporal = temporal
    self.resample = Conv2DBTHWC(
      weightOIHW: try getW("\(prefix).resample.1.weight"),
      bias: try getW("\(prefix).resample.1.bias"),
      stride: (1, 1),
      padMode: .same
    )
    if temporal {
      self.timeConv = CausalConv3D(
        weightOITHW: try getW("\(prefix).time_conv.weight"),
        bias: try getW("\(prefix).time_conv.bias"),
        stride: (1, 1, 1),
        padding: (1, 0, 0)
      )
    } else {
      self.timeConv = nil
    }
  }

  func call(_ x: MLXArray, featCache: inout [VAECacheSlot]?, featIdx: inout Int) -> MLXArray {
    var cur = x
    if temporal, let tc = timeConv, var fc = featCache {
      let idx = featIdx
      featIdx += 1
      switch fc[idx] {
      case .empty:
        fc[idx] = .rep
        featCache = fc
      case .rep:
        let tIn = cur.dim(1)
        let newC: MLXArray
        if tIn < 2 {
          newC = concatenated([zeros(like: cur), cur], axis: 1)
        } else {
          newC = cur[0..., (tIn - vaeCacheT)..., 0..., 0..., 0...]
        }
        let tcOut = tc(cur, cacheX: nil)
        fc[idx] = .tensor(newC)
        featCache = fc
        let b = tcOut.dim(0), t = tcOut.dim(1), h = tcOut.dim(2), w = tcOut.dim(3), c2 = tcOut.dim(4)
        let c = c2 / 2
        cur = tcOut.reshaped([b, t, h, w, 2, c]).transposed(0, 1, 4, 2, 3, 5).reshaped([b, t * 2, h, w, c])
      case .tensor(let prev):
        let tIn = cur.dim(1)
        let newC: MLXArray
        if tIn < 2 {
          let pt = prev.dim(1)
          newC = concatenated([prev[0..., (pt - 1)..., 0..., 0..., 0...], cur], axis: 1)
        } else {
          newC = cur[0..., (tIn - vaeCacheT)..., 0..., 0..., 0...]
        }
        let tcOut = tc(cur, cacheX: prev)
        fc[idx] = .tensor(newC)
        featCache = fc
        let b = tcOut.dim(0), t = tcOut.dim(1), h = tcOut.dim(2), w = tcOut.dim(3), c2 = tcOut.dim(4)
        let c = c2 / 2
        cur = tcOut.reshaped([b, t, h, w, 2, c]).transposed(0, 1, 4, 2, 3, 5).reshaped([b, t * 2, h, w, c])
      }
    }
    return resample(nearest2xBTHWC(cur))
  }
}

/// Pure-Swift MLX Causal Wan2.1 VAE (full 96-ch & LightVAE 24-ch hybrid) for Loxi-Edit.
public final class Wan21StreamingVAEMLX {
  private enum EncLayer { case res(ResBlock3D), down(Wan21Downsample) }
  private enum DecLayer { case res(ResBlock3D), up(Wan21Upsample) }

  public let dtype: DType
  public let encDim: Int
  public let decDim: Int
  private let mean: MLXArray
  private let std: MLXArray
  private let invStd: MLXArray

  private let encConv1: CausalConv3D
  private let encLayers: [EncLayer]
  private let encMid0: ResBlock3D
  private let encMid1: AttnBlock3D
  private let encMid2: ResBlock3D
  private let encHeadG: MLXArray
  private let encHeadConv: CausalConv3D
  private let conv1: CausalConv3D

  private let conv2: CausalConv3D
  private let decConv1: CausalConv3D
  private let decMid0: ResBlock3D
  private let decMid1: AttnBlock3D
  private let decMid2: ResBlock3D
  private let decLayers: [DecLayer]
  private let decHeadG: MLXArray
  private let decHeadConv: CausalConv3D

  private var encCache: [VAECacheSlot] = []
  private var decCache: [VAECacheSlot] = []

  public init(encURL: URL, decURL: URL? = nil, dtype: DType = .bfloat16) throws {
    self.dtype = dtype
    let dURL = decURL ?? encURL
    self.mean = MLXArray(wan21MeanValues, [1, 1, 1, 1, 16])
    self.std = MLXArray(wan21StdValues, [1, 1, 1, 1, 16])
    self.invStd = 1.0 / self.std

    let (encAll, _) = try CheckpointStore.loadAllFast(url: encURL)
    let decAll: [String: MLXArray]
    if dURL == encURL {
      decAll = encAll
    } else {
      decAll = try CheckpointStore.loadAllFast(url: dURL).0
    }

    func getE(_ k: String) throws -> MLXArray {
      guard let w = encAll[k] else { throw LocAvatarError.message("Missing Wan2.1 enc key \(k)") }
      return w.asType(dtype)
    }
    func getD(_ k: String) throws -> MLXArray {
      guard let w = decAll[k] else { throw LocAvatarError.message("Missing Wan2.1 dec key \(k)") }
      return w.asType(dtype)
    }

    self.encDim = try getE("encoder.conv1.weight").dim(0)
    self.decDim = try getD("decoder.head.2.weight").dim(1)

    self.encConv1 = CausalConv3D(weightOITHW: try getE("encoder.conv1.weight"), bias: try getE("encoder.conv1.bias"), padding: (1, 1, 1))
    var eL: [EncLayer] = []
    for i in 0..<11 {
      let pfx = "encoder.downsamples.\(i)"
      if i == 2 {
        eL.append(.down(try Wan21Downsample(getW: getE, prefix: pfx, temporal: false)))
      } else if i == 5 || i == 8 {
        eL.append(.down(try Wan21Downsample(getW: getE, prefix: pfx, temporal: true)))
      } else {
        let hasSC = encAll["\(pfx).shortcut.weight"] != nil
        eL.append(.res(try ResBlock3D(getW: getE, prefix: pfx, hasShortcut: hasSC)))
      }
    }
    self.encLayers = eL
    self.encMid0 = try ResBlock3D(getW: getE, prefix: "encoder.middle.0", hasShortcut: false)
    self.encMid1 = try AttnBlock3D(getW: getE, prefix: "encoder.middle.1")
    self.encMid2 = try ResBlock3D(getW: getE, prefix: "encoder.middle.2", hasShortcut: false)
    self.encHeadG = try getE("encoder.head.0.gamma").reshaped([-1])
    self.encHeadConv = CausalConv3D(weightOITHW: try getE("encoder.head.2.weight"), bias: try getE("encoder.head.2.bias"), padding: (1, 1, 1))
    self.conv1 = CausalConv3D(weightOITHW: try getE("conv1.weight"), bias: try getE("conv1.bias"), padding: (0, 0, 0))

    self.conv2 = CausalConv3D(weightOITHW: try getD("conv2.weight"), bias: try getD("conv2.bias"), padding: (0, 0, 0))
    self.decConv1 = CausalConv3D(weightOITHW: try getD("decoder.conv1.weight"), bias: try getD("decoder.conv1.bias"), padding: (1, 1, 1))
    self.decMid0 = try ResBlock3D(getW: getD, prefix: "decoder.middle.0", hasShortcut: false)
    self.decMid1 = try AttnBlock3D(getW: getD, prefix: "decoder.middle.1")
    self.decMid2 = try ResBlock3D(getW: getD, prefix: "decoder.middle.2", hasShortcut: false)
    var dL: [DecLayer] = []
    for i in 0..<15 {
      let pfx = "decoder.upsamples.\(i)"
      if i == 3 || i == 7 {
        dL.append(.up(try Wan21Upsample(getW: getD, prefix: pfx, temporal: true)))
      } else if i == 11 {
        dL.append(.up(try Wan21Upsample(getW: getD, prefix: pfx, temporal: false)))
      } else {
        let hasSC = decAll["\(pfx).shortcut.weight"] != nil
        dL.append(.res(try ResBlock3D(getW: getD, prefix: pfx, hasShortcut: hasSC)))
      }
    }
    self.decLayers = dL
    self.decHeadG = try getD("decoder.head.0.gamma").reshaped([-1])
    self.decHeadConv = CausalConv3D(weightOITHW: try getD("decoder.head.2.weight"), bias: try getD("decoder.head.2.bias"), padding: (1, 1, 1))

    eval(encHeadG, decHeadG, mean, std, invStd)
    clearAllCaches()
  }

  public func clearEncodeCache() { encCache = Array(repeating: .empty, count: 40) }
  public func clearDecodeCache() { decCache = Array(repeating: .empty, count: 40) }
  public func clearAllCaches() { clearEncodeCache(); clearDecodeCache() }

  /// Encode `[T_pix, H, W, 3]` raw uint8 RGB24 bytes -> `[16, T_lat, H/8, W/8]` bfloat16 (CFHW).
  public func encodeU8ToLatent(_ rgbData: Data, frames: Int, height: Int, width: Int) -> MLXArray {
    let arrU8 = MLXArray(rgbData, [1, frames, height, width, 3], dtype: .uint8)
    var x = (arrU8.asType(.float32) * (2.0 / 255.0) - 1.0).asType(dtype)
    var fcOpt: [VAECacheSlot]? = encCache
    var idx = 0

    x = cacheConv3D(encConv1, x, featCache: &fcOpt, featIdx: &idx)
    for layer in encLayers {
      switch layer {
      case .res(let r): x = r.call(x, featCache: &fcOpt, featIdx: &idx)
      case .down(let d): x = d.call(x, featCache: &fcOpt, featIdx: &idx)
      }
    }
    x = encMid0.call(x, featCache: &fcOpt, featIdx: &idx)
    x = encMid1(x)
    x = encMid2.call(x, featCache: &fcOpt, featIdx: &idx)
    var h = siluExact(rmsNormChannel(x, gamma: encHeadG))
    h = cacheConv3D(encHeadConv, h, featCache: &fcOpt, featIdx: &idx)
    let c1 = conv1(h)
    let mu = c1[0..., 0..., 0..., 0..., 0..<16].asType(.float32)
    let normed = (mu - mean) * invStd
    let out = normed[0].transposed(3, 0, 1, 2).asType(dtype)
    encCache = fcOpt!
    eval(out)
    return out
  }

  /// Decode `[16, F_lat, H_lat, W_lat]` -> `(Data, frameCount)` uint8 RGB24.
  public func decodeLatentToU8(_ latCFHW: MLXArray) -> (Data, Int) {
    var z = latCFHW.asType(.float32).transposed(1, 2, 3, 0)
    z = z.reshaped([1, z.dim(0), z.dim(1), z.dim(2), 16])
    z = (z * std + mean).asType(dtype)
    let zC2 = conv2(z)

    let fLat = latCFHW.dim(1)
    var outData = Data()
    var totalFrames = 0
    var fcOpt: [VAECacheSlot]? = decCache
    for fi in 0..<fLat {
      var idx = 0
      var x = zC2[0..., fi..<(fi + 1), 0..., 0..., 0...]
      x = cacheConv3D(decConv1, x, featCache: &fcOpt, featIdx: &idx)
      x = decMid0.call(x, featCache: &fcOpt, featIdx: &idx)
      x = decMid1(x)
      x = decMid2.call(x, featCache: &fcOpt, featIdx: &idx)
      for layer in decLayers {
        switch layer {
        case .res(let r): x = r.call(x, featCache: &fcOpt, featIdx: &idx)
        case .up(let u): x = u.call(x, featCache: &fcOpt, featIdx: &idx)
        }
      }
      var h = siluExact(rmsNormChannel(x, gamma: decHeadG))
      h = cacheConv3D(decHeadConv, h, featCache: &fcOpt, featIdx: &idx)
      let u8 = clip(round((h[0].asType(.float32) + 1.0) * 127.5), min: 0.0, max: 255.0).asType(.uint8)
      eval(u8)
      totalFrames += u8.dim(0)
      outData.append(contentsOf: u8.asArray(UInt8.self))
    }
    decCache = fcOpt!
    return (outData, totalFrames)
  }
}
