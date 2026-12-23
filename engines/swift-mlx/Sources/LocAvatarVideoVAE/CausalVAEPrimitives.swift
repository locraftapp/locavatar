import Foundation
import LocAvatarCore
import MLX
import MLXFast
import MLXNN

public let vaeCacheT = 2

public enum VAECacheSlot {
  case empty
  case rep
  case tensor(MLXArray)
}

@inline(__always)
public func rmsNormChannel(_ x: MLXArray, gamma: MLXArray, eps: Float = 1e-12) -> MLXArray {
  let c = Float(x.dim(-1))
  let xf = x.asType(.float32)
  let sumSq = sum(xf * xf, axis: -1, keepDims: true)
  let inv = rsqrt(maximum(sumSq, MLXArray(eps)))
  return (xf * inv * sqrtf(c) * gamma.asType(.float32)).asType(x.dtype)
}

@inline(__always)
public func patchify2xBTHWC(_ x: MLXArray) -> MLXArray {
  let b = x.dim(0), t = x.dim(1), h2 = x.dim(2), w2 = x.dim(3), c = x.dim(4)
  return x.reshaped([b, t, h2 / 2, 2, w2 / 2, 2, c])
    .transposed(0, 1, 2, 4, 6, 5, 3)
    .reshaped([b, t, h2 / 2, w2 / 2, c * 4])
}

@inline(__always)
public func unpatchify2xBTHWC(_ x: MLXArray) -> MLXArray {
  let b = x.dim(0), t = x.dim(1), h = x.dim(2), w = x.dim(3), c4 = x.dim(4)
  let c = c4 / 4
  return x.reshaped([b, t, h, w, c, 2, 2])
    .transposed(0, 1, 2, 6, 3, 5, 4)
    .reshaped([b, t, h * 2, w * 2, c])
}

@inline(__always)
public func nearest2xBTHWC(_ x: MLXArray) -> MLXArray {
  let b = x.dim(0), t = x.dim(1), h = x.dim(2), w = x.dim(3), c = x.dim(4)
  let h2 = repeated(x.reshaped([b, t, h, 1, w, c]), count: 2, axis: 3).reshaped([b, t, h * 2, w, c])
  return repeated(h2.reshaped([b, t, h * 2, w, 1, c]), count: 2, axis: 4).reshaped([b, t, h * 2, w * 2, c])
}

public func avgDown3D(_ xIn: MLXArray, outChannels: Int, factorT: Int, factorS: Int) -> MLXArray {
  var x = xIn
  let b = x.dim(0)
  var t = x.dim(1)
  let h = x.dim(2), w = x.dim(3), c = x.dim(4)
  let padT = (factorT - t % factorT) % factorT
  if padT > 0 {
    x = padded(x, widths: [.init(0), .init((padT, 0)), .init(0), .init(0), .init(0)])
    t += padT
  }
  let reshaped = x.reshaped([b, t / factorT, factorT, h / factorS, factorS, w / factorS, factorS, c])
    .transposed(0, 1, 3, 5, 7, 2, 4, 6)
  let factor = factorT * factorS * factorS
  let groupSize = (c * factor) / outChannels
  return reshaped.reshaped([b, t / factorT, h / factorS, w / factorS, outChannels, groupSize]).mean(axis: -1)
}

public func dupUp3D(_ xIn: MLXArray, outChannels: Int, factorT: Int, factorS: Int, firstChunk: Bool = false) -> MLXArray {
  let b = xIn.dim(0), t = xIn.dim(1), h = xIn.dim(2), w = xIn.dim(3), c = xIn.dim(4)
  let factor = factorT * factorS * factorS
  let repeats = (outChannels * factor) / c
  let rep = repeated(xIn, count: repeats, axis: -1)
  var out = rep.reshaped([b, t, h, w, outChannels, factorT, factorS, factorS])
    .transposed(0, 1, 5, 2, 6, 3, 7, 4)
    .reshaped([b, t * factorT, h * factorS, w * factorS, outChannels])
  if firstChunk && factorT > 1 {
    out = out[0..., (factorT - 1)..., 0..., 0..., 0...]
  }
  return out
}

/// Causal 3D convolution on `[B, T, H, W, C]` with PyTorch `[O, I, kT, kH, kW]` weights.
public final class CausalConv3D {
  public let weight: MLXArray  // [O, kT, kH, kW, I]
  public let bias: MLXArray?
  public let stride: IntOrTriple
  public let padT: Int
  public let padH: Int
  public let padW: Int

  public init(weightOITHW: MLXArray, bias: MLXArray?, stride: (Int, Int, Int) = (1, 1, 1), padding: (Int, Int, Int) = (1, 1, 1)) {
    self.weight = weightOITHW.transposed(0, 2, 3, 4, 1)
    self.bias = bias
    self.stride = IntOrTriple((stride.0, stride.1, stride.2))
    self.padT = 2 * padding.0
    self.padH = padding.1
    self.padW = padding.2
  }

  public func callAsFunction(_ xIn: MLXArray, cacheX: MLXArray? = nil) -> MLXArray {
    var x = xIn
    var pt = padT
    if let cx = cacheX, pt > 0 {
      x = concatenated([cx, x], axis: 1)
      pt -= cx.dim(1)
    }
    if pt > 0 || padH > 0 || padW > 0 {
      x = padded(x, widths: [
        .init(0),
        .init((max(pt, 0), 0)),
        .init((padH, padH)),
        .init((padW, padW)),
        .init(0),
      ])
    }
    var y = conv3d(x, weight, stride: stride, padding: 0)
    if let b = bias { y = y + b }
    return y
  }
}

public enum Conv2DPadMode {
  case same
  case asym
  case none
}

public final class Conv2DBTHWC {
  public let weight: MLXArray  // [O, kH, kW, I]
  public let bias: MLXArray?
  public let stride: IntOrPair
  public let padMode: Conv2DPadMode

  public init(weightOIHW: MLXArray, bias: MLXArray?, stride: (Int, Int) = (1, 1), padMode: Conv2DPadMode = .same) {
    self.weight = weightOIHW.transposed(0, 2, 3, 1)
    self.bias = bias
    self.stride = IntOrPair((stride.0, stride.1))
    self.padMode = padMode
  }

  public func callAsFunction(_ x: MLXArray) -> MLXArray {
    let b = x.dim(0), t = x.dim(1), h = x.dim(2), w = x.dim(3), c = x.dim(4)
    var x2 = x.reshaped([b * t, h, w, c])
    var y: MLXArray
    switch padMode {
    case .same:
      y = conv2d(x2, weight, stride: stride, padding: 1)
    case .asym:
      x2 = padded(x2, widths: [.init(0), .init((0, 1)), .init((0, 1)), .init(0)])
      y = conv2d(x2, weight, stride: stride, padding: 0)
    case .none:
      y = conv2d(x2, weight, stride: stride, padding: 0)
    }
    if let bi = bias { y = y + bi }
    return y.reshaped([b, t, y.dim(1), y.dim(2), y.dim(3)])
  }
}

public func cacheConv3D(
  _ conv: CausalConv3D,
  _ x: MLXArray,
  featCache: inout [VAECacheSlot]?,
  featIdx: inout Int
) -> MLXArray {
  guard var fc = featCache else {
    return conv(x)
  }
  let idx = featIdx
  let tLen = x.dim(1)
  let tailStart = max(0, tLen - vaeCacheT)
  var cacheX = x[0..., tailStart..., 0..., 0..., 0...]
  let prevTensor: MLXArray?
  if case .tensor(let prev) = fc[idx] {
    prevTensor = prev
    if cacheX.dim(1) < 2 {
      let pt = prev.dim(1)
      cacheX = concatenated([prev[0..., (pt - 1)..., 0..., 0..., 0...], cacheX], axis: 1)
    }
  } else {
    prevTensor = nil
  }
  let y = conv(x, cacheX: prevTensor)
  fc[idx] = .tensor(cacheX)
  featCache = fc
  featIdx += 1
  return y
}

public final class ResBlock3D {
  public let g0: MLXArray
  public let c1: CausalConv3D
  public let g1: MLXArray
  public let c2: CausalConv3D
  public let shortcut: CausalConv3D?

  public init(getW: (String) throws -> MLXArray, prefix: String, hasShortcut: Bool) throws {
    self.g0 = try getW("\(prefix).residual.0.gamma").reshaped([-1])
    self.c1 = CausalConv3D(
      weightOITHW: try getW("\(prefix).residual.2.weight"),
      bias: try getW("\(prefix).residual.2.bias"),
      padding: (1, 1, 1)
    )
    self.g1 = try getW("\(prefix).residual.3.gamma").reshaped([-1])
    self.c2 = CausalConv3D(
      weightOITHW: try getW("\(prefix).residual.6.weight"),
      bias: try getW("\(prefix).residual.6.bias"),
      padding: (1, 1, 1)
    )
    if hasShortcut {
      self.shortcut = CausalConv3D(
        weightOITHW: try getW("\(prefix).shortcut.weight"),
        bias: try getW("\(prefix).shortcut.bias"),
        padding: (0, 0, 0)
      )
    } else {
      self.shortcut = nil
    }
  }

  public func call(_ x: MLXArray, featCache: inout [VAECacheSlot]?, featIdx: inout Int) -> MLXArray {
    let h = shortcut?(x) ?? x
    var y = siluExact(rmsNormChannel(x, gamma: g0))
    y = cacheConv3D(c1, y, featCache: &featCache, featIdx: &featIdx)
    y = siluExact(rmsNormChannel(y, gamma: g1))
    y = cacheConv3D(c2, y, featCache: &featCache, featIdx: &featIdx)
    return y + h
  }
}

public final class AttnBlock3D {
  public let gamma: MLXArray
  public let qkv: Conv2DBTHWC
  public let proj: Conv2DBTHWC

  public init(getW: (String) throws -> MLXArray, prefix: String) throws {
    self.gamma = try getW("\(prefix).norm.gamma").reshaped([-1])
    self.qkv = Conv2DBTHWC(
      weightOIHW: try getW("\(prefix).to_qkv.weight"),
      bias: try getW("\(prefix).to_qkv.bias"),
      padMode: .none
    )
    self.proj = Conv2DBTHWC(
      weightOIHW: try getW("\(prefix).proj.weight"),
      bias: try getW("\(prefix).proj.bias"),
      padMode: .none
    )
  }

  public func callAsFunction(_ x: MLXArray) -> MLXArray {
    let b = x.dim(0), t = x.dim(1), h = x.dim(2), w = x.dim(3), c = x.dim(4)
    let y = rmsNormChannel(x, gamma: gamma)
    let qkvOut = qkv(y).reshaped([b * t, 1, h * w, 3, c])
    let q = qkvOut[0..., 0..., 0..., 0, 0...]
    let k = qkvOut[0..., 0..., 0..., 1, 0...]
    let v = qkvOut[0..., 0..., 0..., 2, 0...]
    let out = MLXFast.scaledDotProductAttention(
      queries: q, keys: k, values: v, scale: 1.0 / sqrtf(Float(c)), mask: nil
    ).reshaped([b, t, h, w, c])
    return x + proj(out)
  }
}
