import Foundation
import LocAvatarCore
import MLX
import MLXFast
import MLXNN

private let imagenetMeanVals: [Float] = [0.485, 0.456, 0.406]
private let imagenetStdVals: [Float] = [0.229, 0.224, 0.225]

private func extractH3VideoStats(_ sf: SafetensorsFile) throws -> (MLXArray, MLXArray) {
  if sf.contains("latents_mean") && sf.contains("latents_std") {
    return (
      try sf.getMLX("latents_mean", dtype: .float32),
      try sf.getMLX("latents_std", dtype: .float32)
    )
  }
  if let metaStr = sf.metadata["minimax_h3_video_vae"],
     let obj = try? JSONSerialization.jsonObject(with: Data(metaStr.utf8)) as? [String: Any],
     let mNums = obj["latents_mean"] as? [NSNumber],
     let sNums = obj["latents_std"] as? [NSNumber] {
    let m = mNums.map { $0.floatValue }
    let s = sNums.map { $0.floatValue }
    return (MLXArray(m, [m.count]), MLXArray(s, [s.count]))
  }
  throw LocAvatarError.message("Could not find latents_mean/latents_std in \(sf.url.lastPathComponent)")
}

private func reflectPadSpatialCausalTemporal(_ xBTHWC: MLXArray, front: Int, left: Int, right: Int) -> MLXArray {
  var y = xBTHWC
  if front > 0 {
    y = padded(y, widths: [IntOrPair(0), IntOrPair((front, 0)), IntOrPair(0), IntOrPair(0), IntOrPair(0)])
  }
  if left > 0 || right > 0 {
    let h = y.dim(2), w = y.dim(3)
    func reflectIndices(len: Int) -> MLXArray {
      var idxs: [Int32] = []
      idxs.reserveCapacity(len + left + right)
      for raw in (-left)..<(len + right) {
        var v = raw
        if v < 0 { v = -v }
        if v >= len { v = 2 * len - 2 - v }
        v = max(0, min(len - 1, v))
        idxs.append(Int32(v))
      }
      return MLXArray(idxs)
    }
    y = take(y, reflectIndices(len: h), axis: 2)
    y = take(y, reflectIndices(len: w), axis: 3)
  }
  return y
}

private func frameGroupNormSiluBTHWC(_ x: MLXArray, weight: MLXArray, bias: MLXArray) -> MLXArray {
  let b = x.dim(0), t = x.dim(1), h = x.dim(2), w = x.dim(3), c = x.dim(4)
  let cpg = c / 32
  let xf = x.asType(.float32).reshaped([b, t, h, w, 32, cpg])
  let mean = xf.mean(axes: [2, 3, 5], keepDims: true)
  let diff = xf - mean
  let varVal = (diff * diff).mean(axes: [2, 3, 5], keepDims: true)
  var y = (diff * rsqrt(varVal + Float(1e-6))).reshaped([b, t, h, w, c])
  y = y * weight.asType(.float32) + bias.asType(.float32)
  return siluExact(y).asType(x.dtype)
}

/// Pure-Swift MLX H3 3D Causal Condition Image Encoder (`[H, W, 3]` -> `[1, H/16, W/16, 24]`).
public final class H3VideoVAEEncoderMLX {
  public let mean: MLXArray
  public let std: MLXArray
  private let sf: SafetensorsFile
  private var cache: [String: MLXArray] = [:]

  public init(weightsURL: URL) throws {
    self.sf = try SafetensorsFile(url: weightsURL)
    let (m, s) = try extractH3VideoStats(self.sf)
    self.mean = m
    self.std = s
    eval(mean, std)
  }

  private func w(_ name: String) throws -> MLXArray {
    if let hit = cache[name] { return hit }
    let arr = try sf.getMLX(name, dtype: .float32)
    cache[name] = arr
    return arr
  }

  private func runConv3d(_ x: MLXArray, prefix: String, st: Int = 1, ss: Int = 1, left: Int = 1, right: Int = 1) throws -> MLXArray {
    let wt = try w("\(prefix).weight")
    let b = try w("\(prefix).bias")
    let kt = wt.dim(2)
    let front = kt > 1 ? (kt - 1) : 0
    let xp = reflectPadSpatialCausalTemporal(x, front: front, left: left, right: right)
    let wOHWI = wt.transposed(0, 2, 3, 4, 1)
    return conv3d(xp, wOHWI, stride: IntOrTriple((st, ss, ss)), padding: IntOrTriple((0, 0, 0))) + b
  }

  private func act(_ x: MLXArray, prefix: String) throws -> MLXArray {
    frameGroupNormSiluBTHWC(x, weight: try w("\(prefix).weight"), bias: try w("\(prefix).bias"))
  }

  private func encodeTile(_ tile1THWC: MLXArray) throws -> [Float] {
    var h = try runConv3d(tile1THWC, prefix: "encoder.conv_in", st: 1, ss: 1, left: 1, right: 1)
    for level in 0..<6 {
      for blk in 0..<2 {
        let p = "encoder.down.\(level).block.\(blk)"
        var br = try runConv3d(try act(h, prefix: "\(p).norm1"), prefix: "\(p).conv1")
        br = try runConv3d(try act(br, prefix: "\(p).norm2"), prefix: "\(p).conv2")
        if sf.contains("\(p).nin_shortcut.weight") {
          h = try runConv3d(h, prefix: "\(p).nin_shortcut", st: 1, ss: 1, left: 0, right: 0)
        }
        h = h + br
        eval(h)
      }
      if level < 4 {
        let st = (level == 1 || level == 2) ? 2 : 1
        h = try runConv3d(h, prefix: "encoder.down.\(level).downsample.conv", st: st, ss: 2, left: 0, right: 1)
        eval(h)
      }
    }
    h = try runConv3d(try act(h, prefix: "encoder.norm_out"), prefix: "encoder.conv_out")
    h = try runConv3d(h, prefix: "quant_conv", st: 1, ss: 1, left: 0, right: 0)
    let mu = (h[0, 0, 0..., 0..., 0..<24] - mean) / std // [lh, lw, 24]
    eval(mu)
    return mu.asArray(Float.self)
  }

  /// Encode `[H, W, 3]` float32 in `[0, 1]` -> `[1, H/16, W/16, 24]` float32 whitened latent.
  public func encodeImage(_ rgbHWCUnit: MLXArray) throws -> MLXArray {
    let h = rgbHWCUnit.dim(0), w = rgbHWCUnit.dim(1)
    guard h % 16 == 0, w % 16 == 0 else {
      throw LocAvatarError.message("H3VideoVAEEncoderMLX expects H,W divisible by 16, got \(h)x\(w)")
    }

    func splitAxis(_ length: Int) -> ([Int], [Int]) {
      if length <= 256 { return ([0], []) }
      var n = (length + 255) / 256
      while n * 256 - 64 * (n - 1) < length { n += 1 }
      var overlaps = [Int](repeating: 64, count: n - 1)
      let slack = (n * 256 - 64 * (n - 1) - length) / 16
      for i in 0..<slack { overlaps[i % (n - 1)] += 16 }
      var starts = [0]
      for i in 0..<(n - 1) { starts.append(starts.last! + 256 - overlaps[i]) }
      return (starts, overlaps)
    }

    let th = min(h, 256), tw = min(w, 256)
    let lh = th / 16, lw = tw / 16
    let (ys, yOv) = splitAxis(h)
    let (xs, xOv) = splitAxis(w)

    let meanArr = MLXArray(imagenetMeanVals, [1, 1, 3])
    let stdArr = MLXArray(imagenetStdVals, [1, 1, 3])
    let normImg = (rgbHWCUnit.asType(.float32) - meanArr) / stdArr
    eval(normImg)

    var tiles: [[Float]] = []
    tiles.reserveCapacity(ys.count * xs.count)
    for y in ys {
      for x in xs {
        let tile = normImg[y..<(y + th), x..<(x + tw), 0...].reshaped([1, 1, th, tw, 3])
        tiles.append(try encodeTile(tile))
      }
    }

    let outH = h / 16, outW = w / 16
    var outBuf = [Float](repeating: 0, count: outH * outW * 24)
    for (iy, y0) in ys.enumerated() {
      for (ix, x0) in xs.enumerated() {
        var cur = tiles[iy * xs.count + ix]
        if iy > 0 {
          let e = yOv[iy - 1] / 16
          let prev = tiles[(iy - 1) * xs.count + ix]
          for row in 0..<e {
            let alpha = Float(row) / Float(e)
            for col in 0..<lw {
              for ch in 0..<24 {
                let ci = (row * lw + col) * 24 + ch
                let pi = ((lh - e + row) * lw + col) * 24 + ch
                cur[ci] = prev[pi] * (1.0 - alpha) + cur[ci] * alpha
              }
            }
          }
        }
        if ix > 0 {
          let e = xOv[ix - 1] / 16
          let prev = tiles[iy * xs.count + ix - 1]
          for row in 0..<lh {
            for col in 0..<e {
              let alpha = Float(col) / Float(e)
              for ch in 0..<24 {
                let ci = (row * lw + col) * 24 + ch
                let pi = (row * lw + (lw - e + col)) * 24 + ch
                cur[ci] = prev[pi] * (1.0 - alpha) + cur[ci] * alpha
              }
            }
          }
        }
        let takeH = (iy + 1 < ys.count) ? (lh - yOv[iy] / 16) : lh
        let takeW = (ix + 1 < xs.count) ? (lw - xOv[ix] / 16) : lw
        let oy0 = y0 / 16, ox0 = x0 / 16
        for row in 0..<takeH {
          for col in 0..<takeW {
            let srcBase = (row * lw + col) * 24
            let dstBase = ((oy0 + row) * outW + (ox0 + col)) * 24
            for ch in 0..<24 { outBuf[dstBase + ch] = cur[srcBase + ch] }
          }
        }
      }
    }
    return MLXArray(outBuf, [1, outH, outW, 24])
  }
}

/// Pure-Swift MLX H3 FAST8 (8L) or Full (36L) ViT Video Decoder.
public final class H3VideoVAEDecoderMLX {
  private struct ViTBlock {
    let n1: MLXArray
    let qkvW: MLXArray, qkvB: MLXArray
    let outW: MLXArray, outB: MLXArray
    let s1: MLXArray
    let n2: MLXArray
    let w1: MLXArray, b1: MLXArray
    let w2: MLXArray, b2: MLXArray
    let s2: MLXArray
  }

  public let tileSize: Int
  public let numBlocks: Int
  private let dtype: DType = .bfloat16
  private let isSplitFast8: Bool
  private let latentsMean: MLXArray
  private let latentsStd: MLXArray
  private let pqcW: MLXArray, pqcB: MLXArray
  private let xEmbW: MLXArray, xEmbB: MLXArray
  private let registers: MLXArray
  private let normOutW: MLXArray, normOutB: MLXArray
  private let projOutW: MLXArray, projOutB: MLXArray
  private let blocks: [ViTBlock]
  private let ones64: MLXArray
  private let ropeInv: [Float]
  private var ropeCache: [String: (MLXArray, MLXArray)] = [:]

  public init(weightsURL: URL, tileSize: Int = 16) throws {
    self.tileSize = tileSize
    let sf = try SafetensorsFile(url: weightsURL)
    let (m, s) = try extractH3VideoStats(sf)
    self.latentsMean = m
    self.latentsStd = s
    self.isSplitFast8 = sf.contains("decoder.proj_in.weight")
    self.numBlocks = sf.contains("decoder.transformer_blocks.8.norm1.weight") ? 36 : 8

    func getM(_ k: String, _ dt: DType = .bfloat16) throws -> MLXArray {
      try sf.getMLX(k, dtype: dt)
    }

    self.pqcW = try getM("post_quant_conv.weight").reshaped([24, 24])
    self.pqcB = try getM("post_quant_conv.bias")
    let xKey = isSplitFast8 ? "decoder.proj_in" : "decoder.x_embedder"
    self.xEmbW = try getM("\(xKey).weight")
    self.xEmbB = try getM("\(xKey).bias")
    self.registers = try getM("decoder.register_tokens").reshaped([-1, 2048])
    self.normOutW = try getM("decoder.norm_out.weight", .float32)
    self.normOutB = try getM("decoder.norm_out.bias", .float32)
    self.projOutW = try getM("decoder.proj_out.weight")
    self.projOutB = try getM("decoder.proj_out.bias")
    self.ones64 = MLXArray.ones([64], dtype: .float32)

    var blks: [ViTBlock] = []
    blks.reserveCapacity(numBlocks)
    for i in 0..<numBlocks {
      let p = "decoder.transformer_blocks.\(i)"
      let n1 = try getM("\(p).norm1.weight", .float32)
      let n2 = try getM("\(p).norm2.weight", .float32)
      let s1 = try getM("\(p).scale1")
      let s2 = try getM("\(p).scale2")
      let qkvW: MLXArray, qkvB: MLXArray, outW: MLXArray, outB: MLXArray
      let w1: MLXArray, b1: MLXArray, w2: MLXArray, b2: MLXArray
      if isSplitFast8 {
        qkvW = concatenated([try getM("\(p).attn.to_q.weight"), try getM("\(p).attn.to_k.weight"), try getM("\(p).attn.to_v.weight")], axis: 0)
        qkvB = concatenated([try getM("\(p).attn.to_q.bias"), try getM("\(p).attn.to_k.bias"), try getM("\(p).attn.to_v.bias")], axis: 0)
        outW = try getM("\(p).attn.to_out.0.weight")
        outB = try getM("\(p).attn.to_out.0.bias")
        w1 = try getM("\(p).ff.net.0.proj.weight")
        b1 = try getM("\(p).ff.net.0.proj.bias")
        w2 = try getM("\(p).ff.net.2.weight")
        b2 = try getM("\(p).ff.net.2.bias")
      } else {
        qkvW = try getM("\(p).attn.to_qkv.weight")
        qkvB = try getM("\(p).attn.to_qkv.bias")
        outW = try getM("\(p).attn.to_out.weight")
        outB = try getM("\(p).attn.to_out.bias")
        w1 = try getM("\(p).ff.w1.weight")
        b1 = try getM("\(p).ff.w1.bias")
        w2 = try getM("\(p).ff.w2.weight")
        b2 = try getM("\(p).ff.w2.bias")
      }
      blks.append(ViTBlock(n1: n1, qkvW: qkvW, qkvB: qkvB, outW: outW, outB: outB, s1: s1, n2: n2, w1: w1, b1: b1, w2: w2, b2: b2, s2: s2))
    }
    self.blocks = blks
    self.ropeInv = (0..<8).map { Float(pow(100.0, -Double($0) / 8.0)) }

    var toEval: [MLXArray] = [pqcW, xEmbW, registers, projOutW, ones64]
    for blk in blks { toEval.append(contentsOf: [blk.qkvW, blk.outW, blk.w1, blk.w2]) }
    eval(toEval)
  }

  private func getRoPE(t: Int, h: Int, w: Int) -> (MLXArray, MLXArray) {
    let key = "\(t)x\(h)x\(w)"
    if let hit = ropeCache[key] { return hit }
    let count = t * h * w
    let nTot = count + 5
    let twoPi = Float(2.0 * Double.pi)
    var ang = [Float](repeating: 0, count: nTot * 24)
    let ft = (0..<t).map { (2.0 * (Float($0) + 0.5) / Float(t) - 1.0) * twoPi }
    let fy = (0..<h).map { (2.0 * (Float($0) + 0.5) / Float(h) - 1.0) * twoPi }
    let fx = (0..<w).map { (2.0 * (Float($0) + 0.5) / Float(w) - 1.0) * twoPi }
    var idx = 0
    for ti in 0..<t {
      for yi in 0..<h {
        for xi in 0..<w {
          let base = idx * 24
          for f in 0..<8 {
            ang[base + f] = ft[ti] * ropeInv[f]
            ang[base + 8 + f] = fy[yi] * ropeInv[f]
            ang[base + 16 + f] = fx[xi] * ropeInv[f]
          }
          idx += 1
        }
      }
    }
    let angArr = MLXArray(ang, [1, 1, nTot, 24])
    let cosA = cos(angArr)
    let sinA = sin(angArr)
    eval(cosA, sinA)
    ropeCache[key] = (cosA, sinA)
    return (cosA, sinA)
  }

  private func decodeChunk(_ latentsTHWC: MLXArray) -> MLXArray {
    let t = latentsTHWC.dim(0), h = latentsTHWC.dim(1), w = latentsTHWC.dim(2)
    let count = t * h * w
    var rows = latentsTHWC.reshaped([count, 24]).asType(.float32)
    rows = (rows * latentsStd + latentsMean).asType(dtype)
    rows = matmul(rows, pqcW.T) + pqcB
    rows = matmul(rows, xEmbW.T) + xEmbB

    let extraZero = MLXArray.zeros([5 - registers.dim(0), 2048], dtype: dtype)
    var hidden = concatenated([rows, registers, extraZero], axis: 0)
    let nTot = count + 5
    let (cosA, sinA) = getRoPE(t: t, h: h, w: w)
    let scale = Float(1.0 / sqrt(64.0))

    for blk in blocks {
      let hN = MLXFast.rmsNorm(hidden.asType(.float32), weight: blk.n1, eps: 1e-6).asType(dtype)
      let qkv = matmul(hN, blk.qkvW.T) + blk.qkvB
      let q: MLXArray, k: MLXArray, v: MLXArray
      if isSplitFast8 {
        q = qkv[0..., 0..<2048].reshaped([1, nTot, 32, 64]).transposed(0, 2, 1, 3)
        k = qkv[0..., 2048..<4096].reshaped([1, nTot, 32, 64]).transposed(0, 2, 1, 3)
        v = qkv[0..., 4096..<6144].reshaped([1, nTot, 32, 64]).transposed(0, 2, 1, 3)
      } else {
        let qkvH = qkv.reshaped([1, nTot, 32, 3, 64])
        q = qkvH[0..., 0..., 0..., 0, 0...].transposed(0, 2, 1, 3)
        k = qkvH[0..., 0..., 0..., 1, 0...].transposed(0, 2, 1, 3)
        v = qkvH[0..., 0..., 0..., 2, 0...].transposed(0, 2, 1, 3)
      }

      let qf = MLXFast.rmsNorm(q.asType(.float32), weight: ones64, eps: 1e-5)
      let kf = MLXFast.rmsNorm(k.asType(.float32), weight: ones64, eps: 1e-5)
      let qRot = concatenated([
        qf[0..., 0..., 0..., 0..<24] * cosA - qf[0..., 0..., 0..., 24..<48] * sinA,
        qf[0..., 0..., 0..., 24..<48] * cosA + qf[0..., 0..., 0..., 0..<24] * sinA,
        qf[0..., 0..., 0..., 48..<64],
      ], axis: -1).asType(dtype)
      let kRot = concatenated([
        kf[0..., 0..., 0..., 0..<24] * cosA - kf[0..., 0..., 0..., 24..<48] * sinA,
        kf[0..., 0..., 0..., 24..<48] * cosA + kf[0..., 0..., 0..., 0..<24] * sinA,
        kf[0..., 0..., 0..., 48..<64],
      ], axis: -1).asType(dtype)

      var attn = MLXFast.scaledDotProductAttention(queries: qRot, keys: kRot, values: v, scale: scale, mask: nil)
      attn = attn.transposed(0, 2, 1, 3).reshaped([nTot, 2048])
      hidden = hidden + (matmul(attn, blk.outW.T) + blk.outB) * blk.s1

      let h2 = MLXFast.rmsNorm(hidden.asType(.float32), weight: blk.n2, eps: 1e-6).asType(dtype)
      let ff = matmul(h2, blk.w1.T) + blk.b1
      let gate: MLXArray, up: MLXArray
      if isSplitFast8 {
        up = ff[0..., 0..<8192].asType(.float32)
        gate = ff[0..., 8192..<16384].asType(.float32)
      } else {
        gate = ff[0..., 0..<8192].asType(.float32)
        up = ff[0..., 8192..<16384].asType(.float32)
      }
      let act = (siluExact(gate) * up).asType(dtype)
      hidden = hidden + (matmul(act, blk.w2.T) + blk.b2) * blk.s2
    }

    let hOut = MLXFast.layerNorm(hidden[0..<count].asType(.float32), weight: normOutW, bias: normOutB, eps: 1e-5).asType(dtype)
    let patches = (matmul(hOut, projOutW.T) + projOutB).asType(.float32)
    let pixels = patches.reshaped([t, h, w, 3, 4, 16, 16]).transposed(0, 4, 1, 5, 2, 6, 3).reshaped([t * 4, h * 16, w * 16, 3])
    eval(pixels)
    return pixels
  }

  /// Spatially tiled decode `[T, lh, lw, 24]` -> `[T*4, lh*16, lw*16, 3]` float32.
  public func decodeTiledChunk(_ latentsTHWC: MLXArray) -> MLXArray {
    let t = latentsTHWC.dim(0), h = latentsTHWC.dim(1), w = latentsTHWC.dim(2)
    let ts = tileSize
    let ov = ts / 4
    if h <= ts && w <= ts {
      return decodeChunk(latentsTHWC.asType(.float32))
    }

    func splitAxis(_ length: Int) -> ([Int], [Int], [Int]) {
      if length <= ts { return ([0], [length], []) }
      var cnt = (length + ts - 1) / ts
      while cnt * ts - ov * (cnt - 1) < length { cnt += 1 }
      var overlaps = [Int](repeating: ov, count: cnt - 1)
      let slack = cnt * ts - ov * (cnt - 1) - length
      for i in 0..<slack { overlaps[i % (cnt - 1)] += 1 }
      var starts = [0]
      for i in 0..<(cnt - 1) { starts.append(starts.last! + ts - overlaps[i]) }
      return (starts, [Int](repeating: ts, count: cnt), overlaps)
    }

    let (ys, yLens, yOvs) = splitAxis(h)
    let (xs, xLens, xOvs) = splitAxis(w)
    let ot = t * 4, oh = h * 16, ow = w * 16

    var outBuf = [Float](repeating: 0, count: ot * oh * ow * 3)
    var strip: [Float]? = nil
    var stripH = 0

    for (iy, (y0, th)) in zip(ys, yLens).enumerated() {
      let ph = th * 16
      let nextH = (iy + 1 < ys.count) ? yOvs[iy] * 16 : 0
      var nextStrip: [Float]? = nextH > 0 ? [Float](repeating: 0, count: ot * nextH * ow * 3) : nil
      var leftTail: [Float]? = nil
      var leftW = 0

      for (ix, (x0, tw)) in zip(xs, xLens).enumerated() {
        let pw = tw * 16
        let ox = x0 * 16
        let tile = latentsTHWC[0..., y0..<(y0 + th), x0..<(x0 + tw), 0...]
        var vals = decodeChunk(tile.asType(.float32)).asArray(Float.self)

        if iy > 0, let st = strip {
          for f in 0..<ot {
            for r in 0..<stripH {
              let alpha = Float(r) / Float(stripH)
              for c in 0..<pw {
                let vi = ((f * ph + r) * pw + c) * 3
                let si = ((f * stripH + r) * ow + (ox + c)) * 3
                vals[vi + 0] = st[si + 0] * (1.0 - alpha) + vals[vi + 0] * alpha
                vals[vi + 1] = st[si + 1] * (1.0 - alpha) + vals[vi + 1] * alpha
                vals[vi + 2] = st[si + 2] * (1.0 - alpha) + vals[vi + 2] * alpha
              }
            }
          }
        }
        if ix > 0, let lt = leftTail {
          for f in 0..<ot {
            for r in 0..<ph {
              for c in 0..<leftW {
                let alpha = Float(c) / Float(leftW)
                let vi = ((f * ph + r) * pw + c) * 3
                let li = ((f * ph + r) * leftW + c) * 3
                vals[vi + 0] = lt[li + 0] * (1.0 - alpha) + vals[vi + 0] * alpha
                vals[vi + 1] = lt[li + 1] * (1.0 - alpha) + vals[vi + 1] * alpha
                vals[vi + 2] = lt[li + 2] * (1.0 - alpha) + vals[vi + 2] * alpha
              }
            }
          }
        }
        let newLeftW = (ix + 1 < xs.count) ? xOvs[ix] * 16 : 0
        let takeW = pw - newLeftW
        let takeH = ph - nextH
        if newLeftW > 0 {
          var newLT = [Float](repeating: 0, count: ot * ph * newLeftW * 3)
          for f in 0..<ot {
            for r in 0..<ph {
              for c in 0..<newLeftW {
                let src = ((f * ph + r) * pw + (takeW + c)) * 3
                let dst = ((f * ph + r) * newLeftW + c) * 3
                newLT[dst + 0] = vals[src + 0]; newLT[dst + 1] = vals[src + 1]; newLT[dst + 2] = vals[src + 2]
              }
            }
          }
          leftTail = newLT
        } else {
          leftTail = nil
        }
        leftW = newLeftW

        let oy0 = y0 * 16
        for f in 0..<ot {
          for r in 0..<takeH {
            for c in 0..<takeW {
              let src = ((f * ph + r) * pw + c) * 3
              let dst = ((f * oh + (oy0 + r)) * ow + (ox + c)) * 3
              outBuf[dst + 0] = vals[src + 0]; outBuf[dst + 1] = vals[src + 1]; outBuf[dst + 2] = vals[src + 2]
            }
          }
          if nextH > 0 {
            for r in 0..<nextH {
              for c in 0..<takeW {
                let src = ((f * ph + (takeH + r)) * pw + c) * 3
                let dst = ((f * nextH + r) * ow + (ox + c)) * 3
                nextStrip![dst + 0] = vals[src + 0]; nextStrip![dst + 1] = vals[src + 1]; nextStrip![dst + 2] = vals[src + 2]
              }
            }
          }
        }
      }
      strip = nextStrip
      stripH = nextH
    }
    return MLXArray(outBuf, [ot, oh, ow, 3])
  }

  /// Decode one 7-latent window `[7, lh, lw, 24]` -> `(rgb24 Data, frameCount, nextOverlap MLXArray?)`.
  public func decodeStreamingWindowRGB24(
    window7: MLXArray,
    overlap: MLXArray?,
    isLast: Bool,
    maxFrames: Int
  ) -> (Data, Int, MLXArray?) {
    var vals = decodeTiledChunk(window7) // [28, H, W, 3]
    if let ov = overlap {
      let alpha = (MLXArray(0..<5).asType(.float32) / Float(5.0)).reshaped([5, 1, 1, 1])
      let blended = ov * (Float(1.0) - alpha) + vals[3..<8] * alpha
      vals = concatenated([vals[0..<3], blended, vals[8..<28]], axis: 0)
    }

    let take = min(17, maxFrames)
    let nextOverlap = vals[23..<28]
    let tail = (isLast && take < maxFrames) ? min(5, maxFrames - take) : 0
    let raw: MLXArray
    if tail > 0 {
      raw = concatenated([vals[3..<(3 + take)], nextOverlap[0..<tail]], axis: 0)
    } else {
      raw = vals[3..<(3 + take)]
    }

    let stdArr = MLXArray(imagenetStdVals, [1, 1, 1, 3])
    let meanArr = MLXArray(imagenetMeanVals, [1, 1, 1, 3])
    let rgb = clip(raw * stdArr + meanArr, min: Float(0.0), max: Float(1.0))
    let u8 = clip(round(rgb * Float(255.0)), min: Float(0.0), max: Float(255.0)).asType(.uint8)
    if isLast {
      eval(u8)
    } else {
      eval(u8, nextOverlap)
    }
    return (Data(u8.asArray(UInt8.self)), u8.dim(0), isLast ? nil : nextOverlap)
  }
}
