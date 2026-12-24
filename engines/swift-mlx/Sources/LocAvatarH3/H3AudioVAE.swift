import Foundation
import LocAvatarCore
import MLX
import MLXFast
import MLXNN

private func extractH3AudioStats(_ sf: SafetensorsFile) throws -> (MLXArray, MLXArray) {
  if sf.contains("latents_mean") && sf.contains("latents_std") {
    return (
      try sf.getMLX("latents_mean", dtype: .float32),
      try sf.getMLX("latents_std", dtype: .float32)
    )
  }
  if let metaStr = sf.metadata["minimax_h3_audio_vae"],
     let obj = try? JSONSerialization.jsonObject(with: Data(metaStr.utf8)) as? [String: Any],
     let mNums = obj["latents_mean"] as? [NSNumber],
     let sNums = obj["latents_std"] as? [NSNumber] {
    let m = mNums.map { $0.floatValue }
    let s = sNums.map { $0.floatValue }
    return (MLXArray(m, [m.count]), MLXArray(s, [s.count]))
  }
  throw LocAvatarError.message("Could not find audio latents_mean/latents_std in \(sf.url.lastPathComponent)")
}

/// Pure-Swift MLX MiniMax-H3 Audio VAE (32 kHz stereo, 40 Hz latents = 800 samples/latent).
public final class H3AudioVAEMLX {
  public let mean: MLXArray
  public let std: MLXArray
  private let sf: SafetensorsFile
  private var cache: [String: MLXArray] = [:]

  public init(weightsURL: URL) throws {
    self.sf = try SafetensorsFile(url: weightsURL)
    let (m, s) = try extractH3AudioStats(self.sf)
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

  private func runConv1d(_ xNLC: MLXArray, name: String, stride: Int = 1, padding: Int = 0, dilation: Int = 1) throws -> MLXArray {
    let wt = try w("\(name).weight").transposed(0, 2, 1) // [O, I, K] -> [O, K, I]
    var y = conv1d(xNLC, wt, stride: stride, padding: padding, dilation: dilation)
    if sf.contains("\(name).bias") {
      y = y + (try w("\(name).bias"))
    }
    return y
  }

  private func runConvTranspose1d(_ xNLC: MLXArray, name: String, stride: Int, padding: Int) throws -> MLXArray {
    let wt = try w("\(name).weight").transposed(1, 2, 0) // [I, O, K] -> [O, K, I]
    var y = convTransposed1d(xNLC, wt, stride: stride, padding: padding)
    if sf.contains("\(name).bias") {
      y = y + (try w("\(name).bias"))
    }
    return y
  }

  private func snake1d(_ xNLC: MLXArray, name: String) throws -> MLXArray {
    let a = try w("\(name).alpha").reshaped([1, 1, -1])
    let s = sin(a * xNLC)
    return xNLC + (s * s) / (a + Float(1e-9))
  }

  private func aliasFreeSnake(_ xNLC: MLXArray, name: String) throws -> MLXArray {
    let b = xNLC.dim(0), length = xNLC.dim(1), c = xNLC.dim(2)
    let alpha = exp(try w("\(name).act.alpha")).reshaped([1, 1, c])
    let beta = exp(try w("\(name).act.beta")).reshaped([1, 1, c])
    let ufArr = try w("\(name).upsample.filter").reshaped([12])
    let dfArr = try w("\(name).downsample.lowpass.filter").reshaped([12])
    eval(ufArr, dfArr)
    let uf = ufArr.asArray(Float.self)
    let wEvenVals: [Float] = [uf[11], uf[9], uf[7], uf[5], uf[3], uf[1]].map { $0 * 2.0 }
    let wOddVals: [Float] = [uf[10], uf[8], uf[6], uf[4], uf[2], uf[0]].map { $0 * 2.0 }
    let wEven = MLXArray(wEvenVals, [1, 6, 1])
    let wOdd = MLXArray(wOddVals, [1, 6, 1])

    let leftPad = broadcast(xNLC[0..., 0..<1, 0...], to: [b, 3, c])
    let rightPad = broadcast(xNLC[0..., (length - 1)..<length, 0...], to: [b, 3, c])
    let xPad = concatenated([leftPad, xNLC, rightPad], axis: 1) // [B, L+6, C]
    let xc = xPad.transposed(0, 2, 1).reshaped([b * c, length + 6, 1])
    let yEven = conv1d(xc[0..., 0..<(length + 5), 0...], wEven, stride: 1, padding: 0) // [B*C, L, 1]
    let yOdd = conv1d(xc[0..., 1..<(length + 6), 0...], wOdd, stride: 1, padding: 0)   // [B*C, L, 1]
    var up = stacked([yEven, yOdd], axis: 2).reshaped([b, c, length * 2]).transposed(0, 2, 1) // [B, 2L, C]

    let s = sin(alpha * up)
    up = up + (s * s) / (beta + Float(1e-9))

    let upL = broadcast(up[0..., 0..<1, 0...], to: [b, 5, c])
    let upR = broadcast(up[0..., (2 * length - 1)..<(2 * length), 0...], to: [b, 6, c])
    let upPad = concatenated([upL, up, upR], axis: 1) // [B, 2L+11, C]
    let uc = upPad.transposed(0, 2, 1).reshaped([b * c, 2 * length + 11, 1])
    let wDown = dfArr.reshaped([1, 12, 1])
    let down = conv1d(uc, wDown, stride: 2, padding: 0) // [B*C, L, 1]
    return down.reshaped([b, c, length]).transposed(0, 2, 1)
  }

  /// Encode `[2][L]` float32 32 kHz stereo PCM -> `[2, ceil(L/800), 32]` float32 whitened latents.
  public func encode(_ pcm2L: [[Float]]) throws -> MLXArray {
    guard pcm2L.count >= 2 else {
      throw LocAvatarError.message("H3AudioVAEMLX expects stereo [2][L] PCM")
    }
    let length = pcm2L[0].count
    let paddedLen = ((length + 799) / 800) * 800
    var flat = [Float](repeating: 0, count: 2 * paddedLen)
    for i in 0..<length {
      flat[i] = pcm2L[0][i]
      flat[paddedLen + i] = i < pcm2L[1].count ? pcm2L[1][i] : pcm2L[0][i]
    }
    var h = MLXArray(flat, [2, paddedLen, 1])
    h = try runConv1d(h, name: "encoder.block.0", stride: 1, padding: 3)

    let rates = [2, 4, 4, 5, 5]
    let dilations = [1, 3, 9]
    for (stage, rate) in rates.enumerated() {
      let pfx = "encoder.block.\(stage + 1).block"
      for (j, dil) in dilations.enumerated() {
        let nm = "\(pfx).\(j).block"
        var y = try runConv1d(try snake1d(h, name: "\(nm).0"), name: "\(nm).1", stride: 1, padding: 3 * dil, dilation: dil)
        y = try runConv1d(try snake1d(y, name: "\(nm).2"), name: "\(nm).3", stride: 1, padding: 0)
        h = h + y
      }
      h = try runConv1d(try snake1d(h, name: "\(pfx).3"), name: "\(pfx).4", stride: rate, padding: (rate + 1) / 2)
      eval(h)
    }
    h = try runConv1d(try snake1d(h, name: "encoder.block.6"), name: "encoder.block.7", stride: 1, padding: 1)
    let t = h.dim(1)
    let rows = h.reshaped([2 * t, 2048])

    func ln(_ x: MLXArray, _ name: String) throws -> MLXArray {
      MLXFast.layerNorm(x, weight: try w("\(name).weight"), bias: try w("\(name).bias"), eps: 1e-5)
    }
    func lin(_ x: MLXArray, _ name: String) throws -> MLXArray {
      var y = matmul(x, try w("\(name).weight").T)
      if sf.contains("\(name).bias") { y = y + (try w("\(name).bias")) }
      return y
    }

    var qkv = try lin(try ln(rows, "pre_block.norm1"), "pre_block.attn.qkv")
    let qkvB = concatenated([
      try w("pre_block.attn.q_bias"),
      try w("pre_block.attn.zero_k_bias"),
      try w("pre_block.attn.v_bias"),
    ], axis: 0)
    qkv = (qkv + qkvB).reshaped([2, t, 6144])

    let q = qkv[0..., 0..., 0..<2048].reshaped([2, t, 8, 256]).transposed(0, 2, 1, 3)
    let k = qkv[0..., 0..., 2048..<4096].reshaped([2, t, 8, 256]).transposed(0, 2, 1, 3)
    let v = qkv[0..., 0..., 4096..<6144].reshaped([2, t, 8, 256]).transposed(0, 2, 1, 3)
    let att = MLXFast.scaledDotProductAttention(
      queries: q, keys: k, values: v, scale: Float(1.0 / sqrt(256.0)), mask: .causal
    )
    let pooled = att.transposed(0, 2, 1, 3).reshaped([2, t, 8, 32, 8]).mean(axes: [2, 4]).reshaped([2 * t, 32])
    let attnOut = try lin(pooled, "pre_block.attn.proj")

    var z = (try lin(try ln(rows, "pre_block.norm3"), "pre_block.proj")) + attnOut
    let m = try ln(try ln(z, "pre_block.norm2"), "pre_block.mlp.norm")
    let prod = geluApprox(try lin(m, "pre_block.mlp.w0")) * (try lin(m, "pre_block.mlp.w1"))
    z = (z + (try lin(prod, "pre_block.mlp.w2"))).reshaped([2, t, 32])

    let post = try runConv1d(z, name: "mean_proj", stride: 1, padding: 0)
    let out = (post - mean) / std
    eval(out)
    return out
  }

  /// Decode `[2, T, 32]` whitened latents -> `[[Float]]` (`[2][T*800]`) 32 kHz stereo PCM.
  public func decode(_ latents2TC: MLXArray) throws -> [[Float]] {
    let x = (latents2TC.asType(.float32) * std + mean)
    var h = try runConv1d(x, name: "dec_in_proj", stride: 1, padding: 0)
    h = try runConv1d(h, name: "decoder.conv_pre", stride: 1, padding: 3)

    let rates = [5, 5, 2, 2, 2, 2, 2]
    let kernels = [9, 9, 4, 4, 4, 4, 4]
    let reskernels = [3, 7, 11]
    let dilations = [1, 3, 5]
    for (stage, (r, k)) in zip(rates, kernels).enumerated() {
      h = try runConvTranspose1d(h, name: "decoder.ups.\(stage).0", stride: r, padding: (k - r) / 2)
      var acc: MLXArray? = nil
      for (branch, rk) in reskernels.enumerated() {
        var bx = h
        let pfx = "decoder.resblocks.\(stage * 3 + branch)"
        for (j, dil) in dilations.enumerated() {
          var y = try aliasFreeSnake(bx, name: "\(pfx).activations.\(j * 2)")
          y = try runConv1d(y, name: "\(pfx).convs1.\(j)", stride: 1, padding: (rk * dil - dil) / 2, dilation: dil)
          y = try aliasFreeSnake(y, name: "\(pfx).activations.\(j * 2 + 1)")
          y = try runConv1d(y, name: "\(pfx).convs2.\(j)", stride: 1, padding: rk / 2)
          bx = bx + y
        }
        acc = (acc == nil) ? bx : (acc! + bx)
      }
      h = acc! * Float(1.0 / 3.0)
      eval(h)
    }
    h = try runConv1d(try aliasFreeSnake(h, name: "decoder.activation_post"), name: "decoder.conv_post", stride: 1, padding: 3)
    let clipped = clip(h[0..., 0..., 0], min: Float(-1.0), max: Float(1.0))
    eval(clipped)
    let n = clipped.dim(1)
    let flat = clipped.asArray(Float.self)
    return [Array(flat[0..<n]), Array(flat[n..<(2 * n)])]
  }
}
