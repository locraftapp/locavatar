import Foundation
import MLX
import MLXNN

/// Pure-Swift MLX NanoVSR-644k 2x / 4x real-time video super-resolution.
/// Exact mathematical match to `engines/mlx/common/nanovsr_mlx.py` & `engines/nvidia/vidu-s3/src/models/nanovsr.cpp`.
public final class NanoVSRMLX {
  private struct Conv2DLayer {
    let weight: MLXArray  // [Out, kH, kW, In]
    let bias: MLXArray    // [Out]
    let pad: Int

    func call(_ x: MLXArray) -> MLXArray {
      conv2d(x, weight, stride: 1, padding: IntOrPair(pad)) + bias
    }

    func lrelu(_ x: MLXArray, slope: Float = 0.1) -> MLXArray {
      leakyRelu(call(x), negativeSlope: slope)
    }
  }

  private let dtype: DType
  private let extract: Conv2DLayer
  private let forwardBlocks: [Conv2DLayer]
  private let backwardBlocks: [Conv2DLayer]
  private let fusion: Conv2DLayer
  private let upsample1: Conv2DLayer
  private let upsample2: Conv2DLayer
  private let convLast: Conv2DLayer
  private let convLast2x: Conv2DLayer
  private let prelu1: MLXArray
  private let prelu2: MLXArray
  private let prelu2Phase: MLXArray

  public init(checkpointURL: URL, dtype: DType = .float16) throws {
    self.dtype = dtype
    let store = try CheckpointStore(url: checkpointURL)
    var weights: [String: ([Float], [Int])] = [:]
    for k in store.keys {
      weights[k] = try store.getFloat32Array(k)
    }

    func foldBN(_ bnPrefix: String, kernel: [Float], shape: [Int]) throws -> ([Float], [Float]) {
      guard let (gamma, _) = weights["\(bnPrefix).weight"],
            let (beta, _) = weights["\(bnPrefix).bias"],
            let (mean, _) = weights["\(bnPrefix).running_mean"],
            let (varArr, _) = weights["\(bnPrefix).running_var"] else {
        throw LocAvatarError.message("Missing NanoVSR BN weights for \(bnPrefix)")
      }
      let outC = shape[0]
      let inner = kernel.count / outC
      var outK = [Float](repeating: 0, count: kernel.count)
      var outB = [Float](repeating: 0, count: outC)
      for oc in 0..<outC {
        let sc = gamma[oc] / sqrtf(varArr[oc] + 1e-5)
        outB[oc] = beta[oc] - mean[oc] * sc
        let base = oc * inner
        for j in 0..<inner {
          outK[base + j] = kernel[base + j] * sc
        }
      }
      return (outK, outB)
    }

    func fuseRepVGG(_ prefix: String) throws -> Conv2DLayer {
      guard let (dW, dShape) = weights["\(prefix).rbr_dense.0.weight"],
            let (pW, pShape) = weights["\(prefix).rbr_1x1.0.weight"] else {
        throw LocAvatarError.message("Missing RepVGG weights for \(prefix)")
      }
      let outC = dShape[0]
      let inC = dShape[1]
      var (kernel, bias) = try foldBN("\(prefix).rbr_dense.1", kernel: dW, shape: dShape)
      let (pwF, pbF) = try foldBN("\(prefix).rbr_1x1.1", kernel: pW, shape: pShape)

      // Add 1x1 into center (ky=1, kx=1) of 3x3
      for oc in 0..<outC {
        bias[oc] += pbF[oc]
        for ic in 0..<inC {
          kernel[((oc * inC + ic) * 3 + 1) * 3 + 1] += pwF[oc * inC + ic]
        }
      }

      if weights["\(prefix).rbr_identity.weight"] != nil {
        var basis = [Float](repeating: 0, count: outC * outC * 9)
        for c in 0..<outC {
          basis[((c * outC + c) * 3 + 1) * 3 + 1] = 1.0
        }
        let (skW, skB) = try foldBN("\(prefix).rbr_identity", kernel: basis, shape: [outC, outC, 3, 3])
        for i in 0..<kernel.count { kernel[i] += skW[i] }
        for oc in 0..<outC { bias[oc] += skB[oc] }
      }
      return makeConv(kernel, shape: [outC, inC, 3, 3], bias: bias, dtype: dtype)
    }

    func makeConv(_ wOIHW: [Float], shape: [Int], bias: [Float], dtype: DType) -> Conv2DLayer {
      let arr = MLXArray(wOIHW, shape).transposed(0, 2, 3, 1).asType(dtype)
      let b = MLXArray(bias, [shape[0]]).asType(dtype)
      return Conv2DLayer(weight: arr, bias: b, pad: shape[2] / 2)
    }

    func foldRGBDownsample(_ wOIHW: [Float], shape: [Int]) -> ([Float], [Int]) {
      let outC = shape[0]
      let inC = shape[1]
      var folded = [Float](repeating: 0, count: outC * inC * 4 * 3 * 3)
      for py in 0..<2 {
        for px in 0..<2 {
          for ky in 0..<3 {
            for kx in 0..<3 {
              let y = py + ky + 1
              let x = px + kx + 1
              let phase = (y % 2) * 2 + (x % 2)
              let fy = y / 2
              let fx = x / 2
              for oc in 0..<outC {
                for ic in 0..<inC {
                  let srcIdx = ((oc * inC + ic) * 3 + ky) * 3 + kx
                  let dstC = ic * 4 + phase
                  let dstIdx = ((oc * (inC * 4) + dstC) * 3 + fy) * 3 + fx
                  folded[dstIdx] += 0.25 * wOIHW[srcIdx]
                }
              }
            }
          }
        }
      }
      return (folded, [outC, inC * 4, 3, 3])
    }

    self.extract = try fuseRepVGG("feat_extract")
    var fwd: [Conv2DLayer] = []
    var bwd: [Conv2DLayer] = []
    for i in 0..<12 {
      fwd.append(try fuseRepVGG("forward_net.\(i)"))
      bwd.append(try fuseRepVGG("backward_net.\(i)"))
    }
    self.forwardBlocks = fwd
    self.backwardBlocks = bwd

    func simpleConv(_ wKey: String, _ bKey: String) throws -> Conv2DLayer {
      guard let (w, ws) = weights[wKey], let (b, _) = weights[bKey] else {
        throw LocAvatarError.message("Missing NanoVSR weight \(wKey)")
      }
      return makeConv(w, shape: ws, bias: b, dtype: dtype)
    }

    self.fusion = try simpleConv("fusion.weight", "fusion.bias")
    self.upsample1 = try simpleConv("upsample1.conv.weight", "upsample1.conv.bias")
    self.upsample2 = try simpleConv("upsample2.conv.weight", "upsample2.conv.bias")
    self.convLast = try simpleConv("conv_last.weight", "conv_last.bias")

    guard let (clW, clS) = weights["conv_last.weight"],
          let (clB, _) = weights["conv_last.bias"],
          let (p1, p1S) = weights["upsample1.prelu.weight"],
          let (p2, p2S) = weights["upsample2.prelu.weight"] else {
      throw LocAvatarError.message("Missing NanoVSR head weights")
    }
    let (cl2W, cl2S) = foldRGBDownsample(clW, shape: clS)
    self.convLast2x = makeConv(cl2W, shape: cl2S, bias: clB, dtype: dtype)
    self.prelu1 = MLXArray(p1, p1S).asType(dtype)
    self.prelu2 = MLXArray(p2, p2S).asType(dtype)
    if p2.count > 1 {
      var rep = [Float](repeating: 0, count: p2.count * 4)
      for i in 0..<p2.count {
        for r in 0..<4 { rep[i * 4 + r] = p2[i] }
      }
      self.prelu2Phase = MLXArray(rep, [p2.count * 4]).asType(dtype)
    } else {
      self.prelu2Phase = self.prelu2
    }

    // Materialize all fused weights
    var allArrs: [MLXArray] = [
      extract.weight, extract.bias, fusion.weight, fusion.bias,
      upsample1.weight, upsample1.bias, upsample2.weight, upsample2.bias,
      convLast.weight, convLast.bias, convLast2x.weight, convLast2x.bias,
      prelu1, prelu2, prelu2Phase,
    ]
    for b in forwardBlocks + backwardBlocks { allArrs.append(b.weight); allArrs.append(b.bias) }
    eval(allArrs)
  }

  private static func prelu(_ x: MLXArray, slope: MLXArray) -> MLXArray {
    maximum(x, MLXArray(0, dtype: x.dtype)) + minimum(x, MLXArray(0, dtype: x.dtype)) * slope
  }

  private static func pixelShuffleNHWC(_ x: MLXArray, r: Int = 2) -> MLXArray {
    let n = x.dim(0), h = x.dim(1), w = x.dim(2), cRR = x.dim(3)
    let c = cRR / (r * r)
    return x.reshaped([n, h, w, c, r, r]).transposed(0, 1, 4, 2, 5, 3).reshaped([n, h * r, w * r, c])
  }

  private static func bilinearNHWC(_ x: MLXArray, scale: Int) -> MLXArray {
    let h = x.dim(1), w = x.dim(2)
    let oh = h * scale, ow = w * scale

    func interpAxis(_ input: MLXArray, inLen: Int, outLen: Int, axis: Int) -> MLXArray {
      let coords = (MLXArray(0..<outLen).asType(.float32) + 0.5) * Float(inLen) / Float(outLen) - 0.5
      let lo = clip(floor(coords).asType(.int32), min: 0, max: inLen - 1)
      let hi = clip(lo + 1, min: 0, max: inLen - 1)
      var alphaShape = [1, 1, 1, 1]
      alphaShape[axis] = outLen
      let alpha = clip(coords - lo.asType(.float32), min: 0.0, max: 1.0).asType(input.dtype).reshaped(alphaShape)
      let vLo = take(input, lo, axis: axis)
      let vHi = take(input, hi, axis: axis)
      return vLo + (vHi - vLo) * alpha
    }

    let y = interpAxis(x, inLen: h, outLen: oh, axis: 1)
    return interpAxis(y, inLen: w, outLen: ow, axis: 2)
  }

  private func runRecurrent(_ features: MLXArray, reverse: Bool) -> MLXArray {
    let t = features.dim(0)
    let blocks = reverse ? backwardBlocks : forwardBlocks
    var outputs = [MLXArray?](repeating: nil, count: t)
    var prev: MLXArray? = nil
    let indices: [Int] = reverse ? Array((0..<t).reversed()) : Array(0..<t)
    for idx in indices {
      var h = features[idx..<(idx + 1)]
      if let p = prev { h = h + p }
      for blk in blocks { h = blk.lrelu(h, slope: 0.1) }
      outputs[idx] = h
      prev = h
    }
    return concatenated(outputs.compactMap { $0 }, axis: 0)
  }

  /// Upscale `[T, H, W, 3]` float in `[0, 1]` to `[T, H*scale, W*scale, 3]` in `[0, 1]`.
  public func upscaleUnitRange(_ framesNHWC: MLXArray, scale: Int = 2) throws -> MLXArray {
    guard scale == 2 || scale == 4 else {
      throw LocAvatarError.message("NanoVSR supports scale 2 or 4, got \(scale)")
    }
    let x = clip(framesNHWC, min: 0.0, max: 1.0).asType(dtype)
    let t = x.dim(0)
    let feats = extract.lrelu(x, slope: 0.1)
    let fwdAll = runRecurrent(feats, reverse: false)
    let bwdAll = runRecurrent(feats, reverse: true)
    eval(fwdAll, bwdAll)

    let merged = fusion.lrelu(concatenated([fwdAll, bwdAll], axis: -1), slope: 0.1)
    var outFrames: [MLXArray] = []
    let batchSz = (x.dim(1) * x.dim(2) >= 384 * 640) ? 4 : 8
    var start = 0
    while start < t {
      let end = min(start + batchSz, t)
      var h = merged[start..<end]
      h = Self.prelu(Self.pixelShuffleNHWC(upsample1.call(h), r: 2), slope: prelu1)
      let base = Self.bilinearNHWC(x[start..<end], scale: scale)
      let res: MLXArray
      if scale == 2 {
        let h2 = Self.prelu(upsample2.call(h), slope: prelu2Phase)
        res = convLast2x.call(h2)
      } else {
        let h2 = Self.prelu(Self.pixelShuffleNHWC(upsample2.call(h), r: 2), slope: prelu2)
        res = convLast.call(h2)
      }
      let y = clip(base + res, min: 0.0, max: 1.0)
      eval(y)
      outFrames.append(y)
      start = end
    }
    return concatenated(outFrames, axis: 0)
  }

  /// Upscale raw uint8 `[T, H, W, 3]` RGB24 bytes in temporal windows.
  public func upscaleRGB24(_ rgbData: Data, frames: Int, height: Int, width: Int, scale: Int = 2, windowSize: Int = 15) throws -> Data {
    if scale == 1 { return rgbData }
    let frameBytes = height * width * 3
    var out = Data()
    out.reserveCapacity(frames * height * scale * width * scale * 3)
    var start = 0
    while start < frames {
      let end = min(start + windowSize, frames)
      let slice = rgbData.subdata(in: (start * frameBytes)..<(end * frameBytes))
      let arrU8 = MLXArray(slice, [end - start, height, width, 3], dtype: .uint8)
      let arrF = arrU8.asType(.float32) * (1.0 / 255.0)
      let up = try upscaleUnitRange(arrF, scale: scale)
      let u8 = clip(round(up.asType(.float32) * 255.0), min: 0.0, max: 255.0).asType(.uint8)
      eval(u8)
      let bytes = u8.asArray(UInt8.self)
      out.append(contentsOf: bytes)
      Memory.clearCache()
      start = end
    }
    return out
  }
}

public func runNanoVSRCLI(args: [String]) throws {
  guard args.count >= 7 else {
    throw LocAvatarError.message("Usage: nanovsr_upscale <ckpt> <in.rgb> <out.rgb> <width> <height> <frames> <scale> [batch]")
  }
  let ckpt = URL(fileURLWithPath: args[0])
  let inURL = URL(fileURLWithPath: args[1])
  let outURL = URL(fileURLWithPath: args[2])
  let width = Int(args[3]) ?? 0
  let height = Int(args[4]) ?? 0
  let frames = Int(args[5]) ?? 0
  let scale = Int(args[6]) ?? 2
  let batch = args.count > 7 ? max(1, Int(args[7]) ?? 12) : 12

  let t0 = CFAbsoluteTimeGetCurrent()
  let vsr = try NanoVSRMLX(checkpointURL: ckpt)
  let raw = try Data(contentsOf: inURL)
  let frameBytes = width * height * 3
  let actualFrames = min(frames, raw.count / max(frameBytes, 1))
  guard actualFrames > 0 else {
    throw LocAvatarError.message("Empty input RGB buffer: \(inURL.path)")
  }
  let outData = try vsr.upscaleRGB24(raw, frames: actualFrames, height: height, width: width, scale: scale, windowSize: batch)
  try FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
  try outData.write(to: outURL)
  let dt = CFAbsoluteTimeGetCurrent() - t0
  logStderr(String(format: "[nanovsr-swift-mlx] %d frames %dx%d -> %dx%d in %.2fs", actualFrames, width, height, width * scale, height * scale, dt))
}
