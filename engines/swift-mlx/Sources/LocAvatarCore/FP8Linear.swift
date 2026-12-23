import Foundation
import MLX
import MLXFast
import MLXNN

/// Exact IEEE-754 float8_e4m3fn lookup table (256 entries, NaN mapped safely to 0.0).
public let fp8E4M3FNLUT: [Float] = {
  var lut = [Float](repeating: 0, count: 256)
  for u in 0..<256 {
    let sign: Float = (u & 0x80) != 0 ? -1.0 : 1.0
    let exp = (u >> 3) & 0xF
    let mant = u & 0x7
    if exp == 0xF && mant == 0x7 {
      lut[u] = 0.0
    } else if exp == 0 {
      lut[u] = sign * (Float(mant) / 8.0) * powf(2.0, -6.0)
    } else {
      lut[u] = sign * (1.0 + Float(mant) / 8.0) * powf(2.0, Float(exp - 7))
    }
  }
  return lut
}()

public func dequantizeFP8E4M3ToMLX(
  rawBytes: [UInt8],
  shape: [Int],
  weightScale: Float = 1.0,
  dtype: DType = .bfloat16
) -> MLXArray {
  let count = rawBytes.count
  var floats = [Float](repeating: 0, count: count)
  if weightScale == 1.0 {
    for i in 0..<count {
      floats[i] = fp8E4M3FNLUT[Int(rawBytes[i])]
    }
  } else {
    for i in 0..<count {
      floats[i] = fp8E4M3FNLUT[Int(rawBytes[i])] * weightScale
    }
  }
  return MLXArray(floats, shape).asType(dtype)
}

/// Unified dense BF16 or MLX affine quantized linear layer (`y = x @ W^T + b`).
public final class MLXLinearLayer {
  public let weight: MLXArray
  public let bias: MLXArray?
  public let scales: MLXArray?
  public let biases: MLXArray?
  public let bits: Int
  public let groupSize: Int
  public let isQuantized: Bool

  public init(
    weight: MLXArray,
    bias: MLXArray? = nil,
    scales: MLXArray? = nil,
    biases: MLXArray? = nil,
    bits: Int = 4,
    groupSize: Int = 64
  ) {
    self.weight = weight
    self.bias = bias
    self.scales = scales
    self.biases = biases
    self.bits = bits
    self.groupSize = groupSize
    self.isQuantized = (scales != nil && biases != nil)
  }

  public func callAsFunction(_ x: MLXArray) -> MLXArray {
    var y: MLXArray
    if isQuantized, let sc = scales, let bi = biases {
      let rows = x.size / x.dim(-1)
      // Bound large-M Q8 matmuls on Metal for bit-exact safety (matches LocraftKit finding)
      if bits == 8 && rows > 1024 {
        let origShape = x.shape
        let flat = x.reshaped([rows, x.dim(-1)])
        var parts: [MLXArray] = []
        parts.reserveCapacity((rows + 1023) / 1024)
        var s = 0
        while s < rows {
          let e = min(s + 1024, rows)
          parts.append(
            quantizedMM(
              flat[s..<e], weight, scales: sc, biases: bi,
              transpose: true, groupSize: groupSize, bits: bits
            )
          )
          s = e
        }
        var outShape = Array(origShape.dropLast())
        outShape.append(parts[0].dim(-1))
        y = concatenated(parts, axis: 0).reshaped(outShape)
      } else {
        y = quantizedMM(
          x, weight, scales: sc, biases: bi,
          transpose: true, groupSize: groupSize, bits: bits
        )
      }
    } else {
      y = matmul(x, weight.T)
    }
    if let b = bias {
      y = y + b
    }
    return y
  }
}

public func loadLinearFromStore(
  _ store: CheckpointStore,
  prefix: String,
  dtype: DType = .bfloat16,
  defaultBits: Int = 4,
  defaultGroupSize: Int = 64,
  quantizeFP8OnLoadBits: Int? = nil
) throws -> MLXLinearLayer {
  let wKey = "\(prefix).weight"
  let bKey = "\(prefix).bias"
  let sKey = "\(prefix).scales"
  let qbKey = "\(prefix).biases"
  let fp8SKey = "\(prefix).weight_scale"

  let bias: MLXArray? = store.contains(bKey) ? try store.getMLX(bKey, dtype: dtype) : nil

  if store.contains(sKey) && store.contains(qbKey) {
    let w = try store.getMLX(wKey)
    let sc = try store.getMLX(sKey, dtype: dtype)
    let bi = try store.getMLX(qbKey, dtype: dtype)
    let kGroups = sc.dim(-1)
    let inU32 = w.dim(-1)
    let bits: Int
    let gs: Int
    if let mb = store.metadata["quant_bits"], let parsed = Int(mb),
       let mgs = store.metadata["quant_group_size"], let parsedGS = Int(mgs) {
      bits = parsed
      gs = parsedGS
    } else {
      var inferredBits = defaultBits
      if (inU32 * 4) % max(kGroups, 1) == 0 && [32, 64, 128].contains((inU32 * 4) / max(kGroups, 1)) {
        if defaultBits == 8 || ![32, 64, 128].contains((inU32 * 8) / max(kGroups, 1)) {
          inferredBits = 8
        }
      } else if (inU32 * 8) % max(kGroups, 1) == 0 && [32, 64, 128].contains((inU32 * 8) / max(kGroups, 1)) {
        inferredBits = 4
      }
      bits = inferredBits
      let kFull = inU32 * (32 / bits)
      gs = max(1, kFull / max(kGroups, 1))
    }
    return MLXLinearLayer(weight: w, bias: bias, scales: sc, biases: bi, bits: bits, groupSize: gs)
  }

  let sp = try store.spec(wKey)
  if sp.dtypeStr == "I8" && store.contains(fp8SKey) {
    // Signed INT8 [N, K] with groupwise scale [N, K/G] -> convert to MLX affine uint8 packed in uint32
    let (rawBytes, shape) = try store.getUInt8Array(wKey)
    let sc = try store.getMLX(fp8SKey, dtype: dtype)
    let kCols = shape[1]
    let gs = max(1, kCols / max(sc.dim(-1), 1))
    var u8 = [UInt8](repeating: 0, count: rawBytes.count)
    for i in 0..<rawBytes.count {
      u8[i] = rawBytes[i] ^ 0x80
    }
    let wU32 = MLXArray(Data(u8), [shape[0], kCols / 4], dtype: .uint32)
    let bi = (Float(-128.0) * sc.asType(.float32)).asType(dtype)
    return MLXLinearLayer(weight: wU32, bias: bias, scales: sc, biases: bi, bits: 8, groupSize: gs)
  }

  if sp.dtypeStr == "F8_E4M3" || store.contains(fp8SKey) {
    let (rawBytes, shape) = try store.getUInt8Array(wKey)
    var scaleVal: Float = 1.0
    if store.contains(fp8SKey) {
      let (sArr, _) = try store.getFloat32Array(fp8SKey)
      if let first = sArr.first { scaleVal = first }
    }
    let wDense = dequantizeFP8E4M3ToMLX(rawBytes: rawBytes, shape: shape, weightScale: scaleVal, dtype: dtype)
    if let qBits = quantizeFP8OnLoadBits, (qBits == 4 || qBits == 8) {
      let (qw, qs, qb) = quantized(wDense, groupSize: defaultGroupSize, bits: qBits)
      eval(qw, qs)
      if let qb { eval(qb) }
      return MLXLinearLayer(
        weight: qw, bias: bias, scales: qs.asType(dtype), biases: qb?.asType(dtype),
        bits: qBits, groupSize: defaultGroupSize
      )
    }
    eval(wDense)
    return MLXLinearLayer(weight: wDense, bias: bias)
  }

  var w = try store.getMLX(wKey, dtype: dtype)
  if w.ndim > 2 {
    w = w.reshaped([w.dim(0), -1])
  }
  return MLXLinearLayer(weight: w, bias: bias)
}

/// Fast dictionary-backed linear loader (for `CheckpointStore.loadAllFast` results).
public func loadLinearFromDict(
  _ weights: [String: MLXArray],
  prefix: String,
  metadata: [String: String] = [:],
  dtype: DType = .bfloat16,
  defaultBits: Int = 4,
  defaultGroupSize: Int = 64
) throws -> MLXLinearLayer {
  let wKey = "\(prefix).weight"
  let bKey = "\(prefix).bias"
  let sKey = "\(prefix).scales"
  let qbKey = "\(prefix).biases"
  guard var w = weights[wKey] else {
    throw LocAvatarError.message("Missing linear weight '\(wKey)'")
  }
  let bias = weights[bKey]?.asType(dtype)
  if let sc = weights[sKey], let bi = weights[qbKey] {
    let gs = Int(metadata["quant_group_size"] ?? "") ?? defaultGroupSize
    let bits: Int
    if let mb = metadata["quant_bits"], let parsed = Int(mb) {
      bits = parsed
    } else {
      let inFeatures = sc.dim(-1) * gs
      let packedCols = w.dim(-1)
      bits = (packedCols * 32) / max(inFeatures, 1)
    }
    return MLXLinearLayer(weight: w, bias: bias, scales: sc.asType(dtype), biases: bi.asType(dtype), bits: bits, groupSize: gs)
  }
  w = w.asType(dtype)
  if w.ndim > 2 { w = w.reshaped([w.dim(0), -1]) }
  return MLXLinearLayer(weight: w, bias: bias)
}

// MARK: - Common Math / RNG Helpers

/// Deterministic SplitMix64 + Box-Muller standard normal generator (zero Python/NumPy dependency).
public struct SeededRNG {
  private var state: UInt64

  public init(seed: UInt64) {
    self.state = seed == 0 ? 0x9E3779B97F4A7C15 : seed
  }

  public mutating func nextUInt64() -> UInt64 {
    state &+= 0x9E3779B97F4A7C15
    var z = state
    z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
    return z ^ (z >> 31)
  }

  public mutating func nextUniform() -> Double {
    let u = nextUInt64() >> 11
    return max(Double(u) * (1.0 / Double(1 << 53)), 1e-15)
  }

  public mutating func normalArray(shape: [Int], dtype: DType = .bfloat16) -> MLXArray {
    let n = shape.reduce(1, *)
    var out = [Float](repeating: 0, count: n)
    var i = 0
    while i < n {
      let u1 = nextUniform()
      let u2 = nextUniform()
      let r = sqrt(-2.0 * log(u1))
      let theta = 2.0 * Double.pi * u2
      out[i] = Float(r * cos(theta))
      if i + 1 < n {
        out[i + 1] = Float(r * sin(theta))
      }
      i += 2
    }
    return MLXArray(out, shape).asType(dtype)
  }
}

@inline(__always)
public func siluExact(_ x: MLXArray) -> MLXArray {
  MLXNN.silu(x)
}

@inline(__always)
public func geluApprox(_ x: MLXArray) -> MLXArray {
  MLXNN.geluApproximate(x)
}

@inline(__always)
public func layerNormNoAffine(_ x: MLXArray, eps: Float = 1e-6) -> MLXArray {
  let xf = x.asType(.float32)
  let mean = xf.mean(axis: -1, keepDims: true)
  let diff = xf - mean
  let varVal = (diff * diff).mean(axis: -1, keepDims: true)
  return (diff * rsqrt(varVal + eps)).asType(x.dtype)
}

@inline(__always)
public func rmsNormF32(_ x: MLXArray, weight: MLXArray, eps: Float = 1e-6) -> MLXArray {
  MLXFast.rmsNorm(x, weight: weight.asType(x.dtype), eps: eps)
}

public func gpuDeviceName() -> String {
  var size = 0
  sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
  if size > 0 {
    var buf = [CChar](repeating: 0, count: size)
    sysctlbyname("machdep.cpu.brand_string", &buf, &size, nil, 0)
    let brand = String(cString: buf).trimmingCharacters(in: .whitespacesAndNewlines)
    if !brand.isEmpty {
      return "\(brand) (Swift MLX Metal)"
    }
  }
  return "Apple Silicon (Swift MLX Metal)"
}

public func logStderr(_ msg: String) {
  FileHandle.standardError.write(Data((msg + "\n").utf8))
}
