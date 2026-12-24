import Foundation
import Hub
import LocAvatarCore
import MLX
import MLXFast
import MLXNN
import Tokenizers

/// Pure-Swift MLX T5Gemma 9B Q4 text encoder for Vidu-S3 Avatar Mini.
public final class T5GemmaEncoderMLX {
  public let hiddenSize: Int
  public let numLayers: Int
  public let headDim: Int
  public let rmsEps: Float
  public let ropeTheta: Float
  public let queryScale: Float
  public let slidingWindow: Int
  public let bits: Int
  public let groupSize: Int

  private let tokenizer: Tokenizer
  private let store: CheckpointStore
  private let prefix: String

  public init(directory: URL) throws {
    let cfgData = try Data(contentsOf: directory.appendingPathComponent("config.json"))
    guard let rawCfg = try JSONSerialization.jsonObject(with: cfgData) as? [String: Any] else {
      throw LocAvatarError.message("Invalid T5Gemma config.json at \(directory.path)")
    }
    let cfg = (rawCfg["encoder"] as? [String: Any]) ?? rawCfg
    self.hiddenSize = (cfg["hidden_size"] as? Int) ?? 3584
    self.numLayers = (cfg["num_hidden_layers"] as? Int) ?? 42
    self.headDim = (cfg["head_dim"] as? Int) ?? 256
    self.rmsEps = Float((cfg["rms_norm_eps"] as? Double) ?? 1e-6)
    self.ropeTheta = Float((cfg["rope_theta"] as? Double) ?? 10000.0)
    let qScalar = (cfg["query_pre_attn_scalar"] as? NSNumber)?.doubleValue ?? 256.0
    self.queryScale = Float(1.0 / sqrt(qScalar))
    self.slidingWindow = (cfg["sliding_window"] as? Int) ?? 4096

    var qBits = 4
    var qGroup = 64
    let manifestURL = directory.appendingPathComponent("export_manifest.json")
    if FileManager.default.fileExists(atPath: manifestURL.path),
       let mData = try? Data(contentsOf: manifestURL),
       let mObj = try? JSONSerialization.jsonObject(with: mData) as? [String: Any],
       let q = mObj["quantization"] as? [String: Any] {
      qBits = (q["bits"] as? Int) ?? qBits
      qGroup = (q["group_size"] as? Int) ?? qGroup
    } else if let q = rawCfg["quantization"] as? [String: Any] {
      qBits = (q["bits"] as? Int) ?? qBits
      qGroup = (q["group_size"] as? Int) ?? qGroup
    }
    self.bits = qBits
    self.groupSize = qGroup

    let hub = HubApi()
    let tokCfgURL = directory.appendingPathComponent("tokenizer_config.json")
    let tokDataURL = directory.appendingPathComponent("tokenizer.json")
    guard FileManager.default.fileExists(atPath: tokDataURL.path) else {
      throw LocAvatarError.message("Missing T5Gemma tokenizer.json in \(directory.path)")
    }
    let tokCfg = try hub.configuration(fileURL: tokCfgURL)
    let tokData = try hub.configuration(fileURL: tokDataURL)
    self.tokenizer = try AutoTokenizer.from(tokenizerConfig: tokCfg, tokenizerData: tokData)

    self.store = try CheckpointStore(url: directory)
    self.prefix = store.contains("model.encoder.norm.weight") ? "model.encoder." : ""
  }

  public func tokenize(_ prompt: String, maxLength: Int = 4096) -> [Int] {
    var ids = tokenizer.encode(text: prompt, addSpecialTokens: true)
    if ids.count > maxLength {
      ids = Array(ids.prefix(maxLength))
    }
    return ids
  }

  /// Return BF16 hidden states `[1, L, 3584]`.
  public func encode(prompt: String, maxLength: Int = 4096) throws -> MLXArray {
    let ids = tokenize(prompt, maxLength: maxLength)
    guard !ids.isEmpty else {
      throw LocAvatarError.message("T5Gemma tokenizer produced empty token sequence")
    }
    let seqLen = ids.count
    let dtype: DType = .bfloat16
    let p = self.prefix

    func norm(_ x: MLXArray, _ name: String) throws -> MLXArray {
      let w = Float(1.0) + (try store.getMLX(p + name + ".weight", dtype: .float32))
      return MLXFast.rmsNorm(x.asType(.float32), weight: w, eps: rmsEps).asType(dtype)
    }

    func linear(_ x: MLXArray, _ name: String) throws -> MLXArray {
      let k = p + name
      if store.contains(k + ".scales") {
        let w = try store.getMLX(k + ".weight")
        let sc = try store.getMLX(k + ".scales")
        let bi = try store.getMLX(k + ".biases")
        return quantizedMM(x, w, scales: sc, biases: bi, transpose: true, groupSize: groupSize, bits: bits)
      }
      let w = try store.getMLX(k + ".weight", dtype: dtype)
      return matmul(x, w.T)
    }

    let embKey = p + "embed_tokens"
    var hidden: MLXArray
    if store.contains(embKey + ".scales") {
      let wRows = try store.getRowsMLX(embKey + ".weight", rowIndices: ids)
      let sRows = try store.getRowsMLX(embKey + ".scales", rowIndices: ids)
      let bRows = try store.getRowsMLX(embKey + ".biases", rowIndices: ids)
      hidden = dequantized(wRows, scales: sRows, biases: bRows, groupSize: groupSize, bits: bits)
    } else {
      hidden = try store.getRowsMLX(embKey + ".weight", rowIndices: ids, dtype: dtype)
    }
    let scaleEmb = MLXArray(Float(sqrt(Double(hiddenSize)))).asType(dtype)
    hidden = (hidden.asType(dtype) * scaleEmb).expandedDimensions(axis: 0)

    var mask: MLXArray? = nil
    if seqLen > slidingWindow {
      let idx = MLXArray(0..<seqLen).asType(.int32)
      let dist = abs(idx.expandedDimensions(axis: 1) - idx.expandedDimensions(axis: 0))
      mask = which(dist .<= Int32(slidingWindow), MLXArray(Float(0.0)).asType(dtype), MLXArray(Float(-1e9)).asType(dtype))
    }

    for layerIdx in 0..<numLayers {
      let layer = "layers.\(layerIdx)."
      let hNorm = try norm(hidden, layer + "pre_self_attn_layernorm")
      var q = try linear(hNorm, layer + "self_attn.q_proj").reshaped([1, seqLen, -1, headDim]).transposed(0, 2, 1, 3)
      var k = try linear(hNorm, layer + "self_attn.k_proj").reshaped([1, seqLen, -1, headDim]).transposed(0, 2, 1, 3)
      let v = try linear(hNorm, layer + "self_attn.v_proj").reshaped([1, seqLen, -1, headDim]).transposed(0, 2, 1, 3)
      q = MLXFast.RoPE(q, dimensions: headDim, traditional: false, base: ropeTheta, scale: 1.0, offset: 0)
      k = MLXFast.RoPE(k, dimensions: headDim, traditional: false, base: ropeTheta, scale: 1.0, offset: 0)

      let layerMask: MLXArray? = (mask != nil && (layerIdx % 2 == 0)) ? mask : nil
      var attn = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: queryScale, mask: layerMask)
      attn = attn.transposed(0, 2, 1, 3).reshaped([1, seqLen, -1])
      attn = try linear(attn, layer + "self_attn.o_proj")
      hidden = hidden + (try norm(attn, layer + "post_self_attn_layernorm"))

      let hFF = try norm(hidden, layer + "pre_feedforward_layernorm")
      let gate = geluApprox(try linear(hFF, layer + "mlp.gate_proj"))
      let up = try linear(hFF, layer + "mlp.up_proj")
      let ff = try linear(gate * up, layer + "mlp.down_proj")
      hidden = hidden + (try norm(ff, layer + "post_feedforward_layernorm"))
      eval(hidden)
    }

    hidden = try norm(hidden, "norm")
    eval(hidden)
    return hidden
  }
}
