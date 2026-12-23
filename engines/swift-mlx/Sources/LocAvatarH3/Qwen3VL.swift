import Foundation
import Hub
import LocAvatarCore
import MLX
import MLXFast
import MLXNN
import Tokenizers

public struct VisionResultMLX {
  public let embeddings: MLXArray      // [N_vis, 5120] fp32
  public let deepstack: [MLXArray]     // 3 x [N_vis, 5120] fp32
  public let gridH: Int
  public let gridW: Int
}

public struct VisualSpanMLX {
  public let start: Int
  public let embeddings: MLXArray
  public let deepstack: [MLXArray]
}

/// Pure-Swift MLX Qwen3-VL-32B (Vision + 50-layer Text + DeepStack) encoder for H3 / SenseNova-Realita.
public final class Qwen3VLEncoderMLX {
  public let numLayers: Int
  public let hiddenSize: Int
  public let numHeads: Int
  public let numKVHeads: Int
  public let headDim: Int
  public let ropeTheta: Double
  public let rmsEps: Float
  public let bits: Int
  public let groupSize: Int

  public let tokenizer: Tokenizer
  public let visionStartID: Int
  public let visionEndID: Int
  public let imagePadID: Int
  public let videoPadID: Int

  private let sf: SafetensorsFile

  public init(weightsURL: URL, tokenizerURL: URL? = nil) throws {
    self.sf = try SafetensorsFile(url: weightsURL)
    let meta = sf.metadata

    var tc: [String: Any] = [:]
    var qc: [String: Any] = [:]
    if let cfgStr = meta["locraft_text_encoder"],
       let cfgRaw = try? JSONSerialization.jsonObject(with: Data(cfgStr.utf8)) as? [String: Any] {
      tc = cfgRaw["text_config"] as? [String: Any] ?? [:]
      qc = cfgRaw["quantization"] as? [String: Any] ?? [:]
    }
    self.numLayers = (tc["num_hidden_layers"] as? Int) ?? 50
    self.hiddenSize = (tc["hidden_size"] as? Int) ?? 5120
    self.numHeads = (tc["num_attention_heads"] as? Int) ?? 64
    self.numKVHeads = (tc["num_key_value_heads"] as? Int) ?? 8
    self.headDim = (tc["head_dim"] as? Int) ?? 128
    self.ropeTheta = (tc["rope_theta"] as? NSNumber)?.doubleValue ?? 5000000.0
    self.rmsEps = Float((tc["rms_norm_eps"] as? NSNumber)?.doubleValue ?? 1e-6)
    self.bits = (qc["bits"] as? Int) ?? 4
    self.groupSize = (qc["group_size"] as? Int) ?? 64

    let hub = HubApi()
    let tokCfgJSON = #"{"tokenizer_class": "Qwen2Tokenizer"}"#
    let tokCfg = try JSONDecoder().decode(Config.self, from: Data(tokCfgJSON.utf8))
    let tokData: Config
    if let tURL = tokenizerURL, FileManager.default.fileExists(atPath: tURL.path) {
      tokData = try hub.configuration(fileURL: tURL)
    } else if let embedded = meta["tokenizer"] {
      tokData = try JSONDecoder().decode(Config.self, from: Data(embedded.utf8))
    } else {
      throw LocAvatarError.message("Qwen3-VL tokenizer not found in metadata or \(tokenizerURL?.path ?? "nil")")
    }
    self.tokenizer = try AutoTokenizer.from(tokenizerConfig: tokCfg, tokenizerData: tokData)
    self.visionStartID = tokenizer.convertTokenToId("<|vision_start|>") ?? 151652
    self.visionEndID = tokenizer.convertTokenToId("<|vision_end|>") ?? 151653
    self.imagePadID = tokenizer.convertTokenToId("<|image_pad|>") ?? 151655
    self.videoPadID = tokenizer.convertTokenToId("<|video_pad|>") ?? 151656
  }

  private func linearBF16(_ x: MLXArray, prefix: String) throws -> MLXArray {
    if sf.contains("\(prefix).scales") {
      let w = try sf.getMLX("\(prefix).weight")
      let s = try sf.getMLX("\(prefix).scales")
      let b = try sf.getMLX("\(prefix).biases")
      var y = quantizedMM(x.asType(s.dtype), w, scales: s, biases: b, transpose: true, groupSize: groupSize, bits: bits)
      if sf.contains("\(prefix).bias") {
        y = y + (try sf.getMLX("\(prefix).bias", dtype: y.dtype))
      }
      return y.asType(x.dtype)
    }
    var w = try sf.getMLX("\(prefix).weight", dtype: x.dtype)
    if w.ndim > 2 { w = w.reshaped([w.dim(0), -1]) }
    var y = matmul(x, w.T)
    if sf.contains("\(prefix).bias") {
      y = y + (try sf.getMLX("\(prefix).bias", dtype: x.dtype))
    }
    return y
  }

  private func layerNorm(_ x: MLXArray, prefix: String, eps: Float = 1e-6) throws -> MLXArray {
    let w = try sf.getMLX("\(prefix).weight", dtype: .float32)
    let b = try sf.getMLX("\(prefix).bias", dtype: .float32)
    return MLXFast.layerNorm(x.asType(.float32), weight: w, bias: b, eps: eps).asType(x.dtype)
  }

  private func rmsNorm(_ x: MLXArray, prefix: String) throws -> MLXArray {
    let w = try sf.getMLX("\(prefix).weight", dtype: .float32)
    return MLXFast.rmsNorm(x.asType(.float32), weight: w, eps: rmsEps).asType(x.dtype)
  }

  private func mergeVision(_ x: MLXArray, prefix: String, deepstack: Bool) throws -> MLXArray {
    let merged: MLXArray
    if deepstack {
      merged = try layerNorm(x.reshaped([x.dim(0) / 4, 4608]), prefix: "\(prefix).norm")
    } else {
      merged = (try layerNorm(x, prefix: "\(prefix).norm")).reshaped([x.dim(0) / 4, 4608])
    }
    let h = MLXNN.gelu(try linearBF16(merged, prefix: "\(prefix).linear_fc1"))
    return (try linearBF16(h, prefix: "\(prefix).linear_fc2")).asType(.float32)
  }

  /// Encode `[H, W, 3]` float32 in `[0, 1]`, H/W divisible by 32.
  public func encodeVision(_ rgbUnit: MLXArray) throws -> VisionResultMLX {
    let h = rgbUnit.dim(0), w = rgbUnit.dim(1)
    guard h % 32 == 0, w % 32 == 0 else {
      throw LocAvatarError.message("Qwen3-VL vision requires H,W divisible by 32, got \(h)x\(w)")
    }
    let gh = h / 16, gw = w / 16
    let n = gh * gw

    let src = stacked([rgbUnit.asType(.float32), rgbUnit.asType(.float32)], axis: 0) // [2, H, W, 3]
    let img = (src * Float(2.0) - Float(1.0)).transposed(3, 0, 1, 2) // [3, 2, H, W]
    let patches = img.reshaped([3, 2, gh / 2, 2, 16, gw / 2, 2, 16])
      .transposed(2, 5, 3, 6, 0, 1, 4, 7)
      .reshaped([n, 1536])

    var ys = [Float](repeating: 0, count: n)
    var xs = [Float](repeating: 0, count: n)
    var idx = 0
    for by in 0..<(gh / 2) {
      for bx in 0..<(gw / 2) {
        for dy in 0..<2 {
          for dx in 0..<2 {
            ys[idx] = Float(by * 2 + dy)
            xs[idx] = Float(bx * 2 + dx)
            idx += 1
          }
        }
      }
    }

    let peTable = try sf.getMLX("visual.pos_embed.weight", dtype: .float32) // [2304, 1152]
    let ysArr = MLXArray(ys)
    let xsArr = MLXArray(xs)
    let fy = ysArr * Float(47.0 / Double(max(gh - 1, 1)))
    let fx = xsArr * Float(47.0 / Double(max(gw - 1, 1)))
    let y0 = floor(fy).asType(.int32)
    let x0 = floor(fx).asType(.int32)
    let y1 = minimum(y0 + Int32(1), Int32(47))
    let x1 = minimum(x0 + Int32(1), Int32(47))
    let ay = (fy - y0.asType(.float32)).expandedDimensions(axis: 1)
    let ax = (fx - x0.asType(.float32)).expandedDimensions(axis: 1)
    let pe = (Float(1.0) - ay) * (Float(1.0) - ax) * take(peTable, y0 * Int32(48) + x0, axis: 0)
      + (Float(1.0) - ay) * ax * take(peTable, y0 * Int32(48) + x1, axis: 0)
      + ay * (Float(1.0) - ax) * take(peTable, y1 * Int32(48) + x0, axis: 0)
      + ay * ax * take(peTable, y1 * Int32(48) + x1, axis: 0)

    let invF = MLXArray((0..<18).map { Float(pow(10000.0, -Double($0) / 18.0)) }).reshaped([1, 18])
    let angY = ysArr.expandedDimensions(axis: 1) * invF
    let angX = xsArr.expandedDimensions(axis: 1) * invF
    let ang = concatenated([angY, angX], axis: -1) // [N, 36]
    let cosV = cos(ang).reshaped([1, 1, n, 36])
    let sinV = sin(ang).reshaped([1, 1, n, 36])

    var hidden = (try linearBF16(patches.asType(.bfloat16), prefix: "visual.patch_embed.proj")) + pe.asType(.bfloat16)
    eval(hidden)

    var deepstack: [MLXArray] = []
    let scale = Float(1.0 / sqrt(72.0))
    for i in 0..<27 {
      let p = "visual.blocks.\(i)"
      let h1 = try layerNorm(hidden, prefix: "\(p).norm1")
      let qkv = try linearBF16(h1, prefix: "\(p).attn.qkv")
      let q = qkv[0..., 0..<1152].reshaped([1, n, 16, 72]).transposed(0, 2, 1, 3).asType(.float32)
      let k = qkv[0..., 1152..<2304].reshaped([1, n, 16, 72]).transposed(0, 2, 1, 3).asType(.float32)
      let v = qkv[0..., 2304..<3456].reshaped([1, n, 16, 72]).transposed(0, 2, 1, 3)

      let qRot = concatenated([
        q[0..., 0..., 0..., 0..<36] * cosV - q[0..., 0..., 0..., 36..<72] * sinV,
        q[0..., 0..., 0..., 36..<72] * cosV + q[0..., 0..., 0..., 0..<36] * sinV,
      ], axis: -1).asType(.bfloat16)
      let kRot = concatenated([
        k[0..., 0..., 0..., 0..<36] * cosV - k[0..., 0..., 0..., 36..<72] * sinV,
        k[0..., 0..., 0..., 36..<72] * cosV + k[0..., 0..., 0..., 0..<36] * sinV,
      ], axis: -1).asType(.bfloat16)
      var attn = MLXFast.scaledDotProductAttention(queries: qRot, keys: kRot, values: v, scale: scale, mask: nil)
      attn = attn.transposed(0, 2, 1, 3).reshaped([n, 1152])
      hidden = hidden + (try linearBF16(attn, prefix: "\(p).attn.proj"))

      let h2 = try layerNorm(hidden, prefix: "\(p).norm2")
      let ff = geluApprox(try linearBF16(h2, prefix: "\(p).mlp.linear_fc1"))
      hidden = hidden + (try linearBF16(ff, prefix: "\(p).mlp.linear_fc2"))
      if i == 8 || i == 16 || i == 24 {
        let ds = try mergeVision(hidden, prefix: "visual.deepstack_merger_list.\(deepstack.count)", deepstack: true)
        eval(ds)
        deepstack.append(ds)
      }
      eval(hidden)
    }

    let emb = try mergeVision(hidden, prefix: "visual.merger", deepstack: false)
    eval(emb)
    return VisionResultMLX(embeddings: emb, deepstack: deepstack, gridH: gh, gridW: gw)
  }

  /// Run 50-layer Qwen3-VL language stack -> float32 `[N, 5120]`.
  public func encodeText(
    tokenIDs: [Int],
    visualSpans: [VisualSpanMLX] = [],
    positions3D: [[Float]]? = nil
  ) throws -> MLXArray {
    let n = tokenIDs.count
    var hidden = try sf.getRowsMLX("model.embed_tokens.weight", rowIndices: tokenIDs, dtype: .bfloat16)

    if !visualSpans.isEmpty {
      var parts: [MLXArray] = []
      var cursor = 0
      for sp in visualSpans.sorted(by: { $0.start < $1.start }) {
        if sp.start > cursor { parts.append(hidden[cursor..<sp.start]) }
        parts.append(sp.embeddings.asType(.bfloat16))
        cursor = sp.start + sp.embeddings.dim(0)
      }
      if cursor < n { parts.append(hidden[cursor..<n]) }
      hidden = concatenated(parts, axis: 0)
    }
    eval(hidden)

    // Interleaved 3D MRoPE cos/sin [1, 1, N, 64]
    var axes = [Int](repeating: 0, count: 64)
    var invF = [Float](repeating: 0, count: 64)
    for f in 0..<64 {
      if f < 60 && f % 3 == 1 { axes[f] = 1 }
      else if f < 60 && f % 3 == 2 { axes[f] = 2 }
      else { axes[f] = 0 }
      invF[f] = Float(pow(ropeTheta, -Double(f) / 64.0))
    }
    var angles = [Float](repeating: 0, count: n * 64)
    for row in 0..<n {
      let p0: Float, p1: Float, p2: Float
      if let pos = positions3D {
        p0 = pos[row][0]; p1 = pos[row][1]; p2 = pos[row][2]
      } else {
        let r = Float(row); p0 = r; p1 = r; p2 = r
      }
      let pArr = [p0, p1, p2]
      for f in 0..<64 {
        angles[row * 64 + f] = pArr[axes[f]] * invF[f]
      }
    }
    let angArr = MLXArray(angles, [1, 1, n, 64])
    let cosQ = cos(angArr)
    let sinQ = sin(angArr)

    let scale = Float(1.0 / sqrt(Double(headDim)))
    for i in 0..<numLayers {
      let p = "model.layers.\(i)"
      let hNorm = try rmsNorm(hidden, prefix: "\(p).input_layernorm")
      var q = try linearBF16(hNorm, prefix: "\(p).self_attn.q_proj").reshaped([1, n, numHeads, headDim])
      var k = try linearBF16(hNorm, prefix: "\(p).self_attn.k_proj").reshaped([1, n, numKVHeads, headDim])
      let v = try linearBF16(hNorm, prefix: "\(p).self_attn.v_proj").reshaped([1, n, numKVHeads, headDim]).transposed(0, 2, 1, 3)

      q = try rmsNorm(q, prefix: "\(p).self_attn.q_norm").transposed(0, 2, 1, 3).asType(.float32)
      k = try rmsNorm(k, prefix: "\(p).self_attn.k_norm").transposed(0, 2, 1, 3).asType(.float32)

      let qRot = concatenated([
        q[0..., 0..., 0..., 0..<64] * cosQ - q[0..., 0..., 0..., 64..<128] * sinQ,
        q[0..., 0..., 0..., 64..<128] * cosQ + q[0..., 0..., 0..., 0..<64] * sinQ,
      ], axis: -1).asType(.bfloat16)
      let kRot = concatenated([
        k[0..., 0..., 0..., 0..<64] * cosQ - k[0..., 0..., 0..., 64..<128] * sinQ,
        k[0..., 0..., 0..., 64..<128] * cosQ + k[0..., 0..., 0..., 0..<64] * sinQ,
      ], axis: -1).asType(.bfloat16)

      var attn = MLXFast.scaledDotProductAttention(queries: qRot, keys: kRot, values: v, scale: scale, mask: .causal)
      attn = attn.transposed(0, 2, 1, 3).reshaped([n, numHeads * headDim])
      hidden = hidden + (try linearBF16(attn, prefix: "\(p).self_attn.o_proj"))

      let hFF = try rmsNorm(hidden, prefix: "\(p).post_attention_layernorm")
      let gate = siluExact((try linearBF16(hFF, prefix: "\(p).mlp.gate_proj")).asType(.float32)).asType(.bfloat16)
      let up = try linearBF16(hFF, prefix: "\(p).mlp.up_proj")
      hidden = hidden + (try linearBF16(gate * up, prefix: "\(p).mlp.down_proj"))

      if !visualSpans.isEmpty && i < 3 {
        var parts: [MLXArray] = []
        var cursor = 0
        for sp in visualSpans.sorted(by: { $0.start < $1.start }) {
          if i < sp.deepstack.count {
            if sp.start > cursor { parts.append(hidden[cursor..<sp.start]) }
            let spanLen = sp.deepstack[i].dim(0)
            parts.append(hidden[sp.start..<(sp.start + spanLen)] + sp.deepstack[i].asType(.bfloat16))
            cursor = sp.start + spanLen
          }
        }
        if cursor < n { parts.append(hidden[cursor..<n]) }
        if !parts.isEmpty { hidden = concatenated(parts, axis: 0) }
      }

      eval(hidden)
      if (i + 1) % 10 == 0 { Memory.clearCache() }
    }

    let out = hidden.asType(.float32)
    eval(out)
    return out
  }

  public func buildRefPromptInputs(
    promptText: String,
    refImageUnit: MLXArray,
    hasRefAudio: Bool = false
  ) throws -> ([Int], [Int], [VisualSpanMLX], [[Float]]) {
    let vis = try encodeVision(refImageUnit)
    let mh = vis.gridH / 2, mw = vis.gridW / 2
    let rows = mh * mw

    var ids: [Int] = []
    var tags: [Int] = []
    func addText(_ s: String) {
      let tIDs = tokenizer.encode(text: s, addSpecialTokens: false)
      ids.append(contentsOf: tIDs)
      tags.append(contentsOf: Array(repeating: 1, count: tIDs.count))
    }

    addText("<Picture 1>: ")
    ids.append(visionStartID); tags.append(0)
    let visStart = ids.count
    ids.append(contentsOf: Array(repeating: imagePadID, count: rows))
    tags.append(contentsOf: Array(repeating: 0, count: rows))
    ids.append(visionEndID); tags.append(0)
    if hasRefAudio { addText("<Audio 1>: ") }
    addText(promptText.trimmingCharacters(in: .whitespacesAndNewlines))

    var positions: [[Float]] = []
    positions.reserveCapacity(ids.count)
    var cursor = 0
    var i = 0
    while i < ids.count {
      if i == visStart {
        for j in 0..<rows {
          positions.append([Float(cursor), Float(cursor + j / mw), Float(cursor + j % mw)])
        }
        cursor += max(mh, mw)
        i += rows
      } else {
        positions.append([Float(cursor), Float(cursor), Float(cursor)])
        cursor += 1
        i += 1
      }
    }
    let span = VisualSpanMLX(start: visStart, embeddings: vis.embeddings, deepstack: vis.deepstack)
    return (ids, tags, [span], positions)
  }
}
