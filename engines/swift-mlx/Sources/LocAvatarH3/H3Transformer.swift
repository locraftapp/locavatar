import Foundation
import LocAvatarCore
import MLX
import MLXFast
import MLXNN

public struct H3KVEntry {
  public let key: MLXArray
  public let value: MLXArray
  public let roped: Bool
  public let kvBits: Int
  public let kScales: MLXArray?
  public let kBiases: MLXArray?
  public let vScales: MLXArray?
  public let vBiases: MLXArray?
}

private func packKVEntry(kBF16: MLXArray, vBF16: MLXArray, roped: Bool, kvBits: Int) -> H3KVEntry {
  if kvBits == 4 || kvBits == 8 {
    let (kw, ks, kb) = quantized(kBF16, groupSize: 64, bits: kvBits)
    let (vw, vs, vb) = quantized(vBF16, groupSize: 64, bits: kvBits)
    return H3KVEntry(key: kw, value: vw, roped: roped, kvBits: kvBits, kScales: ks, kBiases: kb, vScales: vs, vBiases: vb)
  }
  return H3KVEntry(key: kBF16, value: vBF16, roped: roped, kvBits: 16, kScales: nil, kBiases: nil, vScales: nil, vBiases: nil)
}

private func unpackKVEntry(_ ent: H3KVEntry) -> (MLXArray, MLXArray) {
  if ent.kvBits == 4 || ent.kvBits == 8, let ks = ent.kScales, let vs = ent.vScales {
    let k = dequantized(ent.key, scales: ks, biases: ent.kBiases, groupSize: 64, bits: ent.kvBits).asType(.bfloat16)
    let v = dequantized(ent.value, scales: vs, biases: ent.vBiases, groupSize: 64, bits: ent.kvBits).asType(.bfloat16)
    return (k, v)
  }
  return (ent.key, ent.value)
}

private func evalArraysForKV(_ ent: H3KVEntry) -> [MLXArray] {
  var out = [ent.key, ent.value]
  if let ks = ent.kScales { out.append(ks) }
  if let kb = ent.kBiases { out.append(kb) }
  if let vs = ent.vScales { out.append(vs) }
  if let vb = ent.vBiases { out.append(vb) }
  return out
}

public final class H3KVCacheMLX {
  public let kvBits: Int
  public var blocks: [[String: H3KVEntry]]

  public init(numBlocks: Int = 50, kvBits: Int = 8) {
    self.kvBits = kvBits
    self.blocks = Array(repeating: [:], count: numBlocks)
  }

  public func clear() {
    for i in 0..<blocks.count { blocks[i].removeAll() }
  }

  public func eraseEntry(_ key: String) {
    for i in 0..<blocks.count { blocks[i].removeValue(forKey: key) }
  }

  public func hasEntry(_ key: String) -> Bool {
    blocks[0][key] != nil
  }

  public func keepAudioSlice(srcKey: String, dstKey: String, videoRows: Int, audioRows: Int) {
    var toEval: [MLXArray] = []
    let zero = MLXArray(Float(0.0)).asType(.bfloat16)
    for i in 0..<blocks.count {
      if let ent = blocks[i].removeValue(forKey: srcKey) {
        let (kFull, vFull) = unpackKVEntry(ent)
        let kA = kFull[0..., videoRows..<(videoRows + audioRows), 0...] + zero
        let vA = vFull[0..., videoRows..<(videoRows + audioRows), 0...] + zero
        let newEnt = packKVEntry(kBF16: kA, vBF16: vA, roped: ent.roped, kvBits: kvBits)
        blocks[i][dstKey] = newEnt
        toEval.append(contentsOf: evalArraysForKV(newEnt))
      }
    }
    if !toEval.isEmpty { eval(toEval) }
  }

  public func mergeEntries(srcKeys: [String], dstKey: String, eraseSources: Bool = true) {
    var toEval: [MLXArray] = []
    for i in 0..<blocks.count {
      var kParts: [MLXArray] = []
      var vParts: [MLXArray] = []
      for sk in srcKeys {
        let ent = eraseSources ? blocks[i].removeValue(forKey: sk) : blocks[i][sk]
        if let e = ent {
          let (ek, ev) = unpackKVEntry(e)
          kParts.append(ek)
          vParts.append(ev)
        }
      }
      if !kParts.isEmpty {
        let kCat = kParts.count > 1 ? concatenated(kParts, axis: 1) : kParts[0]
        let vCat = vParts.count > 1 ? concatenated(vParts, axis: 1) : vParts[0]
        let newEnt = packKVEntry(kBF16: kCat, vBF16: vCat, roped: true, kvBits: kvBits)
        blocks[i][dstKey] = newEnt
        toEval.append(contentsOf: evalArraysForKV(newEnt))
      }
    }
    if !toEval.isEmpty { eval(toEval) }
  }
}

@inline(__always)
private func applyH3RoPE3D(_ xHND: MLXArray, posN3: MLXArray, inv16: MLXArray) -> MLXArray {
  let ang = (posN3.expandedDimensions(axis: 2) * inv16.reshaped([1, 1, 16])).reshaped([posN3.dim(0), 48])
  let c = cos(ang).expandedDimensions(axis: 0) // [1, N, 48]
  let s = sin(ang).expandedDimensions(axis: 0)
  let xf = xHND.asType(.float32)
  let x0 = xf[0..., 0..., 0..<48]
  let x1 = xf[0..., 0..., 48..<96]
  let r0 = x0 * c - x1 * s
  let r1 = x1 * c + x0 * s
  return concatenated([r0.asType(xHND.dtype), r1.asType(xHND.dtype), xHND[0..., 0..., 96..<128]], axis: -1)
}

@inline(__always)
private func h3AdaLNNorm(_ x: MLXArray, normW: MLXArray, shift: MLXArray, scale: MLXArray) -> MLXArray {
  let h = MLXFast.rmsNorm(x, weight: normW, eps: 1e-6).asType(.float32)
  return (h * (Float(1.0) + scale) + shift).asType(x.dtype)
}

@inline(__always)
private func h3GatedRes(_ x: MLXArray, branch: MLXArray, gate: MLXArray) -> MLXArray {
  (x.asType(.float32) + branch.asType(.float32) * gate).asType(x.dtype)
}

@inline(__always)
private func h3SwigluAct(_ ff: MLXArray) -> MLXArray {
  let gate = ff[0..., 0..<14336].asType(.float32)
  let up = ff[0..., 14336..<28672].asType(.float32)
  return (siluExact(gate) * up).asType(ff.dtype)
}

private func loadH3LinearFromDict(
  _ weights: [String: MLXArray],
  prefix: String,
  bits: Int,
  groupSize: Int
) throws -> MLXLinearLayer {
  guard let w = weights["\(prefix).weight"] else {
    throw LocAvatarError.message("Missing H3 linear weight '\(prefix).weight'")
  }
  let bias = weights["\(prefix).bias"]?.asType(.bfloat16)
  if let sc = weights["\(prefix).scales"], let bi = weights["\(prefix).biases"] {
    let kGroups = sc.dim(1)
    let inU32 = w.dim(1)
    var detBits = bits
    if (inU32 * 8) % kGroups == 0 && [32, 64, 128].contains((inU32 * 8) / kGroups) && bits == 4 {
      detBits = 4
    } else if (inU32 * 4) % kGroups == 0 && [32, 64, 128].contains((inU32 * 4) / kGroups) {
      detBits = 8
    } else if (inU32 * 8) % kGroups == 0 && [32, 64, 128].contains((inU32 * 8) / kGroups) {
      detBits = 4
    }
    let gs = (inU32 * (32 / detBits)) / kGroups
    return MLXLinearLayer(weight: w, bias: bias, scales: sc.asType(.bfloat16), biases: bi.asType(.bfloat16), bits: detBits, groupSize: gs)
  }
  return MLXLinearLayer(weight: w.asType(.bfloat16), bias: bias)
}

private func loadH3LinearFromSF(
  _ sf: SafetensorsFile,
  prefix: String,
  bits: Int,
  groupSize: Int
) throws -> MLXLinearLayer {
  let bias: MLXArray? = sf.contains("\(prefix).bias") ? try sf.getMLX("\(prefix).bias", dtype: .bfloat16) : nil
  if sf.contains("\(prefix).scales") {
    let w = try sf.getMLX("\(prefix).weight")
    let sc = try sf.getMLX("\(prefix).scales", dtype: .bfloat16)
    let bi = try sf.getMLX("\(prefix).biases", dtype: .bfloat16)
    let kGroups = sc.dim(1)
    let inU32 = w.dim(1)
    var detBits = bits
    if (inU32 * 8) % kGroups == 0 && [32, 64, 128].contains((inU32 * 8) / kGroups) && bits == 4 {
      detBits = 4
    } else if (inU32 * 4) % kGroups == 0 && [32, 64, 128].contains((inU32 * 4) / kGroups) {
      detBits = 8
    } else if (inU32 * 8) % kGroups == 0 && [32, 64, 128].contains((inU32 * 8) / kGroups) {
      detBits = 4
    }
    let gs = (inU32 * (32 / detBits)) / kGroups
    return MLXLinearLayer(weight: w, bias: bias, scales: sc, biases: bi, bits: detBits, groupSize: gs)
  }
  let w = try sf.getMLX("\(prefix).weight", dtype: .bfloat16)
  return MLXLinearLayer(weight: w, bias: bias)
}

private final class H3BlockMLX {
  let norm1: MLXArray
  let norm2: MLXArray
  let qNorm: MLXArray
  let kNorm: MLXArray
  let qkv: MLXLinearLayer
  let outProj: MLXLinearLayer
  let fc1: MLXLinearLayer
  let fc2: MLXLinearLayer
  let adalnW: MLXArray
  let adalnB: MLXArray

  init(weights: [String: MLXArray], idx: Int, bits: Int, groupSize: Int) throws {
    let p = "blocks.\(idx)"
    self.norm1 = weights["\(p).norm1.weight"]!.asType(.bfloat16)
    self.norm2 = weights["\(p).norm2.weight"]!.asType(.bfloat16)
    self.qNorm = weights["\(p).attn.q_norm.weight"]!.asType(.bfloat16)
    self.kNorm = weights["\(p).attn.k_norm.weight"]!.asType(.bfloat16)
    self.qkv = try loadH3LinearFromDict(weights, prefix: "\(p).attn.qkv_proj", bits: bits, groupSize: groupSize)
    self.outProj = try loadH3LinearFromDict(weights, prefix: "\(p).attn.out_proj", bits: bits, groupSize: groupSize)
    self.fc1 = try loadH3LinearFromDict(weights, prefix: "\(p).mlp.fc1", bits: bits, groupSize: groupSize)
    self.fc2 = try loadH3LinearFromDict(weights, prefix: "\(p).mlp.fc2", bits: bits, groupSize: groupSize)
    self.adalnW = weights["\(p).adaln_proj.linear.weight"]!.asType(.float32)
    self.adalnB = weights["\(p).adaln_proj.linear.bias"]!.asType(.float32)
  }

  func computeMods(_ tFeat: MLXArray) -> MLXArray {
    let raw = matmul(tFeat, adalnW.T) + adalnB
    return raw.reshaped([tFeat.dim(0) * 3, 6, 5376])
  }
}

/// Pure-Swift MLX SenseNova-Realita-V1.0 (H3) 50-block Causal KV-Cache Streaming DiT.
public final class H3TransformerMLX {
  public let weightsURL: URL
  public let numBlocks = 50
  public let hidden = 5376
  public let numHeads = 56
  public let headDim = 128
  public let bits: Int
  public let groupSize: Int

  private let adalnTTable: [Float] // [1025 * 8]
  private let ropeInv: MLXArray
  private let videoPatchW: MLXArray, videoPatchB: MLXArray
  private let audioPatchW: MLXArray, audioPatchB: MLXArray
  private let finalNorm: MLXArray
  private let finalAdalnW: MLXArray, finalAdalnB: MLXArray
  private let videoOutW: MLXArray, videoOutB: MLXArray
  private let audioOutW: MLXArray, audioOutB: MLXArray
  private let blocks: [H3BlockMLX]
  private var adalnCache: [String: ([MLXArray], MLXArray)] = [:]

  public init(weightsURL: URL) throws {
    self.weightsURL = weightsURL
    var (weights, meta) = try CheckpointStore.loadAllFast(url: weightsURL)
    var qBits = 4, qGroup = 64
    if let qStr = meta["quantization"],
       let qObj = try? JSONSerialization.jsonObject(with: Data(qStr.utf8)) as? [String: Any] {
      qBits = (qObj["bits"] as? Int) ?? 4
      qGroup = (qObj["group_size"] as? Int) ?? 64
    }
    self.bits = qBits
    self.groupSize = qGroup

    // Drop 1.6 GB BF16 token_refiner & condition_proj before eval so they stay unmaterialized
    for k in Array(weights.keys) {
      if k.hasPrefix("token_refiner.") || k.hasPrefix("condition_proj.") {
        weights.removeValue(forKey: k)
      }
    }

    let tTable = weights["adaln_t_table"]!.asType(.float32)
    eval(tTable)
    self.adalnTTable = tTable.asArray(Float.self)
    self.ropeInv = weights["rope.inv_freq"]!.asType(.float32)
    self.videoPatchW = weights["video_patch_proj.weight"]!.asType(.float32)
    self.videoPatchB = weights["video_patch_proj.bias"]!.asType(.float32)
    self.audioPatchW = weights["audio_patch_proj.weight"]!.asType(.float32)
    self.audioPatchB = weights["audio_patch_proj.bias"]!.asType(.float32)
    self.finalNorm = weights["final_layer.norm.weight"]!.asType(.float32)
    self.finalAdalnW = weights["final_layer.adaln_proj.linear.weight"]!.asType(.float32)
    self.finalAdalnB = weights["final_layer.adaln_proj.linear.bias"]!.asType(.float32)
    self.videoOutW = weights["final_layer.video_out.weight"]!.asType(.float32)
    self.videoOutB = weights["final_layer.video_out.bias"]!.asType(.float32)
    self.audioOutW = weights["final_layer.audio_out.weight"]!.asType(.float32)
    self.audioOutB = weights["final_layer.audio_out.bias"]!.asType(.float32)

    var blks: [H3BlockMLX] = []
    blks.reserveCapacity(numBlocks)
    for i in 0..<numBlocks {
      blks.append(try H3BlockMLX(weights: weights, idx: i, bits: qBits, groupSize: qGroup))
    }
    self.blocks = blks
    weights.removeAll()

    var toEval: [MLXArray] = [
      ropeInv, videoPatchW, videoPatchB, audioPatchW, audioPatchB,
      finalNorm, finalAdalnW, finalAdalnB, videoOutW, videoOutB, audioOutW, audioOutB,
    ]
    for blk in blks {
      toEval.append(contentsOf: [blk.norm1, blk.norm2, blk.qNorm, blk.kNorm, blk.adalnW, blk.adalnB])
      for lin in [blk.qkv, blk.outProj, blk.fc1, blk.fc2] {
        toEval.append(lin.weight)
        if let s = lin.scales { toEval.append(s) }
        if let b = lin.biases { toEval.append(b) }
        if let b = lin.bias { toEval.append(b) }
      }
    }
    eval(toEval)
  }

  private func timeFeatures(_ timesteps: [Double]) -> MLXArray {
    var out = [Float](repeating: 0, count: timesteps.count * 8)
    for (i, t) in timesteps.enumerated() {
      let p = min(max(t, 0.0), 1.0) * 1024.0
      let lo = min(Int(p), 1023)
      let frac = Float(p - Double(lo))
      let b0 = lo * 8
      let b1 = (lo + 1) * 8
      for j in 0..<8 {
        out[i * 8 + j] = adalnTTable[b0 + j] + (adalnTTable[b1 + j] - adalnTTable[b0 + j]) * frac
      }
    }
    return MLXArray(out, [timesteps.count, 8])
  }

  private func getAdaLN(_ timesteps: [Double]) -> ([MLXArray], MLXArray) {
    let key = timesteps.map { String(format: "%.6f", $0) }.joined(separator: ",")
    if let hit = adalnCache[key] { return hit }
    let tf = timeFeatures(timesteps)
    let blockMods = blocks.map { $0.computeMods(tf) }
    let finalMods = (matmul(tf, finalAdalnW.T) + finalAdalnB).reshaped([timesteps.count, 2, 5376])
    eval(blockMods + [finalMods])
    adalnCache[key] = (blockMods, finalMods)
    return (blockMods, finalMods)
  }

  /// Load 2-block `token_refiner` on-demand, refine `[N, 5120]` tensors -> `[N, 5376]` bf16, and release 1.6 GB immediately.
  public func refineTextBatch(_ embeddingsList: [MLXArray]) throws -> [MLXArray] {
    if embeddingsList.isEmpty { return [] }
    struct RefinerBlock {
      let norm1: MLXArray, norm2: MLXArray, qNorm: MLXArray, kNorm: MLXArray
      let qkv: MLXLinearLayer, out: MLXLinearLayer, fc1: MLXLinearLayer, fc2: MLXLinearLayer
    }
    var outs: [MLXArray] = []
    do {
      let sf = try SafetensorsFile(url: weightsURL)
      let condProjW = try sf.getMLX("condition_proj.weight", dtype: .bfloat16)
      let condProjB: MLXArray? = sf.contains("condition_proj.bias") ? try sf.getMLX("condition_proj.bias", dtype: .bfloat16) : nil
      var rBlocks: [RefinerBlock] = []
      for r in 0..<2 {
        let rp = "token_refiner.blocks.\(r)"
        rBlocks.append(RefinerBlock(
          norm1: try sf.getMLX("\(rp).norm1.weight", dtype: .float32),
          norm2: try sf.getMLX("\(rp).norm2.weight", dtype: .float32),
          qNorm: try sf.getMLX("\(rp).attn.q_norm.weight", dtype: .float32),
          kNorm: try sf.getMLX("\(rp).attn.k_norm.weight", dtype: .float32),
          qkv: try loadH3LinearFromSF(sf, prefix: "\(rp).attn.qkv_proj", bits: bits, groupSize: groupSize),
          out: try loadH3LinearFromSF(sf, prefix: "\(rp).attn.out_proj", bits: bits, groupSize: groupSize),
          fc1: try loadH3LinearFromSF(sf, prefix: "\(rp).mlp.fc1", bits: bits, groupSize: groupSize),
          fc2: try loadH3LinearFromSF(sf, prefix: "\(rp).mlp.fc2", bits: bits, groupSize: groupSize)
        ))
      }
      let refinerFinalNorm = try sf.getMLX("token_refiner.final_norm.weight", dtype: .float32)
      let scale = Float(1.0 / sqrt(Double(headDim)))

      for emb in embeddingsList {
        var h = matmul(emb.asType(.bfloat16), condProjW.T)
        if let cb = condProjB { h = h + cb }
        let n = h.dim(0)
        for rb in rBlocks {
          let h1 = MLXFast.rmsNorm(h.asType(.float32), weight: rb.norm1, eps: 1e-6).asType(.bfloat16)
          let qkv = rb.qkv(h1)
          let q = MLXFast.rmsNorm(qkv[0..., 0..<7168].reshaped([n, 56, 128]).asType(.float32), weight: rb.qNorm, eps: 1e-5).asType(.bfloat16)
          let k = MLXFast.rmsNorm(qkv[0..., 7168..<14336].reshaped([n, 56, 128]).asType(.float32), weight: rb.kNorm, eps: 1e-5).asType(.bfloat16)
          let v = qkv[0..., 14336..<21504].reshaped([n, 56, 128])
          var att = MLXFast.scaledDotProductAttention(
            queries: q.transposed(1, 0, 2).expandedDimensions(axis: 0),
            keys: k.transposed(1, 0, 2).expandedDimensions(axis: 0),
            values: v.transposed(1, 0, 2).expandedDimensions(axis: 0),
            scale: scale, mask: nil
          )
          att = att[0].transposed(1, 0, 2).reshaped([n, 7168])
          h = h + rb.out(att)

          let h2 = MLXFast.rmsNorm(h.asType(.float32), weight: rb.norm2, eps: 1e-6).asType(.bfloat16)
          let ff = rb.fc1(h2)
          let gate = ff[0..., 0..<14336].asType(.float32)
          let up = ff[0..., 14336..<28672].asType(.float32)
          h = h + rb.fc2((siluExact(gate) * up).asType(.bfloat16))
        }
        let out = MLXFast.rmsNorm(h.asType(.float32), weight: refinerFinalNorm, eps: 1e-6).asType(.bfloat16)
        eval(out)
        outs.append(out)
      }
    }
    Memory.clearCache()
    return outs
  }

  public func embedVideoPatches(_ latentsTHWC: MLXArray) -> MLXArray {
    let t = latentsTHWC.dim(0), h = latentsTHWC.dim(1), w = latentsTHWC.dim(2)
    let p = latentsTHWC.asType(.float32)
      .reshaped([t, h / 2, 2, w / 2, 2, 24])
      .transposed(0, 1, 3, 5, 2, 4)
      .reshaped([-1, 96])
    return (matmul(p, videoPatchW.T) + videoPatchB).asType(.bfloat16)
  }

  public func embedAudioPatches(_ audio2TC: MLXArray) -> MLXArray {
    let p = audio2TC.asType(.float32).reshaped([-1, 32])
    return (matmul(p, audioPatchW.T) + audioPatchB).asType(.bfloat16)
  }

  private func runBlockKV(
    hidden hiddenIn: MLXArray,
    idx: Int,
    mods: MLXArray,
    modRows: MLXArray?,
    qPos: MLXArray,
    kPos: MLXArray,
    cache: H3KVCacheMLX,
    entryKey: String,
    prefixKeys: [String],
    persist: Bool,
    persistRoped: Bool,
    skipPostKV: Bool,
    splitNV: Int = -1
  ) -> MLXArray {
    let blk = blocks[idx]
    let lq = hiddenIn.dim(0)

    let h1: MLXArray
    var mGathered: MLXArray? = nil
    var mv: MLXArray? = nil
    var ma: MLXArray? = nil
    if splitNV >= 0 {
      let mv0 = mods[0], ma0 = mods[5]
      mv = mv0; ma = ma0
      h1 = concatenated([
        h3AdaLNNorm(hiddenIn[0..<splitNV], normW: blk.norm1, shift: mv0[0], scale: mv0[1]),
        h3AdaLNNorm(hiddenIn[splitNV...], normW: blk.norm1, shift: ma0[0], scale: ma0[1]),
      ], axis: 0)
    } else {
      let m = mods[modRows!]
      mGathered = m
      h1 = h3AdaLNNorm(hiddenIn, normW: blk.norm1, shift: m[0..., 0, 0...], scale: m[0..., 1, 0...])
    }

    let qkv = blk.qkv(h1)
    let qRaw = MLXFast.rmsNorm(qkv[0..., 0..<7168].reshaped([lq, 56, 128]), weight: blk.qNorm, eps: 1e-5).transposed(1, 0, 2)
    let kRaw = MLXFast.rmsNorm(qkv[0..., 7168..<14336].reshaped([lq, 56, 128]), weight: blk.kNorm, eps: 1e-5).transposed(1, 0, 2)
    let vCur = qkv[0..., 14336..<21504].reshaped([lq, 56, 128]).transposed(1, 0, 2)

    let qRot = applyH3RoPE3D(qRaw, posN3: qPos, inv16: ropeInv)
    let kRopedCur = applyH3RoPE3D(kRaw, posN3: qPos, inv16: ropeInv)

    if persist && skipPostKV {
      cache.blocks[idx][entryKey] = packKVEntry(kBF16: persistRoped ? kRopedCur : kRaw, vBF16: vCur, roped: persistRoped, kvBits: cache.kvBits)
      return hiddenIn
    }

    var kSegs: [MLXArray] = []
    var vSegs: [MLXArray] = []
    var off = 0
    for pk in prefixKeys {
      let ent = cache.blocks[idx][pk]!
      let (ek, ev) = unpackKVEntry(ent)
      let segLen = ek.dim(1)
      if ent.roped {
        kSegs.append(ek)
      } else {
        kSegs.append(applyH3RoPE3D(ek, posN3: kPos[off..<(off + segLen)], inv16: ropeInv))
      }
      vSegs.append(ev)
      off += segLen
    }
    kSegs.append(kRopedCur)
    vSegs.append(vCur)

    let kAll = kSegs.count > 1 ? concatenated(kSegs, axis: 1) : kSegs[0]
    let vAll = vSegs.count > 1 ? concatenated(vSegs, axis: 1) : vSegs[0]

    let scale = Float(1.0 / sqrt(Double(headDim)))
    var att = MLXFast.scaledDotProductAttention(
      queries: qRot.expandedDimensions(axis: 0),
      keys: kAll.expandedDimensions(axis: 0),
      values: vAll.expandedDimensions(axis: 0),
      scale: scale, mask: nil
    )
    att = att[0].transposed(1, 0, 2).reshaped([lq, 7168])

    if persist {
      cache.blocks[idx][entryKey] = packKVEntry(kBF16: persistRoped ? kRopedCur : kRaw, vBF16: vCur, roped: persistRoped, kvBits: cache.kvBits)
    }

    let attnOut = blk.outProj(att)
    var hidden = hiddenIn
    if splitNV >= 0, let mv0 = mv, let ma0 = ma {
      hidden = concatenated([
        h3GatedRes(hidden[0..<splitNV], branch: attnOut[0..<splitNV], gate: mv0[2]),
        h3GatedRes(hidden[splitNV...], branch: attnOut[splitNV...], gate: ma0[2]),
      ], axis: 0)
      let h2 = concatenated([
        h3AdaLNNorm(hidden[0..<splitNV], normW: blk.norm2, shift: mv0[3], scale: mv0[4]),
        h3AdaLNNorm(hidden[splitNV...], normW: blk.norm2, shift: ma0[3], scale: ma0[4]),
      ], axis: 0)
      let mlpOut = blk.fc2(h3SwigluAct(blk.fc1(h2)))
      hidden = concatenated([
        h3GatedRes(hidden[0..<splitNV], branch: mlpOut[0..<splitNV], gate: mv0[5]),
        h3GatedRes(hidden[splitNV...], branch: mlpOut[splitNV...], gate: ma0[5]),
      ], axis: 0)
    } else if let m = mGathered {
      hidden = h3GatedRes(hidden, branch: attnOut, gate: m[0..., 2, 0...])
      let h2 = h3AdaLNNorm(hidden, normW: blk.norm2, shift: m[0..., 3, 0...], scale: m[0..., 4, 0...])
      let mlpOut = blk.fc2(h3SwigluAct(blk.fc1(h2)))
      hidden = h3GatedRes(hidden, branch: mlpOut, gate: m[0..., 5, 0...])
    }
    return hidden
  }

  public func prefillKV(
    hiddenIn: MLXArray,
    timesteps: [Double],
    modRows: [Int],
    positions: MLXArray,
    prefixPositions: MLXArray?,
    cache: H3KVCacheMLX,
    entryKey: String,
    prefixKeys: [String],
    persist: Bool = true
  ) {
    let qPos = positions.asType(.float32)
    let kPos: MLXArray = (prefixPositions != nil && prefixPositions!.dim(0) > 0)
      ? concatenated([prefixPositions!.asType(.float32), qPos], axis: 0) : qPos
    let modIdx = MLXArray(modRows.map { Int32($0) })
    let (blockMods, _) = getAdaLN(timesteps)

    var h = hiddenIn.asType(.bfloat16)
    for i in 0..<numBlocks {
      h = runBlockKV(
        hidden: h, idx: i, mods: blockMods[i], modRows: modIdx, qPos: qPos, kPos: kPos,
        cache: cache, entryKey: entryKey, prefixKeys: prefixKeys,
        persist: persist, persistRoped: true,
        skipPostKV: (persist && i == numBlocks - 1)
      )
      if persist {
        eval([h] + evalArraysForKV(cache.blocks[i][entryKey]!))
      } else if (i + 1) % 2 == 0 || i == numBlocks - 1 {
        eval(h)
      }
    }
  }

  public func forwardChunkKV(
    chunkVideo: MLXArray,
    chunkAudio: MLXArray,
    videoT: Double,
    audioT: Double,
    chunkPositions: MLXArray,
    prefixPositions: MLXArray,
    cache: H3KVCacheMLX,
    entryKey: String,
    prefixKeys: [String],
    persist: Bool = false,
    cleanOnly: Bool = false,
    persistRoped: Bool = false
  ) -> (MLXArray?, MLXArray?) {
    let frames = chunkVideo.dim(0), lh = chunkVideo.dim(1), lw = chunkVideo.dim(2)
    let nv = frames * (lh / 2) * (lw / 2)
    let ta = chunkAudio.dim(1)

    let vEmb = embedVideoPatches(chunkVideo)
    let aEmb = embedAudioPatches(chunkAudio)
    var h = concatenated([vEmb, aEmb], axis: 0)

    let qPos = chunkPositions.asType(.float32)
    let kPos = prefixPositions.dim(0) > 0 ? concatenated([prefixPositions.asType(.float32), qPos], axis: 0) : qPos
    let (blockMods, finalMods) = getAdaLN([videoT, audioT])

    let useRoped = persistRoped || (entryKey == "chunk_0")
    for i in 0..<numBlocks {
      h = runBlockKV(
        hidden: h, idx: i, mods: blockMods[i], modRows: nil, qPos: qPos, kPos: kPos,
        cache: cache, entryKey: entryKey, prefixKeys: prefixKeys,
        persist: persist, persistRoped: useRoped,
        skipPostKV: (cleanOnly && persist && i == numBlocks - 1),
        splitNV: nv
      )
      if persist {
        eval([h] + evalArraysForKV(cache.blocks[i][entryKey]!))
      } else if (i + 1) % 5 == 0 || i == numBlocks - 1 {
        eval(h)
      }
    }

    if cleanOnly { return (nil, nil) }

    var vH = MLXFast.rmsNorm(h[0..<nv].asType(.float32), weight: finalNorm, eps: 1e-6)
    vH = vH * (Float(1.0) + finalMods[0, 1]) + finalMods[0, 0]
    let vRaw = matmul(vH, videoOutW.T) + videoOutB
    let vVel = vRaw.reshaped([frames, lh / 2, lw / 2, 24, 2, 2]).transposed(0, 1, 4, 2, 5, 3).reshaped([frames, lh, lw, 24])

    var aH = MLXFast.rmsNorm(h[nv...].asType(.float32), weight: finalNorm, eps: 1e-6)
    aH = aH * (Float(1.0) + finalMods[1, 1]) + finalMods[1, 0]
    let aVel = (matmul(aH, audioOutW.T) + audioOutB).reshaped([2, ta, 32])

    eval(vVel, aVel)
    return (vVel, aVel)
  }
}
