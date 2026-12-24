import Foundation
import MLX

public enum LocAvatarError: Error, CustomStringConvertible {
  case message(String)
  public var description: String {
    switch self {
    case .message(let s): return s
    }
  }
}

public struct TensorSpec {
  public let dtypeStr: String
  public let shape: [Int]
  public let start: Int
  public let end: Int
  public var byteCount: Int { end - start }
}

/// Memory-mapped safetensors reader supporting single files, sharded `model.safetensors.index.json`,
/// and FP8 (`F8_E4M3`) raw uint8 reads without PyTorch or Python.
public final class SafetensorsFile {
  public let url: URL
  public let headerLen: Int
  public let dataBase: Int
  public let metadata: [String: String]
  public let specs: [String: TensorSpec]
  private let mappedData: Data

  public init(url: URL) throws {
    self.url = url
    self.mappedData = try Data(contentsOf: url, options: .mappedIfSafe)
    guard mappedData.count >= 8 else {
      throw LocAvatarError.message("Truncated safetensors file: \(url.path)")
    }
    let hLen = mappedData.withUnsafeBytes { Int($0.loadUnaligned(as: UInt64.self).littleEndian) }
    guard hLen > 0, 8 + hLen <= mappedData.count else {
      throw LocAvatarError.message("Invalid safetensors header length (\(hLen)) in \(url.path)")
    }
    self.headerLen = hLen
    self.dataBase = 8 + hLen
    let headerData = mappedData.subdata(in: 8..<(8 + hLen))
    guard let rawObj = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
      throw LocAvatarError.message("Invalid JSON header in \(url.path)")
    }
    self.metadata = rawObj["__metadata__"] as? [String: String] ?? [:]
    var parsed: [String: TensorSpec] = [:]
    parsed.reserveCapacity(rawObj.count)
    for (k, v) in rawObj where k != "__metadata__" {
      guard let info = v as? [String: Any],
            let dtypeStr = info["dtype"] as? String,
            let shape = info["shape"] as? [Int],
            let offsets = info["data_offsets"] as? [Int],
            offsets.count == 2 else {
        continue
      }
      parsed[k] = TensorSpec(dtypeStr: dtypeStr, shape: shape, start: offsets[0], end: offsets[1])
    }
    self.specs = parsed
  }

  public func contains(_ key: String) -> Bool { specs[key] != nil }

  public func rawBytes(_ key: String) throws -> Data {
    guard let sp = specs[key] else {
      throw LocAvatarError.message("Missing tensor '\(key)' in \(url.lastPathComponent)")
    }
    let lo = dataBase + sp.start
    let hi = dataBase + sp.end
    guard lo >= dataBase, hi <= mappedData.count else {
      throw LocAvatarError.message("Out-of-bounds tensor '\(key)' in \(url.lastPathComponent)")
    }
    return mappedData.subdata(in: lo..<hi)
  }

  public static func mlxDType(for dtypeStr: String) -> DType? {
    switch dtypeStr {
    case "F32": return .float32
    case "F16": return .float16
    case "BF16": return .bfloat16
    case "U32": return .uint32
    case "I32": return .int32
    case "I64": return .int64
    case "I16": return .int16
    case "I8": return .int8
    case "U8", "F8_E4M3": return .uint8
    case "BOOL": return .bool
    default: return nil
    }
  }

  public func getMLX(_ key: String, dtype: DType? = nil) throws -> MLXArray {
    guard let sp = specs[key] else {
      throw LocAvatarError.message("Missing tensor '\(key)' in \(url.lastPathComponent)")
    }
    guard let srcDType = Self.mlxDType(for: sp.dtypeStr) else {
      throw LocAvatarError.message("Unsupported safetensors dtype '\(sp.dtypeStr)' for '\(key)'")
    }
    let lo = dataBase + sp.start
    let hi = dataBase + sp.end
    let slice = mappedData[lo..<hi]
    var arr = MLXArray(slice, sp.shape, dtype: srcDType)
    if let target = dtype, target != srcDType {
      arr = arr.asType(target)
    }
    return arr
  }

  public static func byteWidth(for dtypeStr: String) -> Int? {
    switch dtypeStr {
    case "F32", "U32", "I32": return 4
    case "F16", "BF16", "I16": return 2
    case "I64", "F64": return 8
    case "I8", "U8", "F8_E4M3", "BOOL": return 1
    default: return nil
    }
  }

  /// Slice specific rows along axis 0 directly from the memory-mapped file without loading the full table.
  public func getRowsMLX(_ key: String, rowIndices: [Int], dtype: DType? = nil) throws -> MLXArray {
    guard let sp = specs[key] else {
      throw LocAvatarError.message("Missing tensor '\(key)' in \(url.lastPathComponent)")
    }
    guard sp.shape.count >= 1,
          let srcDType = Self.mlxDType(for: sp.dtypeStr),
          let elemBytes = Self.byteWidth(for: sp.dtypeStr) else {
      throw LocAvatarError.message("Unsupported tensor '\(key)' (\(sp.dtypeStr)) for row slicing")
    }
    let numRows = sp.shape[0]
    let tailShape = Array(sp.shape.dropFirst())
    let rowElems = tailShape.reduce(1, *)
    let rowBytes = rowElems * elemBytes
    var outData = Data(capacity: rowIndices.count * rowBytes)
    let base = dataBase + sp.start
    for idx in rowIndices {
      guard idx >= 0 && idx < numRows else {
        throw LocAvatarError.message("Row index \(idx) out of bounds [0, \(numRows)) for '\(key)'")
      }
      let lo = base + idx * rowBytes
      let hi = lo + rowBytes
      outData.append(mappedData[lo..<hi])
    }
    var arr = MLXArray(outData, [rowIndices.count] + tailShape, dtype: srcDType)
    if let target = dtype, target != srcDType {
      arr = arr.asType(target)
    }
    return arr
  }

  public func getFloat32Array(_ key: String) throws -> ([Float], [Int]) {
    let arr = try getMLX(key, dtype: .float32)
    eval(arr)
    return (arr.asArray(Float.self), arr.shape)
  }

  public func getUInt8Array(_ key: String) throws -> ([UInt8], [Int]) {
    guard let sp = specs[key] else {
      throw LocAvatarError.message("Missing tensor '\(key)' in \(url.lastPathComponent)")
    }
    let bytes = try rawBytes(key)
    return ([UInt8](bytes), sp.shape)
  }
}

/// Unified checkpoint store supporting a single `.safetensors` file or a directory containing
/// `model.safetensors`, `model.safetensors.index.json`, or multiple shard `.safetensors` files.
public final class CheckpointStore {
  public let rootURL: URL
  public let files: [SafetensorsFile]
  public let keyMap: [String: SafetensorsFile]
  public let metadata: [String: String]

  public init(url: URL) throws {
    self.rootURL = url
    var isDir: ObjCBool = false
    guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) else {
      throw LocAvatarError.message("Checkpoint path does not exist: \(url.path)")
    }
    var urls: [URL] = []
    if isDir.boolValue {
      let indexURL = url.appendingPathComponent("model.safetensors.index.json")
      let singleURL = url.appendingPathComponent("model.safetensors")
      if FileManager.default.fileExists(atPath: indexURL.path) {
        let data = try Data(contentsOf: indexURL)
        let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        let wm = obj?["weight_map"] as? [String: String] ?? [:]
        let shardNames = Array(Set(wm.values)).sorted()
        urls = shardNames.map { url.appendingPathComponent($0) }
      } else if FileManager.default.fileExists(atPath: singleURL.path) {
        urls = [singleURL]
      } else {
        let items = try FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: nil)
        urls = items.filter { $0.pathExtension == "safetensors" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
      }
    } else {
      urls = [url]
    }
    guard !urls.isEmpty else {
      throw LocAvatarError.message("No .safetensors files found at \(url.path)")
    }
    var loadedFiles: [SafetensorsFile] = []
    var km: [String: SafetensorsFile] = [:]
    var meta: [String: String] = [:]
    for u in urls {
      let sf = try SafetensorsFile(url: u)
      loadedFiles.append(sf)
      for (k, v) in sf.metadata { meta[k] = v }
      for k in sf.specs.keys { km[k] = sf }
    }
    self.files = loadedFiles
    self.keyMap = km
    self.metadata = meta
  }

  public var keys: [String] { Array(keyMap.keys) }
  public func contains(_ key: String) -> Bool { keyMap[key] != nil }

  public func spec(_ key: String) throws -> TensorSpec {
    guard let sf = keyMap[key], let sp = sf.specs[key] else {
      throw LocAvatarError.message("Missing tensor '\(key)' in \(rootURL.lastPathComponent)")
    }
    return sp
  }

  public func getMLX(_ key: String, dtype: DType? = nil) throws -> MLXArray {
    guard let sf = keyMap[key] else {
      throw LocAvatarError.message("Missing tensor '\(key)' in \(rootURL.lastPathComponent)")
    }
    return try sf.getMLX(key, dtype: dtype)
  }

  public func getRowsMLX(_ key: String, rowIndices: [Int], dtype: DType? = nil) throws -> MLXArray {
    guard let sf = keyMap[key] else {
      throw LocAvatarError.message("Missing tensor '\(key)' in \(rootURL.lastPathComponent)")
    }
    return try sf.getRowsMLX(key, rowIndices: rowIndices, dtype: dtype)
  }

  public func getUInt8Array(_ key: String) throws -> ([UInt8], [Int]) {
    guard let sf = keyMap[key] else {
      throw LocAvatarError.message("Missing tensor '\(key)' in \(rootURL.lastPathComponent)")
    }
    return try sf.getUInt8Array(key)
  }

  public func getFloat32Array(_ key: String) throws -> ([Float], [Int]) {
    guard let sf = keyMap[key] else {
      throw LocAvatarError.message("Missing tensor '\(key)' in \(rootURL.lastPathComponent)")
    }
    return try sf.getFloat32Array(key)
  }

  /// Fast zero-copy bulk load via MLX native C++ safetensors loader (when no FP8 tensors are present).
  public static func loadAllFast(url: URL) throws -> ([String: MLXArray], [String: String]) {
    var isDir: ObjCBool = false
    guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) else {
      throw LocAvatarError.message("Checkpoint path does not exist: \(url.path)")
    }
    var urls: [URL] = []
    if isDir.boolValue {
      let indexURL = url.appendingPathComponent("model.safetensors.index.json")
      let singleURL = url.appendingPathComponent("model.safetensors")
      if FileManager.default.fileExists(atPath: indexURL.path) {
        let data = try Data(contentsOf: indexURL)
        let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        let wm = obj?["weight_map"] as? [String: String] ?? [:]
        urls = Array(Set(wm.values)).sorted().map { url.appendingPathComponent($0) }
      } else if FileManager.default.fileExists(atPath: singleURL.path) {
        urls = [singleURL]
      } else {
        let items = try FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: nil)
        urls = items.filter { $0.pathExtension == "safetensors" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
      }
    } else {
      urls = [url]
    }
    var arrays: [String: MLXArray] = [:]
    var meta: [String: String] = [:]
    for u in urls {
      let (a, m) = try MLX.loadArraysAndMetadata(url: u, stream: .cpu)
      for (k, v) in a { arrays[k] = v }
      for (k, v) in m { meta[k] = v }
    }
    return (arrays, meta)
  }
}

/// Write a dictionary of MLXArrays + metadata to a `.safetensors` file cleanly (atomic rename).
public func saveSafetensors(arrays: [String: MLXArray], metadata: [String: String] = [:], to url: URL) throws {
  try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
  let tmp = url.deletingLastPathComponent().appendingPathComponent(".tmp-\(url.lastPathComponent)")
  if FileManager.default.fileExists(atPath: tmp.path) {
    try? FileManager.default.removeItem(at: tmp)
  }
  try MLX.save(arrays: arrays, metadata: metadata, url: tmp)
  if FileManager.default.fileExists(atPath: url.path) {
    try FileManager.default.removeItem(at: url)
  }
  try FileManager.default.moveItem(at: tmp, to: url)
}
