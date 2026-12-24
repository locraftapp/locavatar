import Foundation
import LocAvatarCore
import LocAvatarH3
import LocAvatarLoxi
import LocAvatarViduS3
import LocAvatarWearAct
import MLX

func dispatch(command: String, args: [String]) throws {
  switch command {
  case "nanovsr_upscale", "nanovsr-upscale":
    try runNanoVSRCLI(args: args)
  case "wearact_native", "wearact-native":
    try runWearActCLI(args: args)
  case "wearact_convert_mlx", "wearact-convert-mlx":
    try runWearActConvertCLI(args: args)
  case "loxi_native", "loxi-native":
    try runLoxiCLI(args: args)
  case "loxi_convert_mlx", "loxi-convert-mlx":
    try runLoxiConvertCLI(args: args)
  case "vidu_generate", "vidu-generate":
    try runViduGenerateCLI(args: args)
  case "h3_generate", "h3-generate":
    try runH3GenerateCLI(args: args)
  case "h3_live_worker", "h3-live-worker":
    try runH3LiveWorkerCLI(args: args)
  case "info", "--info":
    print("locavatar-mlx (Pure Swift MLX · \(gpuDeviceName()))")
  default:
    throw LocAvatarError.message("Unknown command '\(command)'. Available: nanovsr-upscale, wearact-native, wearact-convert-mlx, loxi-native, loxi-convert-mlx, vidu-generate, h3-generate, h3-live-worker, info")
  }
}

do {
  let argv0 = URL(fileURLWithPath: CommandLine.arguments[0]).lastPathComponent
  let rest = Array(CommandLine.arguments.dropFirst())
  if argv0 != "locavatar-mlx" && !argv0.hasPrefix("locavatar-mlx.") {
    try dispatch(command: argv0, args: rest)
  } else if let cmd = rest.first {
    try dispatch(command: cmd, args: Array(rest.dropFirst()))
  } else {
    print("locavatar-mlx (Pure Swift MLX · \(gpuDeviceName()))")
  }
} catch {
  logStderr("[locavatar-mlx] ERROR: \(error)")
  exit(1)
}
