// swift-tools-version: 6.0
import PackageDescription

let mlxDeps: [Target.Dependency] = [
  .product(name: "MLX", package: "mlx-swift"),
  .product(name: "MLXFast", package: "mlx-swift"),
  .product(name: "MLXNN", package: "mlx-swift"),
  .product(name: "MLXRandom", package: "mlx-swift"),
]

let package = Package(
  name: "LocAvatarMLX",
  platforms: [.macOS(.v14)],
  products: [
    .executable(name: "locavatar-mlx", targets: ["LocAvatarCLI"]),
    .library(name: "LocAvatarCore", targets: ["LocAvatarCore"]),
  ],
  dependencies: [
    .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.31.4"),
    .package(url: "https://github.com/huggingface/swift-transformers", exact: "1.3.4"),
  ],
  targets: [
    .target(
      name: "LocAvatarCore",
      dependencies: mlxDeps + [
        .product(name: "Transformers", package: "swift-transformers"),
      ],
      swiftSettings: [.swiftLanguageMode(.v5)]
    ),
    .target(
      name: "LocAvatarVideoVAE",
      dependencies: ["LocAvatarCore"] + mlxDeps,
      swiftSettings: [.swiftLanguageMode(.v5)]
    ),
    .target(
      name: "LocAvatarWearAct",
      dependencies: ["LocAvatarCore", "LocAvatarVideoVAE"] + mlxDeps,
      swiftSettings: [.swiftLanguageMode(.v5)]
    ),
    .target(
      name: "LocAvatarLoxi",
      dependencies: ["LocAvatarCore", "LocAvatarVideoVAE", "LocAvatarWearAct"] + mlxDeps,
      swiftSettings: [.swiftLanguageMode(.v5)]
    ),
    .target(
      name: "LocAvatarViduS3",
      dependencies: ["LocAvatarCore", "LocAvatarVideoVAE"] + mlxDeps + [
        .product(name: "Transformers", package: "swift-transformers"),
      ],
      swiftSettings: [.swiftLanguageMode(.v5)]
    ),
    .target(
      name: "LocAvatarH3",
      dependencies: ["LocAvatarCore"] + mlxDeps + [
        .product(name: "Transformers", package: "swift-transformers"),
      ],
      swiftSettings: [.swiftLanguageMode(.v5)]
    ),
    .executableTarget(
      name: "LocAvatarCLI",
      dependencies: [
        "LocAvatarCore",
        "LocAvatarVideoVAE",
        "LocAvatarWearAct",
        "LocAvatarLoxi",
        "LocAvatarViduS3",
        "LocAvatarH3",
        .product(name: "MLX", package: "mlx-swift"),
      ],
      swiftSettings: [.swiftLanguageMode(.v5)]
    ),
  ]
)
