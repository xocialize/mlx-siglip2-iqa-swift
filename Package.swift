// swift-tools-version: 6.2
import PackageDescription

// mlx-siglip2-iqa-swift — SigLIP2 NR-IQA image-quality scoring for MLXEngine. ONE repo, TWO products:
//   • SigLIP2NRIQA — engine-agnostic Swift/MLX core (no MLXToolKit dep; usable standalone)
//   • MLXSigLIP2IQA — the MLXEngine `imageQualityScore` ModelPackage over that core
// Consolidated 2026-06-18: the former standalone `siglip2-nriqa-mlx-swift` core was folded in (archived).
let package = Package(
    name: "mlx-siglip2-iqa-swift",
    platforms: [
        .macOS(.v26)
    ],
    products: [
        .library(name: "SigLIP2NRIQA", targets: ["SigLIP2NRIQA"]),
        .library(name: "MLXSigLIP2IQA", targets: ["MLXSigLIP2IQA"]),
        .executable(name: "siglip2-iqa-smoke", targets: ["SigLIP2IQASmoke"]),   // engine lane (MAT live check)
    ],
    dependencies: [
        // 0.63.0: contract 1.24 engine-executed WeightSourcing materialization into the flat store layout
        // (MAT-1..5), plus the CAN cancellation gate (CAN-1..3, ≥ 0.27.0). ForgeCore resolves 0.63.0.
        .package(url: "https://github.com/xocialize/mlx-engine-swift", from: "0.63.0"),
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.30.0"),
        .package(url: "https://github.com/xocialize/mlx-profiling.git", from: "0.1.0"),
    ],
    targets: [
        .target(
            name: "SigLIP2NRIQA",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ],
            resources: [
                .copy("Resources/siglip2_iqa_head.safetensors"),
            ]
        ),
        .target(
            name: "MLXSigLIP2IQA",
            dependencies: [
                .product(name: "MLXToolKit", package: "mlx-engine-swift"),
                .product(name: "MLXProfiling", package: "mlx-profiling"),
                "SigLIP2NRIQA",
            ],
            // SigLIP2NRIQAScorer (MLX) isn't Sendable-audited; the engine serializes lifecycle on
            // InferenceActor, so v5 mode keeps region-isolation a warning — same as siblings.
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .testTarget(
            name: "SigLIP2NRIQATests",
            dependencies: [
                "SigLIP2NRIQA",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "MLXSigLIP2IQATests",
            dependencies: [
                "MLXSigLIP2IQA",
                .product(name: "MLXToolKit", package: "mlx-engine-swift"),
                .product(name: "MLXServeCore", package: "mlx-engine-swift"),
                .product(name: "MLXServeConformance", package: "mlx-engine-swift"),  // CAN + MAT gates
            ]
        ),
        // The engine lane: register → prepare (phases observed) → run through the real MLXServeEngine.
        .executableTarget(
            name: "SigLIP2IQASmoke",
            dependencies: [
                "MLXSigLIP2IQA",
                .product(name: "MLXToolKit", package: "mlx-engine-swift"),
                .product(name: "MLXServeCore", package: "mlx-engine-swift"),
            ],
            path: "Sources/Smoke",
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)
