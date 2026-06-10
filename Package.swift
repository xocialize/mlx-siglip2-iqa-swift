// swift-tools-version: 6.2
import PackageDescription

// mlx-siglip2-iqa-swift — the MLXEngine `imageQualityScore` package over SigLIP2 NR-IQA.
// The first assessment capability of the visual optimization tier: scores an Image 0–1
// ("restoration-pays" semantics) to drive pipeline decisions. A thin conformance layer over the
// standalone siglip2-nriqa-mlx-swift core. Module/product is `MLXSigLIP2IQA`.
//
// NOTE: siglip2-nriqa-mlx-swift is a local-path dep for in-workspace dev until pushed + tagged.
let package = Package(
    name: "mlx-siglip2-iqa-swift",
    platforms: [
        .macOS(.v26)
    ],
    products: [
        .library(name: "MLXSigLIP2IQA", targets: ["MLXSigLIP2IQA"]),
    ],
    dependencies: [
        .package(path: "../mlx-engine-swift"),
        .package(path: "../siglip2-nriqa-mlx-swift"),
    ],
    targets: [
        .target(
            name: "MLXSigLIP2IQA",
            dependencies: [
                .product(name: "MLXToolKit", package: "mlx-engine-swift"),
                .product(name: "SigLIP2NRIQA", package: "siglip2-nriqa-mlx-swift"),
            ],
            // SigLIP2NRIQAScorer (MLX) isn't Sendable-audited; the engine serializes lifecycle on
            // InferenceActor, so v5 mode keeps region-isolation a warning — same as siblings.
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
        .testTarget(
            name: "MLXSigLIP2IQATests",
            dependencies: [
                "MLXSigLIP2IQA",
                .product(name: "MLXToolKit", package: "mlx-engine-swift"),
                .product(name: "MLXServeCore", package: "mlx-engine-swift"),
            ]
        ),
    ]
)
