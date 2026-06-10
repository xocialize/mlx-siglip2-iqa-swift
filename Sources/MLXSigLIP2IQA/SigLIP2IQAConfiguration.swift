import Foundation
import MLXToolKit

/// Init-time configuration for `SigLIP2IQAPackage` (C9). The backbone is fetched by the core's
/// `SigLIP2BackboneLoader` (pinned mlx-community revision, SHA256-verified); the IQA head ships
/// inside the core package bundle — so the only knobs are the patch budget and the cache root.
public struct SigLIP2IQAConfiguration: PackageConfiguration, ModelStorable {
    /// Maximum 224² native-scale patches mean-pooled per image (cost/coverage tradeoff).
    public var maxPatches: Int
    /// Where the backbone snapshot is materialized. Set by the engine from its `ModelStore`;
    /// `nil` → the core loader's default cache. Excluded from `Codable` (environment-specific).
    public var modelsRootDirectory: URL?

    public init(maxPatches: Int = 8, modelsRootDirectory: URL? = nil) {
        self.maxPatches = maxPatches
        self.modelsRootDirectory = modelsRootDirectory
    }

    private enum CodingKeys: String, CodingKey {
        case maxPatches
    }
}
