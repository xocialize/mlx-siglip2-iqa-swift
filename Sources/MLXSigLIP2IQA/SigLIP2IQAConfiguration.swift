import Foundation
import MLXToolKit
import SigLIP2NRIQA

/// Init-time configuration for `SigLIP2IQAPackage` (C9). The IQA head ships inside the core package bundle; the
/// backbone is one pinned mlx-community snapshot, so the knobs are the patch budget and where the backbone lives.
///
/// **Where the backbone comes from (contract 1.24, `WeightSourcing`).** One lane, one role: `config.json` +
/// `model.safetensors` (≈ 400 MB, int8) from `mlx-community/siglip2-base-patch16-224-8bit` at the pinned revision
/// the core's SHA256 manifest was taken from. With a model store attached, the ENGINE downloads it into the store's
/// flat repo directory before `load()` and reports `.downloading`; `load()` then SHA256-verifies and loads.
///
/// Resolution order (`backboneDirectory(storeRoot:)`):
///   1. `weightsDirectory` — the dev escape hatch, honored over everything and never touches the network;
///   2. the store's repo directory `<root>/models--mlx-community--siglip2-base-patch16-224-8bit/` (canonical);
///   3. the pre-0.4.0 in-store copy `<root>/SigLIP2/`, which `load()` ADOPTS by moving it into (2) — same volume, a
///      rename, no download;
///   4. no store attached → the core loader's own cache (`SigLIP2BackboneLoader.defaultCacheRoot`), downloaded by the
///      core as before 0.4.0. With a store attached that cache is NOT honored: the engine re-materializes into the
///      store, so the weights live where the storage panel can count and delete them.
public struct SigLIP2IQAConfiguration: PackageConfiguration, ModelStorable {
    /// Maximum 224² native-scale patches mean-pooled per image (cost/coverage tradeoff).
    public var maxPatches: Int
    /// A directory holding `config.json` + `model.safetensors`. Honored OVER the store — dev-mode escape hatch;
    /// never touches the network. Excluded from `Codable` (environment-specific).
    public var weightsDirectory: URL?
    /// Where the engine materializes weights — stamped from its `ModelStore.root` (`ModelStorable`).
    /// Excluded from `Codable` (environment-specific).
    public var modelsRootDirectory: URL?

    /// The backbone repo and the revision the core's SHA256 manifest pins (`SigLIP2BackboneLoader.manifest`).
    public static let repo = "mlx-community/siglip2-base-patch16-224-8bit"
    public static let revision = SigLIP2BackboneLoader.pinnedRevision
    /// The files the backbone needs — exactly the core loader's manifest (the tokenizer is not fetched).
    public static var files: [String] { SigLIP2BackboneLoader.manifest.map(\.filename) }
    /// The pre-0.4.0 in-store directory (`<root>/SigLIP2/`), adopted into the canonical one on first load.
    public static let legacyStoreFolder = "SigLIP2"

    public init(maxPatches: Int = 8, weightsDirectory: URL? = nil, modelsRootDirectory: URL? = nil) {
        self.maxPatches = maxPatches
        self.weightsDirectory = weightsDirectory
        self.modelsRootDirectory = modelsRootDirectory
    }

    /// The canonical directory: the explicit `weightsDirectory`, else the store's flat repo directory (where the
    /// engine's materializer lands files), else `nil` (no store — the core's cache serves).
    public func resolvedWeightsDirectory(storeRoot: URL?) -> URL? {
        weightsDirectory ?? ModelStore(root: storeRoot).directory(for: Self.repo)
    }

    /// The pre-0.4.0 in-store copy, when one is complete under `storeRoot`.
    public func legacyStoreDirectory(storeRoot: URL?) -> URL? {
        guard weightsDirectory == nil, let storeRoot else { return nil }
        let dir = storeRoot.appending(path: Self.legacyStoreFolder, directoryHint: .isDirectory)
        return Self.isComplete(dir) ? dir : nil
    }

    /// Where the backbone files are right now (or will be once materialized): explicit → canonical when complete →
    /// the legacy in-store copy when complete → canonical. `nil` only without a store and without an explicit dir.
    public func backboneDirectory(storeRoot: URL?) -> URL? {
        guard let canonical = resolvedWeightsDirectory(storeRoot: storeRoot) else { return nil }
        if weightsDirectory != nil || Self.isComplete(canonical) { return canonical }
        return legacyStoreDirectory(storeRoot: storeRoot) ?? canonical
    }

    /// Presence of every backbone file at its manifest size (cheap; content is SHA256-verified in `load()`).
    static func isComplete(_ dir: URL) -> Bool {
        SigLIP2BackboneLoader.manifest.allSatisfy { entry in
            let path = dir.appending(path: entry.filename).path
            guard let size = (try? FileManager.default.attributesOfItem(atPath: path))?[.size] as? Int64 else {
                return false
            }
            return entry.expectedSize.map { $0 == size } ?? true
        }
    }

    private enum CodingKeys: String, CodingKey {
        case maxPatches
    }
}

/// Fresh-machine source (contract 1.24: the ENGINE downloads it into the store before `load()`). One role, matching
/// only the two backbone files at the pinned revision.
extension SigLIP2IQAConfiguration: WeightSourcing {
    public var weightSources: [WeightSource] {
        [WeightSource(role: "siglip2-backbone-int8", repo: Self.repo, revision: Self.revision, matching: Self.files)]
    }

    /// Explicit `weightsDirectory` first (every file present → nothing missing), then exactly what `load()` reads from
    /// the store: the flat repo directory with every file at its manifest size, or a complete pre-0.4.0
    /// `<root>/SigLIP2/` copy (`load()` adopts it — a download would only duplicate it). Not the MS-2 default probe:
    /// that also accepts a hub-client `snapshots/` layout `load()` never reads, and a wrong-sized file, which must
    /// read as missing so the engine re-fetches it with progress.
    public func missingWeightSources(storeRoot: URL?) -> [WeightSource] {
        if let dir = weightsDirectory {
            let complete = Self.files.allSatisfy { FileManager.default.fileExists(atPath: dir.appending(path: $0).path) }
            return complete ? [] : weightSources
        }
        guard let canonical = resolvedWeightsDirectory(storeRoot: storeRoot) else { return weightSources }
        if Self.isComplete(canonical) || legacyStoreDirectory(storeRoot: storeRoot) != nil { return [] }
        return weightSources
    }
}

/// Cold-start page-in of the backbone from wherever it resolves.
extension SigLIP2IQAConfiguration: WeightPrewarming {
    public var prewarmPaths: [URL] {
        guard let dir = backboneDirectory(storeRoot: modelsRootDirectory) else { return [] }
        return [dir.appending(path: "model.safetensors")]
    }
}
