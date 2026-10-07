// MaterializationTests.swift — the offline MAT gate (contract 1.24): MAT-1..5, plus the resolution order the
// configuration documents (explicit dir → canonical store dir → adopted pre-0.4.0 `<store>/SigLIP2/` copy).
// No network, no weights: probe files carry the manifest SIZES (sparse), which is all the presence probe reads.

import Foundation
import MLXServeConformance
import MLXServeCore
import MLXToolKit
import SigLIP2NRIQA
import XCTest
@testable import MLXSigLIP2IQA

final class MaterializationTests: XCTestCase {
    private var scratch: [URL] = []

    override func tearDown() {
        for url in scratch { try? FileManager.default.removeItem(at: url) }
        scratch = []
    }

    private func tempDir(_ tag: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "siglip2-mat-\(tag)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        scratch.append(dir)
        return dir
    }

    /// Backbone stand-ins at the manifest sizes (sparse files: `truncate`, no bytes written).
    private func stageBackbone(in dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        for entry in SigLIP2BackboneLoader.manifest {
            let url = dir.appending(path: entry.filename)
            FileManager.default.createFile(atPath: url.path, contents: nil)
            let handle = try FileHandle(forWritingTo: url)
            try handle.truncate(atOffset: UInt64(entry.expectedSize ?? 1))
            try handle.close()
        }
    }

    func testFullMATGate() throws {
        let dir = try tempDir("explicit")
        try stageBackbone(in: dir)
        let report = MaterializationConformance.check(
            freshConfiguration: SigLIP2IQAConfiguration(),
            satisfiedConfiguration: SigLIP2IQAConfiguration(weightsDirectory: dir))
        XCTAssertTrue(report.passed, report.summary)
    }

    /// One role, the pinned revision, only the two backbone files (never the tokenizer).
    func testDeclarationIsOnePinnedRoleOverTheBackboneFiles() {
        let sources = SigLIP2IQAConfiguration().weightSources
        XCTAssertEqual(sources.count, 1)
        XCTAssertEqual(sources.first?.repo, "mlx-community/siglip2-base-patch16-224-8bit")
        XCTAssertEqual(sources.first?.revision, SigLIP2BackboneLoader.pinnedRevision)
        XCTAssertEqual(Set(sources.first?.matching ?? []), ["config.json", "model.safetensors"])
        XCTAssertEqual(SigLIP2IQAPackage.manifest.provenance.revision, SigLIP2BackboneLoader.pinnedRevision)
    }

    func testFreshStoreIsMissingAndResolvesToTheFlatRepoDirectory() throws {
        let root = try tempDir("store")
        let config = SigLIP2IQAConfiguration(modelsRootDirectory: root)
        XCTAssertEqual(config.missingWeightSources(storeRoot: root).count, 1)
        let flat = root.appending(path: "models--mlx-community--siglip2-base-patch16-224-8bit", directoryHint: .isDirectory)
        XCTAssertEqual(config.resolvedWeightsDirectory(storeRoot: root)?.standardizedFileURL, flat.standardizedFileURL)
        XCTAssertEqual(config.backboneDirectory(storeRoot: root)?.standardizedFileURL, flat.standardizedFileURL)

        try stageBackbone(in: flat)
        XCTAssertTrue(config.missingWeightSources(storeRoot: root).isEmpty)
        XCTAssertEqual(config.prewarmPaths.map(\.lastPathComponent), ["model.safetensors"])
    }

    /// A wrong-sized backbone file reads as missing, so the engine re-fetches it (with progress) instead of `load()`
    /// discovering it; a hub-client `snapshots/` layout `load()` never reads does not satisfy the probe either.
    func testWrongSizeOrSnapshotLayoutReadsAsMissing() throws {
        let root = try tempDir("trunc")
        let flat = try XCTUnwrap(ModelStore(root: root).directory(for: SigLIP2IQAConfiguration.repo))
        try stageBackbone(in: flat.appending(path: "snapshots/\(SigLIP2BackboneLoader.pinnedRevision)"))
        let config = SigLIP2IQAConfiguration(modelsRootDirectory: root)
        XCTAssertEqual(config.missingWeightSources(storeRoot: root).count, 1)
        try stageBackbone(in: flat)
        XCTAssertTrue(config.missingWeightSources(storeRoot: root).isEmpty)
        try FileHandle(forWritingTo: flat.appending(path: "model.safetensors")).truncate(atOffset: 1024)
        XCTAssertEqual(config.missingWeightSources(storeRoot: root).count, 1)
    }

    /// The pre-0.4.0 in-store copy satisfies the probe (no download) and `load()`'s adoption moves it into the
    /// canonical directory, removing the emptied legacy folder.
    func testLegacyInStoreCopyIsHonoredThenAdopted() throws {
        let root = try tempDir("legacy")
        let legacy = root.appending(path: "SigLIP2", directoryHint: .isDirectory)
        try stageBackbone(in: legacy)
        let config = SigLIP2IQAConfiguration(modelsRootDirectory: root)
        XCTAssertTrue(config.missingWeightSources(storeRoot: root).isEmpty, "a complete legacy copy needs no download")
        XCTAssertEqual(config.backboneDirectory(storeRoot: root)?.lastPathComponent, "SigLIP2")
        XCTAssertEqual(config.prewarmPaths.first?.deletingLastPathComponent().lastPathComponent, "SigLIP2")

        let canonical = try XCTUnwrap(config.resolvedWeightsDirectory(storeRoot: root))
        SigLIP2IQAPackage.adopt(legacy, into: canonical)
        XCTAssertTrue(SigLIP2IQAConfiguration.isComplete(canonical))
        XCTAssertFalse(FileManager.default.fileExists(atPath: legacy.path), "the emptied legacy folder is removed")
        XCTAssertEqual(config.backboneDirectory(storeRoot: root)?.standardizedFileURL, canonical.standardizedFileURL)
        XCTAssertTrue(config.missingWeightSources(storeRoot: root).isEmpty)
    }

    /// The explicit directory wins over the store and is judged by its own files only.
    func testExplicitDirectoryWinsAndNeverFallsBackToTheStore() throws {
        let root = try tempDir("both")
        try stageBackbone(in: root.appending(path: "SigLIP2"))
        let empty = try tempDir("empty")
        let config = SigLIP2IQAConfiguration(weightsDirectory: empty, modelsRootDirectory: root)
        XCTAssertEqual(config.missingWeightSources(storeRoot: root).count, 1)
        XCTAssertEqual(config.backboneDirectory(storeRoot: root), empty)
        XCTAssertNil(config.legacyStoreDirectory(storeRoot: root))
    }

    func testEngineNeedsDownloadOnAFreshStore() async throws {
        let root = try tempDir("engine")
        let engine = MLXServeEngine()
        await engine.useModelStore(ModelStore(root: root))
        _ = try await engine.register(SigLIP2IQAPackage.registration, configuration: SigLIP2IQAConfiguration())
        let needs = await engine.needsDownload(.imageQualityScore)
        XCTAssertTrue(needs)
    }
}
