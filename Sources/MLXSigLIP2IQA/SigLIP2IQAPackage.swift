import Foundation
import CoreGraphics
import CoreVideo
import ImageIO
import MLXProfiling
import MLXToolKit
import SigLIP2NRIQA

/// Errors at the SigLIP2-IQA package boundary.
public enum SigLIP2IQAPackageError: Error, Equatable {
    case imageDecodeFailed(String)
    case headWeightsMissing
    /// The explicit `weightsDirectory` lacks a backbone file (the escape hatch never downloads).
    case backboneFilesMissing(String)
}

/// An MLXEngine `imageQualityScore` package over **SigLIP2 NR-IQA** — scores an image 0–1 with
/// "restoration-pays" semantics (low where enhancement helps, high on clean / flat-vector
/// content). The first assessment capability of the visual optimization tier; the Layer-3
/// pipeline planner uses this score to decide whether restoration pays on a source.
///
/// A thin conformance wrapper over the standalone `SigLIP2NRIQA` core (siglip2-nriqa-mlx-swift);
/// all model logic (SigLIP2 backbone, dequantized 8-bit load, 224² patch mean-pooling) lives there.
///
/// Engine-owned lifecycle (C13). Weights (contract 1.24, `WeightSourcing`): with a model store
/// attached the ENGINE materializes the pinned backbone into the store before `load()` (observable
/// as `.downloading`); `load()` SHA256-verifies it against the core's pinned manifest and builds the
/// scorer with the bundled head. `run(_:)` maps `ImageQualityScoreRequest → ImageQualityScoreResponse`.
@InferenceActor
public final class SigLIP2IQAPackage: ModelPackage {
    public typealias Configuration = SigLIP2IQAConfiguration

    public nonisolated static var manifest: PackageManifest {
        PackageManifest(
            // Backbone: Apache-2.0 (Google SigLIP2 via mlx-community). Port + head: MIT.
            license: LicenseDeclaration(weightLicense: .apache2, portCodeLicense: .mit),
            provenance: Provenance(sourceRepo: SigLIP2IQAConfiguration.repo,
                                   revision: SigLIP2IQAConfiguration.revision, tier: 1),
            requirements: RequirementsManifest(
                // ~400 MB 8-bit backbone dequantized to fp on load + activations.
                footprints: [QuantFootprint(quant: .int8, residentBytes: 1_200_000_000)],
                requiredBackends: [.metalGPU],
                os: OSRequirement(minMacOS: SemanticVersion(major: 26, minor: 0, patch: 0)),
                chipFloor: nil
            ),
            specialties: [],
            surfaces: [
                ImageQualityContract.descriptor(
                    name: "siglip2-iqa",
                    summary: "SigLIP2 no-reference image quality: 0-1 'restoration-pays' score (low = enhancement helps, high = clean)."
                )
            ]
        )
    }

    private let configuration: Configuration
    private var scorer: SigLIP2NRIQAScorer?

    public nonisolated init(configuration: Configuration) {
        self.configuration = configuration
    }

    public func load() async throws {
        guard scorer == nil else { return }
        let root = try await backboneRoot()
        guard let head = SigLIP2NRIQAScorer.bundledHeadWeightsURL else {
            throw SigLIP2IQAPackageError.headWeightsMissing
        }
        scorer = try SigLIP2NRIQAScorer(
            backboneWeightsURL: root.appending(path: "model.safetensors"),
            headWeightsURL: head,
            maxPatches: configuration.maxPatches)
    }

    public func unload() async {
        scorer = nil
    }

    // MARK: - Backbone resolution

    /// The verified backbone directory `load()` reads, in the configuration's resolution order.
    func backboneRoot() async throws -> URL {
        typealias Config = SigLIP2IQAConfiguration
        // 1. Dev escape hatch: read as-is, never touch the network.
        if let explicit = configuration.weightsDirectory {
            for file in Config.files where !FileManager.default.fileExists(atPath: explicit.appending(path: file).path) {
                throw SigLIP2IQAPackageError.backboneFilesMissing(explicit.appending(path: file).path)
            }
            return explicit
        }
        let store = configuration.modelsRootDirectory
        // 4. No store attached: the core loader's own cache, downloaded by the core (as before 0.4.0).
        guard let canonical = configuration.resolvedWeightsDirectory(storeRoot: store) else {
            return try await SigLIP2BackboneLoader(cacheRoot: SigLIP2BackboneLoader.defaultCacheRoot)
                .ensureWeights(progress: Self.forwardProgress())
        }
        // 3. A pre-0.4.0 `<store>/SigLIP2/` copy is adopted into the canonical directory (same volume: a rename).
        if !Config.isComplete(canonical), let legacy = configuration.legacyStoreDirectory(storeRoot: store) {
            Self.adopt(legacy, into: canonical)
        }
        // 2. The canonical directory, which the engine has already materialized (presence + size). The core verifies
        // the pinned SHA256s and re-downloads a bad or missing file, with progress — a repair, not the first fetch.
        // If the adoption above failed, the legacy copy is read in place.
        let dir = configuration.backboneDirectory(storeRoot: store) ?? canonical
        return try await SigLIP2BackboneLoader(cacheRoot: dir).ensureWeights(progress: Self.forwardProgress())
    }

    /// Move a complete legacy copy's files into `canonical`, then drop the legacy directory if that emptied it.
    /// Best effort: any failure leaves the legacy copy readable in place.
    nonisolated static func adopt(_ legacy: URL, into canonical: URL) {
        let fm = FileManager.default
        do {
            try fm.createDirectory(at: canonical, withIntermediateDirectories: true)
            for file in SigLIP2IQAConfiguration.files {
                let target = canonical.appending(path: file)
                if fm.fileExists(atPath: target.path) { try fm.removeItem(at: target) }
                try fm.moveItem(at: legacy.appending(path: file), to: target)
            }
            if (try? fm.contentsOfDirectory(atPath: legacy.path))?.isEmpty == true {
                try? fm.removeItem(at: legacy)
            }
        } catch {
            print("[SigLIP2IQA] could not adopt \(legacy.path) into \(canonical.path): \(error) — reading it in place")
        }
    }

    /// The core loader's per-file progress as one monotonic fraction over the manifest, reported through
    /// `WeightDownloadProgress` so the engine surfaces `.downloading` for a core-side (repair or no-store) download.
    nonisolated static func forwardProgress() -> @Sendable (SigLIP2BackboneLoader.DownloadProgress) -> Void {
        let manifest = SigLIP2BackboneLoader.manifest
        let total = Double(manifest.reduce(Int64(0)) { $0 + ($1.expectedSize ?? 0) })
        let started = Date()
        return { p in
            let before = manifest.prefix { $0.filename != p.currentFile }.reduce(Int64(0)) { $0 + ($1.expectedSize ?? 0) }
            let done = Double(before + p.bytesDownloaded)
            WeightDownloadProgress.report(fraction: min(done / max(total, 1), 1),
                                          bytesPerSecond: Double(p.bytesDownloaded) / max(Date().timeIntervalSince(started), 0.001))
        }
    }

    public func run(_ request: any CapabilityRequest) async throws -> any CapabilityResponse {
        // CAN-1: the entry checkpoint is the FIRST act of run() — before notLoaded validation
        // (engine ≥ 0.27.0). The run is one small batched forward (sub-second) — the CAN-3
        // exemption in CancellationTests is the posture of record.
        try Task.checkCancellation()
        guard let scorer else { throw PackageError.notLoaded }
        guard request.capability == .imageQualityScore,
              let req = request as? ImageQualityScoreRequest else {
            throw PackageError.unsupportedCapability(request.capability)
        }

        let pixelBuffer = try Self.decodeToPixelBuffer(req.image)
        // Single-shot inference is profiled (MLX_PROFILE=1). `quality` batches the 224² crops into
        // ONE forward and self-evals the pooled score, so the coarse region times it honestly.
        // beginRun sits after load() has materialized the backbone — weight download never skews it.
        let prof = MLXProfiler.shared
        prof.beginRun("siglip2-iqa score \(CVPixelBufferGetWidth(pixelBuffer))x\(CVPixelBufferGetHeight(pixelBuffer))")
        let score = prof.region("iqa", "forward") {
            scorer.quality(pixelBuffer)                     // patch grid → backbone+head → mean, eval'd
        }
        prof.endRun(denominators: ["image": 1])
        return ImageQualityScoreResponse(score: score)
    }

    // MARK: - Image decode

    /// Decode a canonical `Image` (.png/.jpeg bytes) to a BGRA `CVPixelBuffer`.
    nonisolated static func decodeToPixelBuffer(_ image: Image) throws -> CVPixelBuffer {
        guard let source = CGImageSourceCreateWithData(image.data as CFData, nil),
              let cg = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw SigLIP2IQAPackageError.imageDecodeFailed("unreadable \(image.format.rawValue) data")
        }

        let w = cg.width, h = cg.height
        var pb: CVPixelBuffer?
        let attrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: w,
            kCVPixelBufferHeightKey as String: h,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:],
        ]
        guard CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb) == kCVReturnSuccess,
              let buffer = pb else {
            throw SigLIP2IQAPackageError.imageDecodeFailed("pixel buffer allocation (\(w)x\(h))")
        }

        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let base = CVPixelBufferGetBaseAddress(buffer),
              let ctx = CGContext(
                data: base, width: w, height: h, bitsPerComponent: 8,
                bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                space: CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
                    | CGBitmapInfo.byteOrder32Little.rawValue) else {
            throw SigLIP2IQAPackageError.imageDecodeFailed("CGContext for BGRA draw")
        }
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        return buffer
    }
}

extension SigLIP2IQAPackage {
    /// The author one-liner the engine registers.
    public nonisolated static var registration: PackageRegistration {
        .of(SigLIP2IQAPackage.self)
    }
}
