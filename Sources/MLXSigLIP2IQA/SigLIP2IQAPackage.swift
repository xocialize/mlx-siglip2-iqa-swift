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
}

/// An MLXEngine `imageQualityScore` package over **SigLIP2 NR-IQA** — scores an image 0–1 with
/// "restoration-pays" semantics (low where enhancement helps, high on clean / flat-vector
/// content). The first assessment capability of the visual optimization tier; the Layer-3
/// pipeline planner uses this score to decide whether restoration pays on a source.
///
/// A thin conformance wrapper over the standalone `SigLIP2NRIQA` core (siglip2-nriqa-mlx-swift);
/// all model logic (SigLIP2 backbone, dequantized 8-bit load, 224² patch mean-pooling) lives there.
///
/// Engine-owned lifecycle (C13): `load()` materializes the pinned backbone snapshot (SHA256-
/// verified) into the model store and builds the scorer with the bundled head; `run(_:)` maps
/// `ImageQualityScoreRequest → ImageQualityScoreResponse`.
@InferenceActor
public final class SigLIP2IQAPackage: ModelPackage {
    public typealias Configuration = SigLIP2IQAConfiguration

    public nonisolated static var manifest: PackageManifest {
        PackageManifest(
            // Backbone: Apache-2.0 (Google SigLIP2 via mlx-community). Port + head: MIT.
            license: LicenseDeclaration(weightLicense: .apache2, portCodeLicense: .mit),
            provenance: Provenance(sourceRepo: "mlx-community/siglip2-base-patch16-224-8bit",
                                   revision: "main", tier: 1),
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
        // Materialize the pinned backbone snapshot (SHA256-verified) — into the engine's model
        // store when set, else the core loader's default cache.
        let cacheRoot = configuration.modelsRootDirectory
            .map { $0.appending(path: "SigLIP2", directoryHint: .isDirectory) }
            ?? SigLIP2BackboneLoader.defaultCacheRoot
        let loader = SigLIP2BackboneLoader(cacheRoot: cacheRoot)
        let root = try await loader.ensureWeights()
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
