import Testing
import Foundation
import CoreGraphics
import CoreVideo
import ImageIO
import UniformTypeIdentifiers
import MLXToolKit
import SigLIP2NRIQA
@testable import MLXSigLIP2IQA

/// Offline conformance checks — no weights, no Metal. Live scoring is proven in the
/// `MLXEngine Testing` app (the backbone is a ~400 MB download and evaluates quantized MLX ops).
struct SigLIP2IQATests {

    @Test func manifestIsImageQualityAndPermissive() {
        let m = SigLIP2IQAPackage.manifest
        #expect(m.capabilities == [.imageQualityScore])
        #expect(m.license.weightLicense == .apache2)
        #expect(m.license.portCodeLicense == .mit)
        #expect(m.provenance.sourceRepo == "mlx-community/siglip2-base-patch16-224-8bit")
        #expect(LicensePolicy.permissiveOnly.evaluate(m.license) == .admitted)
    }

    @Test func manifestRequirements() {
        let r = SigLIP2IQAPackage.manifest.requirements
        #expect(r.requiredBackends.contains(.metalGPU))
        #expect(r.os.minMacOS == SemanticVersion(major: 26, minor: 0, patch: 0))
        #expect(r.footprints.first?.quant == .int8)
    }

    @Test func surfaceIsTheCanonicalImageQualityDescriptor() {
        let s = SigLIP2IQAPackage.manifest.surfaces.first
        #expect(s?.capability == .imageQualityScore)
        #expect(s?.parameters.first?.kind == .image)
    }

    @Test func registrationConstructs() throws {
        let reg = SigLIP2IQAPackage.registration
        #expect(reg.manifest.capabilities == [.imageQualityScore])
        let pkg = try reg.makePackage(SigLIP2IQAConfiguration())
        #expect(pkg is SigLIP2IQAPackage)
    }

    @Test func bundledHeadWeightsAreReachable() {
        // The core vendors the 770 KB IQA head as a package resource; the wrapper depends on it.
        #expect(SigLIP2NRIQAScorerHeadProbe.headExists())
    }

    @Test func configurationCodableExcludesEnvironmentRoot() throws {
        var c = SigLIP2IQAConfiguration(maxPatches: 4)
        c.modelsRootDirectory = URL(fileURLWithPath: "/tmp/should-not-persist")
        c.weightsDirectory = URL(fileURLWithPath: "/tmp/should-not-persist-either")
        let back = try JSONDecoder().decode(SigLIP2IQAConfiguration.self, from: JSONEncoder().encode(c))
        #expect(back.maxPatches == 4)
        #expect(back.modelsRootDirectory == nil)
        #expect(back.weightsDirectory == nil)
    }

    @Test func pngDecodesToPixelBuffer() throws {
        // 32×32 solid-gray PNG generated in-memory; decode path is pure CoreGraphics (no Metal).
        let png = try #require(Self.makePNG(width: 32, height: 32))
        let image = Image(format: .png, data: png, width: 32, height: 32)
        let pb = try SigLIP2IQAPackage.decodeToPixelBuffer(image)
        #expect(CVPixelBufferGetWidth(pb) == 32)
        #expect(CVPixelBufferGetHeight(pb) == 32)
        #expect(CVPixelBufferGetPixelFormatType(pb) == kCVPixelFormatType_32BGRA)
    }

    // MARK: - Helpers

    static func makePNG(width: Int, height: Int) -> Data? {
        guard let ctx = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                                  bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        ctx.setFillColor(CGColor(gray: 0.5, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        guard let cg = ctx.makeImage() else { return nil }
        let out = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(dest, cg, nil)
        return CGImageDestinationFinalize(dest) ? out as Data : nil
    }
}

/// Probes the core bundle without evaluating any MLX op (safe under the CLI / no metallib).
enum SigLIP2NRIQAScorerHeadProbe {
    static func headExists() -> Bool {
        SigLIP2NRIQAScorer.bundledHeadWeightsURL != nil
    }
}
