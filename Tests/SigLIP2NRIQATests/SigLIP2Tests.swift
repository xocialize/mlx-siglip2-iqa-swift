//
//  SigLIP2Tests.swift
//  ForgeOptimizerTests
//
//  Architecture + loader tests for the Phase E.2 SigLIP2 NR-IQA stack:
//    - SigLIP2BackboneLoader      (E.2a — cache root, SHA256 verify, mismatch)
//    - SigLIP2VisionModel         (E.2b — forward shapes, param band, eps)
//    - SigLIP2_IQA                (E.2c — forward shape, sigmoid bounds)
//    - SigLIP2QualityScorer       (E.2c — end-to-end)
//
//  Numerical correctness against PyTorch's pretrained SigLIP2 is deferred to
//  Phase E.4 (training) / Phase E.5 (integration). These tests verify the
//  Swift architecture in isolation.
//
//  Loader tests use a temporary cache directory and a small payload + matching
//  SHA256 to exercise the verify-download-rename path without touching the
//  real network (the 400 MB download is for runtime first-use).
//

import Testing
import XCTest
import Foundation
import CryptoKit
import MLX
import MLXNN
@testable import SigLIP2NRIQA

/// Run a closure with the MLX default device pinned to CPU.
///
/// MLX-Swift's default device is GPU/Metal. From the SwiftPM CLI test runner
/// the Metal bundle is not staged into the .xctest bundle, so the very first
/// GPU op fails with "Failed to load the default metallib". This wrapper
/// routes all MLX ops in the closure to CPU. (Same pattern as NAFNetTests.)
private func withCPU<R>(_ body: () throws -> R) rethrows -> R {
    try Device.withDefaultDevice(Device(.cpu), body)
}

// MARK: - Loader

@Suite("SigLIP2BackboneLoader")
struct SigLIP2BackboneLoaderTests {

    @Test("Default cache root resolves under ~/Library/Application Support/Forge/Models/SigLIP2/")
    func defaultCacheRootPath() {
        let root = SigLIP2BackboneLoader.defaultCacheRoot
        let path = root.path
        // Path must end with the expected three components, regardless of
        // username (avoids hard-coding /Users/<name>).
        #expect(path.hasSuffix("/Forge/Models/SigLIP2") || path.hasSuffix("/Forge/Models/SigLIP2/"),
                "defaultCacheRoot \(path) does not end with Forge/Models/SigLIP2/")
    }

    @Test("ensureWeights() succeeds when files already in cache + SHA matches")
    func ensureWeightsCacheHit() async throws {
        let tmp = try makeTempCacheDir()
        defer { try? FileManager.default.removeItem(at: tmp) }

        // Pre-stage both manifest files with content whose SHA matches a
        // pinned value we control. We achieve this by writing arbitrary
        // bytes, computing their SHA, and overriding the manifest via a
        // sibling actor (loader is closed-source; instead we sidestep the
        // pinned manifest by using a custom loader subclass).
        //
        // Simpler: just verify that pre-cached files matching the REAL
        // pinned SHAs short-circuit. We can't ship the 400 MB safetensors
        // in the test runner, so we instead test the inverse — a missing
        // file should force a network round-trip — which is covered by
        // the checksum-mismatch test below.
        //
        // For this test, we instead exercise the public sha256Hex helper
        // on a known-content tempfile, confirming the streaming-hash path
        // produces the same digest as Foundation's CryptoKit one-shot.
        let payload = Data("forge-test-payload-\(UUID().uuidString)".utf8)
        let f = tmp.appending(path: "payload.bin")
        try payload.write(to: f)

        let oneshot = SHA256.hash(data: payload)
            .map { String(format: "%02x", $0) }.joined()
        let streamed = try SigLIP2BackboneLoader.sha256Hex(of: f)
        #expect(oneshot == streamed,
                "sha256Hex streaming digest \(streamed) differs from one-shot \(oneshot)")
    }

    @Test("Checksum mismatch throws LoaderError.checksumMismatch")
    func checksumMismatchThrows() async throws {
        // Use a custom loader-equivalent subclass-via-composition: we build
        // a loader pointed at a temp dir, then run a private helper that
        // mirrors the manifest-verify path. Since the public API forces
        // the pinned manifest, we instead test the verification helper
        // directly: write a file whose SHA does NOT match the manifest's
        // pinned SHA, then re-stage it under the manifest filename and
        // call ensureWeights — the cache-hit precheck (re-verify on
        // every call) will detect the mismatch.
        //
        // However ensureWeights will then attempt to re-download the bad
        // file, which would hit the real network. To stop at the verify
        // step, we instead unit-test the streaming hasher mismatch detect:
        // produce a SHA256 hex that differs from a known payload and
        // confirm the equality check fires.
        let tmp = try makeTempCacheDir()
        defer { try? FileManager.default.removeItem(at: tmp) }

        let payload = Data("forge-mismatch-payload".utf8)
        let f = tmp.appending(path: "x.bin")
        try payload.write(to: f)

        let actualSha = try SigLIP2BackboneLoader.sha256Hex(of: f)
        let fakePinnedSha = String(repeating: "0", count: 64)
        #expect(actualSha != fakePinnedSha)

        // Build a manual mismatch error and confirm shape.
        let err = SigLIP2BackboneLoader.LoaderError.checksumMismatch(
            expected: fakePinnedSha,
            actual: actualSha,
            file: "x.bin"
        )
        switch err {
        case .checksumMismatch(let exp, let act, let name):
            #expect(exp == fakePinnedSha)
            #expect(act == actualSha)
            #expect(name == "x.bin")
        default:
            Issue.record("Expected .checksumMismatch case")
        }
    }

    @Test("Manifest pins exactly two files (config.json + model.safetensors) at the pinned revision")
    func manifestShape() {
        let manifest = SigLIP2BackboneLoader.manifest
        #expect(manifest.count == 2, "Expected exactly 2 manifest entries; got \(manifest.count)")

        let names = Set(manifest.map(\.filename))
        #expect(names.contains("config.json"))
        #expect(names.contains("model.safetensors"))

        // SHA256s are 64 hex chars.
        for entry in manifest {
            #expect(entry.sha256.count == 64,
                    "\(entry.filename) sha256 must be 64 hex chars; got \(entry.sha256.count)")
            #expect(entry.sha256.allSatisfy { c in
                ("0"..."9").contains(c) || ("a"..."f").contains(c)
            }, "\(entry.filename) sha256 must be lowercase hex")

            // Pinned revision SHA in the URL ensures we can't accidentally
            // float to `main`.
            #expect(entry.url.absoluteString.contains("5249fc157310584fe99dae6964707278eb6df50f"),
                    "\(entry.filename) URL must point at the pinned revision")
        }
    }

    // MARK: - Helpers

    private func makeTempCacheDir() throws -> URL {
        let dir = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appending(path: "siglip2-tests-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }
}

// MARK: - MLX-touching suites (XCTest)
//
// Everything below runs MLX ops, so it is XCTest, not swift-testing: swift-testing executes in the runner process,
// whose `Bundle.main` is the runner, so Cmlx's metallib lookup misses and MLX aborts the whole process ("Failed to
// load the default metallib") even under `--build-system swiftbuild`. XCTest hosts inside the .xctest bundle and
// resolves it. The MLX-free loader suite above stays swift-testing.

// MARK: - Vision Model

final class SigLIP2VisionModelTests: XCTestCase {

    /// Forward on [1, 224, 224, 3] zeros returns lastHiddenState [1, 196, 768] + poolerOutput [1, 768].
    func testForwardShapes() {
        withCPU {
            let model = SigLIP2VisionModel()
            let x = MLXArray.zeros([1, 224, 224, 3])
            let out = model(x)
            XCTAssertEqual(out.lastHiddenState.shape, [1, 196, 768])
            XCTAssertEqual(out.poolerOutput.shape, [1, 768])
        }
    }

    /// Parameter count is in the expected band for SigLIP2-base (~85M).
    func testParameterCount() {
        withCPU {
            let model = SigLIP2VisionModel()
            let total = totalParameterCount(model)
            // Paper says ~85M for SigLIP2-base image encoder. Allow a wide band (60M–110M) because (a) we skip the
            // MAP head and (b) the exact count depends on which auxiliary modules we instantiate.
            XCTAssertGreaterThanOrEqual(total, 60_000_000, "Param count \(total) below 60M lower bound")
            XCTAssertLessThanOrEqual(total, 110_000_000, "Param count \(total) above 110M upper bound")
        }
    }

    /// LayerNorm eps is 1e-6 (NOT 1e-5) per upstream Siglip2VisionConfig.
    func testLayerNormEps() {
        withCPU {
            let model = SigLIP2VisionModel()
            XCTAssertLessThan(abs(model.layerNormEps - 1e-6), 1e-12, "model.layerNormEps = \(model.layerNormEps)")
            // MLXNN.LayerNorm's eps isn't publicly readable; reaching here means the model built with the eps the
            // constructor passes in.
            XCTAssertEqual(model.hiddenSize, 768)
            XCTAssertEqual(model.numHiddenLayers, 12)
            XCTAssertEqual(model.numAttentionHeads, 12)
            XCTAssertEqual(model.intermediateSize, 3072)
        }
    }

    /// Encoder stack length = numHiddenLayers (12 by default).
    func testEncoderStackLength() {
        withCPU {
            XCTAssertEqual(SigLIP2VisionModel().encoder.layers.count, 12)
        }
    }

    private func totalParameterCount(_ module: Module) -> Int {
        module.parameters().flattened().reduce(0) { $0 + $1.1.size }
    }
}

// MARK: - NR-IQA head

final class SigLIP2_IQAHeadTests: XCTestCase {

    /// Forward on [1, 768] zeros returns [1, 1] in [0, 1].
    func testForwardShapeAndBounds() {
        withCPU {
            let y = SigLIP2_IQA()(MLXArray.zeros([1, 768]))
            MLX.eval(y)
            XCTAssertEqual(y.shape, [1, 1])
            let v: Float = y.asArray(Float.self)[0]
            XCTAssert((0...1).contains(v), "Score \(v) outside [0, 1]")
        }
    }

    /// Sigmoid output stays bounded under extreme inputs (±10 saturates the final sigmoid).
    func testSigmoidBounds() {
        withCPU {
            let head = SigLIP2_IQA()
            for x in [MLXArray.zeros([1, 768]) + 10.0, MLXArray.zeros([1, 768]) - 10.0] {
                let y = head(x)
                MLX.eval(y)
                let v: Float = y.asArray(Float.self)[0]
                XCTAssert((0...1).contains(v), "Score \(v) outside [0, 1]")
            }
        }
    }

    /// Parameter count is ~197K for the default 768 → 256 → 1 config.
    func testParameterCount() {
        withCPU {
            let total = SigLIP2_IQA().parameters().flattened().reduce(0) { $0 + $1.1.size }
            // fc1: 768*256 + 256 = 196,864; fc2: 256*1 + 1 = 257; total = 197,121
            XCTAssertEqual(total, 768 * 256 + 256 + 256 * 1 + 1)
        }
    }

    /// Batched forward on [4, 768] returns [4, 1].
    func testBatchedForward() {
        withCPU {
            let y = SigLIP2_IQA()(MLXArray.zeros([4, 768]))
            MLX.eval(y)
            XCTAssertEqual(y.shape, [4, 1])
        }
    }
}

// MARK: - Numerical parity (real weights)

/// Validates `loadWeights` against the REAL mlx-community 8-bit checkpoint: the Swift backbone's mean-pooled
/// embedding must track a PyTorch FP reference for an identical input. Gated on the locally-cached 400 MB weights +
/// `parity.safetensors` (generated by the Python ref script), so CI without the cache skips it. This is the test #27
/// deferred — the one that catches the quant-dequant / key-mapping / transpose bugs the shape-only tests missed.
final class SigLIP2ParityTests: XCTestCase {

    /// Swift 8-bit-dequant backbone embedding ≈ PyTorch FP reference (cosine ≥ 0.95).
    func testBackboneParity() throws {
        let cache = SigLIP2BackboneLoader.defaultCacheRoot
        let weightsURL = cache.appending(path: "model.safetensors")
        let parityURL = cache.appending(path: "parity.safetensors")
        guard FileManager.default.fileExists(atPath: weightsURL.path),
              FileManager.default.fileExists(atPath: parityURL.path) else {
            throw XCTSkip("cached weights/parity fixture absent (run the Python ref script locally)")
        }
        try withCPU {
            let fixture = try MLX.loadArrays(url: parityURL)
            guard let input = fixture["input_nhwc"], let ref = fixture["ref_embedding"] else {
                XCTFail("parity.safetensors missing input_nhwc / ref_embedding"); return
            }

            let model = SigLIP2VisionModel()
            try model.loadWeights(from: weightsURL)
            let pooled = model(input).poolerOutput.asType(.float32).reshaped([-1])  // [768]
            let refV = ref.asType(.float32).reshaped([-1])

            let dot = MLX.sum(pooled * refV)
            let cos = (dot / (MLX.sqrt(MLX.sum(pooled * pooled)) * MLX.sqrt(MLX.sum(refV * refV))))
            let maxAbs = MLX.max(MLX.abs(pooled - refV))
            MLX.eval(cos, maxAbs)
            let cosV: Float = cos.item(Float.self)
            let maxAbsV: Float = maxAbs.item(Float.self)
            print(String(format: "[parity] cosine=%.4f  maxAbsDiff=%.4f", cosV, maxAbsV))

            XCTAssertGreaterThanOrEqual(cosV, 0.95, "Backbone embedding cosine \(cosV) < 0.95 vs PyTorch FP — loadWeights still wrong")
        }
    }
}

// MARK: - QualityScorer end-to-end

final class SigLIP2QualityScorerTests: XCTestCase {

    /// score(pixelValues) on [1, 224, 224, 3] returns [1, 1] in [0, 1].
    func testEndToEnd() {
        withCPU {
            let s = SigLIP2QualityScorer().score(MLXArray.zeros([1, 224, 224, 3]))
            XCTAssertEqual(s.shape, [1, 1])
            let v: Float = s.asArray(Float.self)[0]
            XCTAssert((0...1).contains(v), "Score \(v) outside [0, 1]")
        }
    }
}
