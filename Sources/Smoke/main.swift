// siglip2-iqa-smoke — the package's engine lane: the real MLXServeEngine, register → prepare → run, with the
// preparation phases sampled while prepare() runs. This is where first-run materialization is proven live: point
// --store at an EMPTY directory and the engine must report `.downloading` and land the backbone in the store's flat
// repo directory before load().
//
//   siglip2-iqa-smoke engine <image.png> [--store ROOT | --weights DIR] [--patches N]
//
// Build with `swift build --build-system swiftbuild --product siglip2-iqa-smoke` (only swiftbuild stages MLX's
// metallib) and run the binary from .build.
import Foundation
import MLXServeCore
import MLXSigLIP2IQA
import MLXToolKit

/// Distinct phase kinds seen while prepare() ran, plus the download fractions.
@MainActor final class PhaseLog {
    var kinds: [String] = []
    var maxDownloadFraction = 0.0
    var downloadSamples = 0

    func record(_ phase: PreparePhase) {
        let kind: String
        switch phase {
        case .idle: kind = "idle"
        case .registering: kind = "registering"
        case .prewarming: kind = "prewarming"
        case .downloading(let f, _):
            kind = "downloading"
            downloadSamples += 1
            maxDownloadFraction = max(maxDownloadFraction, f)
        case .loading: kind = "loading"
        case .ready: kind = "ready"
        case .failed(let why): kind = "failed(\(why))"
        @unknown default: kind = "unknown"
        }
        if kinds.last != kind { kinds.append(kind) }
    }
}

func runEngine(_ a: [String]) async throws {
    func opt(_ k: String) -> String? { a.firstIndex(of: k).map { a[$0 + 1] } }
    guard let imagePath = a.first else { throw SmokeError.usage }
    let store = opt("--store").map { URL(fileURLWithPath: $0, isDirectory: true) }
    let config = SigLIP2IQAConfiguration(maxPatches: opt("--patches").flatMap(Int.init) ?? 8,
                                         weightsDirectory: opt("--weights").map { URL(fileURLWithPath: $0) })
    let engine = MLXServeEngine()
    await engine.useModelStore(ModelStore(root: store))
    let id = try await engine.register(SigLIP2IQAPackage.registration, configuration: config)
    let needs = await engine.needsDownload(.imageQualityScore)

    let log = await PhaseLog()
    let sampler = Task { @MainActor in
        while !Task.isCancelled {
            log.record(engine.preparation.phase(for: .imageQualityScore))
            try? await Task.sleep(nanoseconds: 10_000_000)
        }
    }
    let t0 = Date()
    _ = try await engine.prepare(.imageQualityScore, package: id)
    let tPrep = Date().timeIntervalSince(t0)
    try? await Task.sleep(nanoseconds: 50_000_000)   // let the final phase land
    sampler.cancel()

    let image = Image(format: .png, data: try Data(contentsOf: URL(fileURLWithPath: imagePath)))
    let t1 = Date()
    guard let resp = try await engine.run(ImageQualityScoreRequest(image: image), package: id) as? ImageQualityScoreResponse
    else { throw SmokeError.badResponse }
    let tRun = Date().timeIntervalSince(t1)

    let kinds = await log.kinds, maxF = await log.maxDownloadFraction, samples = await log.downloadSamples
    print("phases: \(kinds.joined(separator: " → "))")
    print(String(format: "downloading: %@ (%d samples, max fraction %.3f)", samples > 0 ? "SEEN" : "not seen", samples, maxF))
    if let store {
        let repoDir = ModelStore(root: store).directory(for: SigLIP2IQAConfiguration.repo)!
        let files = (try? FileManager.default.contentsOfDirectory(atPath: repoDir.path).sorted()) ?? []
        print("store repo dir \(repoDir.lastPathComponent): \(files.joined(separator: ", "))")
        let legacy = store.appending(path: SigLIP2IQAConfiguration.legacyStoreFolder).path
        print("legacy <store>/SigLIP2 present: \(FileManager.default.fileExists(atPath: legacy) ? "yes" : "no")")
    }
    print(String(format: "OK engine score %.6f | needsDownload %@ | prepare %.2f s run %.3f s",
                 resp.score, needs ? "yes" : "no", tPrep, tRun))
}

enum SmokeError: Error { case usage, badResponse }

let args = Array(CommandLine.arguments.dropFirst())
do {
    switch args.first {
    case "engine": try await runEngine(Array(args.dropFirst()))
    default: throw SmokeError.usage
    }
} catch SmokeError.usage {
    print("usage: siglip2-iqa-smoke engine <image.png> [--store ROOT | --weights DIR] [--patches N]")
    exit(2)
} catch {
    print("FAIL: \(error)")
    exit(1)
}
