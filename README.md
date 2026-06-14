# mlx-siglip2-iqa-swift

The MLXEngine **`imageQualityScore`** package over [SigLIP2 NR-IQA](https://github.com/xocialize/siglip2-nriqa-mlx-swift) — no-reference image quality assessment on Apple Silicon, the first **assessment** capability of the visual optimization tier.

Scores an `Image` 0–1 with **"restoration-pays"** semantics (low = enhancement helps, high = clean
or flat-vector content). The Layer-3 pipeline planner uses this score to decide whether restoration
pays on a given source. All model logic (SigLIP2 backbone, dequantized 8-bit load, native-scale
224² patch mean-pooling) lives in the core; this package maps the canonical
`ImageQualityScoreRequest → ImageQualityScoreResponse` contract onto it.

## Capability

| | |
|---|---|
| Capability | `imageQualityScore` |
| Input | `Image` (.png / .jpeg) |
| Output | `score` ∈ [0, 1] (+ optional subscores) |

## Weights

- **Backbone:** `mlx-community/siglip2-base-patch16-224-8bit` (pinned revision, SHA256-verified,
  ~400 MB lazy download into the engine's model store). Apache-2.0.
- **IQA head:** vendored inside the core package (770 KB, MIT; val SRCC 0.902; backbone parity
  cosine 0.9999).

## Usage

```swift
import MLXServeCore
import MLXSigLIP2IQA

let engine = MLXServeEngine()
try await engine.register(SigLIP2IQAPackage.registration, configuration: SigLIP2IQAConfiguration())

let resp = try await engine.run(ImageQualityScoreRequest(image: someImage)) as! ImageQualityScoreResponse
if resp.score < 0.78 { /* restoration pays — run imageRestore */ }
```

## Consuming it

Public + version-tagged on github.com/xocialize. Add by tagged URL:
`.package(url: "https://github.com/xocialize/mlx-siglip2-iqa-swift", from: "0.1.0")`, then import `MLXSigLIP2IQA` (the conformant `imageQualityScore` package). Builds standalone — its engine contract (`MLXToolKit`) and model-core dependencies are tagged-URL net deps, no local checkouts.

Requirements: macOS 26+ (Apple Silicon, Metal GPU). Port code MIT.
