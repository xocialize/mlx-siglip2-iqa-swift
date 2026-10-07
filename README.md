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

- **Backbone:** `mlx-community/siglip2-base-patch16-224-8bit` at the pinned revision
  `5249fc15…` (`config.json` + `model.safetensors`, ~400 MB int8; the tokenizer is never fetched).
  Apache-2.0.
- **IQA head:** vendored inside the core package (770 KB, MIT; val SRCC 0.902; backbone parity
  cosine 0.9999).

### Who downloads the backbone, and where it lives (0.4.0)

`SigLIP2IQAConfiguration` conforms to `WeightSourcing` (engine contract 1.24): one role,
`siglip2-backbone-int8`, matching only the two backbone files at the pinned revision. With a model store
attached, the **engine** downloads the backbone into the store's flat repo directory
`<store>/models--mlx-community--siglip2-base-patch16-224-8bit/` before `load()`, and the app sees a
`.downloading` phase with byte progress. `load()` then SHA256-verifies both files against the core's pinned
manifest. A file that fails the check is re-downloaded by the core, and that progress is forwarded as
`.downloading` too.

Resolution order:

1. **`weightsDirectory`** is the dev escape hatch. It wins over everything, is read as-is and never touches
   the network.
2. **The store's flat repo directory** is the canonical location. Its files are judged at their manifest
   sizes, so a wrong-sized file reads as missing and the engine fetches it again.
3. **A pre-0.4.0 in-store copy `<store>/SigLIP2/`** (where 0.1–0.3 put it) counts as present, so nothing
   downloads. The first `load()` **moves** it into (2): same volume, so it is a rename, not a copy. The
   emptied folder is then removed, and the weights end up beside the engine's marker, where the storage
   panel counts them and can delete them. If the move fails, the copy is read in place.
4. **No store attached:** the core's own cache, `~/Library/Application Support/Forge/Models/SigLIP2/`.
   The core downloads into it, as before 0.4.0, with progress forwarded.

**The cache-root decision.** An existing `defaultCacheRoot` copy is honored **only when no store is
attached**, because in that case it is the cache. With a store attached it is **re-materialized** into the
store: a one-time ~400 MB download. Honoring it there would keep the weights outside the folder the storage
panel manages, which is the store split this release removes. The pre-0.4.0 in-store copy (3) is the
opposite case. It already sits in the chosen folder on the same volume, so adopting it costs nothing and
leaves no orphan behind.

## Usage

```swift
import MLXServeCore
import MLXSigLIP2IQA

let engine = MLXServeEngine()
await engine.useModelStore(ModelStore(root: modelsFolder))   // before register(): the engine stamps the root
try await engine.register(SigLIP2IQAPackage.registration, configuration: SigLIP2IQAConfiguration())

let resp = try await engine.run(ImageQualityScoreRequest(image: someImage)) as! ImageQualityScoreResponse
if resp.score < 0.78 { /* restoration pays — run imageRestore */ }
```

## Engine lane (live first-run check)

```bash
swift build --build-system swiftbuild -c release --product siglip2-iqa-smoke
.build/out/Products/Release/siglip2-iqa-smoke engine <image.png> --store <EMPTY dir>
```

The lane drives the real `MLXServeEngine` (register → prepare → run). It samples the preparation phases
while `prepare()` runs and lists what landed in the store. Measured on 2026-10-06 against a fresh scratch
store: `registering → downloading → prewarming → loading → ready`, with `.downloading` seen across 1,835
samples reaching 1.0. Both files landed flat with the pinned SHA256s, plus the marker, and the second run
needed no download. The adopted legacy copy, the explicit `--weights` directory and the no-store path all
give the same score (0.837035 on `fixtures/boogu-edit-cabin-768.png`).

## Consuming it

Public + version-tagged on github.com/xocialize. Add by tagged URL:
`.package(url: "https://github.com/xocialize/mlx-siglip2-iqa-swift", from: "0.4.0")`, then import `MLXSigLIP2IQA` (the conformant `imageQualityScore` package). Builds standalone — its engine contract (`MLXToolKit`) and model-core dependencies are tagged-URL net deps, no local checkouts.

Requirements: macOS 26+ (Apple Silicon, Metal GPU). Port code MIT.
