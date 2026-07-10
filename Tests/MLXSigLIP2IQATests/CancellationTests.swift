// CancellationTests.swift — SigLIP2-IQA through the engine's CAN gate (offline, no MLX
// kernels). CAN-1/2 drive the real run() pre-cancelled (the entry checkpoint fires before
// notLoaded validation or image decode); CAN-3 is the document of record for the posture:
// the run is ONE small batched forward (224² crops → backbone+head → pooled score, self-evaled
// in the core) with no loop or stage seams — genuinely sub-second, no long-run implication
// (imageQualityScore is not a long-run capability; no ≥ 2 GB transient is declared), so the
// exemption is honest.

import Foundation
import MLXServeConformance
import MLXToolKit
import XCTest
@testable import MLXSigLIP2IQA

final class CancellationTests: XCTestCase {

    // MARK: - CAN-1 / CAN-2 — pre-cancelled run() propagation + classification

    func testCANGatePreCancelledRun() async {
        // Stub config; construction is cheap (C13) and the entry checkpoint throws before
        // validation or weights are touched, so this is offline-safe.
        let package = SigLIP2IQAPackage(configuration: SigLIP2IQAConfiguration())
        let report = await CancellationConformance.checkRun(
            package: package,
            request: ImageQualityScoreRequest(image: Image(format: .png, data: Data())))
        XCTAssertTrue(report.passed, report.summary)
    }

    // MARK: - CAN-3 — checkpoint-cadence declaration (the document of record)

    func testCANCadenceDeclaration() {
        XCTAssertFalse(CancellationConformance.longRunImplied(by: SigLIP2IQAPackage.manifest))

        let report = CancellationConformance.checkCadence(
            manifest: SigLIP2IQAPackage.manifest,
            posture: .subSecondRuns(
                reason: "one small batched forward per image (224² patch grid, one MLX eval), "
                    + "sub-second; entry checkpoint covers the only real seam"))
        XCTAssertTrue(report.passed, report.summary)
    }
}
