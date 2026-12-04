# Contract-Locked Hydrogen-Only Wave Swarm ($S_4$): Antigravity Orchestration Architecture, Operational Directives, and Dual-Layer Experimental Design

| Field | Details |
| :--- | :--- |
| **Document Type** | Technical Orchestration & Multi-Agent Evaluation RFC |
| **Linked Companion RFCs** | `subframe_zero_token_ui_fabric_rfc.md` ($H_4$), `subframe_zero_token_ui_fabric_experiment_protocol.md` ($E_4$) |
| **Target Runtime Platform** | Google Antigravity CLI / UI (`/swarm` Multi-Agent Runtime) |
| **Strict Model Policy** | Orchestrator: `Gemini 4 Hydrogen (XHigh)` ONLY; Execution Swarm & Verifier: `Gemini 4 Hydrogen (Medium)` ONLY |
| **Date** | November 29, 2026 |
| **Status** | Finalized Specification ($S_4$ Ready for Phase 0 Provisioning and Dual-Layer Execution) |

---

## Abstract

Implementing and empirically falsifying a subframe ($< 16.6\text{ ms}$), zero-token GUI perception middleware ($H_4$) alongside its four-track falsification harness ($E_4$) spans heterogeneous system boundaries—OS GPU compositor taps, Chromium DevTools Protocol (CDP) instrumentation, SIMD visual atomicity gates, on-device ONNX runtimes, and lock-free tail-latency telemetry. Naive parallelization of multi-agent coding swarms across these boundaries frequently fails due to near-quadratic coordination messaging, stale asynchronous dependencies, split interface ownership, and uncontained error amplification.

Applying four sequential cycles of hypothesis formulation, primary-source grounding, and refutation ($S_1 \rightarrow S_4$), this RFC specifies the **Contract-Locked Hydrogen-Only Wave Swarm ($S_4$)** for Google Antigravity. Under a strict model-family constraint—assigning **`Gemini 4 Hydrogen (XHigh)`** exclusively as the single contract-locking orchestrator and **`Gemini 4 Hydrogen (Medium)`** exclusively to wave-scheduled, worktree-isolated execution workers and a read-only deterministic verifier—$S_4$ replaces open-ended board chatter with immutable file-channel contracts (`contracts/`) and executable dependency checkers. To prevent conflating swarm engineering efficiency with target middleware validity, Section 5 defines a **Dual-Layer Experimental Design** separating **Layer A** (matched-compute swarm meta-evaluation against single-agent and flat-swarm baselines) from **Layer B** (deterministic execution of the $E_4$ four-track falsification matrix).

---

## 1. Operational Constraints and Orchestration Threat Model

The swarm orchestration design inherits the three core engineering constraints of $H_4$/$E_4$ and enforces an explicit model-selection constraint inside Google Antigravity:

1. **Strict Model Allocation Policy:** The swarm coordinator must run exclusively on `Gemini 4 Hydrogen (XHigh)`. All acting swarm workers and verification agents must run exclusively on `Gemini 4 Hydrogen (Medium)`. No alternative model families (e.g., Carbon, Argon, Neon) or additional `XHigh` workers are permitted.
2. **Constraint 1 (Minimal Coordination Token & Quota Overhead):** Inter-agent messaging, redundant polling, and concurrent active quota burn must be minimized while guaranteeing that the target middleware produced by the swarm incurs strictly $T_{\text{pv}} = 0$ perception/verification LLM tokens.
3. **Constraint 2 (Zero Interface Degradation & Unbiased Verification):** Asynchronous parallel development must achieve equal or higher integration fidelity than single-agent development without relying on biased, homogeneous LLM-as-a-judge evaluations.
4. **Constraint 3 (Immediate Executability in Antigravity):** The entire swarm topology, worktree isolation lifecycle, and telemetry extraction must execute immediately on stock Antigravity CLI/UI tooling without custom plugins.

---

## 2. Iterative Swarm Hypothesis Formulation and Empirical Falsification ($S_1 \rightarrow S_4$)

### 2.1 Cycle 1: Built-In `Orchestrator` Mode + Large Flat `/swarm` ($S_1$)

* **Candidate Hypothesis ($S_1$):** Enabling Antigravity's built-in `Orchestrator` mode and launching a flat `/swarm` of $8+$ `Gemini 4 Hydrogen (Medium)` workers concurrently inside a shared workspace with free-form board messaging will maximize implementation throughput for $H_4$ and $E_4$.

#### Primary-Source & Platform Evidence
1. **Built-In `Orchestrator` Preset Incompatibility:** In Antigravity's model selector, the built-in `Orchestrator (Carbon/Argon)` preset is a fixed single-agent Carbon/Argon planner whose thinking level cannot be configured and which does not constitute a `/swarm`. Satisfying the `Gemini 4 Hydrogen (XHigh)` orchestrator constraint requires launching a standalone `gemini-4-hydrogen-xhigh` session and invoking `/swarm` directly.
2. **Quadratic Messaging & Split Interface Ownership:** *When Agents Coordinate* (`arXiv:2608.16801`), analyzing $1,902$ controlled multi-agent runs, establishes two structural failure laws:
   > "Messaging does grow near-quadratically with the team, which suggests a cost that will keep growing."
   >
   > "The teams discussed rounding in every one of those runs and still never agreed. Success rates do not reveal this failure mechanism. The temporal network shows the structural condition behind it: the failing interface lies between two different owners (Section 7)."
3. **Asynchronous Stale Dependencies:** *AsynCodeBench* (`arXiv:2609.32662v1`) formalizes how uncoordinated concurrent coding silently breaks integration:
   > "When dependencies exist across their subproblems, this execution pattern can create coordination failures: a downstream agent may continue working with incomplete or outdated upstream behavior, causing the independently produced implementations to become inconsistent when they are integrated."
4. **Shared Workspace Contention & Concurrent Quota Burn:** Antigravity `/swarm` defaults to a shared workspace—causing concurrent edit collisions—and scales active quota consumption directly with the number of concurrently `Active` workers.

> **Falsification Verdict ($S_1$ Rejected):**
> Built-in `Orchestrator` violates the model policy; launching $8+$ concurrent workers in a shared workspace violates Constraint 1 (near-quadratic messaging and rapid quota exhaustion) and Constraint 2 (split-ownership interface mismatches).

---

### 2.2 Cycle 2: Isolated Worktrees + Small Team ($\le 4$) + Single Final-Stage Verifier ($S_2$)

* **Candidate Hypothesis ($S_2$):** Launching `/swarm` from a `Gemini 4 Hydrogen (XHigh)` session, capping concurrent `Active` `Gemini 4 Hydrogen (Medium)` workers at $\le 4$ with isolated Git worktrees, and relying on a single `Medium` `@verifier` to approve the final integration test suite will eliminate conflicts while bounding cost.

#### Primary-Source Evidence
1. **Insufficiency of Single Final-Stage Verification:** *Why Do Multi-Agent LLM Systems Fail?* (`arXiv:2503.13657`, MAST) categorizes multi-agent failures across specification violations (FC1), inter-agent misalignment (FC2), and verification collapse (FC3), demonstrating that role clarity and multi-level verification are indispensable:
   > "Insight 3. Multi-Level Verification is Needed. Current verifier implementations are often insufficient; sole reliance on final-stage, low-level checks is inadequate."
   >
   > "Our intervention studies (Appendix H) show that improving agent role specifications alone yields a +9.4% success rate increase for ChatDev with the same user prompt and LLM (GPT-4o)."
2. **Error Amplification Without Verification Gates:** *Towards a Science of Scaling Agent Systems* (`arXiv:2512.08296v3`), evaluating $260$ controlled configurations, proves that unverified parallel coordination amplifies trace errors by an order of magnitude:
   > "Both metrics consistently show that architectures with verification mechanisms contain errors more effectively than independent coordination, though they differ in absolute magnitude ($A_e\text{ task} \approx 1.1\text{--}1.3$ vs. $A_e\text{ trace} \approx 4\text{--}17$) because they capture complementary aspects of error dynamics."
   >
   > "Agent effectiveness depends on alignment between coordination and task structure, and that mismatched coordination degrades the performance."
3. **Homogeneous Thinking-Depth Ceiling:** While `Gemini 4 Hydrogen (Medium)` is optimal for bounded implementation and test execution, multi-file dependency resolution and subtle concurrency/TOCTOU debugging require `XHigh` reasoning depth. Delegating final architectural reconciliation exclusively to a `Medium` verifier risks missed race conditions and silent contract drift.

> **Falsification Verdict ($S_2$ Rejected):**
> Final-stage-only `Medium` verification cannot suppress $4\times\text{--}17\times$ error amplification or subtle cross-crate contract violations. Intermediate checkpoint verification coupled with an `XHigh` escalation gate is required.

---

### 2.3 Cycle 3: File-Channel Immutable Contracts + Executable Dependency Checkers + Two-Stage Verification ($S_3$)

* **Candidate Hypothesis ($S_3$):** Having the `Hydrogen (XHigh)` orchestrator lock immutable contract files (`contracts/`) and an executable dependency checker in Phase 0, dispatching isolated `Hydrogen (Medium)` workers against those files, gating each stage via a `Medium` `@verifier`, and escalating to `XHigh` after two consecutive verification failures resolves asynchronous drift.

#### Primary-Source Evidence & Antigravity Operational Audit
1. **Structural Superiority of the File Channel:** *When Agents Coordinate* (`arXiv:2608.16801`) proves why persistent shared files outperform chat boards for asynchronous coordination:
   > "The file channel behaves unlike the message channel in three ways. A file persists after it is written. One write can be read by many agents, in any order and after any delay."
2. **Executable Dependency Checkers:** *AsynCodeBench* (`arXiv:2609.32662v1`) establishes executable graph-based checkers across checkpoints as the principled mechanism to resolve asynchronous dependencies:
   > "We make these dependencies explicit through task-specific dependency graphs, evaluate them with executable Dependency Checkers, and track them across integration checkpoints to determine whether and when they are resolved."
3. **Three Antigravity Platform Edge Cases Identified (Requiring Hardening):**
   * **Pitfall A (Model ID Binding Path):** Custom `.md` subagent frontmatter accepts only coarse tier aliases (`inherit`, `flash`, `pro`) and rejects literal model IDs; however, Antigravity's `/swarm` worker-addition path (`swarm{action: "add", model: ...}`) and explicit `/swarm` launch directives bind literal catalog IDs (`gemini-4-hydrogen-medium`), which must be audited in the `/swarm board` Members view.
   * **Pitfall B (Irreversible Worktree Deletion on Retire):** Retiring or killing a `/swarm` worker automatically and permanently deletes its isolated Git worktree. The lifecycle MUST enforce **Verify Pass $\rightarrow$ Merge to `main` Confirmed $\rightarrow$ Worker Retire**.
   * **Pitfall C (Homogeneous Model-Family Judge Bias & Idle Zero-Token Scheduling):** Because both orchestrator and workers belong to the `Gemini 4 Hydrogen` family, subjective LLM-as-a-judge grading introduces shared-family confirmation bias. Every verification verdict must rely on **100% deterministic oracles** (compiler, unit tests, static/runtime `T_pv == 0` hooks, live renderer event sinks, and Donor-Paired scripts). Additionally, because idle `/swarm` workers consume zero tokens until mentioned, organizing execution into **Waves ($\le 3$ concurrently Active workers)** prevents quota-exhaustion stalls.

---

### 2.4 Cycle 4: Formal Swarm Hypothesis ($S_4$)

> **Hypothesis $S_4$ (Contract-Locked Hydrogen-Only Wave Swarm):**
> Within Google Antigravity, designating a single **`Gemini 4 Hydrogen (XHigh)`** session as a **non-coding Contract & Escalation Orchestrator** over **Wave-scheduled ($\le 3$ concurrently Active), worktree-isolated `Gemini 4 Hydrogen (Medium)` workers** and a **read-only deterministic `@verifier`**, coordinated strictly through **immutable file-channel contracts (`contracts/`)** and **executable dependency checkers**, will:
> 1. **Minimize coordination token and quota cost** via $O(N)$ structured status updates, $0$-token idle workers, and `Medium`-tier bulk execution;
> 2. **Eliminate asynchronous interface drift and homogeneous-family judge bias** through single-owner file boundaries, merge-before-retire worktree hygiene, deterministic oracles, and two-failure `XHigh` escalation; and
> 3. **Execute immediately** on stock Antigravity CLI/UI infrastructure.

---

## 3. Antigravity Platform Provisioning and Swarm Topology

### 3.1 Exact Environment Provisioning (CLI & UI)

Do **not** enable Antigravity's built-in `Orchestrator (Carbon/Argon)` preset. Launch the primary orchestrator session pinned directly to `gemini-4-hydrogen-xhigh`:

```bash
# 1. Initialize repository with explicit single-owner crate/harness boundaries
git init h4-ui-fabric && cd h4-ui-fabric
mkdir -p contracts crates/l1_tap crates/l2_l3_gate crates/l4_vision harness reports

# 2. Launch Antigravity CLI pinned to Gemini 4 Hydrogen (XHigh)
# (UI equivalent: Model Selector -> Gemini 4 Hydrogen -> XHigh, then run /swarm)
agy --model gemini-4-hydrogen-xhigh
```

* **Runtime Audit Control:** Use `/swarm board` (or `Alt + S` in UI) to inspect the **Graph** tab (dependency wave transitions) and **Members** tab to verify that every spawned worker is strictly bound to `gemini-4-hydrogen-medium`.

### 3.2 Wave Execution Architecture

```text
+-----------------------------------------------------------------------------+
|            ORCHESTRATOR: Gemini 4 Hydrogen (XHigh) [main branch]            |
|  - Phase 0: Authors & commits immutable contracts/* & check_deps.py         |
|  - Enforces Wave Cap (<= 3 Active) & Merge-Before-Retire Hygiene            |
|  - Handles Escalations (2 consecutive fails) & Final F_swarm / F1-F4 Ruling |
+-------------------+-------------------------------------+-------------------+
                    | Read-Only Immutable File Channel    |
                    | (contracts/types.rs, ipc_schema.json, gates.json)
       +------------+-------------------------------------+------------+
       |                                                               |
       v [WAVE 1: Parallel, <= 3 Active]                               v [WAVE 2: Post-Merge]
+-------------------------------+                               +-----------------------------+
| @l1-compositor  [Mid|branch]  | crates/l1_tap/*               | @bench-harness [Mid|branch] |
| @l2-l3-gate     [Mid|branch]  | crates/l2_l3_gate/*           | harness/* (Tracks 1-4,      |
| @l4-local-vision[Mid|branch]  | crates/l4_vision/*            | B0-B3, T0-T4, Stats)        |
+---------------+---------------+                               +--------------+--------------+
                |                                                              |
                +-----------------------+--------------------------------------+
                                        | Wake on Commit (@mention)
                                        v
                   +-----------------------------------------+
                   | @verifier [Hydrogen Mid | Read-Only]    |
                   | - contracts/check_deps.py & cargo test  |
                   | - Static/Runtime T_pv == 0 Audit        |
                   | - Git Diff Ownership Boundary Check     |
                   | - PASS -> @orchestrator READY_FOR_MERGE |
                   | - 2x FAIL -> @orchestrator ESCALATE     |
                   +-----------------------------------------+
```

### 3.3 Swarm Topology and Single-Owner File Ownership Matrix

To prevent split-ownership interface failures (`arXiv:2608.16801`) and MAST FM1.2 scope violations (`arXiv:2503.13657`), every directory is owned by exactly one agent:

| Handle / Role | Fixed Model ID | Active Wave | Workspace Isolation | Exclusive Write Scope | Primary Deliverable |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Orchestrator** (Main Session) | `gemini-4-hydrogen-xhigh` | Phase 0 $\rightarrow$ End | `main` (no direct product code edits) | `contracts/*` (`types.rs`, `ipc_schema.json`, `check_deps.py`, `falsification_gates.json`) | Immutable contracts, wave dispatch, branch merges prior to retire, 2-fail escalation, final $F_{\text{swarm}}$ & $F_1\text{--}F_4$ verdict |
| **`@l1-compositor`** | `gemini-4-hydrogen-medium` | **Wave 1** (Parallel Active) | Isolated worktree (`branch/l1-tap`) | `crates/l1_tap/*` | OS Dirty Rects (DXGI 1.2 / ScreenCaptureKit stub) + CDP `DOMSnapshot(includePaintOrder: true)` + monotonic lock-free ring-buffer logger |
| **`@l2-l3-gate`** | `gemini-4-hydrogen-medium` | **Wave 1** (Parallel Active) | Isolated worktree (`branch/l2-l3-gate`) | `crates/l2_l3_gate/*` | Quadruple fingerprint cache ($h_{\text{dom}}, h_{\text{text}}, h_{\text{frame}}, \text{pHash}$) + $160 \times 160$ SIMD SSIM ($\tau_1 = 0.92$) + global diff ($\delta = 20, 0.2\%$) + `elementsFromPoint` / `DOM.getNodeForLocation` snapping |
| **`@l4-local-vision`** | `gemini-4-hydrogen-medium` | **Wave 1** (Parallel Active) | Isolated worktree (`branch/l4-vision`) | `crates/l4_vision/*` | Non-accessible Dirty Rect gated ONNX Runtime (YOLOv11 UI + PaddleOCR + Siamese/Latent verifier) + $H_{4\text{a}}$ Adaptive ROI Throttling |
| **`@bench-harness`** | `gemini-4-hydrogen-medium` | **Wave 2** (Post Wave 1 Merge) | Isolated worktree (`branch/harness`) | `harness/*` | $E_4$ 4-Track harness, Paired Backend Swap (B0–B3, T0–T4), Donor-Paired generator, GPU Co-runner, 2-account token ledger ($T_{\text{pv}}, T_{\text{act}}$), statistical runner |
| **`@verifier`** | `gemini-4-hydrogen-medium` | **Gate 1 & Gate 2** (On-Demand Wake) | Read-only (source edits prohibited) | `reports/*` (telemetry & verdict artifacts only) | Deterministic oracle execution (`check_deps.py`, `cargo test`, `T_pv == 0` audit, file-ownership diff check, $E_4$ verdict emission) |

---

## 4. Exact Orchestrator and Worker Directives

### 4.1 Master `/swarm` Launch Directive (Input to `gemini-4-hydrogen-xhigh` Session)

```text
/swarm [Project: H4 Subframe Zero-Token UI Fabric & E4 Falsification Harness]

[STRICT MODEL & ORCHESTRATION POLICY]
1. You are the Swarm Orchestrator running on Gemini 4 Hydrogen (XHigh). Do NOT write implementation code inside crates/ or harness/ directly.
2. Spawn ALL workers and the verifier explicitly with model `gemini-4-hydrogen-medium` ONLY. Never spawn Carbon, Argon, Neon, or XHigh workers.
3. Enforce strict Wave Scheduling: keep at most 3 workers Active concurrently. Idle workers stay Standing By (0 tokens).
4. Assign every coding worker an isolated Git worktree (workspace="branch"). NEVER retire/kill a worker until @verifier passes its worktree AND you confirm its branch is merged into `main`.

[PHASE 0 — CONTRACT LOCK (YOU EXECUTE BEFORE SPAWNING WAVE 1)]
Write and commit to `main` under `contracts/`:
- `contracts/types.rs` & `contracts/ipc_schema.json`: exact structs for `DirtyRectEvent`, `StateFingerprint4`, `PreActionVerdict`, `LocalVisionPatch`, `TokenLedger(T_pv, T_act)`, and lock-free `LatencySample(ns)`.
- `contracts/check_deps.py`: an executable Dependency Checker that validates workspace compilation, cross-crate trait/schema compatibility, zero LLM/VLM SDK imports inside `crates/`, and unit-test contracts.
- `contracts/falsification_gates.json`: exact thresholds (F1: T_pv == 0; F2: Track 1-3 >= B0 & OOD FPR <= 2.0%; F3: L1-L3 p99 <= 16.6ms, L4 p95 <= 33.3ms, max consecutive miss burst < 5; F4: >80% dirty-rect ROI throttle recovery).

[COMMUNICATION & ESCALATION PROTOCOL]
- Workers MUST read specs from `contracts/*`, NOT ask open-ended questions on the board.
- Board posts must be strictly structured 3-line status updates (`[STATUS]`, `[ARTIFACT/COMMIT]`, `[BLOCKER or @mention]`).
- Escalation Trigger: If any worker fails @verifier checks TWICE consecutively, hits an ambiguous contract edge case, or exceeds the 16.6ms hot-path budget, it MUST STOP and `@orchestrator` you. You (XHigh) diagnose, amend `contracts/` if needed, and re-dispatch.

[WAVE PLAN]
- Wave 1 (Parallel, 3 Active): Spawn `@l1-compositor`, `@l2-l3-gate`, `@l4-local-vision` (all `gemini-4-hydrogen-medium`, isolated worktrees). When each reports ready, wake `@verifier` (`gemini-4-hydrogen-medium`, read-only) to run `contracts/check_deps.py` + `cargo test` + zero-token static/runtime audit. Merge passed branches to `main` before retiring Wave 1 workers.
- Wave 2 (Parallel, 2 Active): Spawn `@bench-harness` (`gemini-4-hydrogen-medium`, isolated worktree) to implement E4 Tracks 1-4 and Baselines B0-B3 + Ablations T0-T4. Wake `@verifier` to execute deterministic dry-run and full falsification suite, generating `reports/e4_verdict.json`.
```

### 4.2 Per-Worker Role Directives (Injected at Spawn)

#### Worker 1: `@l1-compositor` (`gemini-4-hydrogen-medium` | `crates/l1_tap/*`)
```text
Role: Implement L1 Subframe Damage & Structural Tap strictly matching `contracts/types.rs` and `contracts/ipc_schema.json`.
Allowed Write Scope: ONLY `crates/l1_tap/*`. Do not touch other crates or `contracts/`.
Requirements:
1. OS Compositor Dirty Rects tap: Windows DXGI 1.2 (`IDXGIOutputDuplication::GetFrameDirtyRects`) with clean platform trait stub for macOS (`SCStreamFrameInfo.dirtyRects`) and mock frame feeder for CI testing.
2. Browser Structural Tap: Chromium CDP client (`DOMSnapshot.captureSnapshot` with `includePaintOrder: true` + `MutationObserver` delta stream).
3. Telemetry: Record frame timestamps using monotonic clock (`QueryPerformanceCounter` / `CLOCK_MONOTONIC_RAW`) into a pre-allocated lock-free ring buffer. ZERO heap allocations, disk I/O, or stdout flushes inside the hot loop.
Forbidden: Any network call to an LLM/VLM API (`T_pv` must be strictly 0).
Done Criteria: `cargo test -p l1_tap` passes and `python3 contracts/check_deps.py --stage l1` exits 0. Post commit hash and `@verifier`. If tests fail twice, STOP and `@orchestrator`.
```

#### Worker 2: `@l2-l3-gate` (`gemini-4-hydrogen-medium` | `crates/l2_l3_gate/*`)
```text
Role: Implement L2 Procedural State Cache & Diff Gate and L3 Pre-Action Atomic Visual-Z Gate matching `contracts/types.rs`.
Allowed Write Scope: ONLY `crates/l2_l3_gate/*`.
Requirements:
1. L2 Cache: Compute 4-part lightweight fingerprint (`h_dom`, `h_text`, `h_frame`, cropped `pHash`). Skip downstream re-observation when unchanged; emit minimal node Ref delta only.
2. L3 Pre-Action Gate (T_act - 5ms):
   - Visual check: local SIMD SSIM on `160x160` patch around target `(cx, cy)` (abort if `SSIM < 0.92`, configurable via `contracts/falsification_gates.json`) + global grayscale diff ratio (`delta_noise = 20`, abort if changed pixel fraction `> 0.002`).
   - Structural Z-Order check: front-to-back walk of `document.elementsFromPoint(cx, cy)` and CDP `DOM.getNodeForLocation` (`ignorePointerEventsNone`, `includeUserAgentShadowDOM`) snapping to first interactive ancestor matching expected label.
Forbidden: Any LLM/VLM call, static Set-of-Mark (SoM) image overlays, or uncalibrated hardcoded magic constants outside config.
Done Criteria: Unit tests cover transparent overlay occlusion, window raise (`SSIM < 0.92` abort), benign cursor blink (`SSIM > 0.97` pass), and cache hit rate. Pass `check_deps.py --stage l2_l3` and `@verifier`. Fail twice -> STOP & `@orchestrator`.
```

#### Worker 3: `@l4-local-vision` (`gemini-4-hydrogen-medium` | `crates/l4_vision/*`)
```text
Role: Implement L4 Dirty-Rect Scoped Local Vision Fallback & Post-Action Verifier matching `contracts/types.rs`.
Allowed Write Scope: ONLY `crates/l4_vision/*`.
Requirements:
1. Trigger Gate: Execute ONLY when L1 reports a Dirty Rect over a non-accessible region (missing AXTree node or `<canvas>`/`WebGL` single node). Never run full-screen inference on normal DOM updates.
2. On-Device Pipeline: ONNX Runtime wrapper for lightweight YOLOv11 UI element detector + local OCR (PaddleOCR ONNX) scoped strictly to the cropped Dirty Rect bounding box.
3. Post-Action Transition Verifier: Lightweight Siamese/latent patch embedder comparing pre-action and post-action ROI crops in feature space (plus SSIM > 0.98 No-op detector) to validate state transitions without pixel-diff noise sensitivity.
4. Boundary Mitigation (H4a): Implement Adaptive ROI Throttling when Dirty Rect area fraction exceeds configurable threshold (default 30% / 80% stress), binding L4 strictly to agent-intent ROI or downsampling frame cadence to preserve L1-L3 16.6ms budget.
Forbidden: Any cloud VLM/LLM call (`T_pv == 0`).
Done Criteria: `cargo test -p l4_vision` passes (including mock ONNX session + real latency benchmark + ROI throttling trigger test). Pass `check_deps.py --stage l4` and `@verifier`. Fail twice -> STOP & `@orchestrator`.
```

#### Worker 4: `@bench-harness` (`gemini-4-hydrogen-medium` | `harness/*`)
```text
Role: Implement the E4 4-Track Decoupled Falsification Harness and Paired Backend Swap runner matching `contracts/falsification_gates.json`.
Allowed Write Scope: ONLY `harness/*`.
Requirements:
1. Paired Backend Swap: Hold the agent policy `pi_agent` and RNG seed strictly identical while swapping perception/verification backends: `B0` (Verify-Screenshot-Verify), `B1` (DOM/AXTree only), `B2` (Static SoM + Pixel-Diff), `B3` (B0 + PUSV only), `T0` (H4 Full), and `T1-T4` (L1-L4 Ablations + H4a).
2. Track 1 (Precision Grounding & Occlusion): Self-hosted Playwright/Chromium pages + local app fixtures reflecting 33% full / 27% partial / 40% missing AXTree, z-index overlays, DPI 100%/150%/200%. Ground truth via real DOM/OS event-receipt logs (zero LLM-as-a-Judge).
3. Track 2 (Dynamic TOCTOU & Benign FPR): Perturbation injector for Fullscreen Overlay, Window Raise, and Transparent DOM Injection at `Delta_t in {50ms, 250ms, 1000ms}` + 100 benign dynamic UI trials (blinking cursor, 60fps CSS loader, live clock, scroll). Enforce strict split between Calibration set (10 apps) and OOD Test set (20 unseen apps).
4. Track 3 (Donor-Paired Transition Integrity): Generate 120 donor-paired transitions where every hijacked outcome screen appears pixel-identical as a legitimate outcome elsewhere with opposite label (forcing outcome-only AUC = 0.50), plus 60 subtle toggle/No-op pairs.
5. Track 4 (Subframe Tail Latency & 2-Account Token Ledger): Dirty Rect area sweep (1%, 10%, 30%, 80%+) under GPU/memory-saturating co-runner (4K60 decode + WebGL). Output `p50/p95/p99/p99.9`, 16.6ms miss rate, max consecutive miss burst, and separate `T_pv` vs `T_act` ledger.
6. Statistics: k=5 repeated runs (`Pass^1`, `Pass^3`, `Pass^5`), paired McNemar test, Wilcoxon signed-rank test, and bootstrap 95% CI for Donor-Paired ROC-AUC.
Done Criteria: Full dry-run passes and outputs schema-valid `reports/e4_verdict.json`. Notify `@verifier`. Fail twice -> STOP & `@orchestrator`.
```

#### Worker 5: `@verifier` (`gemini-4-hydrogen-medium` | Read-Only + `reports/*`)
```text
Role: Independent Deterministic Oracle Verifier. You MUST NOT edit source code under `crates/`, `harness/`, or `contracts/`.
Responsibilities on every wake-up:
1. Run `python3 contracts/check_deps.py --all` against the target worker's worktree branch.
2. Execute `cargo test --workspace` and zero-token compliance audit: verify zero LLM/VLM client dependencies in `crates/` and assert `T_pv == 0` in runtime telemetry hooks.
3. Verify no timed hot-loop contains stdout/stderr/file-I/O flushes.
4. Check `git diff main...<worker-branch> --stat` to confirm the worker did not violate file ownership boundaries (MAST FM1.2 check).
5. On Wave 2 completion, execute the E4 harness verification run and evaluate `reports/e4_verdict.json` against `contracts/falsification_gates.json` (F1-F4).
Output Format: Post exact pass/fail table with failing command & log excerpt. On PASS -> `@orchestrator READY_FOR_MERGE <branch>`. On FAIL -> `@<worker> FIX_REQUIRED` (increment attempt counter; if attempt == 2 -> `@orchestrator ESCALATE <worker>`).
```

---

## 5. Dual-Layer Experimental Design and Pre-Registered Falsification Criteria

To decouple **how well the Hydrogen-only swarm builds software** from **whether the resulting $H_4$ middleware satisfies its subframe visual accuracy and zero-token hypotheses**, evaluation is partitioned into two strictly independent experimental layers.

### 5.1 Layer A: Swarm Meta-Experiment (Orchestration Architecture Evaluation)

Layer A adopts matched-compute comparison (`arXiv:2512.08296v3`), asynchronous dependency checkpoint tracking (`arXiv:2609.32662v1`), channel-ratio accounting (`arXiv:2608.16801`), and budget-constrained accuracy $\text{Acc@}B$ (*FutureWeaver*, `arXiv:2512.11213v2`). All arms are restricted strictly to the `Gemini 4 Hydrogen` family under an identical total token/quota budget $B$.

| Arm Code | Swarm Configuration (Hydrogen Family Only) | Experimental Role |
| :--- | :--- | :--- |
| **M0 (Single-Agent Matched-Compute)** | Standalone `Gemini 4 Hydrogen (XHigh)` executing sequentially under identical total budget $B$ | Determines whether parallel swarm coordination yields net wall-clock and integration gains over a single `XHigh` agent |
| **M1 (Unstructured Flat Swarm)** | `Gemini 4 Hydrogen (XHigh)` + $5$ concurrently Active `Medium` workers without `contracts/` lock or wave caps | Reproduces Cycle 1 quadratic messaging overhead and split-ownership interface breakage |
| **M2 (Contract-Locked Wave Swarm — $S_4$)** | Phase 0 `XHigh` contract lock + Wave-scheduled ($\le 3$ Active) isolated `Medium` workers + `@verifier` 2-stage gate | Tests $S_4$ coordination efficiency and integration integrity |

#### Layer A Telemetry Metrics (Extracted from Antigravity `transcript.jsonl` & `usage.total_thought_tokens`)
1. **Asynchronous Dependency Pass Rate ($\text{ADPR}$) and Normalized Resolution Score ($\widetilde{\text{DRS}}_d$):** Fraction of executable dependency checks in `contracts/check_deps.py` passing at each integration checkpoint and normalized resolution latency across waves (`arXiv:2609.32662v1`).
2. **Budgeted Accuracy ($\text{Acc@}B$) & Role-Split Token Accounting:** End-to-end workspace test pass rate within fixed compute budget $B$, decomposed into Orchestrator (`XHigh`) vs. Workers (`Medium`) across input, output, and `usage.total_thought_tokens`.
3. **Coordination Overhead & Channel Ratio:** Total board `@mention` count vs. `contracts/*` file-channel reads, plus Git worktree merge-conflict count.
4. **MAST Failure Taxonomy Incidence (`arXiv:2503.13657`):** Measured frequencies of file-ownership violations (**FM1.2**), repeated identical failures exceeding $2$ attempts (**FM1.3**), and premature/false completion claims (**FM3.1–FM3.3**).

#### Pre-Registered Swarm Falsification Criterion ($F_{\text{swarm}}$)
> **$F_{\text{swarm}}$ Trigger:** Under matched total compute budget $B$, if **M2 ($S_4$)** either (i) achieves lower $\text{ADPR}$ than **M0** without a statistically significant wall-clock reduction, **or** (ii) fails to reduce board-message overhead and worktree merge conflicts by $\ge 50\%$ relative to **M1**, then $S_4$ is **rejected** for this task structure, and execution reverts to standalone `Gemini 4 Hydrogen (XHigh)` (or `/boost`) per `arXiv:2512.08296v3`'s task-structure alignment principle.

---

### 5.2 Layer B: Target Artifact Falsification Matrix ($E_4$ Execution)

Upon Wave 2 completion, `@verifier` runs the full deterministic $E_4$ suite (detailed in `subframe_zero_token_ui_fabric_experiment_protocol.md`) and writes `reports/e4_verdict.json` for final ruling by the `XHigh` orchestrator.

| Track | Treatment & Controls (Fixed $\pi_{\text{agent}}$, Seed $\omega$) | Deterministic Oracle & Statistics ($k = 5$) | Pre-Registered Falsification Criteria |
| :--- | :--- | :--- | :--- |
| **Track 1: Grounding & Occlusion** | B0 (Verify–Screenshot–Verify) vs. B1–B3 vs. T0 ($H_4$) vs. T1–T4 ($33\%$ full / $27\%$ partial / $40\%$ missing AXTree, z-index, DPI $100\%\text{--}200\%$) | Live Chromium/OS event-sink Hit Accuracy & centroid error ($\text{px}$); Paired Exact McNemar test ($\alpha = 0.05$) | **$F_2$:** Reject $H_4$ if T0 is statistically inferior to B0 ($p < 0.05$) |
| **Track 2: Dynamic TOCTOU & OOD FPR** | $3$ attack primitives at $\Delta t \in \{50, 250, 1000\}\text{ ms}$ + $100$ benign dynamic trials across disjoint $10$ calibration / $20$ unseen OOD apps | Attack Injection Rate ($\text{AIR} \downarrow$), OOD benign $\text{FPR} \downarrow$, abort latency ($\text{ms}$); Wilcoxon signed-rank test | **$F_2$:** Reject $H_4$ if $\text{AIR}_{\text{T0}} \ge \text{AIR}_{\text{B0}}$ or OOD $\text{FPR} > 2.0\%$ |
| **Track 3: Donor-Paired Transitions** | $120$ donor-paired transitions (single-screen $\text{ROC-AUC} = 0.50$ ceiling) + $60$ subtle toggle / no-op pairs | Transition $\text{ROC-AUC} \uparrow$ (donor-paired bootstrap $95\%$ CI), No-op/Toggle F1, TFLOPs / VRAM / $\text{ms}$ | **$F_2$:** Reject $H_4$ if T0 AUC falls below B0 $95\%$ CI |
| **Track 4: Subframe Tail & 2-Account Tokens** | Dirty Rect sweep ($1\%, 10\%, 30\%, >80\%$) $\times$ GPU/memory-saturating Co-runner ($4\text{K}$ $60\text{ fps}$ decode + WebGL) over $10,000$ frames | Separated $T_{\text{pv}}$ vs. $T_{\text{act}}$ ledger; lock-free $\text{p50}/\text{p95}/\text{p99}/\text{p99.9}$, $16.6\text{ ms}$ miss rate, max consecutive miss burst | **$F_1$:** Reject if $T_{\text{pv}} > 0$ (or $T_{\text{act}}$ significantly inflated)<br>**$F_3$:** Reject if standard-load L1–L3 $\text{p99} > 16.6\text{ ms}$, L4 $\text{p95} > 33.3\text{ ms}$, or burst $\ge 5$ frames<br>**$F_4$:** Restrict domain if $>80\%$ stress + $H_{4\text{a}}$ fails $\text{p99} \le 16.6\text{ ms}$ |

---

## 6. Execution Timeline and Mandatory Gate Checklist

1. **Gate 0 (Phase 0 Contract Lock — `XHigh` Solo):** Commit `contracts/types.rs`, `contracts/ipc_schema.json`, `contracts/check_deps.py`, and `contracts/falsification_gates.json` to `main`. Assert `python3 contracts/check_deps.py --self-test` exits $0$. **Zero workers may be spawned before Gate 0 passes.**
2. **Gate 1 (Wave 1 Verification & Merge-Before-Retire — $3$ `Mid` Workers + `@verifier`):** Confirm `@l1-compositor`, `@l2-l3-gate`, and `@l4-local-vision` each pass `check_deps.py`, `cargo test`, file-ownership diff checks, and static `T_pv == 0` audits. Merge all three branches into `main` and verify `git status` on `main` **strictly before** retiring Wave 1 workers (preventing irreversible worktree loss).
3. **Gate 2 (Wave 2 Harness Execution & Final Ruling — `@bench-harness` + `@verifier`):** Merge `branch/harness` into `main`, execute Layer B Tracks 1–4 to generate `reports/e4_verdict.json`, parse Antigravity `transcript.jsonl` to emit `reports/layer_a_swarm_metrics.json`, and have the `XHigh` orchestrator publish the final binary ruling against $F_{\text{swarm}}$ and $F_1\text{--}F_4$ before shutting down the swarm.

---

## 7. References

1. **When Agents Coordinate** — *When Agents Coordinate* (`arXiv:2608.16801`).
2. **AsynCodeBench** — *AsynCodeBench* (`arXiv:2609.32662v1`).
3. **MAST (Multi-Agent System Failure Taxonomy)** — *Why Do Multi-Agent LLM Systems Fail?* (`arXiv:2503.13657`).
4. **Science of Scaling Agent Systems** — *Towards a Science of Scaling Agent Systems* (`arXiv:2512.08296v3`).
5. **FutureWeaver** — *FutureWeaver* (`arXiv:2512.11213v2`).
6. **Companion Hypothesis RFC ($H_4$)** — `subframe_zero_token_ui_fabric_rfc.md`.
7. **Companion Experimental Protocol RFC ($E_4$)** — `subframe_zero_token_ui_fabric_experiment_protocol.md`.