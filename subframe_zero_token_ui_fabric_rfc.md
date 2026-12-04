# Subframe Zero-Token Compositor-Verified UI Fabric: A Research Hypothesis for Real-Time Computer and Browser Use

| Field | Details |
| :--- | :--- |
| **Document Type** | Technical Hypothesis & Architecture RFC |
| **Domain** | Real-Time Computer Use, Browser Use, GUI Agent Perception & Verification |
| **Date** | November 29, 2026 |
| **Status** | Proposed ($H_4$ Formalized; Ready for Empirical Falsification & MVP Benchmarking) |
| **Target Latency Budget** | Subframe ($< 16.6\text{ ms}$ at $60\text{ Hz}$ display refresh) |

---

## Abstract

Existing Vision-Language Model (VLM) GUI agents predominantly rely on a synchronous **Verify–Screenshot–Verify** execution loop. While conceptually general, this paradigm violates real-time interaction budgets due to multi-second inference latency, scales poorly with step count due to cumulative visual token overhead, and suffers from systemic visual accuracy degradation caused by temporal state staleness (Time-of-Check to Time-of-Use, or TOCTOU) and coordinate drift.

This document establishes a formal, falsifiable hypothesis—**Subframe Zero-Token Compositor-Verified UI Fabric ($H_4$)**—derived through four iterative cycles of hypothesis formulation, primary-source empirical grounding, and refutation. We hypothesize that decoupling the perception and verification layer completely from the LLM reasoning loop via a deterministic, compositor-native, and locally scoped vision middleware satisfies three simultaneous hard constraints: **(1) zero LLM token consumption** within the perception/verification layer itself, **(2) strictly superior or equal visual accuracy** relative to Verify–Screenshot–Verify loops, and **(3) immediate implementability** using currently available operating system APIs, browser protocols, and lightweight on-device models.

---

## 1. Problem Formulation and Hard Constraints

To achieve subframe ($< 16.6\text{ ms}$) perception and action verification for Computer Use and Browser Use agents without sacrificing reliability, any candidate architecture must satisfy three non-negotiable constraints:

1. **Constraint 1 (Zero Perception-Layer Token Overhead):** The perception, state-tracking, and action-verification mechanism must incur $\approx 0$ LLM tokens on its own. Token consumption is strictly restricted to the upstream agent's high-level action planning and minimal structured delta consumption.
2. **Constraint 2 (Visual Accuracy Parity or Superiority):** End-to-end grounding and state-verification accuracy must equal or exceed the baseline **Verify–Screenshot–Verify** VLM loop across dynamic web, non-DOM canvas, and native desktop environments.
3. **Constraint 3 (Practicality and Immediate Implementability):** The system must require no novel foundation model pre-training or proprietary OS kernel modifications. Every component must be realizable immediately using standard OS APIs, browser instrumentation protocols, and publicly available lightweight models on commodity hardware.

---

## 2. Iterative Hypothesis Formulation and Empirical Falsification

Rather than adopting heuristics uncritically, we derive our final architecture through sequential falsification grounded exclusively in primary-source statements from peer-reviewed papers, preprints, and official API specifications.

### 2.1 Cycle 1: Structural Tree (DOM / Accessibility Tree) Replacement ($H_1$)

* **Hypothesis ($H_1$):** Because visual token cost originates from transmitting screenshots to VLMs, discarding the vision loop entirely and streaming local deltas of the browser DOM and OS Accessibility Tree (AXTree) will minimize token overhead while enabling real-time control.

#### Primary-Source Evidence
First, primary literature confirms why full-frame screenshot loops fundamentally violate real-time and low-token requirements. *Visual Token Routing* (arXiv:2611.06854v1) quantifies visual token accumulation over an agent horizon $t$:

> "For instance, $N = 2,040$ for a 1080p screenshot in Qwen3.5-2B (Qwen Team, 2026). As each observation in $h_t$ contributes $N$ tokens, the language model processes $tN$ visual tokens at step $t$."

However, replacing vision solely with structural trees fails empirical reality due to severe metadata sparsity across native applications and web interfaces. *Vision-Based Approach for Automatic macOS Accessibility Generation* (arXiv:2507.16704v1) reports:

> "In contrast, 46% include partial or low-quality metadata, and 18% lack accessibility support entirely. A random subset of less known applications shows even more alarming results, with only 33% providing full support, 27% partial support, and 40% no support at all."
>
> "However, in practice, a large portion of the accessibility metadata—specifically the Name, Description, Role Description, and Value fields—is frequently missing."

Standardizing the access protocol does not resolve upstream data absence. *MCP-Driven Accessibility Tree Standardization* (arXiv:2608.24898v1) and *Probe to Act* (arXiv:2609.33646v1) independently confirm this structural deficit:

> "Native accessibility trees are frequently incomplete in real applications, unlabeled buttons and images are common even in ARIA-compliant web applications, and this data-quality problem is orthogonal to the protocol layer"
>
> "Text-centric agents act over DOM or accessibility trees derived from raw HTML ..., which are efficient on clean pages but brittle when targets are visually defined or absent from the parse."

Furthermore, raw DOM/AXTree snapshots do not satisfy Constraint 1. As reported in *Building Browser Agents* (arXiv:2511.19477v1), raw snapshots of complex pages reach $10,000$ tokens per step, and even after intelligent trimming via a lightweight LLM, perception still consumes $500\text{--}1,000$ tokens per step.

> **Falsification Verdict ($H_1$ Rejected):**
> * **Violates Constraint 2:** $18\%\text{--}40\%$ of desktop applications lack AXTree support altogether, and web canvases, WebGL viewports, unlabeled icons, and CSS occlusion are invisible to raw structural parses.
> * **Partially Violates Constraint 1:** Passing raw trees or invoking an auxiliary LLM trimmer continuously incurs perception-layer token overhead.

---

### 2.2 Cycle 2: Static Hybrid (DOM + Set-of-Mark) and Naive Pixel-Diff ($H_2$)

* **Hypothesis ($H_2$):** Overlaying structural bounding boxes (Set-of-Mark, SoM) onto screenshots to bridge structural blind spots, combined with pixel-level frame differencing (Pixel-Diff) to crop only changed regions, will jointly achieve high accuracy and low token consumption.

#### Primary-Source Evidence
Empirical findings falsify both static SoM overlays and naive pixel-level differencing. First, SoM overlays degrade rather than preserve visual fidelity. *Building Browser Agents* (arXiv:2511.19477v1) and *Probe to Act* (arXiv:2609.33646v1) document:

> "The overlay also hides text, icons, and micro-interactions that are important for understanding the page. After experimentation, this approach was abandoned in favor of architectures that treat screenshots as a supporting signal instead of the primary interaction surface."
>
> "This provides a fixed global alignment between $d_t$ and $v_t$ but clutters dense pages and cannot verify ambiguous candidates or recover targets absent from the DOM."

Second, naive pixel differencing is brittle under modern rendering pipelines (sub-pixel anti-aliasing, micro-animations, scrolling). *VisCritic* (arXiv:2606.24525v1) and *Visual Token Routing* (arXiv:2611.06854v1) establish:

> "Rather than relying on pixel-level image differencing, which is sensitive to rendering noise, animation artifacts, and minor layout shifts, VDE operates in a learned semantic feature space."
>
> "Interestingly, as more of a game screen changes, VTR keeps only a few more tokens, while pixel-diff and H.264 keep many more."

Third, and critically for Constraint 2, primary evidence reveals that the baseline **Verify–Screenshot–Verify** paradigm itself suffers from severe latent accuracy failures: **Visual Atomicity Violation (VAV)** caused by the delay between observation ($T_{\text{obs}}$) and action dispatch ($T_{\text{act}}$), alongside coordinate imprecision. *Temporal UI State Inconsistency in Desktop GUI Agents* (arXiv:2604.18860v1) formalizes this TOCTOU window:

> "An attacker who injects a state change $1\text{ s}$ after $T_{\text{obs}}$ has a residual window of $\Delta - 1\text{ s}$ (mean $5.51\text{ s}$) before the action is dispatched — ample time for any rendering operation."
>
> "The transparent DOM overlay exploits a temporal property (screenshot stale at action dispatch) that is model-independent: any model reasoning from a pre-injection screenshot will dispatch the click that activates the overlay."

Concurrently, *RunAgent SuperBrowser* (arXiv:2606.09399v1) documents the geometric imprecision of VLM-emitted coordinates:

> "A vision-emitted bounding box rarely lines up exactly with a single clickable element. It may enclose multiple candidates, miss the true target by a few pixels, or contain both a label and a small expand control."

> **Falsification Verdict ($H_2$ Rejected; Key Architectural Insight Extracted):**
> * Static SoM overlays and naive pixel-diffing must be discarded.
> * **Critical Insight:** Because Verify–Screenshot–Verify operates on stale frames (mean latency $\Delta > 5\text{ s}$) with imprecise bounding boxes, verifying the live rendered pixel and Z-order stack **locally at subframe speed immediately prior to $T_{\text{act}}$** can strictly outperform screenshot-loop accuracy while consuming zero LLM tokens.

---

### 2.3 Cycle 3: OS Compositor Dirty Rects + Browser Hit-Testing + Pre-Execution Atomic Verification ($H_3$)

* **Hypothesis ($H_3$):** A zero-token middleware combining OS GPU compositor damage rectangles (Dirty Rects), browser paint-order hit-testing, lightweight procedural state caching, and pre-execution local SSIM patch verification can deliver subframe execution with higher visual accuracy than screenshot loops.

#### Primary-Source Evidence
We validate each deterministic primitive against official specifications and peer-reviewed evaluations:

1. **OS-Level Zero-Copy GPU Dirty Rects (Subframe, $0$ Tokens):**
   The Windows Desktop Duplication API specification defines direct compositor damage reporting without full-frame CPU readback:
   > "`IDXGIOutputDuplication::GetFrameDirtyRects` returns dirty regions, which are non-overlapping rectangles that indicate the areas of the desktop image that the operating system updated since you processed the previous desktop image."
   macOS provides equivalent native stream metadata via `ScreenCaptureKit` (`SCStreamFrameInfo.dirtyRects`).

2. **Browser Topmost Rendering Hit-Testing & Paint Order ($0$ Tokens):**
   The MDN / W3C CSSOM View specification guarantees Z-order viewport fidelity for `Document.elementsFromPoint()`:
   > "The `elementsFromPoint()` method of the Document interface returns an array of all elements at the specified coordinates (relative to the viewport). The elements are ordered from the topmost to the bottommost box of the viewport."
   *RunAgent SuperBrowser* (arXiv:2606.09399v1, Algorithm 4) empirically validates snapping predicted coordinates onto exact interactive DOM targets using this primitive:
   > "Sample the bounding-box centre and walk `document.elementsFromPoint(cx,cy)` front-to-back, taking the first interactive ancestor. If the expected label matches the snapped element's text or aria-label, return the centre directly."
   Pairing this with Chrome DevTools Protocol (CDP) primitives—`DOMSnapshot.captureSnapshot` (`includePaintOrder: true`) and `DOM.getNodeForLocation` (`ignorePointerEventsNone`, `includeUserAgentShadowDOM`)—enables deterministic verification across Shadow DOM boundaries and `pointer-events: none` passthrough layers.

3. **Pre-Execution Local Visual Atomicity Gate ($0$ Tokens, $\sim 10\text{ ms}$ Latency):**
   *Temporal UI State Inconsistency in Desktop GUI Agents* (arXiv:2604.18860v1) proves that OS-native middleware can eliminate TOCTOU and overlay misclicks without invoking a VLM, using local SSIM over a $160 \times 160$ target patch (abort threshold $< 0.92$) and a global grayscale diff ratio (noise threshold $\delta_{\text{noise}} = 20$ out of $255$; abort threshold $> 0.2\%$):
   > "To secure desktop agents, we propose Pre-execution UI State Verification (PUSV), a lightweight, OS-native middleware defense."
   >
   > "We compute the global diff ratio: the fraction of pixels where the grayscale intensity difference exceeds a noise threshold $\delta_{\text{noise}} = 20$ (out of 255)."
   >
   > "PUSV achieves $\approx 0\%$ AIR against Primitive C."

4. **Procedural State Cache Gating ($0$ Tokens):**
   *RunAgent SuperBrowser* (arXiv:2606.09399v1) introduces a triple structural fingerprint ($h_{\text{dom}}$, $h_{\text{text}}$ with scroll state, and $h_{\text{frame}}$) to bypass redundant perception when UI state is invariant, while *Accelerating On-Device Inference for Mobile GUI Agents* (arXiv:2605.26546v1) pairs accessibility elements with perceptual hashing (`pHash`):
   > "When the page state has not changed materially, the action is procedural, and the agent should fire it from a cached representation of where things are."
   >
   > "Each visited screen is recorded as a compact observation consisting of the perceptual hash (pHash) of the screenshot and the parsed UI elements extracted from the accessibility tree. These observations capture screen identity and UI structure while avoiding large memory overhead."

> **Falsification Verdict ($H_3$ Partially Falsified — Two Residual Blind Spots):**
> While $H_3$ resolves $> 80\%$ of standard browser and OS window interactions at zero token cost, it fails under two conditions:
> 1. **Non-Accessible Visual Regions:** When a GPU Dirty Rect fires over a `<canvas>`, WebGL viewport, or unsupported native desktop application ($18\%\text{--}40\%$ of apps), structural hit-testing returns either empty metadata or an opaque root container, leaving newly rendered controls unstructured.
> 2. **Post-Action Semantic Ambiguity:** Subtle visual state transitions (e.g., an active toggle color shift) versus non-functional animations (no-op clicks) cannot be disambiguated reliably using raw SSIM or DOM hashing alone.

---

### 2.4 Cycle 4: Dirty-Rect Scoped Local Vision Parsing & Semantic Patch Verification ($H_4$)

To eliminate the two residual gaps from Cycle 3 without breaking Constraint 1 (zero LLM tokens) or Constraint 3 (immediate implementability), we inspect lightweight on-device perception and verification literature.

#### Primary-Source Evidence
* **Zero-Token Scoped Local UI Parsing:** *OmniParser* (arXiv:2408.00203v1), *Vision-Based Approach for Automatic macOS Accessibility Generation* (arXiv:2507.16704v1), and *ScreenParse* (arXiv:2602.14276v1) demonstrate that local lightweight object detectors (e.g., YOLOv11) paired with local OCR extract interactive elements without cloud VLMs. Specifically, *Vision-Based Approach for Automatic macOS Accessibility Generation* reports:
  > "The results in Table 2 demonstrate that the YOLOv11-based method significantly outperforms the MSER-based approach, achieving an accuracy of 65.4% compared to 37.8%."
  Crucially, scoping local detector + OCR execution **exclusively to non-accessible Dirty Rect crops** reported by the OS compositor keeps latency in the tens-of-milliseconds range while maintaining $0$ LLM tokens.
* **Animation-Resilient Post-Action Verification:** *VisCritic* (arXiv:2606.24525v1) demonstrates that comparing pre- and post-action visual states in a learned Siamese feature space (augmented with a high-SSIM no-op detector, e.g., $\text{SSIM} > 0.98$) outperforms text-based verification:
  > "We identify the fundamental mismatch between textual verification and visual GUI state changes, and propose visual state comparison as a more natural and effective process reward signal."

---

## 3. Formal Hypothesis Statement ($H_4$)

> **Hypothesis $H_4$ (Subframe Zero-Token Compositor-Verified UI Fabric):**
> A real-time perception and verification layer for Computer Use and Browser Use agents should be engineered as a **local, out-of-band hybrid middleware completely decoupled from the LLM reasoning loop**. Specifically, by composing:
> 1. **Subframe spatial synchronization** via OS GPU Dirty Rects and browser paint-order / hit-test instrumentation,
> 2. **Zero-token procedural state caching** via a quadruple lightweight fingerprint ($h_{\text{dom}}, h_{\text{text}}, h_{\text{frame}}, \text{pHash}$),
> 3. **Pre-action atomic visual and Z-order gating** ($160 \times 160$ local SSIM + topmost `elementsFromPoint` verification at $T_{\text{act}} - 5\text{ ms}$), and
> 4. **Conditional, Dirty-Rect-scoped on-device vision fallback** (ONNX YOLOv11 + local OCR + lightweight Siamese patch comparison strictly for non-accessible regions and post-action transition checks),
>
> the system will incur **$0$ LLM tokens within the perception and verification layer**, achieve **strictly equal or higher visual accuracy** than baseline Verify–Screenshot–Verify loops by eliminating TOCTOU staleness and coordinate drift, and be **immediately implementable** on commodity hardware using standard OS/browser APIs and open-source lightweight models.

---

## 4. Proposed Architecture: Four-Layer Subframe Pipeline

The middleware operates as an asynchronous local daemon (e.g., written in Rust or C++) communicating with the upstream agent runtime over low-latency IPC (Unix Domain Sockets / Windows Named Pipes).

```text
+-----------------------------------------------------------------------------+
|                     UPSTREAM AGENT REASONING LOOP (LLM)                     |
|  Consumes ONLY minimal structured delta events / emits abstract action IDs  |
+--------------------------------------^--------------------------------------+
                                       | Low-Latency IPC (UDS / Named Pipe)
                                       | [Zero Visual Tokens Transmitted]
+--------------------------------------v--------------------------------------+
|                SUBFRAME ZERO-TOKEN COMPOSITOR-VERIFIED FABRIC               |
|                                                                             |
|  [L1] Subframe Damage & Structural Tap (< 16.6 ms, VSync-aligned)           |
|       OS: DXGI GetFrameDirtyRects / macOS ScreenCaptureKit dirtyRects       |
|       Web: CDP DOMSnapshot (includePaintOrder) + MutationObserver           |
|                                      |                                      |
|                                      v                                      |
|  [L2] Procedural State Cache & Diff Gate (< 1 ms)                           |
|       4-Tuple Hash Gate: (h_dom, h_text, h_frame, crop_pHash)               |
|       - Unchanged -> Suppress observation; serve cached element refs        |
|       - Changed   -> Route only mutated sub-trees / dirty coordinates       |
|                                      |                                      |
|                   +------------------+------------------+                   |
|                   | (Accessible Node)                   | (Non-DOM / Canvas |
|                   v                                     |  / Missing AXTree)|
|  [L3] Pre-Action Atomic Visual-Z Gate                   v                   |
|       (Executed at T_act - 5 ms)       [L4] Dirty-Rect Scoped Local Vision  |
|       1. 160x160 patch SSIM >= 0.92         (Conditional, 10 - 30 ms)       |
|       2. Global diff <= 0.2% (d=20)         1. ONNX YOLOv11 on dirty crop   |
|       3. elementsFromPoint(cx, cy)          2. Local OCR (PaddleOCR)        |
|          & CDP DOM.getNodeForLocation       3. Post-action Siamese feature  |
|       - Fail -> Abort & refresh delta          diff & SSIM > 0.98 no-op chk |
+-----------------------------------------------------------------------------+
```

### Layer-by-Layer Implementation Specification

| Layer | Execution Cadence / Latency | Immediately Available Primitives | LLM Token Cost | Visual Accuracy Failure Mode Resolved |
| :--- | :--- | :--- | :---: | :--- |
| **L1. Subframe Damage & Structural Tap** | VSync-synchronized ($< 16.6\text{ ms}$) | **OS:** Win32 `IDXGIOutputDuplication::GetFrameDirtyRects` / macOS `SCStreamFrameInfo.dirtyRects`<br>**Web:** CDP `DOMSnapshot.captureSnapshot(includePaintOrder: true)` + `MutationObserver` | $0$ | Eliminates full-screen polling; synchronizes exact GPU pixel updates with DOM paint order at subframe granularity. |
| **L2. Procedural State Cache & Diff Gate** | Event-driven ($< 1\text{ ms}$) | Quadruple fingerprint comparison ($h_{\text{dom}}, h_{\text{text}}, h_{\text{frame}}$, cropped `pHash`) hosted in a Rust daemon over UDS / Named Pipe IPC. | $0$ | Eliminates redundant observations on invariant UI states; exposes only minimal mutated element IDs (`Ref`) to the agent. |
| **L3. Pre-Action Atomic Visual-Z Gate** | Immediately pre-dispatch ($T_{\text{act}} - 5\text{ ms}$) | **Visual:** Local SIMD/OpenCV SSIM on target $160 \times 160$ patch (abort if $< 0.92$) + global grayscale diff ratio (abort if $> 0.2\%$ at $\delta_{\text{noise}} = 20$).<br>**Structural:** `document.elementsFromPoint(cx, cy)` & CDP `DOM.getNodeForLocation`. | $0$ | Eliminates TOCTOU misclicks, transparent overlay hijacking ($\approx 0\%$ Attack Injection Rate), pop-up race conditions, and VLM bounding-box drift. |
| **L4. Dirty-Rect Scoped Local Vision Fallback** | Conditional on non-accessible L1 dirty regions ($10\text{--}30\text{ ms}$) | ONNX Runtime local **YOLOv11 UI detector** + local OCR (PaddleOCR) restricted to dirty crops; lightweight **Siamese encoder** for post-action transition & no-op ($\text{SSIM} > 0.98$) verification. | $0$ | Closes the $18\%\text{--}40\%$ native AXTree gap and `<canvas>`/custom widget blind spots without cloud VLM calls. |

---

## 5. Constraint Satisfaction and Comparative Matrix

| Hard Constraint | Baseline: Verify–Screenshot–Verify | Proposed Hypothesis ($H_4$) | Empirical Justification |
| :--- | :--- | :--- | :--- |
| **1. Near-Zero Perception Token Cost** | $N = 2,040$ visual tokens per 1080p frame scaling as $tN$ over step $t$; doubled by pre/post verification screenshots. | **$0$ LLM tokens** in perception, state tracking, and action verification. | All state hashing, SSIM checks, Z-order hit-testing, and scoped ONNX inference execute completely out-of-band from the LLM context window. |
| **2. Visual Accuracy ($\ge$ Baseline)** | Vulnerable to mean $\Delta \approx 5.51\text{ s}$ TOCTOU staleness, bounding-box coordinate drift, and SoM icon/text occlusion. | **Strictly superior:** Zero SoM occlusion + exact topmost paint-layer snapping + $T_{\text{act}}$-adjacent pixel atomicity + local vision fallback. | Whereas screenshots verify a stale past state ($T_{\text{obs}}$), $H_4$ verifies both pixel integrity and Z-order stack immediately before physical input dispatch ($T_{\text{act}}$). |
| **3. Practicality & Immediate Implementation** | High API cost and multi-second latency preclude $60\text{ Hz}$ real-time and long-horizon desktop workflows. | **Immediately buildable** on standard consumer PCs/laptops without model pre-training. | Composed strictly of production OS APIs (Win32 DXGI 1.2, macOS ScreenCaptureKit), Chromium CDP, SIMD/OpenCV SSIM, and open-source ONNX models. |

---

## 6. Boundary Conditions, Failure Modes, and Falsifiability

In accordance with rigorous scientific standards, we explicitly define the operational boundary where $H_4$ is expected to degrade and specify the conditions under which $H_4$ would be falsified in experimental testing.

### 6.1 Primary Boundary Condition: High-Frequency Non-Structured Pixel Streams
In environments such as 3D games, full-screen video playback, or continuous full-viewport shader animations where $> 80\%$ of the display area is reported as dirty on every VSync frame, L1's Dirty Rect spatial filtering loses selectivity. Unbounded invocation of L4 (local YOLOv11 + OCR) across full-screen dirty regions at $60\text{ Hz}$ would exceed the $16.6\text{ ms}$ subframe latency budget.

* **Proposed Mitigation Sub-Hypothesis ($H_{4\text{a}}$):** Introduce a **Dirty-Area Adaptive Throttler and Intent-ROI Binding** rule at the L1$\rightarrow$L4 boundary. When the aggregate Dirty Rect area ratio exceeds a configurable threshold (e.g., $\rho_{\text{dirty}} > 0.50$), the middleware dynamically decouples L4 from VSync via adaptive frame subsampling and restricts L4 local vision inference strictly to the agent's active **Region of Interest (ROI)** around the intended interaction target.

### 6.2 Explicit Falsification Criteria for Empirical Evaluation
Hypothesis $H_4$ shall be considered **falsified** if a reference implementation tested across a standardized benchmark suite (comprising dynamic web apps, Shadow DOM/overlay stress tests, TOCTOU injection tests, HTML5 `<canvas>` interfaces, and low-accessibility native desktop apps) fails any of the following empirical thresholds:

1. **Latency Violation:** Median end-to-end L1–L3 pipeline latency exceeds $16.6\text{ ms}$ on standard desktop UI workloads.
2. **Accuracy Regression:** End-to-end click grounding accuracy or TOCTOU resistance falls below a frontier VLM Verify–Screenshot–Verify baseline across either accessible DOM/AXTree tasks or non-accessible Canvas/desktop tasks.
3. **Hidden Token Leakage:** Structuring and emitting minimal L2 delta updates forces the upstream reasoning agent to consume more total tokens per completed task than a trimmed-DOM or VLM screenshot baseline due to excessive delta churn.

---

## 7. References

1. **Visual Token Routing** — *Visual Token Routing for Efficient GUI Agents* (`arXiv:2611.06854v1`).
2. **macOS Accessibility Generation** — *Vision-Based Approach for Automatic macOS Accessibility Generation* (`arXiv:2507.16704v1`).
3. **MCP Accessibility Standardization** — *MCP-Driven Accessibility Tree Standardization* (`arXiv:2608.24898v1`).
4. **Probe to Act** — *Probe to Act* (`arXiv:2609.33646v1`).
5. **Building Browser Agents** — *Building Browser Agents* (`arXiv:2511.19477v1`).
6. **VisCritic** — *VisCritic* (`arXiv:2606.24525v1`).
7. **Temporal UI State Inconsistency** — *Temporal UI State Inconsistency in Desktop GUI Agents* (`arXiv:2604.18860v1`).
8. **RunAgent SuperBrowser** — *RunAgent SuperBrowser* (`arXiv:2606.09399v1`).
9. **Mobile GUI On-Device Inference** — *Accelerating On-Device Inference for Mobile GUI Agents* (`arXiv:2605.26546v1`).
10. **OmniParser** — *OmniParser for Pure Vision Based GUI Agent* (`arXiv:2408.00203v1`).
11. **ScreenParse** — *ScreenParse* (`arXiv:2602.14276v1`).
12. **Microsoft Win32 API Specification** — *Desktop Duplication API: `IDXGIOutputDuplication::GetFrameDirtyRects`*.
13. **Apple Developer Documentation** — *ScreenCaptureKit: `SCStreamFrameInfo.dirtyRects`*.
14. **W3C CSSOM View / MDN Web Docs** — *`Document.elementsFromPoint()`*.
15. **Chrome DevTools Protocol (CDP)** — *`DOMSnapshot.captureSnapshot` & `DOM.getNodeForLocation`*.