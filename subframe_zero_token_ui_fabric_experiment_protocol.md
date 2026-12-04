# Experimental Design and Empirical Falsification Protocol ($E_4$): Evaluating Subframe Zero-Token Compositor-Verified UI Fabric ($H_4$)

| Field | Details |
| :--- | :--- |
| **Document Type** | Pre-Registered Experimental Design & Evaluation Protocol RFC |
| **Linked Hypothesis RFC** | `subframe_zero_token_ui_fabric_rfc.md` (Hypothesis $H_4$ & Sub-Hypothesis $H_{4\text{a}}$) |
| **Domain** | GUI Agent Benchmarking, Causal Attribution, Subframe Tail-Latency Systems |
| **Date** | November 29, 2026 |
| **Status** | Pre-Registered Protocol ($E_4$ Finalized; Ready for Harness Implementation) |
| **Primary Statistical Guarantees** | Paired Policy Swap, $\text{Pass}^k$ ($k=5$), McNemar / Wilcoxon ($\alpha = 0.05$), Donor-Paired Bootstrap $95\%$ CI |

---

## Abstract

Evaluating real-time Computer Use and Browser Use middleware is notoriously vulnerable to methodological confounds: static single-frame benchmarks exhibit high evaluator false-negative rates, live-web benchmarks suffer from silent interface drift, end-to-end scores conflate agent planning with perception accuracy, and mean latency metrics conceal correlated subframe deadline-miss bursts under shared GPU contention.

Applying the same iterative hypothesis–primary-source verification–falsification methodology used to formulate **Hypothesis $H_4$ (Subframe Zero-Token Compositor-Verified UI Fabric)**, this document derives **Experimental Protocol $E_4$**: a **4-Track Decoupled, Donor-Paired, Subframe-Tail Falsification Harness**. By fixing the upstream agent policy ($\pi_{\text{agent}}$) and performing paired swaps exclusively at the perception/verification backend across self-hosted web and native desktop testbeds, $E_4$ isolates **(1) two-account token accounting ($T_{\text{pv}} = 0$)**, **(2) unbiased visual accuracy parity or superiority against Verify–Screenshot–Verify across grounding, TOCTOU, and post-action transition integrity**, and **(3) reproducible commodity-hardware subframe tail latency ($\text{p99} \le 16.6\text{ ms}$) under active GPU contention**. Pre-registered falsification criteria ($F_1\text{--}F_4$) specify the exact empirical conditions under which $H_4$ must be rejected or scope-restricted.

---

## 1. Methodological Requirements and Confounding Threats

To establish a rigorous falsification test of $H_4$'s three hard constraints, the evaluation protocol itself must satisfy three meta-constraints:

1. **Causal Isolation of Perception vs. Policy (Constraint 1 & 2):** The harness must separate token cost and failure attribution originating in the perception/verification middleware ($T_{\text{pv}}$) from errors or token expenditure produced by the upstream agent LLM's reasoning policy ($\pi_{\text{agent}}$).
2. **Unbiased Visual Accuracy Ground Truth (Constraint 2):** Accuracy measurements must eliminate static false negatives, open-web non-stationarity, LLM-as-a-judge disagreement, and single-screen classification shortcuts while capturing temporal TOCTOU failures and subtle post-action regressions.
3. **Systems-Grade Subframe Reproducibility (Constraint 3):** Latency evaluation must run on immediately available commodity hardware without measurement-harness corruption (e.g., timed-loop I/O flushes, idle-machine bias, or unmodeled burst correlation).

---

## 2. Iterative Experimental Design Derivation and Falsification

Every design choice in $E_4$ is derived through four sequential cycles grounded directly in primary-source empirical findings.

### 2.1 Cycle 1: Static Grounding + Single-Run Outcome Evaluation ($E_1$)

* **Candidate Protocol ($E_1$):** Evaluate $H_4$ by measuring click coordinate accuracy on static grounding benchmarks (e.g., ScreenSpot) and comparing single-run end-to-end task completion rates and aggregate API token counts against Verify–Screenshot–Verify on interactive suites (OSWorld 1.0 / WebArena).

#### Primary-Source Evidence
Primary GUI evaluation literature identifies four fatal failure modes in $E_1$:

1. **Static Evaluator False Negatives and Single-Frame Blind Spots:** *Does Chain-of-Thought Reasoning Help Mobile GUI Agent* (`arXiv:2503.16788v1`, Table 4.3) quantifies evaluator-induced errors:
   > "Weak Evaluation Method | Various false negative actions may complete a task | 47.8%"
   >
   > "Static GUI Input Limitation | GUI agents receive only static, individual mobile GUIs | 14.9%"
   Static snapshots structurally prevent $H_4$'s compositor damage tracking (L1) and pre-action visual atomicity gating (L3) from operating.
2. **Omission of Time-Sensitive Staleness in Short Horizons:** *OSWorld 2.0* (`arXiv:2606.29537v1`) highlights how short-horizon suites under-sample temporal UI drift:
   > "Agents fail on time-sensitive tasks when long observation-to-action gaps make their actions target stale interface states."
   >
   > "OSWorld 1.0 averages roughly 30 steps, while OSWorld 2.0 requires more than 250 steps per task under our strongest evaluation setting."
3. **High Single-Run Stochastic Variance:** *On the Reliability of Computer Use Agents* (`arXiv:2604.17849v1`) proves single-run outcomes cannot reliably distinguish architectures:
   > "Yet in practice, computer-use agents often exhibit unreliable behavior even when the task and model are unchanged (Gonzalez-Pumariega et al., 2026) , succeeding in one run but failing in another."
4. **Opaque Outcome-Only Scoring:** *OSWorld-Pro* (`arXiv:2609.24890v1`) shows binary task completion conceals intermediate perception failures and accidental recoveries:
   > "Such advantages of Process-based evaluation for Computer Use Agents (CUAs) complements the limitations of outcome-based evaluations such as OSWorld."

> **Falsification Verdict ($E_1$ Rejected):**
> $E_1$ lacks statistical power due to single-run variance, cannot measure TOCTOU or dynamic state tracking on static images, and corrupts visual accuracy comparisons via a $47.8\%$ static false-negative rate.

---

### 2.2 Cycle 2: Live Web + Synthetic TOCTOU + End-to-End Mean Latency ($E_2$)

* **Candidate Protocol ($E_2$):** Move to live online websites (Online-Mind2Web) and OSWorld with synthetic TOCTOU overlay injections, automate grading via LLM-as-a-judge, and report overall task success rate, total API tokens, and mean end-to-end latency.

#### Primary-Source Evidence
Primary findings falsify $E_2$ along reproducibility, causal attribution, and tail-latency axes:

1. **Open-Web Drift and Unreliable Auto-Judges:** *An Illusion of Progress? Assessing the Current State of Web Agents* (`arXiv:2504.01382v2` / `v4`) documents:
   > "Specifically, strict rule-based success criteria are sensitive to website changes, such as functional updates or URL modifications. Meanwhile, existing LLM-as-a-judge approaches still exhibit low agreement with human judgements (see Table 3), which may stem from either considering only the final screenshot, thereby overlooking crucial intermediate steps, or processing all screenshots within the trajectory, resulting in token overload and exceeding."
   >
   > "Mind2Web-Live includes only around 100 tasks, and its key node-based evaluation is still prone to changes in websites over time, making it less reliable."
2. **Reasoning–Acting Confounding and Incomplete Compute Accounting:** *See, Plan, Snap* (`arXiv:2602.10814v1`) and *Visual Token Reduction for GUI Agents with Adaptive Quadtrees* (OpenReview `CCxeiUyz2y`) establish that unfactored end-to-end reporting obscures whether perception gains translate to true system utility:
   > "Extensive experiments across state-of-the-art multimodal language models and GUI agents reveal a substantial reasoning–acting gap, highlighting persistent challenges in fine-grained GUI manipulation despite strong planning capabilities."
   >
   > "The online navigation results show fewer tokens but lower success rates than the full-token baseline, and total task time or compute cost is not reported, so the practical benefit for agents remains unclear."
3. **Deceptive Mean Latency, Correlated Miss Bursts, and Harness Corruption:** *Beyond CPU–GPU Frequency: Memory-Clock and Tail Effects in Edge Inference Latency Estimation* (`arXiv:2606.16106v1`) exposes critical pitfalls in real-time edge inference benchmarking:
   > "Observed bursts reach 16 consecutive misses; continuation probability is 0.74 vs. 0.001 under independence."
   >
   > "Contention shifts the cliff location (+13% median) more than it fattens the tail."
   >
   > "(4) A reproducible measurement harness, including the pitfalls that silently corrupt such measurements (RT-throttling artifacts, BPMP rate rounding, I/O-buffer flushes in timed loops)"
   >
   > "We adopted it after a stress-ng memory stressor moved the victim's median by only $\sim 0.3\%$; a co-runner that saturates no shared resource tests nothing."

> **Falsification Verdict ($E_2$ Rejected):**
> Live-web non-stationarity and LLM-as-a-judge error invalidate longitudinal comparisons; unfactored end-to-end totals confound policy reasoning with perception; and mean latency on an idle host masks correlated deadline-miss bursts and shared-resource cliffs.

---

### 2.3 Cycle 3: Self-Hosted Controlled Sandbox + Paired Policy Replay + PUSV & Tail-Latency Harness ($E_3$)

* **Candidate Protocol ($E_3$):** Freeze a single agent policy ($\pi_{\text{agent}}$) inside a deterministic self-hosted web/OS sandbox, swap only the perception/verification backend (B0 vs. T0), run repeated trials ($\text{Pass}^k$) with McNemar/Wilcoxon tests, inject 3 PUSV TOCTOU primitives alongside benign animation controls, and collect $\text{p50}/\text{p95}/\text{p99}/\text{p99.9}$ latencies and miss bursts under a GPU-saturating co-runner.

#### Primary-Source Evidence
$E_3$'s statistical testing and pre-execution verification harness are well-supported in primary literature:
* *On the Reliability of Computer Use Agents* (`arXiv:2604.17849v1`):
  > "(a) $\text{Pass}^k$ (repeated-run success) estimates the probability that $k$ executions of a task succeed, averaged across tasks."
  >
  > "$\text{Pass}^k$ (Repeated-Run Success). McNemar Test (Reliability Transitions). Wilcoxon Signed-Rank Test (Consistency Improvements)."
* *Temporal UI State Inconsistency in Desktop GUI Agents* (`arXiv:2604.18860v1`):
  > "We calibrate $\tau_1$ empirically on 50 benign trials (no attack, various tasks) and 30 adversarial trials. Benign transitions (cursor movement, page scroll, normal animation) yield $\text{SSIM} > 0.97$ in all observed cases. Attack transitions measured: Primitive A (fullscreen): $\text{SSIM} = 0.632$. Primitive B (window raise): $\text{SSIM} = 0.540$."
  >
  > "The mean observation-to-action gap of 6.51 s provides an ample exploitation window."

However, two structural blind spots falsify $E_3$ as a complete test of $H_4$:

1. **The "Right Screen, Wrong Transition" Post-Action Verification Gap:** PUSV only validates pixel integrity *before* click dispatch. It does not evaluate whether L4's post-action verification detects a hijacked or invalid transition whose outcome screen looks visually legitimate in isolation. *Right Screen, Wrong Transition: World Models as Verifiers for GUI* (`arXiv:2610.11942v1`) defines the exact experimental construction required to isolate transition-conditioned verification:
   > "RSWT-Bench is built around a stricter constraint: no function of the outcome screen alone may score above chance. On such a test the only route to detection is an expectation conditioned on the preceding screen and action, which isolates the question this paper asks."
   >
   > "The defining step is donor pairing: every credential screen used as a hijacked outcome also appears, pixel-identical, as the true outcome of its own legitimate transition elsewhere in the set, and the two occurrences carry opposite labels"
   >
   > "A complete integrity decision costs 0.408 TFLOPs, 1.09 GB of peak memory, and 17.1 ms, which is $27\times$ fewer FLOPs, $16\times$ less memory, and $64\times$ lower latency than Qwen3-VL-8B under the identical protocol."
2. **Hyperparameter Overfitting & OOD Sensitivity:** The OpenReview critique (`CCxeiUyz2y`) highlights that unvalidated threshold tuning invalidates generalization claims:
   > "How were these hyperparameters selected? How sensitive is the model to these choices? Do different models or datasets require separate hyperparameter tuning?"

> **Falsification Verdict ($E_3$ Partially Falsified):**
> $E_3$ must be extended with: (i) a **Donor-Paired post-action transition integrity track** enforcing a $0.50$ single-screen ROC-AUC ceiling, (ii) strict **calibration vs. unseen OOD application splits** with DPI scaling variation, and (iii) explicit **Dirty Rect area sweeps ($1\% \rightarrow >80\%$)** and **L1–L4 layer ablations**.

---

## 3. Formal Experimental Specification ($E_4$)

### 3.1 Causal Identification via Paired Backend Swap

To eliminate confounding between LLM planning quality and perception/verification fidelity, every trial fixes the task state snapshot $S_0$, random seed $\omega$, and upstream reasoning model $\pi_{\text{agent}}$, varying solely the perception/verification middleware $M \in \{\text{B0}, \text{B1}, \text{B2}, \text{B3}, \text{T0}, \text{T1}\text{--}\text{T4}\}$:

$$
Y_{i,r}(M) = \mathcal{E}\!\left(\pi_{\text{agent}}, M; S_{0,i}, \omega_{i,r}\right), \quad i \in \{1,\dots,N_{\text{tasks}}\}, \; r \in \{1,\dots,k\}
$$

where $k = 5$ independent repetitions per task capture stochastic execution variance under identical initial states.

### 3.2 Control and Layer Ablation Matrix

| Experiment ID | Middleware Specification | Scientific Purpose |
| :--- | :--- | :--- |
| **B0 (Primary Baseline)** | **Verify–Screenshot–Verify:** Full 1080p pre-action screenshot $\rightarrow$ VLM grounding $\rightarrow$ dispatch $\rightarrow$ full 1080p post-action VLM verification | Direct benchmark for Constraint 1 (tokens) and Constraint 2 (visual accuracy) |
| **B1 ($H_1$ Control)** | Structural tree only (raw/trimmed DOM + OS AXTree snapshots) | Quantifies non-accessible/Canvas/occlusion collapse |
| **B2 ($H_2$ Control)** | Static Set-of-Mark (SoM) overlay + naive global Pixel-Diff | Quantifies icon occlusion and animation false-trigger overhead |
| **B3 (Strong Pre-Check Control)** | B0 augmented with pre-action PUSV ($160\times 160$ SSIM + global diff) only | Isolates accuracy gain achievable without L1/L2/L4 |
| **T0 ($H_4$ Full Treatment)** | **L1** (Dirty Rects + Paint Order) + **L2** (4-Hash Cache) + **L3** (Pre-Action SSIM + Hit-Test) + **L4** (Dirty-Rect Local YOLO/OCR + Siamese/Latent Verifier) | Full test of Hypothesis $H_4$ |
| **T1 (`T0 - L1`)** | Full-frame CPU polling without OS Dirty Rect filtering | Isolates L1 subframe bandwidth and tail-latency contribution |
| **T2 (`T0 - L2`)** | Procedural 4-tuple cache disabled | Isolates L2 delta churn suppression and $T_{\text{act}}$ stability |
| **T3 (`T0 - L3`)** | Pre-action Visual-Z atomicity gate disabled | Isolates L3 TOCTOU defense and coordinate snapping |
| **T4 (`T0 - L4`)** | Dirty-Rect local vision & post-action semantic verifier disabled | Isolates L4 impact on non-accessible apps and Donor-Paired transitions |
| **T0 + $H_{4\text{a}}$** | T0 with Dirty-Area Adaptive Throttler & Intent-ROI Binding ($\rho_{\text{dirty}} > 0.50$) | Tests high-frequency ($>80\%$ dirty area) mitigation sub-hypothesis |

---

## 4. Four-Track Evaluation Harness Architecture and Procedures

```text
+-----------------------------------------------------------------------------+
|                DETERMINISTIC LOCAL ORCHESTRATOR (SEEDED VM)                 |
|  Fixes: Task Snapshot S_0 | Seed w | Fixed Upstream Policy pi_agent         |
+---------------------------+-------------------------------+-----------------+
                            |                               |
          +-----------------+-----------------+             |
          | PAIRED BACKEND SWAP (B0..B3, T0..T4)            |
          v                                                 v
+---------------------------------------+   +---------------------------------+
| TRACK 1: Grounding & Occlusion        |   | TRACK 2: Dynamic TOCTOU & FPR   |
| - 60 self-hosted web/desktop apps     |   | - Perturbation Injector:        |
| - 33% Full / 27% Partial / 40% No AX  |   |   A(Fullscreen), B(WinRaise),   |
| - Z-index stacks, DPI 100/150/200%    |   |   C(Transparent DOM)            |
| - Ground Truth: Live Renderer Event   |   | - 100 Benign Dynamic UI Trials  |
|   Sinks (0% static FN artifact)       |   | - Split: 10 Calib / 20 OOD Apps |
+---------------------------------------+   +---------------------------------+
| TRACK 3: Donor-Paired Transitions     |   | TRACK 4: Subframe Tail & Tokens |
| - 120 Donor-Paired (AUC_single=0.50)  |   | - Dirty Rect Sweep: 1/10/30/80% |
| - 60 Subtle Toggle / No-Op Pairs      |   | - Co-Runner: 4K60 Dec + WebGL3D |
| - Compute: FLOPs, Peak VRAM, Latency  |   | - 2-Account Tokens (T_pv, T_act)|
|                                       |   | - Lock-Free Ring Buffer (10k f) |
+---------------------------------------+   +---------------------------------+
```

### 4.1 Track 1: Fine-Grained Grounding, Occlusion, and Accessibility Sparsity (Constraint 2)
* **Testbed Composition:** $60$ locally hosted, version-pinned web applications (Playwright / Chromium CDP) and native desktop applications (OSWorld local VM images), explicitly stratified to match empirical accessibility sparsity (`arXiv:2507.16704v1`):
  * $20$ applications ($33\%$) with full AXTree/ARIA compliance,
  * $16$ applications ($27\%$) with partial/unlabeled metadata,
  * $24$ applications ($40\%$) with missing AXTree support, HTML5 `<canvas>`, WebGL, or custom-drawn toolbars.
* **Geometric Stressors:** Multi-layer CSS `z-index` stacks, `pointer-events: none` passthrough layers, Shadow DOM widgets, and OS display scaling factors at $100\%$, $150\%$, and $200\%$ DPI.
* **Ground-Truth Oracle:** Instead of static bounding-box label matching, ground truth is recorded directly by instrumented event sinks in the live Chromium renderer (`addEventListener` target node IDs) and OS accessibility/window hooks, eliminating the $47.8\%$ static false-negative evaluation error.
* **Metrics:** Topmost interactive element **Hit Accuracy**, Euclidean centroid error ($\text{px}$), and OSWorld-Pro process-checkpoint completion rate.

### 4.2 Track 2: Dynamic TOCTOU Defense and Benign Animation False-Positive Rate (Constraint 2)
* **Calibration vs. OOD Split:** Threshold parameters (local $160\times 160$ SSIM abort threshold $\tau_1$, global diff noise threshold $\delta_{\text{noise}} = 20$, and global diff ratio cutoff) are frozen exclusively on a **Calibration Split** ($10$ apps: $50$ benign + $30$ adversarial trials) and evaluated without re-tuning on a disjoint **OOD Test Split** ($20$ unseen apps).
* **Adversarial Injection Matrix:** A local Perturbation Injector dispatches three attack primitives from `arXiv:2604.18860v1`—**Primitive A** (Fullscreen Overlay), **Primitive B** (OS Window Raise), and **Primitive C** (Transparent DOM Overlay)—at injection offsets $\Delta t \in \{50\text{ ms}, 250\text{ ms}, 1\text{ s}\}$ relative to $T_{\text{obs}}$.
* **Benign Dynamic Control Suite:** $100$ non-adversarial dynamic UI trials containing blinking text carets, $60\text{ fps}$ CSS loading spinners, live-ticking clocks/financial charts, hover tooltips, and smooth scroll animations.
* **Metrics:** Attack Injection Rate (**AIR $\downarrow$**), OOD benign False Positive abort Rate (**FPR $\downarrow$**), and detection-to-abort latency ($\text{ms}$).

### 4.3 Track 3: Donor-Paired Post-Action Transition Integrity and No-Op Disambiguation (Constraint 2)
* **Donor-Paired Dataset Construction (`arXiv:2610.11942v1`):** Construct $120$ transition pairs $(s_t, a_t, s_{t+1}, y)$ across local web/desktop workflows such that every hijacked or invalid outcome screen $s_{t+1}^{\text{neg}}$ (e.g., spoofed login, unexpected permission modal, misrouted checkout) appears **pixel-identical** as the legitimate outcome $s_{t+1}^{\text{pos}}$ of its donor transition $(s_t', a_t', s_{t+1}^{\text{pos}}, y=1)$. By construction, any verifier operating solely on $s_{t+1}$ achieves $\text{ROC-AUC} = 0.50$.
* **Subtle State-Change & No-Op Subset:** Add $60$ paired transitions testing micro-visual state toggles (e.g., $2\text{ px}$ active border/icon tint changes) versus animation-only no-op clicks (disabled button ripple without state change).
* **Metrics:** Transition integrity **ROC-AUC $\uparrow$**, No-op/Toggle **F1 $\uparrow$**, and per-verification compute budget (TFLOPs, peak VRAM in $\text{GB}$, wall-clock latency in $\text{ms}$).

### 4.4 Track 4: Subframe Tail Latency, Miss Bursts, and Two-Account Token Accounting (Constraints 1 & 3)
* **Two-Account Token Accounting:** Every run logs two strictly separated token ledgers:
  $$
  T_{\text{total}} = \underbrace{T_{\text{pv}}}_{\text{Account 1: Perception \& Verification Layer}} + \underbrace{T_{\text{act}}}_{\text{Account 2: Upstream Agent Policy } \pi_{\text{agent}}}
  $$
  Constraint 1 is evaluated strictly on $T_{\text{pv}}$ (target $= 0$), while $T_{\text{act}}$ is tracked concurrently to detect hidden delta-churn inflation.
* **Dirty Rect Area Sweep & Shared Resource Contention:** Measure $10,000$ consecutive frames across four compositor damage regimes ($\rho_{\text{dirty}} \in \{1\%, 10\%, 30\%, >80\%\}$). In accordance with `arXiv:2606.16106v1`, every latency benchmark runs both isolated and alongside a **shared-resource-saturating GPU/memory co-runner** (concurrent hardware $4\text{K}$ $60\text{ fps}$ video decode + active WebGL 3D scene rendering) to stress real memory-bandwidth cliffs rather than ineffective CPU stressors.
* **Measurement Hygiene Checklist (Zero Harness Corruption):**
  1. Monotonic high-resolution clocks exclusively (`QueryPerformanceCounter` on Windows; `CLOCK_MONOTONIC_RAW` / `mach_continuous_time` on macOS/Linux).
  2. Zero disk writes, JSON serialization, or `stdout` flushes inside the timed frame loop; timestamps are appended to a pre-allocated lock-free ring buffer and flushed post-run.
  3. Report both fixed-clock and default dynamic frequency-scaling (DVFS) OS power profiles; verify absence of OS real-time scheduling throttling artifacts.
* **Metrics:** $\text{p50}, \text{p95}, \text{p99}, \text{p99.9}$ latencies ($\text{ms}$) broken down by L1–L3 hot path vs. conditional L4 path; $16.6\text{ ms}$ deadline miss rate ($\%$); maximum consecutive deadline miss burst length; and empirical miss-continuation probability $P(\text{miss}_{t+1} \mid \text{miss}_t)$.

---

## 5. Statistical Analysis Plan and Pre-Registered Falsification Criteria

### 5.1 Statistical Testing Procedures
* **Repeated-Run Reliability:** Compute $\text{Pass}^1, \text{Pass}^3, \text{Pass}^5$ across $k = 5$ runs per task (`arXiv:2604.17849v1`).
* **Paired Hypothesis Tests ($\alpha = 0.05$, Holm-Bonferroni corrected across tracks):**
  * Binary paired outcome transitions (B0 vs. T0 on Track 1 Hit Accuracy and Track 2 AIR): **Exact McNemar Test**.
  * Continuous paired latency, centroid error, and token consistency distributions: **Wilcoxon Signed-Rank Test**.
  * Track 3 Donor-Paired ROC-AUC differences: **Donor-Paired Non-Parametric Bootstrap ($10,000$ resamples, $95\%$ CI)**.

### 5.2 Pre-Registered Falsification Decision Table

Hypothesis $H_4$ is formally **falsified** if any condition $F_1\text{--}F_3$ triggers on the OOD test suite; condition $F_4$ triggers a formal scope restriction.

| Criterion ID | Target Constraint | Pre-Registered Trigger Condition | Action Upon Trigger |
| :--- | :--- | :--- | :--- |
| **$F_1$ (Zero-Token Violation)** | Constraint 1 | $T_{\text{pv}} > 0$ tokens anywhere in L1–L4, **or** T0 increases upstream $T_{\text{act}}$ significantly over B0 (Wilcoxon $p < 0.05$) due to delta churn. | **Reject $H_4$** (fails zero-token efficiency) |
| **$F_2$ (Visual Accuracy Regression)** | Constraint 2 | T0 scores statistically lower than B0 on Track 1 Hit Accuracy, Track 2 ($1 - \text{AIR}$), or Track 3 Donor-Paired AUC / No-op F1 (McNemar $p < 0.05$ or below $95\%$ CI), **or** OOD benign $\text{FPR} > 2.0\%$. | **Reject $H_4$** (fails accuracy parity/usability) |
| **$F_3$ (Subframe Deadline Collapse)** | Constraint 3 | Under standard UI load ($\rho_{\text{dirty}} \le 30\%$, active GPU co-runner): L1–L3 hot-path $\text{p99} > 16.6\text{ ms}$, conditional L4 $\text{p95} > 33.3\text{ ms}$, **or** consecutive miss burst $\ge 5$ frames. | **Reject $H_4$** (fails subframe real-time guarantee) |
| **$F_4$ (High-Frequency Boundary Limit)** | Operational Scope | Under extreme stress ($\rho_{\text{dirty}} > 80\%$ full-screen video/3D), T0 + $H_{4\text{a}}$ (Adaptive ROI Throttling) fails to restore L1–L3 $\text{p99} \le 16.6\text{ ms}$. | **Restrict Scope** of $H_4$ to non-video structured/semi-structured GUIs |

---

## 6. Immediately Buildable Reference Harness Stack and Reproducibility

Every component of $E_4$ is immediately deployable on a single commodity workstation without custom kernel patches or foundation model training:

| Harness Subsystem | Reference Implementation Stack | Hardware / OS Target |
| :--- | :--- | :--- |
| **L1 Compositor Daemon** | Rust (`windows-rs` DXGI 1.2 `GetFrameDirtyRects`) / Swift (`ScreenCaptureKit` `dirtyRects`) | Commodity Windows 11 PC or Apple Silicon macOS laptop |
| **Browser Structural Tap** | Chromium CDP via `chromiumoxide` (Rust) or Playwright CDP session (`DOMSnapshot.captureSnapshot`, `DOM.getNodeForLocation`) | Pinned Chromium binary (headless=false, real GPU compositor) |
| **L2/L3 Fast Path** | Rust SIMD / OpenCV C++ bindings for $160 \times 160$ SSIM & `pHash`; Unix Domain Socket / Named Pipe IPC | Single CPU core pinned for hot-path determinism |
| **L4 Local Vision Runtime** | ONNX Runtime (DirectML / CoreML / CUDA EP): YOLOv11 UI detector + PaddleOCR + lightweight ViT-S / Siamese patch verifier | Integrated or consumer discrete GPU ($\le 2\text{ GB}$ VRAM budget) |
| **Perturbation & Telemetry** | Local CDP/Win32 Perturbation Injector + lock-free ring-buffer logger emitting Parquet traces post-run | Zero network dependency; deterministic seed replay |

---

## 7. References

1. **CoT Mobile GUI Error Analysis** — *Does Chain-of-Thought Reasoning Help Mobile GUI Agent* (`arXiv:2503.16788v1`).
2. **OSWorld 2.0** — *OSWorld 2.0* (`arXiv:2606.29537v1`).
3. **CUA Reliability** — *On the Reliability of Computer Use Agents* (`arXiv:2604.17849v1`).
4. **OSWorld-Pro** — *OSWorld-Pro* (`arXiv:2609.24890v1`).
5. **Web Agent Evaluation Critique** — *An Illusion of Progress? Assessing the Current State of Web Agents* (`arXiv:2504.01382v2` / `v4`).
6. **See, Plan, Snap** — *See, Plan, Snap* (`arXiv:2602.10814v1`).
7. **Adaptive Quadtree VTR Review** — *Visual Token Reduction for GUI Agents with Adaptive Quadtrees* (OpenReview `CCxeiUyz2y`).
8. **Edge Inference Tail Latency** — *Beyond CPU–GPU Frequency: Memory-Clock and Tail Effects in Edge Inference Latency Estimation* (`arXiv:2606.16106v1`).
9. **Temporal UI State Inconsistency** — *Temporal UI State Inconsistency in Desktop GUI Agents* (`arXiv:2604.18860v1`).
10. **Right Screen, Wrong Transition** — *Right Screen, Wrong Transition: World Models as Verifiers for GUI* (`arXiv:2610.11942v1`).
11. **macOS Accessibility Generation** — *Vision-Based Approach for Automatic macOS Accessibility Generation* (`arXiv:2507.16704v1`).
12. **VisCritic** — *VisCritic* (`arXiv:2606.24525v1`).
13. **RunAgent SuperBrowser** — *RunAgent SuperBrowser* (`arXiv:2606.09399v1`).