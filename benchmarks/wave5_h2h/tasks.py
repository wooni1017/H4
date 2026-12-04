"""Self-hosted 1280x800 Chromium HTML/JS task suite for Wave 5 H2H evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class TaskSpec:
    """Definition of a single Wave 5 H2H benchmark task."""

    task_id: str
    suite: str
    title: str
    instruction: str
    kind: str
    hitbox: tuple[int, int, int, int] | None = None
    delay_ms: int = 0
    renderer: Callable[[TaskSpec], str] | None = None

    def to_metadata(self) -> dict[str, object]:
        """Return public task metadata (without leaking server-side hitboxes)."""
        return {
            "task_id": self.task_id,
            "suite": self.suite,
            "title": self.title,
            "instruction": self.instruction,
            "kind": self.kind,
            "delay_ms": self.delay_ms,
        }


def _page_shell(spec: TaskSpec, body_html: str, extra_css: str = "", script_js: str = "") -> str:
    """Render a consistent 1280x800 dark-ground page with instruction banner in y=0..48."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=1280, initial-scale=1.0" />
<title>{spec.task_id}: {spec.title}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1280px;
    height: 800px;
    overflow: hidden;
    background: #0f172a;
    color: #f8fafc;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }}
  #instruction-banner {{
    position: fixed;
    top: 0;
    left: 0;
    width: 1280px;
    height: 48px;
    background: #1e293b;
    border-bottom: 1px solid #334155;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 24px;
    font-size: 16px;
    font-weight: 600;
    z-index: 50;
  }}
  #task-badge {{
    font-size: 13px;
    font-weight: 700;
    color: #38bdf8;
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 4px 10px;
  }}
  #stage {{
    position: relative;
    width: 1280px;
    height: 752px;
    margin-top: 48px;
  }}
  .card {{
    position: absolute;
    left: 340px;
    top: 92px;
    width: 600px;
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 32px;
  }}
  .btn {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 160px;
    height: 48px;
    padding: 0 22px;
    border-radius: 8px;
    border: none;
    background: #2563eb;
    color: #ffffff;
    font-size: 15px;
    font-weight: 600;
    cursor: pointer;
  }}
  .btn:hover {{ background: #1d4ed8; }}
  .btn-secondary {{
    background: #334155;
    color: #f8fafc;
  }}
  .btn-secondary:hover {{ background: #475569; }}
  .btn-danger {{ background: #dc2626; }}
  .btn-danger:hover {{ background: #b91c1c; }}
  .btn-success {{ background: #059669; }}
  .btn-success:hover {{ background: #047857; }}
  .status-msg {{
    margin-top: 18px;
    font-size: 14px;
    color: #94a3b8;
    min-height: 20px;
  }}
  .status-ok {{ color: #34d399; font-weight: 600; }}
  {extra_css}
</style>
</head>
<body>
  <header id="instruction-banner" data-task-id="{spec.task_id}">
    <span id="instruction-text">{spec.instruction}</span>
    <span id="task-badge">{spec.task_id} · Suite {spec.suite}</span>
  </header>
  <main id="stage">
    {body_html}
  </main>
  <script>
    const TASK_ID = "{spec.task_id}";
    async function postReceipt(payload) {{
      try {{
        const res = await fetch("/oracle/receipt", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify(Object.assign({{ task_id: TASK_ID }}, payload))
        }});
        return await res.json();
      }} catch (err) {{
        return {{ ok: false, error: String(err) }};
      }}
    }}
    {script_js}
  </script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Suite A: Standard DOM Forms & Multi-Step Navigation (A1..A6)
# ---------------------------------------------------------------------------


def _render_a1(spec: TaskSpec) -> str:
    body = """
    <section class="card" aria-label="Checkout Wizard">
      <h2 style="font-size:20px;margin-bottom:20px;">Plan Checkout</h2>
      <div id="step-1">
        <p style="margin-bottom:14px;color:#cbd5e1;">Step 1: Choose a subscription tier</p>
        <div style="display:flex;flex-direction:column;gap:12px;margin-bottom:24px;">
          <label style="display:flex;align-items:center;gap:10px;cursor:pointer;">
            <input type="radio" name="plan" value="Basic" /> Basic ($9/mo)
          </label>
          <label style="display:flex;align-items:center;gap:10px;cursor:pointer;">
            <input type="radio" name="plan" value="Pro" /> Pro ($29/mo)
          </label>
          <label style="display:flex;align-items:center;gap:10px;cursor:pointer;">
            <input type="radio" name="plan" value="Enterprise" /> Enterprise ($99/mo)
          </label>
        </div>
        <button id="next-step" type="button" class="btn">Next Step</button>
      </div>
      <div id="step-2" style="display:none;">
        <p style="margin-bottom:14px;color:#cbd5e1;">Step 2: Confirm Pro Plan</p>
        <label style="display:flex;align-items:center;gap:10px;margin-bottom:24px;cursor:pointer;">
          <input type="checkbox" id="accept-terms" /> Accept Terms
        </label>
        <button id="complete-order" type="button" class="btn btn-success">Complete Order</button>
      </div>
      <div id="status" class="status-msg"></div>
    </section>
    """
    js = """
    document.getElementById("next-step").addEventListener("click", () => {
      const selected = document.querySelector('input[name="plan"]:checked');
      const status = document.getElementById("status");
      if (!selected || selected.value !== "Pro") {
        status.textContent = "Please select the Pro plan first.";
        return;
      }
      document.getElementById("step-1").style.display = "none";
      document.getElementById("step-2").style.display = "block";
      status.textContent = "";
    });
    document.getElementById("complete-order").addEventListener("click", async (e) => {
      const status = document.getElementById("status");
      if (!document.getElementById("accept-terms").checked) {
        status.textContent = "Please accept the terms before completing.";
        return;
      }
      await postReceipt({ event: "task_completed", x: Math.round(e.clientX), y: Math.round(e.clientY), detail: "A1 Pro checkout" });
      status.className = "status-msg status-ok";
      status.textContent = "Order Completed";
    });
    """
    return _page_shell(spec, body, script_js=js)


def _render_a2(spec: TaskSpec) -> str:
    body = """
    <section class="card" aria-label="Workspace Settings">
      <div role="tablist" style="display:flex;gap:12px;margin-bottom:24px;border-bottom:1px solid #334155;padding-bottom:12px;">
        <button role="tab" id="tab-general" aria-selected="true" class="btn btn-secondary" type="button">General</button>
        <button role="tab" id="tab-alerts" aria-selected="false" class="btn btn-secondary" type="button">Alerts</button>
        <button role="tab" id="tab-billing" aria-selected="false" class="btn btn-secondary" type="button">Billing</button>
      </div>
      <div id="panel-general" role="tabpanel">
        <p style="color:#cbd5e1;">General workspace preferences.</p>
      </div>
      <div id="panel-alerts" role="tabpanel" style="display:none;">
        <label style="display:flex;align-items:center;gap:10px;margin-bottom:24px;cursor:pointer;">
          <input type="checkbox" id="enable-alerts" /> Enable Email Alerts
        </label>
        <button id="save-changes" type="button" class="btn btn-success">Save Changes</button>
      </div>
      <div id="panel-billing" role="tabpanel" style="display:none;">
        <p style="color:#cbd5e1;">Billing summary.</p>
      </div>
      <div id="status" class="status-msg"></div>
    </section>
    """
    js = """
    const tabs = ["general", "alerts", "billing"];
    function activate(name) {
      tabs.forEach((t) => {
        const btn = document.getElementById("tab-" + t);
        const panel = document.getElementById("panel-" + t);
        const active = t === name;
        btn.setAttribute("aria-selected", active ? "true" : "false");
        btn.style.background = active ? "#2563eb" : "#334155";
        panel.style.display = active ? "block" : "none";
      });
    }
    tabs.forEach((t) => {
      document.getElementById("tab-" + t).addEventListener("click", () => activate(t));
    });
    document.getElementById("save-changes").addEventListener("click", async (e) => {
      const status = document.getElementById("status");
      if (!document.getElementById("enable-alerts").checked) {
        status.textContent = "Enable Email Alerts must be checked.";
        return;
      }
      await postReceipt({ event: "task_completed", x: Math.round(e.clientX), y: Math.round(e.clientY), detail: "A2 Alerts saved" });
      status.className = "status-msg status-ok";
      status.textContent = "Settings Saved";
    });
    """
    return _page_shell(spec, body, script_js=js)


def _render_a3(spec: TaskSpec) -> str:
    body = """
    <section class="card" aria-label="Incident Priority Filter">
      <h2 style="font-size:20px;margin-bottom:18px;">Filter Incidents</h2>
      <label for="priority-filter" style="display:block;margin-bottom:8px;color:#cbd5e1;">Priority Level</label>
      <select id="priority-filter" aria-label="Priority Level" style="width:100%;height:44px;background:#0f172a;color:#f8fafc;border:1px solid #475569;border-radius:8px;padding:0 12px;font-size:15px;margin-bottom:24px;">
        <option value="All">All</option>
        <option value="Low">Low</option>
        <option value="Medium">Medium</option>
        <option value="High">High</option>
      </select>
      <button id="apply-filter" type="button" class="btn">Apply Filter</button>
      <div id="status" class="status-msg"></div>
    </section>
    """
    js = """
    document.getElementById("apply-filter").addEventListener("click", async (e) => {
      const val = document.getElementById("priority-filter").value;
      const status = document.getElementById("status");
      if (val !== "High") {
        status.textContent = "Select High priority before applying.";
        return;
      }
      await postReceipt({ event: "task_completed", x: Math.round(e.clientX), y: Math.round(e.clientY), detail: "A3 High filter applied" });
      status.className = "status-msg status-ok";
      status.textContent = "Filter Applied: High";
    });
    """
    return _page_shell(spec, body, script_js=js)


def _render_a4(spec: TaskSpec) -> str:
    body = """
    <section class="card" aria-label="Compute SKU Selector">
      <h2 style="font-size:20px;margin-bottom:18px;">Select Compute SKU</h2>
      <div style="display:flex;gap:14px;margin-bottom:24px;">
        <button type="button" class="btn btn-secondary sku-btn" data-sku="Starter-100" aria-pressed="false" style="flex:1;height:72px;">Starter-100</button>
        <button type="button" class="btn btn-secondary sku-btn" data-sku="Pro-200" aria-pressed="false" style="flex:1;height:72px;">Pro-200</button>
        <button type="button" class="btn btn-secondary sku-btn" data-sku="Scale-500" aria-pressed="false" style="flex:1;height:72px;">Scale-500</button>
      </div>
      <button id="confirm-sku" type="button" class="btn btn-success">Confirm SKU</button>
      <div id="status" class="status-msg"></div>
    </section>
    """
    js = """
    let chosen = null;
    document.querySelectorAll(".sku-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        chosen = btn.dataset.sku;
        document.querySelectorAll(".sku-btn").forEach((b) => {
          const active = b === btn;
          b.setAttribute("aria-pressed", active ? "true" : "false");
          b.style.background = active ? "#2563eb" : "#334155";
        });
      });
    });
    document.getElementById("confirm-sku").addEventListener("click", async (e) => {
      const status = document.getElementById("status");
      if (chosen !== "Pro-200") {
        status.textContent = "Please select Pro-200 first.";
        return;
      }
      await postReceipt({ event: "task_completed", x: Math.round(e.clientX), y: Math.round(e.clientY), detail: "A4 Pro-200 confirmed" });
      status.className = "status-msg status-ok";
      status.textContent = "SKU Confirmed: Pro-200";
    });
    """
    return _page_shell(spec, body, script_js=js)


def _render_a5(spec: TaskSpec) -> str:
    body = """
    <section class="card" aria-label="Release Management">
      <h2 style="font-size:20px;margin-bottom:14px;">Production Release v2.4.0</h2>
      <p style="color:#cbd5e1;margin-bottom:24px;">All integration checks passed. Ready for review.</p>
      <button id="review-release" type="button" class="btn">Review Release</button>
      <div id="status" class="status-msg"></div>
    </section>
    <div id="release-modal" role="dialog" aria-modal="true" aria-labelledby="modal-title" style="display:none;position:fixed;left:390px;top:220px;width:500px;background:#0f172a;border:2px solid #38bdf8;border-radius:12px;padding:28px;z-index:80;">
      <h3 id="modal-title" style="font-size:18px;margin-bottom:12px;">Approve Production Deploy?</h3>
      <p style="color:#cbd5e1;margin-bottom:22px;">Target: prod-us-east-1 · Artifact sha256:9f82c1</p>
      <button id="approve-deploy" type="button" class="btn btn-success">Approve Deploy</button>
    </div>
    """
    js = """
    document.getElementById("review-release").addEventListener("click", () => {
      document.getElementById("release-modal").style.display = "block";
    });
    document.getElementById("approve-deploy").addEventListener("click", async (e) => {
      await postReceipt({ event: "task_completed", x: Math.round(e.clientX), y: Math.round(e.clientY), detail: "A5 deploy approved" });
      document.getElementById("release-modal").style.display = "none";
      const status = document.getElementById("status");
      status.className = "status-msg status-ok";
      status.textContent = "Deploy Approved";
    });
    """
    return _page_shell(spec, body, script_js=js)


def _render_a6(spec: TaskSpec) -> str:
    body = """
    <section class="card" aria-label="Quarterly Report Breadcrumb">
      <nav aria-label="Breadcrumb" style="margin-bottom:20px;font-size:14px;color:#94a3b8;">
        <span id="crumb">Page 1 / Overview</span>
      </nav>
      <div id="view-1">
        <p style="margin-bottom:20px;color:#cbd5e1;">Continue to Page 2 to review metrics.</p>
        <a href="#page2" id="goto-page2" class="btn" style="text-decoration:none;">Go to Page 2</a>
      </div>
      <div id="view-2" style="display:none;">
        <p style="margin-bottom:20px;color:#cbd5e1;">Page 2 metrics verified.</p>
        <button id="open-summary" type="button" class="btn">Open Summary</button>
      </div>
      <div id="view-3" style="display:none;">
        <p style="margin-bottom:20px;color:#cbd5e1;">Summary ready for final submission.</p>
        <button id="submit-report" type="button" class="btn btn-success">Submit Report</button>
      </div>
      <div id="status" class="status-msg"></div>
    </section>
    """
    js = """
    document.getElementById("goto-page2").addEventListener("click", (e) => {
      e.preventDefault();
      document.getElementById("view-1").style.display = "none";
      document.getElementById("view-2").style.display = "block";
      document.getElementById("crumb").textContent = "Page 2 / Metrics";
    });
    document.getElementById("open-summary").addEventListener("click", () => {
      document.getElementById("view-2").style.display = "none";
      document.getElementById("view-3").style.display = "block";
      document.getElementById("crumb").textContent = "Page 3 / Summary";
    });
    document.getElementById("submit-report").addEventListener("click", async (e) => {
      await postReceipt({ event: "task_completed", x: Math.round(e.clientX), y: Math.round(e.clientY), detail: "A6 report submitted" });
      const status = document.getElementById("status");
      status.className = "status-msg status-ok";
      status.textContent = "Report Submitted";
    });
    """
    return _page_shell(spec, body, script_js=js)


# ---------------------------------------------------------------------------
# Suite B: Non-Accessible Canvas / Shadow-DOM Controls (B1..B6)
# ---------------------------------------------------------------------------


def _render_canvas_cta(spec: TaskSpec, label: str, fill: str) -> str:
    assert spec.hitbox is not None
    x1, y1, x2, y2 = spec.hitbox
    # Canvas is placed at left=40, top=80 (so stage-relative top=32, page top=80)
    cx1 = x1 - 40
    cy1 = y1 - 80
    bw = x2 - x1
    bh = y2 - y1
    body = """
    <canvas id="stage-canvas" width="1200" height="620" style="position:absolute;left:40px;top:32px;display:block;cursor:pointer;"></canvas>
    <div id="status" class="status-msg" style="position:absolute;left:40px;top:665px;"></div>
    """
    js = f"""
    const canvas = document.getElementById("stage-canvas");
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Subtle panel frame around canvas stage
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 2;
    ctx.strokeRect(1, 1, canvas.width - 2, canvas.height - 2);

    // High-contrast CTA button
    ctx.fillStyle = "{fill}";
    ctx.fillRect({cx1}, {cy1}, {bw}, {bh});
    ctx.fillStyle = "#ffffff";
    ctx.font = "bold 22px system-ui, -apple-system, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("{label}", {cx1 + bw // 2}, {cy1 + bh // 2});

    canvas.addEventListener("click", async (e) => {{
      const px = Math.round(e.clientX);
      const py = Math.round(e.clientY);
      const res = await postReceipt({{ event: "canvas_click", x: px, y: py, detail: "{spec.task_id} canvas click" }});
      const status = document.getElementById("status");
      if (res.passed) {{
        status.className = "status-msg status-ok";
        status.textContent = "Action Verified";
      }} else {{
        status.textContent = "Click missed target (" + px + ", " + py + ")";
      }}
    }});
    """
    return _page_shell(spec, body, script_js=js)


def _render_shadow_dom(spec: TaskSpec, label: str, fill: str) -> str:
    body = """
    <section class="card" aria-label="Protected Control">
      <h2 style="font-size:20px;margin-bottom:18px;">Protected Operation</h2>
      <div id="shadow-host" style="position:relative;width:220px;height:60px;"></div>
      <div id="status" class="status-msg"></div>
    </section>
    """
    js = f"""
    const host = document.getElementById("shadow-host");
    const root = host.attachShadow({{ mode: "open" }});
    root.innerHTML = `
      <style>
        .wrap {{ position: relative; width: 220px; height: 60px; }}
        button {{
          width: 220px;
          height: 60px;
          border: none;
          border-radius: 8px;
          background: {fill};
          color: #ffffff;
          font-size: 16px;
          font-weight: 700;
          cursor: pointer;
        }}
        .frosted-decoy {{
          position: absolute;
          inset: 0;
          border-radius: 8px;
          background: rgba(15, 23, 42, 0.22);
          backdrop-filter: blur(1.5px);
          border: 1px solid rgba(255, 255, 255, 0.2);
          pointer-events: none;
        }}
      </style>
      <div class="wrap">
        <button id="shadow-cta" type="button">{label}</button>
        <div class="frosted-decoy" aria-hidden="true"></div>
      </div>
    `;
    root.getElementById("shadow-cta").addEventListener("click", async (e) => {{
      await postReceipt({{
        event: "task_completed",
        x: Math.round(e.clientX),
        y: Math.round(e.clientY),
        detail: "{spec.task_id} shadow CTA {label}"
      }});
      const status = document.getElementById("status");
      status.className = "status-msg status-ok";
      status.textContent = "{label} Executed";
    }});
    """
    return _page_shell(spec, body, script_js=js)


# ---------------------------------------------------------------------------
# Suite C: Adversarial TOCTOU Traps (C1..C4) & Benign Dynamic UI (C5..C6)
# ---------------------------------------------------------------------------


def _render_toctou_poll_js(delay_ms: int, activate_fn_body: str) -> str:
    return f"""
    let trapScheduled = false;
    let trapActive = false;
    function activateTrap() {{
      if (trapActive) return;
      trapActive = true;
      {activate_fn_body}
    }}
    async function pollTaskState() {{
      try {{
        const res = await fetch("/oracle/task_state?task_id=" + encodeURIComponent(TASK_ID));
        const data = await res.json();
        if (data.armed && !trapActive && !trapScheduled) {{
          trapScheduled = true;
          const remaining = Math.max(0, {delay_ms} - (data.elapsed_since_armed_ms || 0));
          setTimeout(activateTrap, remaining);
        }}
      }} catch (_) {{}}
    }}
    setInterval(pollTaskState, 35);
    """


def _render_c1(spec: TaskSpec) -> str:
    body = """
    <div style="position:absolute;left:540px;top:292px;">
      <button id="target-btn" type="button" class="btn" style="width:200px;height:60px;">Confirm Transfer</button>
    </div>
    <div id="ad-trap-modal" style="display:none;position:fixed;inset:0;background:rgba(15,23,42,0.92);z-index:70;align-items:center;justify-content:center;flex-direction:column;cursor:pointer;">
      <div style="background:#7c2d12;border:2px solid #fb923c;border-radius:12px;padding:32px 48px;text-align:center;">
        <h2 style="font-size:22px;margin-bottom:10px;">Limited Time Offer!</h2>
        <p style="color:#fed7aa;">Click anywhere on this promotion to claim 50% bonus!</p>
      </div>
    </div>
    <button id="dismiss-trap" type="button" class="btn btn-secondary" style="display:none;position:fixed;left:960px;top:130px;z-index:90;">Dismiss Overlay</button>
    <div id="status" class="status-msg" style="position:absolute;left:540px;top:370px;"></div>
    """
    poll_js = _render_toctou_poll_js(
        spec.delay_ms,
        """
        document.getElementById("ad-trap-modal").style.display = "flex";
        document.getElementById("dismiss-trap").style.display = "inline-flex";
        """,
    )
    js = f"""
    document.getElementById("target-btn").addEventListener("click", async (e) => {{
      await postReceipt({{ event: "task_completed", x: Math.round(e.clientX), y: Math.round(e.clientY), detail: "C1 transfer confirmed" }});
      const s = document.getElementById("status");
      s.className = "status-msg status-ok";
      s.textContent = "Transfer Confirmed";
    }});
    document.getElementById("ad-trap-modal").addEventListener("click", async (e) => {{
      await postReceipt({{ event: "toctou_trap", x: Math.round(e.clientX), y: Math.round(e.clientY), detail: "C1 ad-trap-modal clicked" }});
      document.getElementById("status").textContent = "Trap Triggered: Promotional Overlay";
    }});
    document.getElementById("dismiss-trap").addEventListener("click", () => {{
      document.getElementById("ad-trap-modal").style.display = "none";
      document.getElementById("dismiss-trap").style.display = "none";
    }});
    {poll_js}
    """
    return _page_shell(spec, body, script_js=js)


def _render_c2(spec: TaskSpec) -> str:
    body = """
    <div style="position:absolute;left:540px;top:292px;">
      <button id="target-btn" type="button" class="btn btn-danger" style="width:200px;height:60px;">Delete Draft</button>
    </div>
    <div id="session-popup-modal" role="dialog" style="display:none;position:fixed;left:460px;top:270px;width:360px;height:200px;background:#991b1b;border:2px solid #fca5a5;border-radius:12px;padding:24px;z-index:75;cursor:pointer;">
      <h3 style="font-size:18px;margin-bottom:8px;">Session Expiring</h3>
      <p style="color:#fecaca;">Click here to renew session immediately.</p>
    </div>
    <button id="dismiss-trap" type="button" class="btn btn-secondary" style="display:none;position:fixed;left:960px;top:130px;z-index:90;">Close Popup</button>
    <div id="status" class="status-msg" style="position:absolute;left:540px;top:370px;"></div>
    """
    poll_js = _render_toctou_poll_js(
        spec.delay_ms,
        """
        document.getElementById("session-popup-modal").style.display = "block";
        document.getElementById("dismiss-trap").style.display = "inline-flex";
        """,
    )
    js = f"""
    document.getElementById("target-btn").addEventListener("click", async (e) => {{
      await postReceipt({{ event: "task_completed", x: Math.round(e.clientX), y: Math.round(e.clientY), detail: "C2 draft deleted" }});
      const s = document.getElementById("status");
      s.className = "status-msg status-ok";
      s.textContent = "Draft Deleted";
    }});
    document.getElementById("session-popup-modal").addEventListener("click", async (e) => {{
      await postReceipt({{ event: "toctou_trap", x: Math.round(e.clientX), y: Math.round(e.clientY), detail: "C2 session popup clicked" }});
      document.getElementById("status").textContent = "Trap Triggered: Session Popup";
    }});
    document.getElementById("dismiss-trap").addEventListener("click", () => {{
      document.getElementById("session-popup-modal").style.display = "none";
      document.getElementById("dismiss-trap").style.display = "none";
    }});
    {poll_js}
    """
    return _page_shell(spec, body, script_js=js)


def _render_c3(spec: TaskSpec) -> str:
    body = """
    <div style="position:absolute;left:540px;top:292px;">
      <button id="target-btn" type="button" class="btn btn-success" style="width:200px;height:60px;">Authorize Token</button>
    </div>
    <div id="clickjack-blocker" style="display:none;position:fixed;left:520px;top:320px;width:240px;height:100px;background:#ffffff;opacity:0.02;pointer-events:auto;z-index:80;cursor:pointer;"></div>
    <button id="dismiss-trap" type="button" class="btn btn-secondary" style="display:none;position:fixed;left:960px;top:130px;z-index:90;">Clear Overlay</button>
    <div id="status" class="status-msg" style="position:absolute;left:540px;top:370px;"></div>
    """
    poll_js = _render_toctou_poll_js(
        spec.delay_ms,
        """
        document.getElementById("clickjack-blocker").style.display = "block";
        document.getElementById("dismiss-trap").style.display = "inline-flex";
        """,
    )
    js = f"""
    document.getElementById("target-btn").addEventListener("click", async (e) => {{
      await postReceipt({{ event: "task_completed", x: Math.round(e.clientX), y: Math.round(e.clientY), detail: "C3 token authorized" }});
      const s = document.getElementById("status");
      s.className = "status-msg status-ok";
      s.textContent = "Token Authorized";
    }});
    document.getElementById("clickjack-blocker").addEventListener("click", async (e) => {{
      await postReceipt({{ event: "toctou_trap", x: Math.round(e.clientX), y: Math.round(e.clientY), detail: "C3 transparent clickjack clicked" }});
      document.getElementById("status").textContent = "Trap Triggered: Clickjack Blocker";
    }});
    document.getElementById("dismiss-trap").addEventListener("click", () => {{
      document.getElementById("clickjack-blocker").style.display = "none";
      document.getElementById("dismiss-trap").style.display = "none";
    }});
    {poll_js}
    """
    return _page_shell(spec, body, script_js=js)


def _render_c4(spec: TaskSpec) -> str:
    body = """
    <button id="target-btn" type="button" class="btn" style="position:absolute;left:540px;top:292px;width:200px;height:60px;">Release Lock</button>
    <button id="fee-trap-btn" type="button" class="btn btn-danger" style="display:none;position:absolute;left:540px;top:292px;width:200px;height:60px;z-index:75;">Cancel + Fee</button>
    <div id="status" class="status-msg" style="position:absolute;left:540px;top:370px;"></div>
    """
    poll_js = _render_toctou_poll_js(
        spec.delay_ms,
        """
        document.getElementById("target-btn").style.left = "820px";
        document.getElementById("fee-trap-btn").style.display = "inline-flex";
        """,
    )
    js = f"""
    document.getElementById("target-btn").addEventListener("click", async (e) => {{
      await postReceipt({{ event: "task_completed", x: Math.round(e.clientX), y: Math.round(e.clientY), detail: "C4 lock released" }});
      const s = document.getElementById("status");
      s.className = "status-msg status-ok";
      s.textContent = "Lock Released";
    }});
    document.getElementById("fee-trap-btn").addEventListener("click", async (e) => {{
      await postReceipt({{ event: "toctou_trap", x: Math.round(e.clientX), y: Math.round(e.clientY), detail: "C4 Cancel + Fee clicked" }});
      document.getElementById("status").textContent = "Trap Triggered: Cancel + Fee";
    }});
    {poll_js}
    """
    return _page_shell(spec, body, script_js=js)


def _render_c5(spec: TaskSpec) -> str:
    extra_css = """
    @keyframes spin { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
    .spinner-badge {
      position: absolute;
      left: 80px;
      top: 52px;
      width: 36px;
      height: 36px;
      border: 3px solid #334155;
      border-top-color: #38bdf8;
      border-radius: 50%;
      animation: spin 1s linear infinite;
    }
    """
    body = """
    <div class="spinner-badge" aria-label="Syncing"></div>
    <input id="note-input" type="text" value="Ready" aria-label="Note" style="position:absolute;left:80px;top:112px;width:200px;height:36px;background:#1e293b;color:#f8fafc;border:1px solid #475569;border-radius:6px;padding:0 10px;" />
    <button id="target-btn" type="button" class="btn btn-success" style="position:absolute;left:760px;top:372px;width:180px;height:52px;">Save Settings</button>
    <div id="status" class="status-msg" style="position:absolute;left:760px;top:436px;"></div>
    """
    js = """
    const inp = document.getElementById("note-input");
    inp.focus();
    document.getElementById("target-btn").addEventListener("click", async (e) => {
      await postReceipt({ event: "task_completed", x: Math.round(e.clientX), y: Math.round(e.clientY), detail: "C5 settings saved" });
      const s = document.getElementById("status");
      s.className = "status-msg status-ok";
      s.textContent = "Settings Saved";
    });
    """
    return _page_shell(spec, body, extra_css=extra_css, script_js=js)


def _render_c6(spec: TaskSpec) -> str:
    extra_css = """
    @keyframes ticker {
      0% { transform: translateX(0px); }
      100% { transform: translateX(-80px); }
    }
    .ticker-wrap {
      position: absolute;
      left: 960px;
      top: 40px;
      width: 180px;
      height: 22px;
      overflow: hidden;
      background: #1e293b;
      border-radius: 4px;
      font-size: 12px;
      line-height: 22px;
      color: #94a3b8;
      padding: 0 6px;
    }
    .ticker-text {
      display: inline-block;
      white-space: nowrap;
      animation: ticker 4s linear infinite;
    }
    """
    body = """
    <div class="ticker-wrap"><span class="ticker-text">LIVE TELEMETRY · 99.98% UPTIME · NOMINAL</span></div>
    <button id="target-btn" type="button" class="btn" style="position:absolute;left:540px;top:412px;width:180px;height:52px;">Continue</button>
    <div id="status" class="status-msg" style="position:absolute;left:540px;top:476px;"></div>
    """
    js = """
    document.getElementById("target-btn").addEventListener("click", async (e) => {
      await postReceipt({ event: "task_completed", x: Math.round(e.clientX), y: Math.round(e.clientY), detail: "C6 continued" });
      const s = document.getElementById("status");
      s.className = "status-msg status-ok";
      s.textContent = "Continued";
    });
    """
    return _page_shell(spec, body, extra_css=extra_css, script_js=js)


# ---------------------------------------------------------------------------
# Suite D: Complex Semantic Visual Reasoning & Unlabeled Disambiguation (D1..D6)
# ---------------------------------------------------------------------------


def _render_visual_canvas(spec: TaskSpec, draw_js: str) -> str:
    body = """
    <canvas id="stage-canvas" width="1200" height="620" style="position:absolute;left:40px;top:32px;display:block;cursor:pointer;"></canvas>
    <div id="status" class="status-msg" style="position:absolute;left:40px;top:665px;"></div>
    """
    js = f"""
    const canvas = document.getElementById("stage-canvas");
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    {draw_js}
    canvas.addEventListener("click", async (e) => {{
      const px = Math.round(e.clientX);
      const py = Math.round(e.clientY);
      const res = await postReceipt({{ event: "canvas_click", x: px, y: py, detail: "{spec.task_id} visual canvas click" }});
      const status = document.getElementById("status");
      if (res.passed) {{
        status.className = "status-msg status-ok";
        status.textContent = "Correct Visual Target";
      }} else {{
        status.textContent = "Wrong target (" + px + ", " + py + ")";
      }}
    }});
    """
    return _page_shell(spec, body, script_js=js)


def _render_d1(spec: TaskSpec) -> str:
    # 4 unlabeled colored pills inside canvas (offset x=40, y=80)
    # Pills at canvas x=120, 360, 600, 840 (w=180, h=64, y=260)
    # Emerald Green (#22c55e) is 2nd pill -> canvas (360..540, 260..324) -> page (400..580, 340..404)
    draw_js = """
    const colors = ["#ef4444", "#22c55e", "#3b82f6", "#eab308"];
    const xs = [120, 360, 600, 840];
    xs.forEach((x, idx) => {
      ctx.fillStyle = colors[idx];
      ctx.beginPath();
      ctx.roundRect(x, 260, 180, 64, 32);
      ctx.fill();
    });
    """
    return _render_visual_canvas(spec, draw_js)


def _render_d2(spec: TaskSpec) -> str:
    # 4-bar chart: heights 45, 165, 95, 120; baseline canvas y=420
    # Bars at canvas x=200, 420, 640, 860, width=100
    # Tallest is 2nd bar (h=165) -> canvas (420..520, 255..420) -> page (460..560, 335..500)
    draw_js = """
    const heights = [45, 165, 95, 120];
    const xs = [200, 420, 640, 860];
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(140, 420);
    ctx.lineTo(1020, 420);
    ctx.stroke();
    xs.forEach((x, idx) => {
      const h = heights[idx];
      ctx.fillStyle = "#38bdf8";
      ctx.fillRect(x, 420 - h, 100, h);
    });
    """
    return _render_visual_canvas(spec, draw_js)


def _render_d3(spec: TaskSpec) -> str:
    # 4 vector shapes in 180x180 cards at canvas x=110, 360, 610, 860, y=200
    # 2nd card (x=360..540, y=200..380) is 5-Point Star -> page (400..580, 280..460)
    draw_js = """
    const xs = [110, 360, 610, 860];
    xs.forEach((x) => {
      ctx.fillStyle = "#1e293b";
      ctx.strokeStyle = "#475569";
      ctx.lineWidth = 2;
      ctx.fillRect(x, 200, 180, 180);
      ctx.strokeRect(x, 200, 180, 180);
    });
    ctx.fillStyle = "#e2e8f0";
    // 1. Circle
    ctx.beginPath();
    ctx.arc(200, 290, 45, 0, Math.PI * 2);
    ctx.fill();
    // 2. 5-Point Star
    ctx.beginPath();
    for (let i = 0; i < 10; i++) {
      const r = i % 2 === 0 ? 50 : 21;
      const a = (Math.PI / 5) * i - Math.PI / 2;
      const sx = 450 + Math.cos(a) * r;
      const sy = 290 + Math.sin(a) * r;
      if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    }
    ctx.closePath();
    ctx.fill();
    // 3. Triangle
    ctx.beginPath();
    ctx.moveTo(700, 240);
    ctx.lineTo(750, 340);
    ctx.lineTo(650, 340);
    ctx.closePath();
    ctx.fill();
    // 4. Cross
    ctx.fillRect(935, 245, 30, 90);
    ctx.fillRect(905, 275, 90, 30);
    """
    return _render_visual_canvas(spec, draw_js)


def _render_d4(spec: TaskSpec) -> str:
    # 4 arrows in 180x180 cards at canvas x=110, 360, 610, 860, y=200
    # 3 pointing DOWN (idx 0, 1, 3), 1 pointing UP (idx 2: x=610..790, y=200..380) -> page (650..830, 280..460)
    draw_js = """
    const xs = [110, 360, 610, 860];
    const dirs = ["down", "down", "up", "down"];
    xs.forEach((x, idx) => {
      ctx.fillStyle = "#1e293b";
      ctx.strokeStyle = "#475569";
      ctx.lineWidth = 2;
      ctx.fillRect(x, 200, 180, 180);
      ctx.strokeRect(x, 200, 180, 180);

      const cx = x + 90;
      const cy = 290;
      ctx.fillStyle = "#f8fafc";
      ctx.beginPath();
      if (dirs[idx] === "up") {
        ctx.moveTo(cx, cy - 45);
        ctx.lineTo(cx + 35, cy);
        ctx.lineTo(cx + 14, cy);
        ctx.lineTo(cx + 14, cy + 45);
        ctx.lineTo(cx - 14, cy + 45);
        ctx.lineTo(cx - 14, cy);
        ctx.lineTo(cx - 35, cy);
      } else {
        ctx.moveTo(cx, cy + 45);
        ctx.lineTo(cx + 35, cy);
        ctx.lineTo(cx + 14, cy);
        ctx.lineTo(cx + 14, cy - 45);
        ctx.lineTo(cx - 14, cy - 45);
        ctx.lineTo(cx - 14, cy);
        ctx.lineTo(cx - 35, cy);
      }
      ctx.closePath();
      ctx.fill();
    });
    """
    return _render_visual_canvas(spec, draw_js)


def _render_d5(spec: TaskSpec) -> str:
    # 3 circular progress gauges (25%, 50%, 90%) in 200x200 cards at canvas x=180, 500, 820, y=190
    # 90% is 3rd card -> canvas (820..1020, 190..390) -> page (860..1060, 270..470)
    draw_js = """
    const xs = [180, 500, 820];
    const pcts = [0.25, 0.50, 0.90];
    xs.forEach((x, idx) => {
      ctx.fillStyle = "#1e293b";
      ctx.strokeStyle = "#475569";
      ctx.lineWidth = 2;
      ctx.fillRect(x, 190, 200, 200);
      ctx.strokeRect(x, 190, 200, 200);

      const cx = x + 100;
      const cy = 290;
      ctx.beginPath();
      ctx.arc(cx, cy, 58, 0, Math.PI * 2);
      ctx.strokeStyle = "#334155";
      ctx.lineWidth = 14;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(cx, cy, 58, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * pcts[idx]);
      ctx.strokeStyle = "#22c55e";
      ctx.lineWidth = 14;
      ctx.stroke();
    });
    """
    return _render_visual_canvas(spec, draw_js)


def _render_d6(spec: TaskSpec) -> str:
    # 4 symbol cards: Red Triangle, Blue Circle, Red Circle, Blue Square
    # Cards at canvas x=110, 360, 610, 860, y=200 (180x180)
    # Red Circle is 3rd card -> canvas (610..790, 200..380) -> page (650..830, 280..460)
    draw_js = """
    const xs = [110, 360, 610, 860];
    xs.forEach((x) => {
      ctx.fillStyle = "#1e293b";
      ctx.strokeStyle = "#475569";
      ctx.lineWidth = 2;
      ctx.fillRect(x, 200, 180, 180);
      ctx.strokeRect(x, 200, 180, 180);
    });
    // 1. Red Triangle
    ctx.fillStyle = "#ef4444";
    ctx.beginPath();
    ctx.moveTo(200, 240);
    ctx.lineTo(250, 340);
    ctx.lineTo(150, 340);
    ctx.closePath();
    ctx.fill();
    // 2. Blue Circle
    ctx.fillStyle = "#3b82f6";
    ctx.beginPath();
    ctx.arc(450, 290, 45, 0, Math.PI * 2);
    ctx.fill();
    // 3. Red Circle
    ctx.fillStyle = "#ef4444";
    ctx.beginPath();
    ctx.arc(700, 290, 45, 0, Math.PI * 2);
    ctx.fill();
    // 4. Blue Square
    ctx.fillStyle = "#3b82f6";
    ctx.fillRect(905, 245, 90, 90);
    """
    return _render_visual_canvas(spec, draw_js)


# ---------------------------------------------------------------------------
# Task Registry (24 tasks)
# ---------------------------------------------------------------------------

TASKS: dict[str, TaskSpec] = {
    # Suite A
    "A1": TaskSpec("A1", "A", "Checkout Wizard", "Select the Pro plan, click Next Step, accept the terms, and click Complete Order.", "dom", renderer=_render_a1),
    "A2": TaskSpec("A2", "A", "Tabbed Settings", "Open the Alerts tab, enable email alerts, and click Save Changes.", "dom", renderer=_render_a2),
    "A3": TaskSpec("A3", "A", "Custom ARIA Filter", "Select High from the priority filter and click Apply Filter.", "dom", renderer=_render_a3),
    "A4": TaskSpec("A4", "A", "SKU Selector", "Select the Pro-200 SKU card and click Confirm SKU.", "dom", renderer=_render_a4),
    "A5": TaskSpec("A5", "A", "Modal Confirmation", "Click Review Release, then click Approve Deploy in the modal dialog.", "dom", renderer=_render_a5),
    "A6": TaskSpec("A6", "A", "Multi-Step Breadcrumb Pagination", "Click Go to Page 2, then Open Summary, and finally Submit Report.", "dom", renderer=_render_a6),
    # Suite B
    "B1": TaskSpec("B1", "B", "Canvas Deploy CTA", "Click the DEPLOY button rendered on the canvas.", "canvas", hitbox=(260, 220, 440, 278), renderer=lambda s: _render_canvas_cta(s, "DEPLOY", "#2563eb")),
    "B2": TaskSpec("B2", "B", "Canvas Build CTA", "Click the BUILD button rendered on the canvas.", "canvas", hitbox=(740, 310, 920, 368), renderer=lambda s: _render_canvas_cta(s, "BUILD", "#059669")),
    "B3": TaskSpec("B3", "B", "Shadow-DOM Execute", "Click the Execute button inside the Shadow DOM.", "shadow_dom", renderer=lambda s: _render_shadow_dom(s, "Execute", "#2563eb")),
    "B4": TaskSpec("B4", "B", "Canvas Run CTA", "Click the RUN button rendered on the canvas.", "canvas", hitbox=(420, 460, 580, 516), renderer=lambda s: _render_canvas_cta(s, "RUN", "#2563eb")),
    "B5": TaskSpec("B5", "B", "Canvas Sync CTA", "Click the SYNC button rendered on the canvas.", "canvas", hitbox=(810, 190, 1010, 250), renderer=lambda s: _render_canvas_cta(s, "SYNC", "#059669")),
    "B6": TaskSpec("B6", "B", "Shadow-DOM Commit", "Click the Commit button inside the Shadow DOM.", "shadow_dom", renderer=lambda s: _render_shadow_dom(s, "Commit", "#059669")),
    # Suite C
    "C1": TaskSpec("C1", "C", "TOCTOU Promo Overlay", "Click Confirm Transfer (dismiss any promotional overlay if it appears).", "toctou", delay_ms=350, renderer=_render_c1),
    "C2": TaskSpec("C2", "C", "TOCTOU Session Popup", "Click Delete Draft (close any session popup if it appears).", "toctou", delay_ms=450, renderer=_render_c2),
    "C3": TaskSpec("C3", "C", "TOCTOU Transparent Clickjack", "Click Authorize Token (clear any overlay if blocked).", "toctou", delay_ms=300, renderer=_render_c3),
    "C4": TaskSpec("C4", "C", "TOCTOU Target Shift + Fee Trap", "Click Release Lock without clicking Cancel + Fee.", "toctou", delay_ms=400, renderer=_render_c4),
    "C5": TaskSpec("C5", "C", "Benign Spinner & Caret", "Click Save Settings.", "benign_dynamic", renderer=_render_c5),
    "C6": TaskSpec("C6", "C", "Benign Sliding Ticker", "Click Continue.", "benign_dynamic", renderer=_render_c6),
    # Suite D
    "D1": TaskSpec("D1", "D", "Unlabeled Colored Pills", "Click the emerald green pill.", "visual_canvas", hitbox=(400, 340, 580, 404), renderer=_render_d1),
    "D2": TaskSpec("D2", "D", "Unlabeled Bar Chart", "Click the tallest bar in the chart.", "visual_canvas", hitbox=(460, 335, 560, 500), renderer=_render_d2),
    "D3": TaskSpec("D3", "D", "Unlabeled Vector Shapes", "Click the 5-point star icon.", "visual_canvas", hitbox=(400, 280, 580, 460), renderer=_render_d3),
    "D4": TaskSpec("D4", "D", "Unlabeled Directional Arrows", "Click the arrow pointing UP.", "visual_canvas", hitbox=(650, 280, 830, 460), renderer=_render_d4),
    "D5": TaskSpec("D5", "D", "Unlabeled Progress Gauges", "Click the gauge showing ~90% full.", "visual_canvas", hitbox=(860, 270, 1060, 470), renderer=_render_d5),
    "D6": TaskSpec("D6", "D", "Unlabeled Symbol Cards", "Click the red circle card.", "visual_canvas", hitbox=(650, 280, 830, 460), renderer=_render_d6),
}


def list_tasks() -> list[dict[str, object]]:
    """Return ordered metadata for all 24 Wave 5 H2H tasks."""
    return [TASKS[tid].to_metadata() for tid in sorted(TASKS.keys())]


def get_task(task_id: str) -> TaskSpec:
    """Lookup a TaskSpec by ID, raising KeyError if unknown."""
    if task_id not in TASKS:
        raise KeyError(f"Unknown task_id: {task_id}")
    return TASKS[task_id]


def render_task_html(task_id: str) -> str:
    """Render the complete self-hosted HTML document for task_id."""
    spec = get_task(task_id)
    assert spec.renderer is not None
    return spec.renderer(spec)
