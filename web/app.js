(() => {
  const $ = (id) => document.getElementById(id);
  const qs = new URLSearchParams(location.search);
  const API = (qs.get("api") || window.RUNWAY_API_BASE || "").replace(/\/$/, "");
  const KEY_STORE = "runway-sentinel-key"; // sessionStorage: cleared when the tab closes
  let run = null, chart = null, defaults = {};

  const money = (x) => (x < 0 ? "-$" : "$") + Math.abs(Math.round(x)).toLocaleString("en-US");
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  function safeGet(k) { try { return sessionStorage.getItem(k) || ""; } catch { return ""; } }
  function safeSet(k, v) { try { sessionStorage.setItem(k, v); } catch { /* private mode */ } }

  async function api(path, body) {
    const headers = { "Content-Type": "application/json" };
    const key = $("apikey").value.trim();
    if (key && $("provider").value !== "offline") headers["X-LLM-API-Key"] = key;
    const res = await fetch(API + path, body ? { method: "POST", headers, body: JSON.stringify(body) } : { headers });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    return data;
  }

  function llmOpts() {
    const provider = $("provider").value;
    return { provider, model: $("model").value.trim() || null };
  }

  function setBusy(b, msg) {
    for (const id of ["run", "approve", "revise", "reject"]) $(id).disabled = b;
    $("status").className = "muted";
    $("status").textContent = msg || "";
  }

  function fail(e) {
    setBusy(false);
    $("status").className = "error";
    $("status").textContent = e.message;
  }

  function syncProvider() {
    const p = $("provider").value;
    $("model").placeholder = defaults[p] || "default";
    $("apikey").disabled = p === "offline";
    $("apikey").placeholder = p === "claude" ? "Paste your Anthropic API key" :
      p === "offline" ? "Not needed in offline mode" : "Paste your Gemini API key";
  }

  function render(r) {
    run = r;
    $("results").hidden = false;
    const risk = r.risk, fc = r.forecast, after = r.actions.forecast_after;
    $("k-risk").textContent = risk.level.toUpperCase();
    $("k-risk").className = "v lvl-" + risk.level;
    $("k-breach").textContent = risk.breach_week ? `Week ${risk.breach_week}` : "None";
    $("k-min").textContent = money(risk.min_balance);
    $("k-runway").textContent = risk.runway_weeks == null ? "Cash-positive" : `${risk.runway_weeks} wks`;

    const css = getComputedStyle(document.documentElement);
    const c = (v) => css.getPropertyValue(v).trim();
    const labels = fc.weeks.map((w) => "W" + w.week);
    const data = {
      labels,
      datasets: [
        { label: "Closing cash (no action)", data: fc.weeks.map((w) => w.closing), borderColor: c("--red"), backgroundColor: c("--red"), tension: .25 },
        { label: "With recommended plan", data: after.weeks.map((w) => w.closing), borderColor: c("--green"), backgroundColor: c("--green"), borderDash: [6, 4], tension: .25 },
        { label: "Cash covenant", data: labels.map(() => risk.min_cash), borderColor: c("--muted"), pointRadius: 0, borderWidth: 1 },
      ],
    };
    if (chart) chart.destroy();
    chart = new Chart($("chart"), {
      type: "line", data,
      options: {
        maintainAspectRatio: false, animation: false,
        plugins: { legend: { labels: { color: c("--ink") } },
                   tooltip: { callbacks: { label: (x) => `${x.dataset.label}: ${money(x.parsed.y)}` } } },
        scales: { y: { ticks: { color: c("--muted"), callback: (v) => "$" + (v / 1e6).toFixed(1) + "M" }, grid: { color: c("--line") } },
                  x: { ticks: { color: c("--muted") }, grid: { display: false } } },
      },
    });

    $("drivers").innerHTML = risk.drivers.length
      ? risk.drivers.map((d) => `<li><b>${esc(d.name)}</b> - ${money(d.impact)}<div class="muted">${esc(d.detail)}</div></li>`).join("")
      : `<li class="muted">No covenant breach in the 13-week horizon.</li>`;
    $("findings").textContent = JSON.stringify(r.findings, null, 2);

    const recs = r.actions.recommended;
    $("actions").innerHTML = recs.length
      ? recs.map((a) => `<li><label><input type="checkbox" data-id="${esc(a.id)}" checked> <span>${esc(a.title)}<div class="d">${esc(a.detail)}</div></span></label></li>`).join("")
      : `<li class="muted">No action needed. Approve to issue the brief.</li>`;
    const waiting = !!r.pending_approval;
    $("approvalRow").hidden = !waiting;
    document.querySelectorAll("#actions input").forEach((x) => (x.disabled = !waiting));
    if (!waiting && r.status === "rejected") $("actions").insertAdjacentHTML("beforeend", `<li class="error">Plan rejected by ${esc(r.approval.approver)}.</li>`);

    $("briefCard").hidden = !r.brief;
    if (r.brief) $("brief").innerHTML = md(r.brief);
    const llmFail = r.trace.find((t) => /failed|ungrounded/.test(t.msg));
    $("llmWarn").hidden = !llmFail;
    if (llmFail) $("llmWarn").textContent = `LLM issue: ${llmFail.msg}. Check the API key and model id; the agents used deterministic fallbacks so figures are still exact.`;
    $("trace").innerHTML = r.trace.map((t) => `<li><code>${esc(t.node)}</code> ${esc(t.msg)}</li>`).join("");
  }

  // Tiny Markdown subset: headings, bullets, bold, paragraphs. Escapes first.
  function md(src) {
    const out = [];
    let list = false;
    for (const raw of esc(src).split("\n")) {
      const line = raw.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
      if (/^\s*[-*] /.test(line)) { if (!list) { out.push("<ul>"); list = true; } out.push("<li>" + line.replace(/^\s*[-*] /, "") + "</li>"); continue; }
      if (list) { out.push("</ul>"); list = false; }
      if (/^#{1,4} /.test(line)) out.push("<h3>" + line.replace(/^#+ /, "") + "</h3>");
      else if (line.trim()) out.push("<p>" + line + "</p>");
    }
    if (list) out.push("</ul>");
    return out.join("");
  }

  async function start() {
    const p = $("provider").value;
    if (p !== "offline" && !$("apikey").value.trim()) return fail(new Error("Paste an API key, or pick Offline demo."));
    safeSet(KEY_STORE, $("apikey").value.trim());
    setBusy(true, "Agents working: planner, forecaster, specialists, risk, action planner...");
    try {
      const r = await api("/api/runs", { scenario: $("scenario").value, question: $("question").value, ...llmOpts() });
      render(r);
      setBusy(false, `Run ${r.run_id} is waiting for your approval.`);
    } catch (e) { fail(e); }
  }

  async function decide(decision) {
    if (!run) return;
    const exclude = [...document.querySelectorAll("#actions input[type=checkbox]")].filter((x) => !x.checked).map((x) => x.dataset.id);
    if (decision === "revise" && !exclude.length) return fail(new Error("Untick at least one action to revise."));
    setBusy(true, decision === "approve" ? "Writing the CEO brief..." : "Re-planning...");
    try {
      const r = await api(`/api/runs/${run.run_id}/approval`, { decision, approver: $("approver").value || "CEO", exclude, ...llmOpts() });
      render(r);
      setBusy(false, r.pending_approval ? "Revised plan is waiting for approval." : `Run ${r.status}.`);
    } catch (e) { fail(e); }
  }

  async function init() {
    $("apikey").value = safeGet(KEY_STORE);
    // The free-tier server sleeps when idle; say so instead of showing an empty form.
    const slow = setTimeout(() => setBusy(true, "Waking up the demo server (free tier, up to ~50 s)..."), 1200);
    try {
      const [scs, cfg] = await Promise.all([api("/api/scenarios"), api("/api/config")]);
      clearTimeout(slow);
      setBusy(false, "");
      defaults = cfg.default_models;
      $("scenario").innerHTML = scs.map((s) => `<option value="${esc(s.id)}">${esc(s.id.replace("_", " "))} - opening ${money(s.opening_balance)}</option>`).join("");
      $("scenario").value = qs.get("scenario") || "late_whale";
      if (qs.get("provider")) $("provider").value = qs.get("provider");
      syncProvider();
      if (qs.get("autorun")) { await start(); if (qs.get("autoapprove")) await decide("approve"); }
    } catch (e) {
      clearTimeout(slow);
      fail(new Error(`Cannot reach the API at ${API || location.origin} (${e.message}). On the free Render tier the first call can take ~50s to wake up; retry shortly.`));
    }
  }

  $("provider").addEventListener("change", syncProvider);
  $("run").addEventListener("click", start);
  $("approve").addEventListener("click", () => decide("approve"));
  $("revise").addEventListener("click", () => decide("revise"));
  $("reject").addEventListener("click", () => decide("reject"));
  init();
})();
