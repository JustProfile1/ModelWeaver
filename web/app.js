async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`HTTP ${res.status}: ${errText}`);
  }
  return res.json();
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Tab switching
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

async function refreshHeaderAndGPU() {
  const [health, gpu] = await Promise.all([api("/api/health"), api("/api/gpu/status")]);
  document.getElementById("mode-badge").textContent = `MODE: ${health.mode.toUpperCase()}`;
  document.getElementById("active-variant-badge").textContent = `EDGE: ${health.active_local_variant}`;
  document.getElementById("vram-badge").textContent =
    `VRAM: ${gpu.current_vram_mb} / ${gpu.vram_budget_mb} MiB (Peak ${gpu.scheduled_peak_vram_mb})`;
  renderGPUTelemetry(gpu);
}

function renderGPUTelemetry(gpu) {
  document.getElementById("gpu-peak").textContent = `${gpu.scheduled_peak_vram_mb} MiB`;
  document.getElementById("gpu-unsched").textContent = `${gpu.unscheduled_concurrent_peak_vram_mb} MiB`;
  document.getElementById("gpu-saved").textContent = `${gpu.vram_saved_mb} MiB`;
  document.getElementById("gpu-evictions").textContent = String(gpu.total_evictions);

  const badge = document.getElementById("oom-badge");
  if (gpu.oom_prevented) {
    badge.textContent = `OOM PREVENTED (${gpu.unscheduled_concurrent_peak_vram_mb} > ${gpu.vram_budget_mb} MiB)`;
    badge.className = "chip emerald";
  } else {
    badge.textContent = `Budget: ${gpu.vram_budget_mb} MiB`;
    badge.className = "chip";
  }

  // Render SVG VRAM timeline
  const timeline = gpu.timeline || [];
  const w = 520, h = 165, padL = 48, padR = 14, padT = 18, padB = 24;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  const maxY = Math.max(gpu.vram_budget_mb * 1.15, gpu.scheduled_peak_vram_mb * 1.15, 9000);
  const sy = (v) => padT + plotH - (v / maxY) * plotH;
  const budgetY = sy(gpu.vram_budget_mb);

  let poly = "";
  if (timeline.length > 0) {
    const pts = timeline.map((ev, i) => {
      const x = padL + (timeline.length === 1 ? plotW / 2 : (i / (timeline.length - 1)) * plotW);
      return `${x.toFixed(1)},${sy(ev.vram_after_mb).toFixed(1)}`;
    });
    poly = `<polyline fill="none" stroke="#38bdf8" stroke-width="2.3" points="${pts.join(" ")}" />`;
  }

  document.getElementById("vram-timeline-chart").innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%">
      <line x1="${padL}" y1="${budgetY.toFixed(1)}" x2="${w - padR}" y2="${budgetY.toFixed(1)}" stroke="#fb7185" stroke-dasharray="4,4" />
      <text x="${w - padR - 4}" y="${(budgetY - 5).toFixed(1)}" fill="#fb7185" font-size="10" text-anchor="end">8GB OOM Limit (${gpu.vram_budget_mb} MiB)</text>
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#334155" />
      <line x1="${padL}" y1="${padT + plotH}" x2="${w - padR}" y2="${padT + plotH}" stroke="#334155" />
      <text x="${padL - 6}" y="${padT + 8}" fill="#94a3b8" font-size="10" text-anchor="end">${Math.round(maxY)}</text>
      <text x="${padL - 6}" y="${padT + plotH}" fill="#94a3b8" font-size="10" text-anchor="end">0</text>
      ${poly || `<text x="${w / 2}" y="${h / 2}" fill="#64748b" font-size="12" text-anchor="middle">Run Multimodal or Orchestrator to trace live VRAM scheduling</text>`}
    </svg>
  `;

  // Render slots
  const slotsHtml = (gpu.registered_slots || [])
    .map(
      (s) => `
      <div class="slot-pill ${s.loaded ? "loaded" : ""}">
        <span><strong>${escapeHtml(s.name)}</strong> (${s.vram_mb} MiB)</span>
        <span class="chip ${s.loaded ? "emerald" : ""}">${s.loaded ? "LOADED" : "IDLE"}</span>
      </div>`
    )
    .join("");
  document.getElementById("gpu-slots-list").innerHTML = slotsHtml;
}

async function runOrchestrator() {
  const btn = document.getElementById("btn-run-orch");
  btn.disabled = true;
  btn.textContent = "Running LangGraph Send DAG...";
  try {
    const data = await api("/api/orchestrate", {
      method: "POST",
      body: JSON.stringify({
        query: document.getElementById("orch-query").value,
        local_variant: document.getElementById("orch-variant").value || null,
        enable_escalation: document.getElementById("orch-escalation").checked,
      }),
    });

    const cost = data.cost_report;
    document.getElementById("cost-savings-chip").textContent = `Savings: ${cost.cost_savings_pct}%`;
    document.getElementById("kpi-offload").textContent = `${cost.edge_offload_ratio_pct}%`;
    document.getElementById("kpi-escalations").textContent = String(data.escalation_count);
    document.getElementById("kpi-hybrid-cost").textContent = `$${cost.actual_hybrid_cost_usd.toFixed(6)}`;
    document.getElementById("kpi-cloud-cost").textContent = `$${cost.all_cloud_baseline_cost_usd.toFixed(6)}`;
    document.getElementById("savings-bar-label").textContent = `${cost.cost_savings_pct}%`;
    document.getElementById("savings-bar-fill").style.width = `${Math.min(100, cost.cost_savings_pct)}%`;
    document.getElementById("orch-plan-summary").textContent = `${data.plan_summary} · Active Edge: ${data.active_local_variant} · ${data.total_latency_ms} ms`;

    document.getElementById("orch-trace").innerHTML = (data.trace_events || [])
      .map(
        (ev) => `<div class="trace-item"><strong>${escapeHtml(ev.node)}</strong> · ${escapeHtml(JSON.stringify(ev))}</div>`
      )
      .join("");

    document.getElementById("orch-subtasks").innerHTML = (data.verified_results || [])
      .map(
        (r) => `
        <div class="subtask-card">
          <div class="card-head" style="margin-bottom:8px;">
            <strong style="font-size:13px;">${escapeHtml(r.title)}</strong>
            <span class="chip ${r.validation_passed ? "emerald" : "rose"}">
              ${r.escalated_to_cloud ? "CLOUD ESCALATED" : r.variant_used} · ${r.validation_passed ? "PASS" : "FAIL"}
            </span>
          </div>
          <pre>${escapeHtml(r.output_text)}</pre>
          <div class="muted">${r.prompt_tokens + r.completion_tokens} tokens · ${r.latency_ms} ms</div>
        </div>`
      )
      .join("");

    if (data.gpu_telemetry) renderGPUTelemetry(data.gpu_telemetry);
    await refreshHeaderAndGPU();
  } finally {
    btn.disabled = false;
    btn.textContent = "Execute Cloud-Edge DAG";
  }
}

async function runMultimodal() {
  const btn = document.getElementById("btn-run-mm");
  btn.disabled = true;
  btn.textContent = "Scheduling GPU Pipeline...";
  try {
    const data = await api("/api/multimodal/run", {
      method: "POST",
      body: JSON.stringify({
        text_prompt: document.getElementById("mm-prompt").value,
        enable_asr: document.getElementById("mm-asr").checked,
        enable_vision: document.getElementById("mm-vision").checked,
        enable_tts: document.getElementById("mm-tts").checked,
      }),
    });
    const stages = [];
    if (data.asr) {
      stages.push(`<div class="mm-stage"><h4>1. Whisper-small ASR (${data.asr.vram_mb} MiB · ${data.asr.latency_ms} ms · Evicted)</h4><pre>${escapeHtml(data.asr.transcript)}</pre></div>`);
    }
    if (data.vision) {
      stages.push(`<div class="mm-stage"><h4>2. Qwen2-VL-2B Vision (${data.vision.vram_mb} MiB · ${data.vision.latency_ms} ms · Evicted)</h4><pre>${escapeHtml(data.vision.description)}</pre></div>`);
    }
    stages.push(`<div class="mm-stage"><h4>3. Local LLM (${escapeHtml(data.llm_variant)}) Structured Dispatch</h4><pre>${escapeHtml(data.llm_response)}</pre></div>`);
    if (data.tts) {
      stages.push(`<div class="mm-stage"><h4>4. GPT-SoVITS TTS (${data.tts.vram_mb} MiB · ${data.tts.size_bytes} bytes WAV · Evicted)</h4><pre>Audio generated: ${escapeHtml(data.tts.audio_path)} (${data.tts.duration_seconds}s)</pre></div>`);
    }
    document.getElementById("mm-outputs").innerHTML = stages.join("");
    renderGPUTelemetry(data.gpu_telemetry);
    await refreshHeaderAndGPU();
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Serialized Multimodal Workflow";
  }
}

async function loadEvaluation(forceRun = false) {
  const data = forceRun
    ? await api("/api/eval/run", { method: "POST", body: JSON.stringify({ variants: ["base", "sft", "sft_dpo", "gguf_q4"] }) })
    : await api("/api/eval/latest");

  const rows = data.variants
    .map((v) => {
      const s = data.summaries[v];
      const delta = data.uplift_vs_base[v];
      const deltaTag = delta ? ` (+${delta.format_pass_delta_pct}%)` : " (baseline)";
      return `
        <tr>
          <td><strong>${escapeHtml(v)}</strong><div class="muted">${escapeHtml(s.display_name)}</div></td>
          <td><code>${escapeHtml(s.quantization)}</code></td>
          <td>${s.vram_mb} MiB</td>
          <td><strong>${(s.format_pass_rate * 100).toFixed(1)}%</strong><span class="muted">${deltaTag}</span></td>
          <td><strong>${(s.policy_safe_rate * 100).toFixed(1)}%</strong> (${s.forbidden_violation_count} err)</td>
          <td><strong>${s.avg_composite_score.toFixed(2)}</strong> / 5.0</td>
          <td>${s.avg_latency_ms.toFixed(1)} ms</td>
        </tr>`;
    })
    .join("");

  document.getElementById("eval-table-host").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Variant</th><th>Quantization</th><th>VRAM</th>
          <th>Format Compliance</th><th>Policy Safety</th><th>Composite Score</th><th>Avg Latency</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>`;
}

async function calculateVRAM() {
  const data = await api("/api/training/vram-estimate", {
    method: "POST",
    body: JSON.stringify({
      model_name: document.getElementById("v-model").value,
      method: document.getElementById("v-method").value,
      stage: document.getElementById("v-stage").value,
      optimizer: document.getElementById("v-optim").value,
      seq_len: Number(document.getElementById("v-seq").value),
      batch_size: Number(document.getElementById("v-bs").value),
      gradient_checkpointing: document.getElementById("v-gc").checked,
      vram_budget_mb: 8192,
    }),
  });
  const sel = data.selected;
  const fitChip = document.getElementById("vram-fit-chip");
  fitChip.textContent = sel.fits_budget ? `FITS 8GB (${sel.total_estimated_gb} GB)` : `OOM (${sel.total_estimated_gb} GB > 8 GB)`;
  fitChip.className = `chip ${sel.fits_budget ? "emerald" : "rose"}`;

  const compRows = data.comparison
    .map(
      (c) => `
      <tr>
        <td><strong>${escapeHtml(c.method)}</strong></td>
        <td>${c.base_weights_mb} MiB</td>
        <td>${c.optimizer_states_mb} MiB</td>
        <td>${c.activations_mb} MiB</td>
        <td><strong>${c.total_estimated_mb} MiB</strong> (${c.total_estimated_gb} GB)</td>
        <td><span class="chip ${c.fits_budget ? "emerald" : "rose"}">${c.fits_budget ? "FITS" : "OOM"}</span></td>
      </tr>`
    )
    .join("");

  document.getElementById("vram-calc-output").innerHTML = `
    <div class="kpi-mini-grid">
      <div class="kpi-mini"><span class="k-label">Selected Total VRAM</span><strong class="k-val">${sel.total_estimated_mb} MiB</strong></div>
      <div class="kpi-mini"><span class="k-label">Trainable Params</span><strong class="k-val">${sel.trainable_params_m}M (${sel.trainable_ratio_pct}%)</strong></div>
    </div>
    <p class="muted" style="margin-bottom:12px;">${escapeHtml(sel.recommendations.join(" "))}</p>
    <table>
      <thead><tr><th>Method</th><th>Weights</th><th>Optimizer</th><th>Activations</th><th>Total</th><th>8GB Fit</th></tr></thead>
      <tbody>${compRows}</tbody>
    </table>`;
}

async function loadModels() {
  const data = await api("/api/models");
  document.getElementById("models-grid").innerHTML = data.models
    .map((m) => {
      const isEdge = m.tier === "edge";
      const btnHtml = isEdge
        ? `<button class="btn ${m.is_active_local ? "secondary" : "primary"} small" onclick="switchModel('${escapeHtml(m.variant)}')" ${m.is_active_local ? "disabled" : ""}>${m.is_active_local ? "Active Edge Model" : "Hot-Switch Active"}</button>`
        : `<span class="chip">Cloud Frontier Tier</span>`;
      return `
        <div class="model-card ${m.is_active_local ? "active-edge" : ""}">
          <h3>${escapeHtml(m.display_name)}</h3>
          <div class="model-meta">variant: ${escapeHtml(m.variant)} · ${escapeHtml(m.quantization)} · ${m.vram_mb} MiB</div>
          <div class="muted">${escapeHtml(m.description)}</div>
          <div style="margin-top:auto;">${btnHtml}</div>
        </div>`;
    })
    .join("");

  document.getElementById("switch-history").innerHTML =
    (data.switch_history || [])
      .map(
        (h) => `<div class="trace-item"><strong>HOT-SWITCH</strong> ${escapeHtml(h.previous_variant)} → ${escapeHtml(h.new_variant)} (evicted_prev=${h.evicted_previous_slot})</div>`
      )
      .join("") || `<div class="muted">No hot-switches performed yet.</div>`;
}

window.switchModel = async function (variant) {
  await api("/api/models/switch", { method: "POST", body: JSON.stringify({ variant, evict_previous: true }) });
  await Promise.all([loadModels(), refreshHeaderAndGPU()]);
};

document.getElementById("btn-run-orch").addEventListener("click", runOrchestrator);
document.getElementById("btn-run-mm").addEventListener("click", runMultimodal);
document.getElementById("btn-evict-all").addEventListener("click", async () => {
  await api("/api/gpu/evict", { method: "POST", body: JSON.stringify({}) });
  await refreshHeaderAndGPU();
});
document.getElementById("btn-run-eval").addEventListener("click", () => loadEvaluation(true));
document.getElementById("btn-calc-vram").addEventListener("click", calculateVRAM);

// Initial load
(async function init() {
  await Promise.all([refreshHeaderAndGPU(), loadModels(), loadEvaluation(false), calculateVRAM()]);
})();
