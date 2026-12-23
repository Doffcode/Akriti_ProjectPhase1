const badge = document.getElementById("status-badge");
const modWeapon = document.getElementById("mod-weapon");
const modExpr = document.getElementById("mod-expression");
const modMove = document.getElementById("mod-movement");
const liveImg = document.getElementById("live-frame");
const resVideo = document.getElementById("result-video");
const placeholder = document.getElementById("empty-placeholder");
const summaryBar = document.getElementById("live-summary");
const uploadStatus = document.getElementById("upload-status");
const incidentsList = document.getElementById("incidents-list");

let ws = null;

async function fetchHealth() {
  try {
    const r = await fetch("/api/health");
    const data = await r.json();
    badge.textContent = `Ready · Device: ${data.device.toUpperCase()}`;
    modWeapon.checked = data.modules.weapon.enabled;
    modExpr.checked = data.modules.expression.enabled;
    modMove.checked = data.modules.movement.enabled;
  } catch {
    badge.textContent = "Server Offline";
  }
}

async function toggleModule(module, enabled) {
  await fetch("/api/modules/toggle", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ module, enabled }),
  });
}

modWeapon.addEventListener("change", () => toggleModule("weapon", modWeapon.checked));
modExpr.addEventListener("change", () => toggleModule("expression", modExpr.checked));
modMove.addEventListener("change", () => toggleModule("movement", modMove.checked));

async function refreshIncidents() {
  const r = await fetch("/api/incidents?limit=30");
  const data = await r.json();
  if (!data.incidents.length) {
    incidentsList.innerHTML = "<p style='color:#93a1b3'>No incidents logged yet.</p>";
    return;
  }
  incidentsList.innerHTML = data.incidents
    .map(
      (inc) => `
      <div class="incident-item">
        <div>
          <span class="lvl-${inc.threat_level}">${inc.threat_level}</span>
          <span> (score ${inc.score}) · t=${inc.timestamp_sec}s · tracks [${inc.track_ids.join(", ")}]</span>
          <div style="color:#93a1b3;font-size:0.85rem;margin-top:4px">${inc.reasons.join(" | ")}</div>
        </div>
        <div>
          ${inc.snapshot_path ? `<a href="/outputs/evidence/${inc.snapshot_path.split("/").pop()}" target="_blank" style="color:#60a5fa">Snapshot</a>` : ""}
        </div>
      </div>`
    )
    .join("");
}

document.getElementById("btn-refresh-incidents").addEventListener("click", refreshIncidents);

const detailsBox = document.getElementById("detection-details");

function renderDetails(data) {
  let focus = null;
  if (data.timeline && data.timeline.length) {
    focus = data.timeline.reduce((best, cur) => ((cur.threat_score || 0) >= (best.threat_score || 0) ? cur : best), data.timeline[0]);
  }
  const parts = [];
  parts.push(`<strong>Result:</strong> <span class="lvl-${data.peak_threat_level}">${data.peak_threat_level}</span> (score <strong>${data.peak_threat_score}</strong>) · Media: ${data.media_type || "video"} · Incidents: ${data.incidents.length}`);
  if (focus) {
    if (data.media_type === "video") {
      parts.push(`<strong>Peak Frame:</strong> #${focus.frame_idx} (t=${focus.timestamp_sec}s · score=${focus.threat_score})`);
    }
    if (focus.weapons && focus.weapons.length) {
      parts.push(`<strong>Weapons (${focus.weapons.length}):</strong> ` + focus.weapons.map((w) => `${w.state}:${w.label} (${w.conf})`).join(", "));
    }
    if (focus.expressions && focus.expressions.length) {
      parts.push(`<strong>Affect (${focus.expressions.length}):</strong> ` + focus.expressions.map((ex) => `ID:${ex.track_id} [${ex.backend_used}] ${ex.emotion} (agg=${ex.aggression_score}, dist=${ex.distress_score})`).join(" | "));
    }
    if (focus.movement) {
      parts.push(`<strong>Movement:</strong> MCOV=${focus.movement.mcov_global_score} (abnormal=${focus.movement.mcov_abnormal}) · Violence=${(focus.movement.violence_events || []).length} · Following=${(focus.movement.following_events || []).length}`);
    }
    if (focus.active_reasons && focus.active_reasons.length) {
      parts.push(`<strong>Reasons:</strong> ${focus.active_reasons.slice(0, 5).join(" ; ")}`);
    }
  }
  detailsBox.innerHTML = parts.map((p) => `<div style="margin:4px 0">${p}</div>`).join("");
  detailsBox.hidden = false;
}

document.getElementById("upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fileInput = document.getElementById("video-file");
  if (!fileInput.files.length) return;
  const f = fileInput.files[0];
  uploadStatus.textContent = `Processing ${f.name} (running enabled modules)...`;
  const btn = document.getElementById("btn-analyze");
  btn.disabled = true;
  const fd = new FormData();
  fd.append("file", f);
  fd.append("weapon_enabled", modWeapon.checked);
  fd.append("expression_enabled", modExpr.checked);
  fd.append("movement_enabled", modMove.checked);

  try {
    const r = await fetch("/api/analyze/upload", { method: "POST", body: fd });
    const data = await r.json();
    if (!r.ok) {
      uploadStatus.textContent = `Error: ${data.detail || r.statusText}`;
      return;
    }
    uploadStatus.textContent = `Done · ${f.name} · Peak: ${data.peak_threat_level} (${data.peak_threat_score}) · Incidents: ${data.incidents.length}`;
    placeholder.hidden = true;
    if (data.media_type === "image" && data.annotated_image_url) {
      resVideo.hidden = true;
      resVideo.pause();
      liveImg.hidden = false;
      liveImg.src = data.annotated_image_url + "?t=" + Date.now();
    } else if (data.annotated_video_url) {
      liveImg.hidden = true;
      resVideo.hidden = false;
      resVideo.src = data.annotated_video_url + "?t=" + Date.now();
      resVideo.muted = true;
      resVideo.loop = true;
      resVideo.load();
      resVideo.play().catch(() => {});
    }
    summaryBar.textContent = `File: ${f.name} | Peak Threat: ${data.peak_threat_level} (${data.peak_threat_score}) | Frames logged: ${(data.timeline || []).length}`;
    renderDetails(data);
    refreshIncidents();
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("btn-start-stream").addEventListener("click", () => {
  if (ws) ws.close();
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/ws/stream`);
  ws.onopen = () => {
    ws.send(
      JSON.stringify({
        source: document.getElementById("stream-source").value,
        weapon: modWeapon.checked,
        expression: modExpr.checked,
        movement: modMove.checked,
      })
    );
  };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.error) {
      summaryBar.textContent = `Stream error: ${msg.error}`;
      return;
    }
    if (msg.image_b64) {
      placeholder.hidden = true;
      resVideo.hidden = true;
      liveImg.hidden = false;
      liveImg.src = `data:image/jpeg;base64,${msg.image_b64}`;
    }
    const r = msg.result;
    summaryBar.textContent = `Frame ${r.frame_idx} | Threat: ${r.threat_level} (${r.threat_score}) | ${r.active_reasons.join(" ; ")}`;
    if (r.incident) refreshIncidents();
  };
});

document.getElementById("btn-stop-stream").addEventListener("click", () => {
  if (ws) {
    ws.close();
    ws = null;
  }
});

fetchHealth();
refreshIncidents();
