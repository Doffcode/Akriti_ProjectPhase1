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

document.getElementById("upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fileInput = document.getElementById("video-file");
  if (!fileInput.files.length) return;
  uploadStatus.textContent = "Analyzing CCTV footage...";
  const fd = new FormData();
  fd.append("file", fileInput.files[0]);
  fd.append("weapon_enabled", modWeapon.checked);
  fd.append("expression_enabled", modExpr.checked);
  fd.append("movement_enabled", modMove.checked);

  const r = await fetch("/api/analyze/upload", { method: "POST", body: fd });
  const data = await r.json();
  uploadStatus.textContent = `Done · Peak Threat: ${data.peak_threat_level} (${data.peak_threat_score}) · Incidents: ${data.incidents.length}`;
  placeholder.hidden = true;
  liveImg.hidden = true;
  resVideo.hidden = false;
  resVideo.src = data.annotated_video_url;
  summaryBar.textContent = `Peak Threat: ${data.peak_threat_level} (${data.peak_threat_score})`;
  refreshIncidents();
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
