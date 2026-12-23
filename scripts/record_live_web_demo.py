#!/usr/bin/env python3
"""Record a real, silent, expanded browser screen-capture demo of the live FastAPI web dashboard.

Uses 100% genuine, watermark-free real-world images and HD CCTV surveillance clips across:
  1. Weapon Detector ONLY (4 real-world images + 2 real CCTV videos)
  2. Facial & Context Emotion ONLY — HSEmotion + EMOTIC fallback (4 real-world images + 3 real CCTV videos)
  3. Body Movement & Following ONLY — MCOV-LR + Pose (2 real CCTV frames + 3 real CCTV videos)
  4. ALL 3 MODULES ENABLED TOGETHER — Integrated pipeline (1 real multi-person image + 3 real CCTV videos)
     plus live Incident Log & Evidence review with Snapshot links.

Produces ONE single silent H.264 MP4 at `outputs/Akriti_Real_Web_Demo_ScreenRecording.mp4`.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_MP4 = PROJECT_ROOT / "outputs" / "Akriti_Real_Web_Demo_ScreenRecording.mp4"
STAGE_DIR = Path(
    "/home/shiva/.gemini/antigravity-cli/brain/21f8a0e4-e138-4d12-bbc5-b40e3c6d4767/scratch/real_world_demo"
)
CHROME_BIN = "/usr/bin/google-chrome"
FFMPEG_BIN = shutil.which("ffmpeg") or str(Path.home() / ".local" / "bin" / "ffmpeg")
HOST = "127.0.0.1"
PORT = 8000
BASE_URL = f"http://{HOST}:{PORT}"

CURSOR_AND_TAG_INIT_JS = r"""
(() => {
  const init = () => {
    if (document.getElementById('__demo_cursor')) return;
    const dot = document.createElement('div');
    dot.id = '__demo_cursor';
    dot.style.cssText = [
      'position:fixed', 'top:0', 'left:0', 'width:15px', 'height:15px',
      'border-radius:50%', 'background:rgba(56,189,248,0.85)',
      'border:2px solid #ffffff', 'box-shadow:0 0 8px rgba(0,0,0,0.65)',
      'pointer-events:none', 'z-index:2147483647',
      'transform:translate(-50%,-50%)', 'transition:transform 0.08s ease'
    ].join(';');
    document.body.appendChild(dot);

    const tag = document.createElement('div');
    tag.id = '__demo_tag';
    tag.style.cssText = [
      'position:fixed', 'bottom:12px', 'right:14px', 'padding:5px 12px',
      'border-radius:999px', 'background:rgba(15,23,42,0.88)',
      'border:1px solid rgba(56,189,248,0.6)', 'color:#e2e8f0',
      'font:600 12px/1.3 system-ui,sans-serif', 'pointer-events:none',
      'z-index:2147483645', 'box-shadow:0 4px 12px rgba(0,0,0,0.45)',
      'display:none'
    ].join(';');
    document.body.appendChild(tag);

    document.addEventListener('mousemove', (e) => {
      dot.style.left = e.clientX + 'px';
      dot.style.top = e.clientY + 'px';
    }, true);

    document.addEventListener('mousedown', (e) => {
      const ripple = document.createElement('div');
      ripple.style.cssText = [
        'position:fixed', `left:${e.clientX}px`, `top:${e.clientY}px`,
        'width:12px', 'height:12px', 'border-radius:50%',
        'border:2.5px solid #38bdf8', 'pointer-events:none',
        'z-index:2147483646', 'transform:translate(-50%,-50%) scale(1)',
        'opacity:0.95', 'transition:transform 0.45s ease-out, opacity 0.45s ease-out'
      ].join(';');
      document.body.appendChild(ripple);
      requestAnimationFrame(() => {
        ripple.style.transform = 'translate(-50%,-50%) scale(3.2)';
        ripple.style.opacity = '0';
      });
      setTimeout(() => ripple.remove(), 500);
    }, true);
  };
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
"""


def set_tag(page: Page, text: str) -> None:
    page.evaluate(
        """(t) => {
            const el = document.getElementById('__demo_tag');
            if (!el) return;
            el.textContent = t;
            el.style.display = t ? 'block' : 'none';
        }""",
        text,
    )


def wait_for_server(timeout_sec: float = 90.0) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/api/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Server did not become healthy at {BASE_URL} within {timeout_sec}s")


def move_and_click(page: Page, selector: str, pause_after: float = 0.28) -> None:
    loc = page.locator(selector)
    loc.scroll_into_view_if_needed()
    box = loc.bounding_box()
    if box:
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, steps=8)
        page.wait_for_timeout(120)
    loc.click()
    page.wait_for_timeout(int(pause_after * 1000))


def set_checkbox(page: Page, selector: str, target: bool) -> None:
    loc = page.locator(selector)
    if loc.is_checked() != target:
        move_and_click(page, selector, pause_after=0.2)


def upload_and_analyze(
    page: Page,
    file_path: Path,
    tag_text: str,
    wait_sec_after: float = 3.0,
    is_video: bool = False,
) -> None:
    assert file_path.exists(), f"Missing file: {file_path}"
    set_tag(page, tag_text)
    page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
    page.wait_for_timeout(250)

    inp = page.locator("#video-file")
    box = inp.bounding_box()
    if box:
        page.mouse.move(box["x"] + box["width"] / 3, box["y"] + box["height"] / 2, steps=8)
        page.wait_for_timeout(150)
    inp.set_input_files(str(file_path))
    page.wait_for_timeout(300)

    move_and_click(page, "#btn-analyze", pause_after=0.1)
    page.mouse.move(1220, 120, steps=6)
    page.wait_for_function(
        """() => {
            const txt = (document.getElementById('upload-status')?.textContent || '');
            return txt.startsWith('Done') || txt.startsWith('Error');
        }""",
        timeout=240_000,
    )
    status_txt = page.locator("#upload-status").inner_text()
    print(f"  [{file_path.name}] -> {status_txt}", flush=True)
    if status_txt.startswith("Error"):
        raise RuntimeError(f"Upload failed for {file_path.name}: {status_txt}")

    if is_video:
        page.wait_for_function(
            """() => {
                const v = document.getElementById('result-video');
                return v && !v.hidden && v.readyState >= 2;
            }""",
            timeout=30_000,
        )
        page.evaluate("() => { const v = document.getElementById('result-video'); v.muted = true; v.loop = true; v.play().catch(() => {}); }")
    else:
        page.wait_for_function(
            """() => {
                const img = document.getElementById('live-frame');
                return img && !img.hidden && img.complete && img.naturalWidth > 0;
            }""",
            timeout=20_000,
        )

    page.wait_for_timeout(int(wait_sec_after * 1000))


def smooth_scroll(page: Page, y: int, wait_ms: int = 1200) -> None:
    page.evaluate(f"window.scrollTo({{top: {y}, behavior: 'smooth'}})")
    page.wait_for_timeout(wait_ms)


def main() -> None:
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    assert STAGE_DIR.exists(), f"Missing staged real-world demo assets at {STAGE_DIR}"

    db_path = PROJECT_ROOT / "outputs" / "incidents.db"
    db_backup = None
    tmp_dir = Path(tempfile.mkdtemp(prefix="akriti_web_demo_v2_"))
    if db_path.exists():
        db_backup = tmp_dir / "incidents.db.bak"
        shutil.copy2(db_path, db_backup)
        db_path.unlink()

    server_log = tmp_dir / "uvicorn.log"
    server_proc = None
    webm_path: Path | None = None

    try:
        print("Starting live FastAPI server...", flush=True)
        with open(server_log, "w", encoding="utf-8") as logf:
            server_proc = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "src.app.server:app", "--host", HOST, "--port", str(PORT)],
                cwd=str(PROJECT_ROOT),
                stdout=logf,
                stderr=subprocess.STDOUT,
            )
            wait_for_server(timeout_sec=120.0)
            print("Server ready at", BASE_URL, flush=True)

            video_dir = tmp_dir / "video"
            video_dir.mkdir(parents=True, exist_ok=True)

            with sync_playwright() as p:
                browser = p.chromium.launch(
                    executable_path=CHROME_BIN,
                    headless=True,
                    args=["--no-sandbox", "--disable-dev-shm-usage", "--autoplay-policy=no-user-gesture-required"],
                )
                context = browser.new_context(
                    viewport={"width": 1280, "height": 720},
                    record_video_dir=str(video_dir),
                    record_video_size={"width": 1280, "height": 720},
                )
                context.add_init_script(CURSOR_AND_TAG_INIT_JS)
                page = context.new_page()

                print("Opening web dashboard...", flush=True)
                page.goto(BASE_URL, wait_until="networkidle")
                page.wait_for_function(
                    "() => (document.getElementById('status-badge')?.textContent || '').startsWith('Ready')",
                    timeout=30_000,
                )
                set_tag(page, "Live Dashboard · Real-World Samples")
                page.wait_for_timeout(1800)

                # --- SECTION 1: WEAPON DETECTOR ONLY (4 real images + 2 real CCTV videos) ---
                print("Section 1: Weapon-Only (4 real images + 2 real CCTV videos)...", flush=True)
                set_checkbox(page, "#mod-weapon", True)
                set_checkbox(page, "#mod-expression", False)
                set_checkbox(page, "#mod-movement", False)
                page.wait_for_timeout(300)

                upload_and_analyze(page, STAGE_DIR / "outdoor_handgun_firing.jpg", "Weapon Only · Image 1/4: Outdoor Handgun Firing", wait_sec_after=3.0)
                upload_and_analyze(page, STAGE_DIR / "concealed_waistband_revolver.jpg", "Weapon Only · Image 2/4: Partially Occluded Revolver", wait_sec_after=3.0)
                upload_and_analyze(page, STAGE_DIR / "handgun_aiming_scene.jpg", "Weapon Only · Image 3/4: Aiming Handgun Frame", wait_sec_after=2.8)
                upload_and_analyze(page, STAGE_DIR / "outdoor_bat_scene.jpg", "Weapon Only · Image 4/4: Outdoor Bat (Blunt Object)", wait_sec_after=3.0)
                upload_and_analyze(page, STAGE_DIR / "bus_assault_cctv.mp4", "Weapon Only · Video 1/2: Real Bus CCTV (720p)", wait_sec_after=4.5, is_video=True)
                upload_and_analyze(page, STAGE_DIR / "parking_lot_calm_cctv.mp4", "Weapon Only · Video 2/2: Calm Parking Lot CCTV", wait_sec_after=3.8, is_video=True)

                # --- SECTION 2: EXPRESSION ONLY (4 real scenes + 3 real CCTV videos) ---
                print("Section 2: Expression-Only (4 real images + 3 real CCTV videos)...", flush=True)
                set_checkbox(page, "#mod-weapon", False)
                set_checkbox(page, "#mod-expression", True)
                set_checkbox(page, "#mod-movement", False)
                page.wait_for_timeout(300)

                upload_and_analyze(page, STAGE_DIR / "street_umpire_anger.jpg", "Expression Only · Image 1/4: Real Outdoor Anger (HSEmotion)", wait_sec_after=3.0)
                upload_and_analyze(page, STAGE_DIR / "street_motorbike_scene.jpg", "Expression Only · Image 2/4: Street Scene (HSEmotion)", wait_sec_after=2.8)
                upload_and_analyze(page, STAGE_DIR / "back_turned_emotic_fallback.jpg", "Expression Only · Image 3/4: Back-Turned (EMOTIC Fallback)", wait_sec_after=3.0)
                upload_and_analyze(page, STAGE_DIR / "outdoor_smiling_people.jpg", "Expression Only · Image 4/4: Calm Smiling (HSEmotion+EMOTIC)", wait_sec_after=2.8)
                upload_and_analyze(page, STAGE_DIR / "bus_assault_cctv.mp4", "Expression Only · Video 1/3: Real Bus CCTV Affect", wait_sec_after=4.5, is_video=True)
                upload_and_analyze(page, STAGE_DIR / "corridor_fight_cctv.mp4", "Expression Only · Video 2/3: Corridor Fight Affect", wait_sec_after=4.5, is_video=True)
                upload_and_analyze(page, STAGE_DIR / "calm_4person_cctv.mp4", "Expression Only · Video 3/3: Calm 4-Person CCTV", wait_sec_after=4.0, is_video=True)

                # --- SECTION 3: MOVEMENT ONLY (2 real CCTV frames + 3 real CCTV videos) ---
                print("Section 3: Movement-Only (2 real frames + 3 real CCTV videos)...", flush=True)
                set_checkbox(page, "#mod-weapon", False)
                set_checkbox(page, "#mod-expression", False)
                set_checkbox(page, "#mod-movement", True)
                page.wait_for_timeout(300)

                upload_and_analyze(page, STAGE_DIR / "office_altercation_frame.jpg", "Movement Only · Image 1/2: Office CCTV Pose Frame", wait_sec_after=2.8)
                upload_and_analyze(page, STAGE_DIR / "corridor_fight_frame.jpg", "Movement Only · Image 2/2: Fight CCTV Pose Frame", wait_sec_after=2.8)
                upload_and_analyze(page, STAGE_DIR / "bus_assault_cctv.mp4", "Movement Only · Video 1/3: Bus Assault MCOV+Violence", wait_sec_after=4.5, is_video=True)
                upload_and_analyze(page, STAGE_DIR / "office_altercation_cctv.mp4", "Movement Only · Video 2/3: Office CCTV MCOV+Violence", wait_sec_after=4.5, is_video=True)
                upload_and_analyze(page, STAGE_DIR / "mall_atrium_calm_cctv.mp4", "Movement Only · Video 3/3: Calm Mall Atrium CCTV", wait_sec_after=3.8, is_video=True)

                # --- SECTION 4: ALL 3 MODULES ENABLED TOGETHER (1 image + 3 real CCTV videos) ---
                print("Section 4: ALL 3 Modules Enabled Together...", flush=True)
                set_checkbox(page, "#mod-weapon", True)
                set_checkbox(page, "#mod-expression", True)
                set_checkbox(page, "#mod-movement", True)
                page.wait_for_timeout(350)

                upload_and_analyze(page, STAGE_DIR / "street_umpire_anger.jpg", "All 3 Modules · Image: Multi-Person Real Scene", wait_sec_after=3.2)
                upload_and_analyze(page, STAGE_DIR / "corridor_fight_cctv.mp4", "All 3 Modules · Video 1/3: Corridor Fight (4 Threat Types)", wait_sec_after=5.2, is_video=True)
                upload_and_analyze(page, STAGE_DIR / "bus_assault_cctv.mp4", "All 3 Modules · Video 2/3: Real Bus Assault CCTV (720p)", wait_sec_after=5.2, is_video=True)
                upload_and_analyze(page, STAGE_DIR / "parking_lot_calm_cctv.mp4", "All 3 Modules · Video 3/3: Calm Parking Lot (NONE 0.0)", wait_sec_after=4.2, is_video=True)

                # Scroll down to show live Incident Log & Evidence populated with real snapshots
                set_tag(page, "Live Incident Log & Evidence Snapshots")
                smooth_scroll(page, 620, wait_ms=2800)
                smooth_scroll(page, 1050, wait_ms=2500)

                video_obj = page.video
                context.close()
                browser.close()
                if video_obj is not None:
                    webm_path = Path(video_obj.path())

        if webm_path is None or not webm_path.exists():
            raise RuntimeError("Playwright did not produce a recorded .webm file.")

        print(f"Transcoding {webm_path.name} -> silent H.264 MP4...", flush=True)
        cmd = [
            FFMPEG_BIN, "-y", "-loglevel", "error",
            "-i", str(webm_path),
            "-an",
            "-c:v", "libx264", "-preset", "fast", "-crf", "22",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(OUT_MP4),
        ]
        subprocess.run(cmd, check=True)
        size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
        print(f"Saved expanded real-world web demo: {OUT_MP4} ({size_mb:.2f} MB)", flush=True)

    finally:
        if server_proc is not None and server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                server_proc.kill()
        if db_backup is not None and db_backup.exists():
            shutil.copy2(db_backup, db_path)
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
