#!/usr/bin/env python3
"""Record a real, silent browser screen-capture demo of the live FastAPI web dashboard.

Starts the actual FastAPI server (`src.app.server:app`) with the genuine SurveillancePipeline,
opens it in headless Google Chrome via Playwright (1280x720), toggles modules, uploads real
image and CCTV video files through the UI, waits for live processing, plays the actual H.264
annotated outputs inline, shows the live Incident Log populating, and saves a single silent
H.264 MP4 to `outputs/Akriti_Real_Web_Demo_ScreenRecording.mp4`.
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
CHROME_BIN = "/usr/bin/google-chrome"
FFMPEG_BIN = shutil.which("ffmpeg") or str(Path.home() / ".local" / "bin" / "ffmpeg")
HOST = "127.0.0.1"
PORT = 8000
BASE_URL = f"http://{HOST}:{PORT}"

# Subtle visual cursor dot + click ripple so viewers see every real click and interaction.
CURSOR_INIT_JS = r"""
(() => {
  const init = () => {
    if (document.getElementById('__demo_cursor')) return;
    const dot = document.createElement('div');
    dot.id = '__demo_cursor';
    dot.style.cssText = [
      'position:fixed', 'top:0', 'left:0', 'width:16px', 'height:16px',
      'border-radius:50%', 'background:rgba(56,189,248,0.85)',
      'border:2px solid #ffffff', 'box-shadow:0 0 8px rgba(0,0,0,0.65)',
      'pointer-events:none', 'z-index:2147483647',
      'transform:translate(-50%,-50%)', 'transition:transform 0.08s ease'
    ].join(';');
    document.body.appendChild(dot);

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


def move_and_click(page: Page, selector: str, pause_after: float = 0.35) -> None:
    loc = page.locator(selector)
    loc.scroll_into_view_if_needed()
    box = loc.bounding_box()
    if box:
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, steps=10)
        page.wait_for_timeout(180)
    loc.click()
    page.wait_for_timeout(int(pause_after * 1000))


def set_checkbox(page: Page, selector: str, target: bool) -> None:
    loc = page.locator(selector)
    if loc.is_checked() != target:
        move_and_click(page, selector, pause_after=0.25)


def upload_and_analyze(page: Page, file_path: Path, wait_sec_after: float = 3.5, is_video: bool = False) -> None:
    assert file_path.exists(), f"Missing file: {file_path}"
    page.evaluate("window.scrollTo({top: 0, behavior: 'smooth'})")
    page.wait_for_timeout(350)

    # Highlight file input visually, then attach the real file.
    inp = page.locator("#video-file")
    box = inp.bounding_box()
    if box:
        page.mouse.move(box["x"] + box["width"] / 3, box["y"] + box["height"] / 2, steps=10)
        page.wait_for_timeout(200)
    inp.set_input_files(str(file_path))
    page.wait_for_timeout(450)

    # Click Analyze Image / CCTV Clip, move cursor aside so button stays readable, and wait for live backend processing.
    move_and_click(page, "#btn-analyze", pause_after=0.1)
    page.mouse.move(1220, 130, steps=8)
    page.wait_for_function(
        """() => {
            const txt = (document.getElementById('upload-status')?.textContent || '');
            return txt.startsWith('Done') || txt.startsWith('Error');
        }""",
        timeout=180_000,
    )
    status_txt = page.locator("#upload-status").inner_text()
    print(f"  [{file_path.name}] -> {status_txt}", flush=True)
    if status_txt.startswith("Error"):
        raise RuntimeError(f"Upload failed for {file_path.name}: {status_txt}")

    if is_video:
        # Ensure video element has loaded real video frames and is actively playing.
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
    db_path = PROJECT_ROOT / "outputs" / "incidents.db"
    db_backup = None

    # Temporarily back up existing incidents.db so the recording visibly starts empty and populates live.
    tmp_dir = Path(tempfile.mkdtemp(prefix="akriti_web_demo_"))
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
                context.add_init_script(CURSOR_INIT_JS)
                page = context.new_page()

                print("Opening web dashboard...", flush=True)
                page.goto(BASE_URL, wait_until="networkidle")
                page.wait_for_function(
                    "() => (document.getElementById('status-badge')?.textContent || '').startsWith('Ready')",
                    timeout=30_000,
                )
                page.wait_for_timeout(2000)

                # Brief view of empty Incident Log at start
                smooth_scroll(page, 400, wait_ms=1100)
                smooth_scroll(page, 0, wait_ms=900)

                # 1. Weapon-Only Image Uploads (gun, knife, blunt_object)
                print("Demo 1: Weapon-Only image uploads...", flush=True)
                set_checkbox(page, "#mod-weapon", True)
                set_checkbox(page, "#mod-expression", False)
                set_checkbox(page, "#mod-movement", False)
                page.wait_for_timeout(400)

                upload_and_analyze(page, PROJECT_ROOT / "demo_assets/weapon_samples/gun_3.jpg", wait_sec_after=3.5, is_video=False)
                upload_and_analyze(page, PROJECT_ROOT / "demo_assets/weapon_samples/knife_3.jpg", wait_sec_after=3.2, is_video=False)
                upload_and_analyze(page, PROJECT_ROOT / "demo_assets/weapon_samples/blunt_object_0.jpg", wait_sec_after=3.5, is_video=False)

                # 2. Expression-Only Image Uploads (HSEmotion anger & fear)
                print("Demo 2: Expression-Only image uploads (HSEmotion)...", flush=True)
                set_checkbox(page, "#mod-weapon", False)
                set_checkbox(page, "#mod-expression", True)
                set_checkbox(page, "#mod-movement", False)
                page.wait_for_timeout(400)

                upload_and_analyze(page, PROJECT_ROOT / "demo_assets/expression_samples/anger_2.jpg", wait_sec_after=3.2, is_video=False)
                upload_and_analyze(page, PROJECT_ROOT / "demo_assets/expression_samples/fear_0.jpg", wait_sec_after=3.2, is_video=False)

                # 3. Full 3-Module Pipeline on Real Abnormal CCTV Video
                print("Demo 3: Full pipeline on real_abnormal_cctv.mp4...", flush=True)
                set_checkbox(page, "#mod-weapon", True)
                set_checkbox(page, "#mod-expression", True)
                set_checkbox(page, "#mod-movement", True)
                page.wait_for_timeout(400)

                upload_and_analyze(page, PROJECT_ROOT / "samples/real_abnormal_cctv.mp4", wait_sec_after=6.0, is_video=True)

                # Scroll down to inspect live populated Incident Log & Evidence
                smooth_scroll(page, 600, wait_ms=2600)
                smooth_scroll(page, 0, wait_ms=700)

                # 4. Full 3-Module Pipeline on Real Normal CCTV Video
                print("Demo 4: Full pipeline on real_normal_cctv.mp4...", flush=True)
                upload_and_analyze(page, PROJECT_ROOT / "samples/real_normal_cctv.mp4", wait_sec_after=5.5, is_video=True)

                # 5. Movement-Only Toggle on Real Abnormal CCTV Video
                print("Demo 5: Movement-Only mode on real_abnormal_cctv.mp4...", flush=True)
                set_checkbox(page, "#mod-weapon", False)
                set_checkbox(page, "#mod-expression", False)
                set_checkbox(page, "#mod-movement", True)
                page.wait_for_timeout(400)

                upload_and_analyze(page, PROJECT_ROOT / "samples/real_abnormal_cctv.mp4", wait_sec_after=5.5, is_video=True)

                # Final view of full Incident Log
                smooth_scroll(page, 900, wait_ms=2800)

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
            "-an",  # strictly NO audio
            "-c:v", "libx264", "-preset", "fast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(OUT_MP4),
        ]
        subprocess.run(cmd, check=True)
        size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
        print(f"Saved silent real web demo video: {OUT_MP4} ({size_mb:.2f} MB)", flush=True)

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
