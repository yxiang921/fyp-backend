"""Two-thread camera stream: a capture/display thread plus an asynchronous AI thread."""
from __future__ import annotations

import logging
import re
import threading
import time
from collections import deque
from typing import Any, Dict, Iterator, List, Optional

import cv2
import numpy as np

from app.services.face_service import VisionEngine

logger = logging.getLogger("findsight.camera")

OPEN_TIMEOUT_MS = 10_000      # give up opening a network stream after this long
READ_TIMEOUT_MS = 5_000       # give up waiting for a network frame after this long
NO_FRAME_RECONNECT_S = 5.0    # reconnect when no frame has arrived for this long
STATS_EVERY_S = 15.0          # how often the AI thread logs throughput
JPEG_QUALITY = 80


def redact(source: str) -> str:
    """Hide credentials embedded in a stream URL before logging it."""
    return re.sub(r"//[^/@\s]+@", "//***@", str(source))


class CameraStream:
    """Captures camera frames at full FPS and runs AI asynchronously.

    Thread 1 (display):  camera.read() → draw AI overlays → encode JPEG → publish
    Thread 2 (AI):       latest raw frame → VisionEngine.process_frame()

    Each start() begins a new "run" with its own stop event, so a restart never
    waits for the previous run's threads (which may be blocked in a read).
    """

    def __init__(self, engine: VisionEngine, camera_index: str | int = 0, camera_id: str = "") -> None:
        self.engine = engine
        self.camera_index = camera_index
        self.camera_id = camera_id or str(camera_index)

        # ── Display frame (JPEG bytes) – consumed by Flask generator ──
        self._display_frame: Optional[bytes] = None
        self._display_seq = 0
        self._display_cond = threading.Condition()

        # ── Raw frame buffer – single slot, always the latest frame ──
        self._raw_frame: Optional[np.ndarray] = None
        self._raw_lock = threading.Lock()
        self._raw_frame_ready = threading.Event()

        # ── State ──────────────────────────────────────────────────────
        self._state_lock = threading.Lock()
        self._run_id = 0
        self._stop_event = threading.Event()
        self._stop_event.set()
        self._state = "stopped"
        self._message = "Recognition is stopped. Press Start Recognition."
        self._last_error: Optional[str] = None
        self._frames_read = 0
        self._frames_processed = 0
        self._last_frame_at: Optional[float] = None
        self._events: deque = deque(maxlen=30)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def start(self) -> None:
        with self._state_lock:
            if not self._stop_event.is_set():
                return
            self._run_id += 1
            run_id = self._run_id
            stop = threading.Event()
            self._stop_event = stop
            self._frames_read = self._frames_processed = 0
            self._last_frame_at = None
            self._last_error = None
            self.engine.reset_tracking()
        with self._display_cond:
            self._display_frame = None
        self._set_state(run_id, "connecting", f"Starting camera {redact(self.camera_index)}")

        threading.Thread(target=self._display_loop, args=(run_id, stop), daemon=True,
                         name=f"camera-display-{self.camera_id}").start()
        threading.Thread(target=self._ai_loop, args=(run_id, stop), daemon=True,
                         name=f"camera-ai-{self.camera_id}").start()

    @property
    def is_running(self) -> bool:
        with self._state_lock:
            return not self._stop_event.is_set()

    def stop(self) -> None:
        """Stop inference. The capture thread releases the camera itself."""
        with self._state_lock:
            if self._stop_event.is_set():
                return
            self._stop_event.set()
            run_id = self._run_id
        self._raw_frame_ready.set()  # unblock AI thread if waiting
        self._set_state(run_id, "stopped", "Recognition is stopped. Press Start Recognition.")
        with self._display_cond:
            self._display_frame = None
            self._display_seq += 1
            self._display_cond.notify_all()

    def status(self) -> Dict[str, Any]:
        """Snapshot for the API: what the stream is doing and recent events."""
        with self._state_lock:
            last = self._last_frame_at
            return {
                "state": self._state,
                "message": self._message,
                "last_error": self._last_error,
                "frames_read": self._frames_read,
                "frames_processed": self._frames_processed,
                "seconds_since_last_frame": round(time.time() - last, 1) if last else None,
                "metrics": self.engine.get_fps_metrics(),
                "events": list(self._events),
            }

    def frames(self) -> Iterator[bytes]:
        """Generator for Flask multi-part streaming.

        Yields each new camera frame once. While no frame is available it yields
        a status card about once a second, so the viewer sees what is happening
        instead of a black box.

        Something is always written at least once a second. A closed browser is
        only noticed on a write, so a silent feed would hold its server thread
        forever and eventually block every request, including /health.
        """
        last_seq = -1
        while True:
            with self._display_cond:
                if self._display_seq == last_seq or self._display_frame is None:
                    self._display_cond.wait(timeout=1.0)
                frame, seq = self._display_frame, self._display_seq
            last_seq = seq
            if frame is None:
                with self._state_lock:
                    state, message = self._state, self._message
                frame = status_card(self.camera_id, state, message)
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _set_state(self, run_id: int, state: str, message: str, *, error: bool = False) -> None:
        with self._state_lock:
            if run_id != self._run_id:
                return  # an old run finishing late must not overwrite the new one
            if self._stop_event.is_set() and state != "stopped":
                return  # threads winding down after stop() keep the "stopped" state
            changed = (state, message) != (self._state, self._message)
            self._state, self._message = state, message
            if error:
                self._last_error = message
            if changed:
                self._events.append({"at": time.strftime("%H:%M:%S"), "state": state, "message": message})
        if changed:
            (logger.warning if error else logger.info)("[%s] %s: %s", self.camera_id, state, message)

    def _open(self) -> cv2.VideoCapture:
        source = self.camera_index
        if str(source).isdigit():
            camera = cv2.VideoCapture(int(source))
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return camera
        # Network stream: bounded open/read times so a dead URL fails fast
        # instead of blocking for OpenCV's ~30 s default.
        return cv2.VideoCapture(str(source), cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, OPEN_TIMEOUT_MS,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS,
        ])

    # ------------------------------------------------------------------
    # Thread 1 – Display loop (camera FPS)
    # ------------------------------------------------------------------
    def _display_loop(self, run_id: int, stop: threading.Event) -> None:
        source = redact(self.camera_index)
        attempt = 0
        problem = ""
        try:
            while not stop.is_set():
                attempt += 1
                retry_note = f" Last problem: {problem}" if problem else ""
                self._set_state(run_id, "connecting" if attempt == 1 else "reconnecting",
                                f"Opening {source} (attempt {attempt}).{retry_note}")
                opened_at = time.monotonic()
                camera = self._open()
                open_s = time.monotonic() - opened_at
                if not camera.isOpened():
                    camera.release()
                    wait = min(2 ** min(attempt, 4), 15)
                    problem = (f"Cannot open {source} after {open_s:.1f}s. Check the URL, that the phone app "
                               f"is running, and that this server can reach it.")
                    self._set_state(run_id, "error", f"{problem} Retrying in {wait}s.", error=True)
                    stop.wait(wait)
                    continue
                problem = ""

                logger.info("[%s] opened %s in %.1fs (backend %s)", self.camera_id, source, open_s,
                            camera.getBackendName() if hasattr(camera, "getBackendName") else "?")
                self._set_state(run_id, "connecting", f"Connected to {source}, waiting for the first frame")
                if self._read_frames(run_id, stop, camera, source):
                    attempt = 0  # it streamed, so the next reconnect starts fresh
                    problem = f"the video from {source} stopped for {NO_FRAME_RECONNECT_S:.0f}s."
                else:
                    problem = f"{source} opened but sent no video for {NO_FRAME_RECONNECT_S:.0f}s."
                camera.release()
                if not stop.is_set():
                    with self._display_cond:
                        self._display_frame = None  # show the status card, not a frozen picture
                    self._set_state(run_id, "reconnecting", f"Lost video: {problem} Reconnecting...", error=True)
                    stop.wait(1.0)
        except Exception as exc:  # pragma: no cover - last-resort guard
            logger.exception("[%s] capture thread crashed", self.camera_id)
            self._set_state(run_id, "error", f"Capture crashed: {exc}", error=True)

    def _read_frames(self, run_id: int, stop: threading.Event, camera: cv2.VideoCapture, source: str) -> bool:
        """Read until the stream stalls or stop is requested. Returns True if any frame arrived."""
        started = time.monotonic()
        last_ok = started
        got_frame = False
        while not stop.is_set():
            ok, frame = camera.read()
            now = time.monotonic()
            if not ok or frame is None:
                if now - last_ok > NO_FRAME_RECONNECT_S:
                    logger.warning("[%s] no frame from %s for %.1fs", self.camera_id, source, now - last_ok)
                    return got_frame
                stop.wait(0.05)
                continue
            last_ok = now
            if not got_frame:
                got_frame = True
                h, w = frame.shape[:2]
                self._set_state(run_id, "streaming",
                                f"Streaming {w}x{h} (first frame after {now - started:.1f}s)")

            with self._state_lock:
                self._frames_read += 1
                self._last_frame_at = time.time()
            self.engine.record_camera_fps()

            # ── Publish raw frame for AI thread (latest-frame strategy) ──
            with self._raw_lock:
                self._raw_frame = frame
            self._raw_frame_ready.set()

            # ── Draw AI overlays on a display copy, encode, publish ──────
            display = frame.copy()
            self.engine.draw_overlays(display)
            ok, encoded = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok and not stop.is_set():
                with self._display_cond:
                    self._display_frame = encoded.tobytes()
                    self._display_seq += 1
                    self._display_cond.notify_all()
        return got_frame

    # ------------------------------------------------------------------
    # Thread 2 – AI loop (asynchronous, at its own pace)
    # ------------------------------------------------------------------
    def _ai_loop(self, run_id: int, stop: threading.Event) -> None:
        next_stats = time.monotonic() + STATS_EVERY_S
        last_error_log = 0.0
        first = True
        window_frames, window_busy, window_slowest = 0, 0.0, 0.0
        while not stop.is_set():
            # Wait for the next raw frame (with timeout so we can check stop)
            if not self._raw_frame_ready.wait(timeout=0.5):
                continue
            with self._raw_lock:
                frame = self._raw_frame
                self._raw_frame = None
            self._raw_frame_ready.clear()
            if frame is None or stop.is_set():
                continue

            started = time.monotonic()
            try:
                # The expensive call – YOLO + ByteTrack + SCRFD + ArcFace
                self.engine.process_frame(frame, send_alerts=True)
            except Exception:
                if time.monotonic() - last_error_log > 10:
                    last_error_log = time.monotonic()
                    logger.exception("[%s] AI processing failed", self.camera_id)
                continue
            busy = time.monotonic() - started
            with self._state_lock:
                self._frames_processed += 1
            if first:
                first = False
                logger.info("[%s] first AI frame processed in %.0f ms (includes model warm-up)",
                            self.camera_id, busy * 1000)
                continue
            window_frames += 1
            window_busy += busy
            window_slowest = max(window_slowest, busy)
            if time.monotonic() >= next_stats:
                next_stats = time.monotonic() + STATS_EVERY_S
                m = self.engine.get_fps_metrics()
                logger.info("[%s] camera %.1f fps | AI analysed %d frames in %.0fs (%.1f/s), avg %.0f ms, "
                            "slowest %.0f ms | people %d", self.camera_id, m.get("camera_fps", 0), window_frames,
                            STATS_EVERY_S, window_frames / STATS_EVERY_S, window_busy / max(window_frames, 1) * 1000,
                            window_slowest * 1000, int(m.get("tracked_persons", 0)))
                window_frames, window_busy, window_slowest = 0, 0.0, 0.0


_CARD_CACHE: Dict[tuple, bytes] = {}


def status_card(camera_id: str, state: str, message: str) -> bytes:
    """A 640x360 JPEG explaining why there is no video yet."""
    key = (camera_id, state, message)
    cached = _CARD_CACHE.get(key)
    if cached is not None:
        return cached
    colours = {"error": (60, 60, 220), "reconnecting": (0, 165, 255), "connecting": (0, 200, 255),
               "streaming": (80, 200, 80), "stopped": (160, 160, 160)}
    img = np.full((360, 640, 3), 24, dtype=np.uint8)
    cv2.putText(img, f"Camera {camera_id}", (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 230, 230), 2, cv2.LINE_AA)
    cv2.putText(img, state.upper(), (24, 96), cv2.FONT_HERSHEY_SIMPLEX, 1.1, colours.get(state, (230, 230, 230)),
                2, cv2.LINE_AA)
    y = 140
    for line in _wrap(message, 58)[:6]:
        cv2.putText(img, line, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1, cv2.LINE_AA)
        y += 28
    ok, encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    data = encoded.tobytes() if ok else b""
    if len(_CARD_CACHE) > 200:
        _CARD_CACHE.clear()
    _CARD_CACHE[key] = data
    return data


def _wrap(text: str, width: int) -> List[str]:
    lines: List[str] = []
    line = ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        lines.append(line)
    return lines
