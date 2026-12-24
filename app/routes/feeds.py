"""Live camera feed, recognition control, and output file serving."""
from __future__ import annotations

import os
import threading

from flask import Flask, Response, abort, flash, jsonify, redirect, request, send_from_directory, url_for

from app.routes._shared import camera_stream, camera_streams, cameras
from app.services.face_service import OUTPUT_DIR


# Each open live view holds one server thread (gunicorn runs 16). Cap them so
# the API and /health always have threads left.
MAX_VIEWERS = int(os.environ.get("MAX_FEED_VIEWERS", "10"))
_viewer_slots = threading.BoundedSemaphore(MAX_VIEWERS)


def feed_response(stream) -> Response:
    if not _viewer_slots.acquire(blocking=False):
        abort(503, "Too many live views are open. Close one and try again.")
    response = Response(stream.frames(), mimetype="multipart/x-mixed-replace; boundary=frame")
    response.call_on_close(_viewer_slots.release)
    return response


def register(app: Flask) -> None:
    @app.get("/video_feed")
    def video_feed():
        available = cameras()
        if not available:
            abort(404, "No online cameras are available")
        return feed_response(camera_stream(available[0]["id"]))

    @app.get("/video_feed/<camera_id>")
    def named_video_feed(camera_id: str):
        return feed_response(camera_stream(camera_id))

    @app.post("/cameras/<camera_id>/recognition")
    def camera_recognition(camera_id: str):
        stream = camera_stream(camera_id)
        action = request.form.get("action")
        if action == "start":
            stream.start()
            flash(f"Recognition started for {camera_id}.", "success")
        elif action == "stop":
            stream.stop()
            flash(f"Recognition stopped for {camera_id}.", "success")
        else:
            abort(400, "Action must be start or stop")
        return redirect(request.referrer or url_for("dashboard"))

    @app.route("/api/cameras/<camera_id>/recognition", methods=["GET", "POST"])
    def camera_recognition_api(camera_id: str):
        available = next((camera for camera in cameras() if camera["id"] == camera_id), None)
        if not available:
            return jsonify({"success": False, "message": "Camera not found or disabled"}), 404

        if request.method == "POST":
            action = (request.get_json(silent=True) or {}).get("action")
            stream = camera_stream(camera_id)
            if action == "start":
                stream.start()
            elif action == "stop":
                stream.stop()
            else:
                return jsonify({"success": False, "message": "Action must be start or stop"}), 422

        stream = camera_streams().get(camera_id)
        running = bool(stream and stream.is_running)
        detail = stream.status() if stream else {
            "state": "stopped", "message": "Recognition has not been started yet.", "events": []}
        return jsonify({
            "success": True,
            "camera_id": camera_id,
            "running": running,
            "status": "running" if running else "stopped",
            **detail,
        })

    @app.get("/outputs/<path:filename>")
    def output_file(filename: str):
        return send_from_directory(OUTPUT_DIR, filename)
