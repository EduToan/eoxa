"""
server.py — EOXA local Flask server
────────────────────────────────────
Run:  python server.py
Then open http://localhost:5000 in your browser.

Routes
  GET  /            → serve index.html
  GET  /script.js   → serve script.js
  GET  /styles.css  → serve styles.css
  POST /analyse     → receive audio, convert → WAV, run transcribe.py,
                       return pronunciation_report.json as JSON
"""

from flask import Flask, request, jsonify, send_from_directory
import os
import subprocess
import json
import io
from pydub import AudioSegment

# ── paths ──────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR   = os.path.join(BASE_DIR, "input")
REPORT_PATH = os.path.join(BASE_DIR, "aligned_output", "pronunciation_report.json")

os.makedirs(INPUT_DIR, exist_ok=True)

# ── app ────────────────────────────────────────────────────────
app = Flask(__name__, static_folder=BASE_DIR, static_url_path="")


# ── static files ───────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/script.js")
def script_js():
    return send_from_directory(BASE_DIR, "script.js")


@app.route("/styles.css")
def styles_css():
    return send_from_directory(BASE_DIR, "styles.css")


# ── analysis endpoint ──────────────────────────────────────────
@app.route("/analyse", methods=["POST"])
def analyse():
    # 1. Validate upload
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided."}), 400

    audio_file = request.files["audio"]
    audio_bytes = audio_file.read()
    if not audio_bytes:
        return jsonify({"error": "Uploaded file is empty."}), 400

    # 2. Convert the uploaded audio (WebM, MP3, WAV, M4A, …) → MP3
    #    pydub detects the format automatically via ffmpeg.
    try:
        seg = AudioSegment.from_file(io.BytesIO(audio_bytes))
        out_path = os.path.join(INPUT_DIR, "free.mp3")
        seg.export(out_path, format="mp3")
    except Exception as e:
        return jsonify({"error": f"Audio conversion failed: {e}"}), 422

    # 3. Delete stale report so we never return data from a previous run
    if os.path.exists(REPORT_PATH):
        os.remove(REPORT_PATH)

    # 4. Run transcribe.py (blocking; timeout = 10 min)
    try:
        result = subprocess.run(
            [r"C:\Users\admin\miniconda3\envs\rocm312\python.exe", os.path.join(BASE_DIR, "transcribe.py")],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=600,
        )
        if result.returncode != 0:
            # Surface the Python traceback to the client for debugging
            detail = result.stderr[-2000:] if result.stderr else "No stderr output."
            return jsonify({"error": "Analysis pipeline failed.", "details": detail}), 500
    except subprocess.TimeoutExpired:
        return jsonify({"error": "Analysis timed out after 10 minutes."}), 500
    except Exception as e:
        return jsonify({"error": f"Could not launch transcribe.py: {e}"}), 500

    # 4. Read and return the report
    if not os.path.exists(REPORT_PATH):
        return jsonify({"error": "Report file was not created. Check server logs."}), 500

    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        report = json.load(f)

    return jsonify(report)


# ── entry point ────────────────────────────────────────────────
if __name__ == "__main__":
    print("EOXA server starting — open http://localhost:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
    # debug=False is important: debug mode forks the process and would cause
    # the pipeline (and Whisper model) to be loaded twice.
    app.run(host="127.0.0.1", port=5000, debug=False)
