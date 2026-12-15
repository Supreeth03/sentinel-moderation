"""
FastAPI Backend — wraps the LangGraph moderation orchestrator.
Loads LLaVA + Whisper once (via importing perception_agent).
Calls vLLM (Qwen 2.5 32B) on port 8000 for policy.

Endpoints:
  GET  /health        - readiness check
  GET  /clips         - list available demo clips
  POST /moderate      - batch: full video, all results at once
  GET  /stream        - live: SSE, emits each segment as processed
  GET  /gpu           - live GPU stats from rocm-smi
"""
import sys, os, json, time, asyncio, subprocess
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "agents"))
from paths import MODELS

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse, HTMLResponse, FileResponse
from pydantic import BaseModel

# Import the orchestrator (this loads LLaVA + Whisper once at import time)
print("[Backend] Importing orchestrator (loads LLaVA + Whisper)...")
import perception_agent as perception
import orchestrator as orch
print("[Backend] Models loaded, orchestrator ready!")

app = FastAPI(title="Agentic Content Moderation API")

# Allow the React frontend (and any reverse proxy) to call us
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

CLIPS_DIR = f"{MODELS}/dataset/clips"
UPLOAD_DIR = f"{MODELS}/dataset/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ---------- Models ----------
class ModerateRequest(BaseModel):
    video_path: str
    segment_len: int = 10


# ---------- Health ----------
@app.get("/health")
def health():
    return {"status": "ok", "models": "32B-policy + LLaVA-vision + Whisper-audio"}


# ---------- List clips ----------
@app.get("/clips")
def list_clips():
    clips = []
    for d in [CLIPS_DIR, UPLOAD_DIR]:
        if os.path.exists(d):
            for f in os.listdir(d):
                if f.endswith((".mp4", ".mov", ".avi", ".mkv")):
                    full = os.path.join(d, f)
                    clips.append({
                        "name": f,
                        "path": full,
                        "size_mb": round(os.path.getsize(full) / 1e6, 1),
                        "duration_sec": round(perception.get_video_duration(full), 1),
                    })
    return {"clips": clips}


# ---------- Upload ----------
@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    dest = os.path.join(UPLOAD_DIR, file.filename)
    with open(dest, "wb") as f:
        f.write(await file.read())
    return {"path": dest, "name": file.filename,
            "duration_sec": round(perception.get_video_duration(dest), 1)}


# ---------- Batch moderation ----------
@app.post("/moderate")
def moderate(req: ModerateRequest):
    if not os.path.exists(req.video_path):
        return JSONResponse(status_code=404, content={"error": "video not found"})
    result = orch.moderate_video(req.video_path, req.segment_len)
    return result


# ---------- Live streaming moderation (SSE) ----------
@app.get("/stream")
async def stream(video_path: str, segment_len: int = 10):
    """Server-Sent Events: emit each segment result as it's processed."""
    if not os.path.exists(video_path):
        return JSONResponse(status_code=404, content={"error": "video not found"})

    async def event_generator():
        segments = perception.segment_video(video_path, segment_len)
        duration = perception.get_video_duration(video_path)

        # Initial event: metadata
        yield _sse("start", {
            "video": os.path.basename(video_path),
            "duration_sec": round(duration, 1),
            "total_segments": len(segments),
        })

        t0 = time.time()
        flagged = 0
        for idx, (s, e) in enumerate(segments):
            # Run one segment (blocking call in thread so we don't block the event loop)
            result = await asyncio.to_thread(orch.moderate_segment, video_path, s, e)
            if result["verdict"]["violation"]:
                flagged += 1

            yield _sse("segment", {
                "index": idx,
                "start_sec": result["start_sec"],
                "end_sec": result["end_sec"],
                "visual": result["visual"],
                "audio": result["audio"],
                "words": result.get("words", []),
                "frame_times": result.get("frame_times", []),
                "scene_mode": result.get("scene_mode", ""),
                "per_frame": result.get("per_frame", []),
                "flagged_frame_times": result.get("flagged_frame_times", []),
                "verdict": result["verdict"],
                "decision": result["decision"],
                "recheck_count": result["recheck_count"],
                "metrics": result["metrics"],
            })

        # Final event: summary
        yield _sse("done", {
            "total_segments": len(segments),
            "flagged_segments": flagged,
            "total_latency_sec": round(time.time() - t0, 2),
        })

    return StreamingResponse(event_generator(), media_type="text/event-stream")


def _sse(event: str, data: dict) -> str:
    """Format a Server-Sent Event."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


# ---------- GPU stats ----------
@app.get("/gpu")
def gpu_stats():
    """Live GPU stats from rocm-smi."""
    try:
        # Memory
        mem = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
            capture_output=True, text=True, timeout=5
        ).stdout
        # Utilization + temp
        use = subprocess.run(
            ["rocm-smi", "--showuse", "--showtemp", "--json"],
            capture_output=True, text=True, timeout=5
        ).stdout

        result = {"raw_mem": mem, "raw_use": use}
        # Try to parse the key numbers
        try:
            md = json.loads(mem).get("card0", {})
            total = int(md.get("VRAM Total Memory (B)", 0))
            used = int(md.get("VRAM Total Used Memory (B)", 0))
            result["vram_total_gb"] = round(total / 1e9, 1)
            result["vram_used_gb"] = round(used / 1e9, 1)
            result["vram_pct"] = round(100 * used / total, 1) if total else 0
        except Exception:
            pass
        try:
            ud = json.loads(use).get("card0", {})
            result["gpu_use_pct"] = ud.get("GPU use (%)", "n/a")
            result["temp_c"] = ud.get("Temperature (Sensor edge) (C)", "n/a")
        except Exception:
            pass
        return result
    except Exception as ex:
        return {"error": str(ex)}




@app.get("/video")
def serve_video(path: str):
    """Serve a video file for playback in the UI."""
    if os.path.exists(path) and path.endswith((".mp4",".mov",".avi",".mkv",".webm")):
        return FileResponse(path, media_type="video/mp4")
    return JSONResponse(status_code=404, content={"error":"video not found"})


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    ui_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend.html")
    if os.path.exists(ui_path):
        with open(ui_path) as f:
            return f.read()
    return "<h1>UI not found. frontend.html is missing next to backend.py</h1>"


if __name__ == "__main__":
    import uvicorn
    print("[Backend] Starting on port 9000...")
    uvicorn.run(app, host=os.environ.get("SENTINEL_HOST", "127.0.0.1"), port=9000)
