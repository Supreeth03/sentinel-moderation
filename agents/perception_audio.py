"""
Perception Agent - Audio half. Transcribes audio from video using Whisper.
"""
import os
from paths import MODELS
import whisper
import time

print("Loading Whisper large-v3...")
_model = whisper.load_model("large-v3", download_root=f"{MODELS}/whisper")
print("Whisper loaded!")


def transcribe_audio(video_path: str) -> dict:
    """Transcribe audio from a video file with timestamped segments."""
    t0 = time.time()
    result = _model.transcribe(video_path, fp16=True)
    elapsed = time.time() - t0
    return {
        "transcript": result["text"].strip(),
        "segments": [
            {"start": round(s["start"], 1), "end": round(s["end"], 1), "text": s["text"].strip()}
            for s in result["segments"]
        ],
        "language": result.get("language", "unknown"),
        "latency_sec": round(elapsed, 2),
    }


if __name__ == "__main__":
    import sys, json
    path = sys.argv[1] if len(sys.argv) > 1 else f"{MODELS}/dataset/clips/01_safe_shortfilm.mp4"
    print(f"Transcribing: {path}")
    out = transcribe_audio(path)
    print(f"\nLanguage: {out['language']}")
    print(f"Latency: {out['latency_sec']}s")
    print(f"Transcript: {out['transcript'][:300]}")
    print(f"\nSegments: {len(out['segments'])}")
    for s in out['segments'][:5]:
        print(f"  [{s['start']}-{s['end']}] {s['text']}")
"""
Perception Agent - Audio half. Transcribes audio from video using Whisper.
"""
import whisper
import time

print("Loading Whisper large-v3...")
_model = whisper.load_model("large-v3", download_root=f"{MODELS}/whisper")
print("Whisper loaded!")


def transcribe_audio(video_path: str) -> dict:
    """Transcribe audio from a video file with timestamped segments."""
    t0 = time.time()
    result = _model.transcribe(video_path, fp16=True)
    elapsed = time.time() - t0
    return {
        "transcript": result["text"].strip(),
        "segments": [
            {"start": round(s["start"], 1), "end": round(s["end"], 1), "text": s["text"].strip()}
            for s in result["segments"]
        ],
        "language": result.get("language", "unknown"),
        "latency_sec": round(elapsed, 2),
    }


if __name__ == "__main__":
    import sys, json
    path = sys.argv[1] if len(sys.argv) > 1 else f"{MODELS}/dataset/clips/01_safe_shortfilm.mp4"
    print(f"Transcribing: {path}")
    out = transcribe_audio(path)
    print(f"\nLanguage: {out['language']}")
    print(f"Latency: {out['latency_sec']}s")
    print(f"Transcript: {out['transcript'][:300]}")
    print(f"\nSegments: {len(out['segments'])}")
    for s in out['segments'][:5]:
        print(f"  [{s['start']}-{s['end']}] {s['text']}")
