"""
Perception Agent — unified multimodal perception engine (optimized).
Loads Whisper + LLaVA once. Transcribes video ONCE, processes segments efficiently.
"""
import os
from paths import MODELS
import time
import torch
import whisper
import cv2
import scene_detect
from PIL import Image
from transformers import LlavaForConditionalGeneration, AutoProcessor

# ---------- Model loading (once) ----------
print("[Perception] Loading Whisper large-v3...")
_whisper = whisper.load_model("large-v3", download_root=f"{MODELS}/whisper")

print("[Perception] Loading LLaVA...")
_llava_path = f"{MODELS}/vision/llava-7b"
_processor = AutoProcessor.from_pretrained(_llava_path)
_llava = LlavaForConditionalGeneration.from_pretrained(
    _llava_path, torch_dtype=torch.float16, device_map="cuda"
)
print("[Perception] All models loaded!")

# Cache for transcripts (transcribe each video only once)
_transcript_cache = {}


def transcribe_full(video_path: str):
    """Transcribe the entire video ONCE, cache the segmented result."""
    if video_path in _transcript_cache:
        return _transcript_cache[video_path]
    t0 = time.time()
    result = _whisper.transcribe(video_path, fp16=True, word_timestamps=True)
    elapsed = time.time() - t0
    data = {
        "full_text": result["text"].strip(),
        "segments": [
            {"start": s["start"], "end": s["end"], "text": s["text"].strip(),
             "words": [
                 {"word": w["word"].strip(), "start": w["start"], "end": w["end"]}
                 for w in s.get("words", [])
             ]}
            for s in result["segments"]
        ],
        "transcribe_latency": round(elapsed, 2),
    }
    _transcript_cache[video_path] = data
    return data


def get_audio_for_segment(video_path: str, start_sec: float, end_sec: float):
    """Slice cached transcript to a time segment."""
    data = transcribe_full(video_path)
    segs = [s["text"] for s in data["segments"]
            if s["start"] < end_sec and s["end"] > start_sec]
    return " ".join(segs).strip()

def get_words_for_segment(video_path: str, start_sec: float, end_sec: float):
    """Return word-level timestamps that fall within this segment's time-range."""
    data = transcribe_full(video_path)
    words = []
    for s in data["segments"]:
        for w in s.get("words", []):
            if w["start"] < end_sec and w["end"] > start_sec:
                words.append({"word": w["word"], "start": round(w["start"], 2), "end": round(w["end"], 2)})
    return words



def extract_frames(video_path: str, start_sec: float, end_sec: float, n_frames: int = 2):
    """Extract n representative frames from a segment."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    fracs = [0.3, 0.7] if n_frames == 2 else [0.2, 0.5, 0.8][:n_frames]
    for frac in fracs:
        t = start_sec + (end_sec - start_sec) * frac
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ret, frame = cap.read()
        if ret:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))
    cap.release()
    return frames


def describe_frames(frames, prompt="Describe what is happening in this image, including people, actions, objects, visible text, and any potentially concerning or harmful content."):
    """Run LLaVA on frames, return combined description."""
    descriptions = []
    for img in frames:
        conversation = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": prompt}]}]
        full_prompt = _processor.apply_chat_template(conversation, add_generation_prompt=True)
        inputs = _processor(images=img, text=full_prompt, return_tensors="pt").to("cuda", torch.float16)
        with torch.no_grad():
            output = _llava.generate(**inputs, max_new_tokens=120, do_sample=False)
        resp = _processor.decode(output[0], skip_special_tokens=True)
        if "ASSISTANT:" in resp:
            resp = resp.split("ASSISTANT:")[-1].strip()
        descriptions.append(resp)
    return " | ".join(descriptions)


def perceive_segment(video_path: str, start_sec: float, end_sec: float):
    """Full perception for one segment: visual + audio."""
    t0 = time.time()
    frames = extract_frames(video_path, start_sec, end_sec)
    visual = describe_frames(frames)
    audio = get_audio_for_segment(video_path, start_sec, end_sec)
    return {
        "segment": f"{start_sec:.0f}-{end_sec:.0f}s",
        "start": start_sec,
        "end": end_sec,
        "visual": visual,
        "audio": audio,
        "latency_sec": round(time.time() - t0, 2),
    }



def _frame_concerning(img):
    """Cheap yes/no: does this frame contain violent/weapon/explicit/harmful content?"""
    q = "Does this image contain any violent, weapon, gore, explicit, or harmful content? Answer with only YES or NO."
    conversation = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
    full_prompt = _processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = _processor(images=img, text=full_prompt, return_tensors="pt").to("cuda", torch.float16)
    with torch.no_grad():
        output = _llava.generate(**inputs, max_new_tokens=3, do_sample=False)
    resp = _processor.decode(output[0], skip_special_tokens=True)
    if "ASSISTANT:" in resp:
        resp = resp.split("ASSISTANT:")[-1].strip()
    return resp.strip().upper().startswith("YES")


def describe_frames_flagged(frames, frame_times):
    """Per-frame description + concerning flag. Returns (combined_text, per_frame list).
    per_frame = [{"time": t, "desc": d, "concerning": bool}, ...]"""
    prompt = "Describe what is happening in this image, including people, actions, objects, visible text, and any potentially concerning or harmful content."
    per_frame = []
    descriptions = []
    for img, t in zip(frames, frame_times):
        conversation = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        full_prompt = _processor.apply_chat_template(conversation, add_generation_prompt=True)
        inputs = _processor(images=img, text=full_prompt, return_tensors="pt").to("cuda", torch.float16)
        with torch.no_grad():
            output = _llava.generate(**inputs, max_new_tokens=120, do_sample=False)
        resp = _processor.decode(output[0], skip_special_tokens=True)
        if "ASSISTANT:" in resp:
            resp = resp.split("ASSISTANT:")[-1].strip()
        concerning = _frame_concerning(img)
        per_frame.append({"time": round(t, 2), "desc": resp, "concerning": concerning})
        descriptions.append(resp)
    return " | ".join(descriptions), per_frame


def perceive_visual_scene_aware(video_path: str, start_sec: float, end_sec: float, max_scenes: int = 4):
    """Scene-aware visual perception with per-frame flagging.
    Returns (visual_text, frame_times, scene_mode, per_frame, flagged_times)."""
    frames, frame_times, mode = scene_detect.extract_frames_scene_aware(
        video_path, start_sec, end_sec, max_scenes=max_scenes)
    visual, per_frame = describe_frames_flagged(frames, frame_times)
    flagged_times = [f["time"] for f in per_frame if f["concerning"]]
    return visual, frame_times, mode, per_frame, flagged_times

def get_video_duration(video_path: str):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    return frames / fps if fps else 0


def segment_video(video_path: str, segment_len: int = 10):
    """Yield (start, end) tuples for the whole video."""
    dur = get_video_duration(video_path)
    segs = []
    s = 0
    while s < dur:
        segs.append((s, min(s + segment_len, dur)))
        s += segment_len
    return segs


if __name__ == "__main__":
    import sys, json
    path = sys.argv[1] if len(sys.argv) > 1 else f"{MODELS}/dataset/clips/demo_tedtalk_40s.mp4"
    dur = get_video_duration(path)
    print(f"Video: {path}")
    print(f"Duration: {dur:.1f}s")
    print(f"Segments: {segment_video(path)}")
    print("\nPre-transcribing full video (once)...")
    t = transcribe_full(path)
    print(f"Transcribe latency: {t['transcribe_latency']}s")
    print(f"Full transcript: {t['full_text'][:200]}")
    print("\nPerceiving segment 0-10s...")
    out = perceive_segment(path, 0, 10)
    print(json.dumps(out, indent=2))
