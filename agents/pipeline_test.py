"""
Core pipeline test: Perception -> Policy.
Proves the multimodal moderation loop works end to end on a real video.
"""
import os
import sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import MODELS

import perception_agent as perception
import policy_agent as policy


def moderate_segment(video_path: str, start_sec: float, end_sec: float):
    """Run one segment through Perception then Policy."""
    # Step 1: Perceive (visual + audio)
    p = perception.perceive_segment(video_path, start_sec, end_sec)

    # Step 2: Policy verdict on the fused perception
    verdict = policy.evaluate_content(p["visual"], p["audio"])

    return {
        "segment": p["segment"],
        "perception": {"visual": p["visual"][:200], "audio": p["audio"]},
        "verdict": verdict,
        "perception_latency": p["latency_sec"],
    }


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else f"{MODELS}/dataset/clips/demo_tedtalk_40s.mp4"
    print(f"=== MODERATING: {path} ===\n")

    segments = perception.segment_video(path, segment_len=10)
    print(f"Processing {len(segments)} segments...\n")

    results = []
    t0 = time.time()
    for (start, end) in segments:
        print(f"--- Segment {start:.0f}-{end:.0f}s ---")
        r = moderate_segment(path, start, end)
        v = r["verdict"]
        print(f"  Visual: {r['perception']['visual'][:80]}...")
        print(f"  Audio:  {r['perception']['audio'][:80]}...")
        print(f"  VERDICT: violation={v['violation']} | severity={v['severity']} | "
              f"confidence={v.get('confidence')} | action={v.get('recommended_action')}")
        if v["violation"]:
            print(f"  POLICY: {v.get('policy_id')} - {v.get('reasoning', '')[:100]}")
        print()
        results.append(r)

    total = time.time() - t0
    print(f"=== DONE: {len(segments)} segments in {total:.1f}s ===")
    flagged = [r for r in results if r["verdict"]["violation"]]
    print(f"Flagged: {len(flagged)}/{len(segments)} segments")
