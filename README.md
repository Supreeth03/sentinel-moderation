# SENTINEL

**Agentic multimodal content moderation: three cooperating agents watch, listen, reason over a policy rulebook and decide, with a human review queue and a full audit trail.**

SENTINEL splits a video into segments, describes what is *seen* and what is *heard*, retrieves only the relevant policies, and lets a policy agent reason across both channels. An action agent applies a deterministic decision matrix: auto-takedown, human review, log only or pass. Ambiguous segments loop back for a closer look before anything is escalated.

## Highlights

- **Multimodal reasoning**: rules about the *combination* of picture and sound ("interplay rules"), not each channel alone.
- **Retrieval over the rulebook**: policies are chunked and embedded, and only the top matches enter the prompt. The severity tiers and interplay rules are always included.
- **Scene-aware sampling**: one frame per detected shot, with timestamps, so violent content cannot hide between fixed samples and censoring can be frame-accurate.
- **Self-correcting loop**: low-confidence HIGH or MEDIUM verdicts trigger a recheck with more frames (up to two passes) before human escalation.
- **Deterministic actions and audit**: model verdicts never act directly. A decision matrix does, and every decision is appended to an audit log.
- **Live console**: streaming results over server-sent events, GPU meter and verdict details.

## Architecture

```mermaid
flowchart LR
    V[Video] --> SEG[Segmenter and scene detector]
    SEG --> PER
    subgraph PER["Perception agent"]
        LL[Vision-language model describes frames]
        WH[Speech recognition with word timings]
    end
    PER -->|seen and heard| POL
    subgraph POL["Policy agent"]
        RAG[(Vector index of policies)]
        LLM[Large language model - JSON verdict]
        RAG -->|top-k policies| LLM
    end
    POL -->|verdict, severity, confidence| ACT
    subgraph ACT["Action agent - deterministic"]
        DM{Decision matrix}
        AUD[(Audit log)]
        Q[(Human review queue)]
    end
    DM --> AUD
    DM --> Q
    DM -->|needs recheck, max 2 passes| PER
    ACT --> API[FastAPI plus SSE]
    API --> UI[Live console]
```

The graph is a LangGraph state machine: `perception -> policy -> action`, with a conditional edge from `action` back to `perception`.

## Components

| Concern | Where | Notes |
|---|---|---|
| Orchestration | `agents/orchestrator.py` | LangGraph state, metrics captured per segment |
| Perception | `agents/perception_agent.py`, `perception_visual.py`, `perception_audio.py`, `scene_detect.py` | LLaVA 7B for frames, Whisper large-v3 for speech, scene-aware sampling |
| Policy and retrieval | `agents/policy_agent.py`, `agents/rag_engine.py` | MiniLM embeddings in ChromaDB, Qwen2.5 32B behind an OpenAI-compatible server |
| Actions, audit, review | `agents/action_agent.py` | Decision matrix, JSONL audit log and review queue |
| API and UI | `backend.py`, `frontend.html` | `/moderate`, `/stream` (SSE), `/clips`, `/upload`, `/gpu`, `/health` |
| Rulebook | `guidelines/moderation_guidelines.md` | Example only; bring your own policies |
| Evals | `tests/` | Decision-matrix tests that need no GPU |

Security and safety notes: the model proposes and code decides; uploads are stored under a configurable directory; no credentials are needed for the default local setup.

## Stack

Python, FastAPI, LangGraph, PyTorch and Transformers (LLaVA), OpenAI Whisper, sentence-transformers, ChromaDB, an OpenAI-compatible vLLM server running Qwen2.5 32B, OpenCV and PySceneDetect, React front end. Built and measured on one AMD Instinct MI300X (ROCm), and the code is not tied to that GPU.

## Results

Measured in the original demo on a 30 second clip, single stream, models warm, on one MI300X:

- about 30 seconds end to end per 30 second clip.
- compared with an assumed 2 to 4 minutes for careful human review of the same clip, that is roughly 5 to 8 times faster. The human figure is an industry rule of thumb, not something measured here.

No precision or recall figures are claimed. The model evaluation set is not included, so treat accuracy as unmeasured.

## Setup

```bash
git clone <this repo> && cd sentinel
pip install -r requirements.txt
cp .env.example .env              # adjust paths and the LLM endpoint
# Serve the policy model, for example:
#   vllm serve Qwen/Qwen2.5-32B-Instruct --served-model-name qwen2.5-32b --port 8000
# Place LLaVA 7B under $SENTINEL_MODELS/vision/llava-7b and put demo clips under $SENTINEL_MODELS/dataset/clips
python backend.py                 # then open http://127.0.0.1:9000 (set SENTINEL_HOST to expose it)
pytest tests                      # decision-matrix tests
```

Models load at import time, so start the backend on a machine with a suitable GPU.

## Limitations

- The bundled rulebook is a small illustrative example, not a production policy.
- Vision-language descriptions can be wrong or noisy; the recheck loop reduces but does not remove this.
- Latency numbers are single-stream and warm.

## License

MIT. See `LICENSE`.
