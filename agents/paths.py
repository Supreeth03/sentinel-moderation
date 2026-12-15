"""Filesystem layout, overridable by environment variables."""
import os

PROJECT = os.environ.get("SENTINEL_PROJECT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = os.environ.get("SENTINEL_MODELS", os.path.join(PROJECT, "models"))
LOGS = os.environ.get("SENTINEL_LOGS", os.path.join(PROJECT, "logs"))
GUIDELINES = os.environ.get("SENTINEL_GUIDELINES", os.path.join(PROJECT, "guidelines", "moderation_guidelines.md"))
LLM_BASE_URL = os.environ.get("SENTINEL_LLM_URL", "http://localhost:8000/v1")
