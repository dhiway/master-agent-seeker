from dotenv import load_dotenv

load_dotenv()
import os
import json
from typing import Final

import logging

# Load environment variables
load_dotenv()
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# API Keys
GOOGLE_API_KEY: Final[str] = os.getenv("GOOGLE_API_KEY", "")

# A2A Service URLs
MASTER_AGENT_A2A_URL: Final[str] = os.getenv(
    "MASTER_AGENT_A2A_URL", "http://localhost:8001"
)
A2A_MASTER_AGENT_PORT: Final[str] = os.getenv("A2A_MASTER_AGENT_PORT", "8001")
A2A_MASTER_HOST: Final[str] = os.getenv("A2A_MASTER_HOST", "0.0.0.0")

DEMO_AGENT_A2A_URL: Final[str] = os.getenv(
    "DEMO_AGENT_A2A_URL", "http://localhost:8002"
)
A2A_DEMO_JOB_APPLY_AGENT_PORT: Final[str] = os.getenv(
    "A2A_DEMO_JOB_APPLY_AGENT_PORT", "8002"
)
A2A_DEMO_HOST: Final[str] = os.getenv("A2A_MASTER_HOST", "0.0.0.0")


# ADK Configuration
MASTER_AGENT_MODEL: Final[str] = os.getenv("MASTER_AGENT_MODEL", "gemini-2.0-flash")
DEMO_AGENT_MODEL: Final[str] = os.getenv("DEMO_AGENT_MODEL", "gemini-2.0-flash")

SUB_AGENT_URLS = os.getenv("SUB_AGENT_URLS", "[]")
try:
    SUB_AGENT_URLS: Final[list[str]] = json.loads(SUB_AGENT_URLS)
except json.JSONDecodeError:
    raise ValueError(f"Invalid AGENT_URLS format: {SUB_AGENT_URLS}")

API_KEY = os.getenv("MASTER_AGENT_API_KEY")
if not API_KEY:
    raise ValueError("MASTER_AGENT_API_KEY is missing.")

A2A_AUTH_ENABLED = os.getenv("A2A_AUTH_ENABLED", "false").lower() == "true"
A2A_MASTER_AGENT_API_KEY = os.getenv("A2A_MASTER_AGENT_API_KEY")


# Load SUB_AGENT_KEYS as a JSON array of dicts
SUB_AGENT_KEYS_JSON = os.getenv("SUB_AGENT_KEYS", "[]")
try:
    raw_sub_agent_keys = json.loads(SUB_AGENT_KEYS_JSON)

    # Merge list of dicts into one dict
    SUB_AGENT_KEYS = {}
    if isinstance(raw_sub_agent_keys, list):
        for item in raw_sub_agent_keys:
            if isinstance(item, dict):
                SUB_AGENT_KEYS.update(item)
            else:
                logger.warning(f"Skipping non-dict item in SUB_AGENT_KEYS: {item}")
    else:
        logger.error("SUB_AGENT_KEYS must be a list of dictionaries.")
        SUB_AGENT_KEYS = {}

except json.JSONDecodeError as e:
    logger.error(f"Failed to parse SUB_AGENT_KEYS as JSON: {e}")
    SUB_AGENT_KEYS = {}
