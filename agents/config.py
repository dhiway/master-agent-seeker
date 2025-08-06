import os
import json
from typing import Final
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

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
