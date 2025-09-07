"""Demo Search Agent implementation using ADK"""

import re
import requests
import json
import logging
from typing import Callable, Optional
from google.adk.agents import LlmAgent
from google.adk.tools import google_search
from demo_agent.prompt import DEMO_SEARCH_AGENT_PROMPT

# Set up logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def fetch_url_content(url: str) -> str:
    """
    Fetch content from a given URL and return it as text.
    Handles JSON, text files, HTML, or other text-based content.
    """
    logger.info(f"Fetching content from URL: {url}")
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        content_type = response.headers.get("content-type", "")
        logger.info(f"Content-Type: {content_type}")

        if "application/json" in content_type:
            return response.text
        elif "text" in content_type or "html" in content_type:
            return response.text
        else:
            logger.warning(f"Unsupported content type: {content_type}")
            return f"Error: The URL ({url}) does not point to a supported text-based file (Content-Type: {content_type})."
    except requests.RequestException as e:
        logger.error(f"Error fetching URL ({url}): {str(e)}")
        return f"Error fetching URL ({url}): {str(e)}"


def evaluate_content(content: str, url: str) -> str:
    """
    Evaluate the fetched content and format it as a prompt for the AI model.
    Returns a string that describes the content for AI processing.
    """
    logger.info(f"Evaluating content from {url} (length: {len(content)})")
    if content.startswith("Error"):
        logger.error(f"Content evaluation failed: {content}")
        return content

    try:
        # Try parsing JSON
        parsed = json.loads(content)
        logger.info("Successfully parsed JSON content")
        # Format JSON content as a prompt for the AI model
        prompt = (
            f"The following JSON content was fetched from {url}:\n"
            f"{json.dumps(parsed, indent=2)}\n\n"
            f"Please provide a concise summary of this content, explain its significance, "
            f"and provide any relevant context about what this data might represent. "
            f"For example, if this is a status endpoint, describe what the fields like "
            f"'status', 'uptime', 'timestamp', and 'pid' indicate and their relevance to the service."
        )
        return prompt
    except json.JSONDecodeError:
        logger.info("Content is not JSON, falling back to summarization")
        # Not JSON, fallback to summarization
        max_summary_length = 200
        if len(content) > max_summary_length:
            summary = content[:max_summary_length]
            last_period = summary.rfind(".")
            if last_period != -1:
                summary = summary[: last_period + 1]
            else:
                summary += "..."
        else:
            summary = content
        return (
            f"The following text content was fetched from {url}:\n"
            f"{summary}\n\n"
            f"Please provide a concise summary of this content and explain its significance."
        )


def extract_url_from_query(query: str) -> Optional[str]:
    """
    Extract a URL from the query using regex.
    Returns the first URL found or None if no URL is present.
    """
    url_pattern = r"(https?://[^\s]+)"
    match = re.search(url_pattern, query)
    url = match.group(0) if match else None
    logger.info(f"Extracted URL from query: {url}")
    return url


# --- Subclass LlmAgent to support query_handler ---
class DemoAgent(LlmAgent):
    query_handler: Optional[Callable] = None
    model_config = {"extra": "allow"}


def create_demo_search_agent() -> DemoAgent:
    def handle_query(query: str, runner) -> str:
        """
        Handle the query by fetching URL content or preparing a search prompt.
        If a URL is provided, fetch and evaluate content. Otherwise, prepare a prompt for Google Search.
        """
        logger.info(f"Handling query: {query}")
        url = extract_url_from_query(query)
        if url:
            content = fetch_url_content(url)
            prompt = evaluate_content(content, url)
            return prompt
        logger.info("No URL found, preparing Google search prompt")
        return query

    agent = DemoAgent(
        name="search_agent",
        model="gemini-2.0-flash",
        description="An agent that dynamically handles user queries, fetching and processing text-based content from URLs or performing searches when no URL is provided.",
        instruction=DEMO_SEARCH_AGENT_PROMPT,
        tools=[google_search],
        query_handler=handle_query,
    )
    return agent
