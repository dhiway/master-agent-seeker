"""Demo Search Agent implementation using ADK"""

from google.adk.agents import Agent
from demo_agent.prompt import DEMO_SEARCH_AGENT_PROMPT
from google.adk.tools import google_search


def create_demo_search_agent() -> Agent:
    return Agent(
        name="search_agent",
        model="gemini-2.0-flash",
        description="An agent that helps users search for relevant information, resources, or services based on natural language queries.",
        instruction=DEMO_SEARCH_AGENT_PROMPT,
        tools=[google_search],
    )


root_agent = create_demo_search_agent()
