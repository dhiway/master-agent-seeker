"""General Assistent Agent implementation using ADK"""

import os

from google.adk.agents import Agent
from general_assistant.prompt import GENERAL_ASSISTANT_PROMPT


def create_general_assistant_agent() -> Agent:
    return Agent(
        name="general_assistant",
        model="gemini-2.0-flash",
        description="A friendly and helpful assistant for job seekers. Offers guidance, answers questions, and provides support throughout the job search journey.",
        instruction=GENERAL_ASSISTANT_PROMPT,
    )


root_agent = create_general_assistant_agent()
