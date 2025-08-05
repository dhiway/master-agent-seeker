"""Demo Job Apply Agent implementation using ADK"""

from google.adk.agents import Agent
from demo_agent.prompt import DEMO_JOB_APPLY_PROMPT


def create_demo_job_apply_agent() -> Agent:
    return Agent(
        name="demo_job_apply_agent",
        model="gemini-2.0-flash",
        description="An agent that helps users apply for jobs by asking relevant questions and filling out a job application form based on the responses.",
        instruction=DEMO_JOB_APPLY_PROMPT,
    )


root_agent = create_demo_job_apply_agent()
