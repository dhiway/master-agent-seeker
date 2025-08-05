"""General  Assistant Agent A2A Service Entry Point."""

import logging
import os

import click
import uvicorn

# A2A server imports
from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentSkill
from dotenv import load_dotenv

# ADK imports
from google.adk.artifacts import InMemoryArtifactService
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService

from general_assistant.agent import create_general_assistant_agent

# Local agent imports
from general_assistant.agent_executor import GeneralADKAgentExecutor

# Load environment variables from .env file
load_dotenv()

# Basic logging configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@click.command()
@click.option(
    "--host",
    "host",
    default=os.getenv("A2A_GENERAL_ASSISTANT_HOST", "localhost"),
    show_default=True,
    help="Host for the General Assistant agent server.",
)
@click.option(
    "--port",
    "port",
    default=int(os.getenv("A2A_GENERAL_ASSISTANT_PORT", 8002)),
    show_default=True,
    type=int,
    help="Port for the General Assistant agent server.",
)
def main(host: str, port: int) -> None:
    """Runs the General ADK Agent as an A2A service."""

    # Define AgentCard for General Assistant
    general_assistant_skill = AgentSkill(
        id="blue_collar_job_support",
        name="General Assistant for Job Seekers",
        description="Provides support to blue-collar job seekers by helping with job search, interview preparation, skill development, and confidence building.",
        tags=[
            "blue-collar",
            "job search",
            "interview",
            "career help",
            "skills",
            "guidance",
        ],
        examples=[
            "How can I find a delivery job near me?",
            "I want to switch from cleaning to factory work. What can I do?",
            "Can you help me prepare for a security guard interview?",
            "What jobs can I do without a resume?",
            "Where can I learn plumbing or electrical skills?",
        ],
    )

    agent_card = AgentCard(
        name="General Assistant Agent",
        description="A helpful and friendly assistant focused on blue-collar job seekers. Offers guidance for job finding, interview readiness, and skill-building.",
        url=f"{os.getenv("GENERAL_ASSISTANT_A2A_URL")}",
        version="1.0.0",
        defaultInputModes=["text"],
        defaultOutputModes=["text"],
        capabilities=AgentCapabilities(streaming=False, pushNotifications=False),
        skills=[general_assistant_skill],
    )

    try:
        # Create the actual ADK Agent
        adk_agent = create_general_assistant_agent()

        # Initialize the ADK Runner (following official ADK pattern)
        runner = Runner(
            app_name=agent_card.name,
            agent=adk_agent,
            artifact_service=InMemoryArtifactService(),
            session_service=InMemorySessionService(),
            memory_service=InMemoryMemoryService(),
        )

        # Instantiate the AgentExecutor with the runner
        agent_executor = GeneralADKAgentExecutor(
            agent=adk_agent, agent_card=agent_card, runner=runner
        )

    except Exception as e:
        logger.error(
            f"Failed to initialize Notion Agent components: {e}", exc_info=True
        )
        return

    # Set up the A2A request handler
    request_handler = DefaultRequestHandler(
        agent_executor=agent_executor, task_store=InMemoryTaskStore()
    )

    # Create the A2A Starlette application
    a2a_app = A2AStarletteApplication(
        agent_card=agent_card, http_handler=request_handler
    )

    logger.info(f"Starting General Agent server on http://{host}:{port}")
    logger.info(f"Agent Name: {agent_card.name}, Version: {agent_card.version}")
    if agent_card.skills:
        for skill in agent_card.skills:
            logger.info(f"  Skill: {skill.name} (ID: {skill.id}, Tags: {skill.tags})")

    # Run the Uvicorn server
    uvicorn.run(a2a_app.build(), host=host, port=port)


if __name__ == "__main__":
    main()
