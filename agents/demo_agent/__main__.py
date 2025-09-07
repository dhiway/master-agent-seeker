"""Demo Search Agent A2A Service Entry Point."""

import logging
import os

import click
import uvicorn
from dotenv import load_dotenv

# A2A server imports
from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
    APIKeySecurityScheme,
    SecurityScheme,
)

# ADK imports
from google.adk.artifacts import InMemoryArtifactService
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService

# Local agent and executor
from demo_agent.agent import create_demo_search_agent  # <-- updated agent
from demo_agent.agent_executor import DemoADKAgentExecutor

# Load environment variables from .env file
load_dotenv()
from config import (
    DEMO_AGENT_A2A_URL,
    A2A_DEMO_JOB_APPLY_AGENT_PORT,
    A2A_DEMO_HOST,
    API_KEY,
)

from demo_agent.middleware.api_key_auth import APIKeyAuthMiddleware

# Basic logging configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@click.command()
@click.option(
    "--host",
    "host",
    default=A2A_DEMO_HOST,
    show_default=True,
    help="Host for the Demo Search Agent server.",
)
@click.option(
    "--port",
    "port",
    default=A2A_DEMO_JOB_APPLY_AGENT_PORT,
    show_default=True,
    type=int,
    help="Port for the Demo Search Agent server.",
)
def main(host: str, port: int) -> None:
    """Runs the Demo Search ADK Agent as an A2A service."""

    # Define AgentCard for Demo Search Agent
    search_skill = AgentSkill(
        id="profile_search_agent",
        name="Profile ,resolve url & Search Assistant",
        description="Helps users create profile, resolver provided url ,search for information, services, or resources based on their needs.",
        tags=[
            "search",
            "query",
            "lookup",
            "discovery",
            "information",
            "profile",
            "resolve url",
        ],
        examples=[
            "Help me to create profile."
            "help me to resolve this url: https://jsonplaceholder.typicode.com/todos/1"
        ],
    )

    security_schemes = {
        "apiKey": SecurityScheme(
            root=APIKeySecurityScheme(
                type="apiKey",
                name="X-API-Key",
                in_="header",
                description="API key authentication for accessing the Search Agent.",
            )
        )
    }
    security = [{"apiKey": []}]

    agent_card = AgentCard(
        name="Demo Profile & Search Agent",
        description="An agent that helps users create profile, resolver provided url ,  search for relevant information or services using natural language.",
        url=DEMO_AGENT_A2A_URL,
        version="1.0.0",
        defaultInputModes=["text"],
        defaultOutputModes=["text"],
        capabilities=AgentCapabilities(streaming=False, pushNotifications=False),
        skills=[search_skill],
        security=security,
        security_schemes=security_schemes,
        preferred_transport="JSONRPC",
        protocol_version="0.3.0",
    )

    try:
        # Create the Demo Search ADK Agent
        adk_agent = create_demo_search_agent()  # <-- changed function

        # Initialize the ADK Runner
        runner = Runner(
            app_name=agent_card.name,
            agent=adk_agent,
            artifact_service=InMemoryArtifactService(),
            session_service=InMemorySessionService(),
            memory_service=InMemoryMemoryService(),
        )

        # Instantiate the AgentExecutor
        agent_executor = DemoADKAgentExecutor(
            agent=adk_agent, agent_card=agent_card, runner=runner
        )

    except Exception as e:
        logger.error(f"Failed to initialize Demo Search Agent: {e}", exc_info=True)
        return

    # Set up the A2A request handler
    request_handler = DefaultRequestHandler(
        agent_executor=agent_executor, task_store=InMemoryTaskStore()
    )

    # Build and launch the A2A Starlette application
    a2a_app = A2AStarletteApplication(
        agent_card=agent_card, http_handler=request_handler
    )

    app = a2a_app.build()

    app.add_middleware(APIKeyAuthMiddleware, api_key=API_KEY)
    logging.debug("\n✅ Registered Routes:")
    for route in app.routes:
        logging.info(f"-> {route.path} ({route.methods})")

    logger.info(f"🚀 Starting Demo Search Agent server on http://{host}:{port}")
    logger.info(f"Agent Name: {agent_card.name}, Version: {agent_card.version}")
    if agent_card.skills:
        for skill in agent_card.skills:
            logger.info(f"  Skill: {skill.name} (ID: {skill.id}, Tags: {skill.tags})")

    # Start Uvicorn server
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
