"""Master Agent A2A Service Entry Point."""

import logging
import os
import click
import uvicorn
import asyncio
import signal
from master_agent.agent import RoutingAgent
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
from dotenv import load_dotenv
from google.adk.artifacts import InMemoryArtifactService
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from master_agent.agent import create_master_agent
from master_agent.agent_executor import MasterAdkAgentExecutor
from master_agent.middleware.api_key_auth import APIKeyAuthMiddleware
from master_agent.webhook.routes import routes as webhook_routes
from master_agent.utils.twilio_handler import TwilioCallAPI
from master_agent.webhook.handlers import set_executor, set_twilio_api
from config import API_KEY
from config import (
    A2A_MASTER_AGENT_PORT,
    MASTER_AGENT_A2A_URL,
    A2A_MASTER_HOST,
    GOOGLE_API_KEY,
    A2A_MASTER_AGENT_API_KEY,
    A2A_AUTH_ENABLED,
)


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
log_level = os.getenv("LOG_LEVEL", "INFO").upper()
numeric_level = getattr(logging, log_level, logging.INFO)
logger = logging.getLogger(__name__)
logger.setLevel(numeric_level)
ch = logging.StreamHandler()
ch.setLevel(numeric_level)
logger.addHandler(ch)

load_dotenv()


@click.command()
@click.option(
    "--host",
    default=A2A_MASTER_HOST,
    show_default=True,
    help="Host for the Master agent server.",
)
@click.option(
    "--port",
    default=A2A_MASTER_AGENT_PORT,
    show_default=True,
    type=int,
    help="Port for the Master agent server.",
)
def main(host: str, port: int) -> None:
    """Runs the Master ADK Agent as an A2A service."""

    async def start_server():
        if not GOOGLE_API_KEY:
            logger.error("GOOGLE_API_KEY environment variable is required but not set.")
            raise ValueError("GOOGLE_API_KEY is missing.")

        auth_enabled = A2A_AUTH_ENABLED
        if auth_enabled and not A2A_MASTER_AGENT_API_KEY:
            logger.warning(
                "A2A_AUTH_ENABLED is true but A2A_MASTER_AGENT_API_KEY is not set. Authentication will be disabled."
            )
            auth_enabled = False

        orchestration_skill = AgentSkill(
            id="orchestrate_workflows",
            name="Orchestrate Multi-Agent Workflows",
            description=(
                "Understands blue-collar job seeker requests and delegates tasks like profile creation, skill assessment, "
                "skill verifications to sub-agents."
            ),
            tags=[
                "blue-collar",
                "job-seeking",
                "delegation",
                "multi-agent",
                "worker-support",
            ],
            examples=[
                "help me to do tailor assessment",
            ],
        )

        security_schemes = None
        security = []
        if auth_enabled:
            security_schemes = {
                "apiKey": SecurityScheme(
                    root=APIKeySecurityScheme(
                        type="apiKey",
                        name="X-API-Key",
                        in_="header",
                        description="API key authentication for accessing the Master Agent's.",
                    )
                )
            }
            security = [{"apiKey": []}]

        agent_card = AgentCard(
            id="seeker-master-agent",
            name="Master Agent Orchestrator",
            description=(
                "A master agent that helps individuals find and apply for blue-collar jobs by orchestrating task delegation "
                "to specialized agents. It coordinates job searches, profile creation, outbound calls and training recommendations "
                "through dynamic multi-agent workflows."
            ),
            url=MASTER_AGENT_A2A_URL,
            version="0.0.1",
            defaultInputModes=["text/plain"],
            defaultOutputModes=["text/plain"],
            capabilities=AgentCapabilities(streaming=False, pushNotifications=False),
            skills=[orchestration_skill],
            security=security,
            security_schemes=security_schemes,
            preferred_transport="JSONRPC",
            protocol_version="0.3.0",
        )

        try:
            adk_agent, routing_agent = await create_master_agent()
            runner = Runner(
                app_name=agent_card.name,
                agent=adk_agent,
                artifact_service=InMemoryArtifactService(),
                session_service=InMemorySessionService(),
                memory_service=InMemoryMemoryService(),
            )
            agent_executor = MasterAdkAgentExecutor(
                agent=adk_agent, agent_card=agent_card, runner=runner
            )
            set_executor(agent_executor)
            twilio_api = TwilioCallAPI()
            set_twilio_api(twilio_api)
            request_handler = DefaultRequestHandler(
                agent_executor=agent_executor, task_store=InMemoryTaskStore()
            )
            a2a_app = A2AStarletteApplication(
                agent_card=agent_card, http_handler=request_handler
            )
            app = a2a_app.build()
            app.routes.extend(webhook_routes)
            app.add_middleware(APIKeyAuthMiddleware, api_key=API_KEY)
            logging.debug("\n✅ Registered Routes:")
            for route in app.routes:
                logging.info(f"-> {route.path} ({route.methods})")

            logger.info(f"🌟 Starting Master Agent A2A Server on port {port}")
            logger.info(f"Agent Name: {agent_card.name}, Version: {agent_card.version}")
            for skill in agent_card.skills:
                logger.info(f"Skill: {skill.name} (ID: {skill.id}, Tags: {skill.tags})")

            logging.debug("\n✅ Registered Routes:")
            for route in app.routes:
                logging.debug(f"-> {route.path} ({route.methods})")

            config = uvicorn.Config(app=app, host=host, port=port)
            server = uvicorn.Server(config)

            loop = asyncio.get_running_loop()

            async def handle_shutdown():
                await routing_agent.close()
                tasks = [
                    task
                    for task in asyncio.all_tasks(loop)
                    if task is not asyncio.current_task()
                ]
                for task in tasks:
                    task.cancel()
                await server.shutdown()
                await loop.shutdown_asyncgens()
                loop.close()

            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(
                    sig, lambda: asyncio.create_task(handle_shutdown())
                )
            await server.serve()

        except Exception as e:
            logger.error(
                f"Failed to initialize Master Agent components: {e}", exc_info=True
            )
            raise

    asyncio.run(start_server())


if __name__ == "__main__":
    main()
