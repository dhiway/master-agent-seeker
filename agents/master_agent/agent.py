# ruff: noqa: E501
# pylint: disable=logging-fstring-interpolation
import asyncio
import json

# import os
import uuid

from typing import Any
from master_agent.prompt import get_root_instruction_prompt
import httpx

from a2a.client import A2ACardResolver
from a2a.types import (
    AgentCard,
    DataPart,
    Message,
    MessageSendConfiguration,
    MessageSendParams,
    Part,
    Task,
    TaskState,
    TextPart,
)
from master_agent.remote_agent_connection import (
    RemoteAgentConnections,
    TaskUpdateCallback,
)
import logging
from dotenv import load_dotenv
from google.adk import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.tools.tool_context import ToolContext
from config import SUB_AGENT_URLS, MASTER_AGENT_MODEL

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def convert_part(part: Part, tool_context: ToolContext) -> str:
    """Convert a part to text. Only text parts are supported."""
    logger.debug(f"Processing part: {part}")
    if hasattr(part, "type") and part.type == "text":
        return part.text
    if hasattr(part, "text"):
        return part.text
    return f"Unknown part structure: {part}"


async def convert_parts(parts: list[Part], tool_context: ToolContext):
    rval = []
    for p in parts:
        rval.append(await convert_part(p, tool_context))
    return rval


def create_send_message_payload(
    text: str, task_id: str | None = None, context_id: str | None = None
) -> dict[str, Any]:
    """Helper function to create the payload for sending a task."""
    payload: dict[str, Any] = {
        "message": {
            "role": "user",
            "parts": [{"type": "text", "text": text}],
            "messageId": uuid.uuid4().hex,
        },
    }

    if task_id:
        payload["message"]["taskId"] = task_id

    if context_id:
        payload["message"]["contextId"] = context_id
    return payload


class RoutingAgent:
    """The Routing agent.

    This is the agent responsible for choosing which remote seller agents to send
    tasks to and coordinate their work.
    """

    def __init__(
        self,
        task_callback: TaskUpdateCallback | None = None,
    ):
        self.task_callback = task_callback
        self.remote_agent_connections: dict[str, RemoteAgentConnections] = {}
        self.cards: dict[str, AgentCard] = {}
        self.agents: str = ""

    async def _async_init_components(self, remote_agent_addresses: list[str]) -> None:
        async with httpx.AsyncClient(timeout=30) as client:
            for address in remote_agent_addresses:
                logger.info(f"Attempting to initialize agent at {address}")
                card_resolver = A2ACardResolver(client, address)
                try:
                    card = await card_resolver.get_agent_card()
                    logger.info(f"Successfully retrieved agent card: {card.name}")
                    remote_connection = RemoteAgentConnections(
                        agent_card=card, agent_url=address
                    )
                    self.remote_agent_connections[card.name] = remote_connection
                    self.cards[card.name] = card
                except httpx.ConnectError as e:
                    logger.error(f"Failed to connect to {address}: {e}")
                    continue
                except Exception as e:
                    logger.error(
                        f"Failed to initialize connection for {address}: {e}",
                        exc_info=True,
                    )
                    continue
            if not self.cards:
                logger.error("No remote agents could be initialized.")
                raise RuntimeError("Failed to initialize any remote agents")
            logger.info(
                f"Initialized {len(self.cards)} remote agents: {list(self.cards.keys())}"
            )

        agent_info = [
            json.dumps(agent_detail_dict)
            for agent_detail_dict in self.list_remote_agents()
        ]
        self.agents = "\n".join(agent_info)

    @classmethod
    async def create(
        cls,
        remote_agent_addresses: list[str],
        task_callback: TaskUpdateCallback | None = None,
    ) -> "RoutingAgent":
        """Create and asynchronously initialize an instance of the RoutingAgent."""
        instance = cls(task_callback)
        await instance._async_init_components(remote_agent_addresses)
        return instance

    def create_agent(self) -> Agent:
        """Create an instance of the RoutingAgent."""
        return Agent(
            model=MASTER_AGENT_MODEL,
            name="master_agent",
            instruction=self.root_instruction,
            before_model_callback=self.before_model_callback,
            description=(
                "This Routing agent orchestrates the decomposition of the user asking for job related "
            ),
            tools=[
                self.send_message,
                self.list_remote_agents,
            ],
        )

    def root_instruction(self, context: ReadonlyContext) -> str:
        current_agent = self.check_active_agent(context)
        return get_root_instruction_prompt(
            agents=self.agents, active_agent=current_agent["active_agent"]
        )

    def check_active_agent(self, context: ReadonlyContext):
        state = context.state
        if (
            "session_id" in state
            and "session_active" in state
            and state["session_active"]
            and "active_agent" in state
        ):
            return {"active_agent": f'{state["active_agent"]}'}
        return {"active_agent": "None"}

    def before_model_callback(self, callback_context: CallbackContext, llm_request):
        state = callback_context.state
        if "session_active" not in state or not state["session_active"]:
            if "session_id" not in state:
                state["session_id"] = str(uuid.uuid4())
            state["session_active"] = True

    def list_remote_agents(self):
        """List the available remote agents you can use to delegate the task."""
        if not self.cards:
            return []

        remote_agent_info = []
        for card in self.cards.values():
            logging.info("=" * 100)
            logging.info(f"Found agent card: {card.model_dump(exclude_none=True)}")
            logging.info("=" * 100)
            remote_agent_info.append(
                {"name": card.name, "description": card.description}
            )
        return remote_agent_info

    async def send_message(
        self, agent_name: str, message: str, tool_context: ToolContext
    ):
        if agent_name not in self.remote_agent_connections:
            raise ValueError(f"Agent {agent_name} not found")
        state = tool_context.state
        state["agent"] = agent_name
        client = self.remote_agent_connections[agent_name]
        task_id = state.get("task_id", str(uuid.uuid4()))
        context_id = state.get("context_id", None)
        message_id = state.get("message_id", str(uuid.uuid4()))

        request = MessageSendParams(
            id=task_id,
            message=Message(
                role="user",
                parts=[TextPart(text=message)],
                message_id=message_id,
                context_id=context_id,
            ),
            configuration=MessageSendConfiguration(
                accepted_output_modes=["text", "text/plain", "image/png"]
            ),
        )

        response = await client.send_message(request, self.task_callback)
        if self.task_callback and isinstance(response, Task):
            try:
                self.task_callback(response, client.card)
            except Exception as e:
                logger.error(f"Task callback failed: {e}", exc_info=True)

        if isinstance(response, Message):
            return await convert_parts(response.parts, tool_context)

        task: Task = response
        state["session_active"] = task.status.state not in [
            TaskState.completed,
            TaskState.canceled,
            TaskState.failed,
            TaskState.unknown,
        ]
        if task.context_id:
            state["context_id"] = task.context_id
        state["task_id"] = task.id

        if task.status.state == TaskState.input_required:
            tool_context.actions.skip_summarization = True
            tool_context.actions.escalate = True
        elif task.status.state == TaskState.canceled:
            raise ValueError(f"Agent {agent_name} task {task.id} is cancelled")
        elif task.status.state == TaskState.failed:
            raise ValueError(f"Agent {agent_name} task {task.id} failed")

        response_parts = []
        if task.status.message:
            response_parts.extend(
                await convert_parts(task.status.message.parts, tool_context)
            )
        if task.artifacts:
            for artifact in task.artifacts:
                response_parts.extend(await convert_parts(artifact.parts, tool_context))
        return response_parts


async def create_master_agent() -> Agent:
    """Asynchronously creates and initializes the RoutingAgent from AGENT_URLS."""

    routing_agent_instance = await RoutingAgent.create(
        remote_agent_addresses=SUB_AGENT_URLS
    )
    return routing_agent_instance.create_agent()
