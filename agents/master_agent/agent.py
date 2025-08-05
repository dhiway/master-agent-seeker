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
    MessageSendParams,
    Part,
    SendMessageRequest,
    SendMessageResponse,
    SendMessageSuccessResponse,
    Task,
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


def convert_part(part: Part, tool_context: ToolContext):
    """Convert a part to text. Only text parts are supported."""
    if part.type == "text":
        return part.text

    return f"Unknown type: {part.type}"


def convert_parts(parts: list[Part], tool_context: ToolContext):
    """Convert parts to text."""
    rval = []
    for p in parts:
        rval.append(convert_part(p, tool_context))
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
        """Asynchronous part of initialization."""
        # Use a single httpx.AsyncClient for all card resolutions for efficiency
        async with httpx.AsyncClient(timeout=30) as client:
            for address in remote_agent_addresses:
                card_resolver = A2ACardResolver(client, address)  # Constructor is sync
                try:
                    card = (
                        await card_resolver.get_agent_card()
                    )  # get_agent_card is async

                    remote_connection = RemoteAgentConnections(
                        agent_card=card, agent_url=address
                    )
                    self.remote_agent_connections[card.name] = remote_connection
                    self.cards[card.name] = card
                except httpx.ConnectError as e:
                    logging.error(
                        f"ERROR: Failed to get agent card from {address}: {e}"
                    )
                except Exception as e:  # Catch other potential errors
                    logging.error(
                        f"ERROR: Failed to initialize connection for {address}: {e}"
                    )

        # Populate self.agents using the logic from original __init__ (via list_remote_agents)
        agent_info = []
        for agent_detail_dict in self.list_remote_agents():
            agent_info.append(json.dumps(agent_detail_dict))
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

    async def send_message(self, agent_name: str, task: str, tool_context: ToolContext):
        """Sends a task to remote seller agent."""

        if agent_name not in self.remote_agent_connections:
            raise ValueError(f"Agent {agent_name} not found")

        state = tool_context.state
        state["active_agent"] = agent_name
        client = self.remote_agent_connections[agent_name]

        if not client:
            raise ValueError(f"Client not available for {agent_name}")

        # Initialize per-agent task tracking
        if "agent_tasks" not in state:
            state["agent_tasks"] = {}

        task_id = state["agent_tasks"].get(agent_name)  # Only reuse if it exists
        context_id = state.get("context_id", str(uuid.uuid4()))

        message_id = ""
        metadata = {}
        if "input_message_metadata" in state:
            metadata.update(**state["input_message_metadata"])
            message_id = metadata.get("message_id", "")
        if not message_id:
            message_id = str(uuid.uuid4())

        # Build message payload
        payload = {
            "message": {
                "role": "user",
                "parts": [{"type": "text", "text": task}],
                "messageId": message_id,
            }
        }

        if task_id:
            payload["message"]["taskId"] = task_id  # Only send if already created

        payload["message"]["contextId"] = context_id

        message_request = SendMessageRequest(
            id=message_id, params=MessageSendParams.model_validate(payload)
        )

        send_response: SendMessageResponse = await client.send_message(
            message_request=message_request
        )
        logging.info(
            "send_response",
            send_response.model_dump_json(exclude_none=True, indent=2),
        )

        if not isinstance(send_response.root, SendMessageSuccessResponse):
            logging.warning("received non-success response. Aborting get task ")
            return None

        if not isinstance(send_response.root.result, Task):
            logging.warning("received non-task response. Aborting get task ")
            return None

        # ✅ Save task ID per agent for follow-up
        new_task_id = send_response.root.result.id
        state["agent_tasks"][agent_name] = new_task_id

        # ✅ Also save context_id globally if not already set
        if "context_id" not in state:
            state["context_id"] = context_id

        return send_response.root.result


async def create_master_agent() -> Agent:
    """Asynchronously creates and initializes the RoutingAgent from AGENT_URLS."""

    # raw = os.getenv("AGENT_URLS", "[]")
    # try:
    #     urls = json.loads(raw)
    #     if not (isinstance(urls, list) and all(isinstance(u, str) for u in urls)):
    #         raise ValueError
    # except Exception:
    #     raise ValueError(
    #         f"Invalid AGENT_URLS format: {raw} — expected a JSON-style list of strings"
    #     )

    routing_agent_instance = await RoutingAgent.create(
        remote_agent_addresses=SUB_AGENT_URLS
    )
    return routing_agent_instance.create_agent()
