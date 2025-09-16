import asyncio
import json
import uuid
from typing import Any, Tuple
from master_agent.prompt import get_root_instruction_prompt
import httpx
from a2a.client import A2ACardResolver
from a2a.types import (
    AgentCard,
    Message,
    MessageSendConfiguration,
    MessageSendParams,
    Part,
    Task,
    TaskState,
    TextPart,
    JSONRPCErrorResponse,
    JSONRPCError,
)
from master_agent.remote_agent_connection import (
    RemoteAgentConnections,
    TaskUpdateCallback,
)
import logging
from google.adk import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.tools.tool_context import ToolContext
from config import SUB_AGENT_URLS, MASTER_AGENT_MODEL

# Logging configuration
logger = logging.getLogger(__name__)


async def convert_part(part: Part, tool_context: ToolContext) -> str:
    """Convert a part to text. Only text parts are supported."""
    logger.debug(f"Processing part: {part}")
    actual = getattr(part, "root", part)
    if hasattr(actual, "kind") and actual.kind == "text" and hasattr(actual, "text"):
        logger.debug(f"Extracted text from TextPart: {actual.text}")
        return actual.text
    if hasattr(actual, "type") and actual.type == "text" and hasattr(actual, "text"):
        logger.debug(f"Extracted text from part with type=text: {actual.text}")
        return actual.text
    if hasattr(actual, "text"):
        logger.debug(f"Extracted text from fallback: {actual.text}")
        return actual.text
    logger.warning(f"Unknown part structure: {part}")
    return f"Unknown part structure: {part}"


async def convert_parts(parts: list[Part], tool_context: ToolContext) -> list[str]:
    """Convert parts to text."""
    logger.debug(f"Parts to convert: {parts}")
    result = []
    for p in parts:
        logger.debug(f"Converting part: {p}")
        converted = await convert_part(p, tool_context)
        logger.debug(f"Converted part result: {converted}")
        if converted and not converted.startswith("Unknown part structure"):
            result.append(converted)
        else:
            logger.warning(f"Skipping invalid part: {p}")
    logger.debug(f"Converted parts result: {result}")
    return result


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
        payload["message"]["task_id"] = task_id
    if context_id:
        payload["message"]["contextId"] = context_id
    return payload


class RoutingAgent:
    def __init__(self, task_callback: TaskUpdateCallback | None = None):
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
                        agent_card=card, agent_url=card.url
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
        instance = cls(task_callback)
        await instance._async_init_components(remote_agent_addresses)
        return instance

    def create_agent(self) -> Agent:
        return Agent(
            model=MASTER_AGENT_MODEL,
            name="master_agent",
            instruction=self.root_instruction,
            before_model_callback=self.before_model_callback,
            description=(
                "This Routing agent orchestrates the decomposition of user requests for job-related tasks, "
                "delegating to specialized sub-agents for job searches, profile creation, and other tasks."
            ),
            tools=[self.send_message, self.list_remote_agents],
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
            and "agent" in state
        ):
            return {"active_agent": state["agent"]}
        return {"active_agent": "None"}

    def before_model_callback(self, callback_context: CallbackContext, llm_request):
        state = callback_context.state
        if "session_active" not in state or not state["session_active"]:
            if "session_id" not in state:
                state["session_id"] = str(uuid.uuid4())
            state["session_active"] = True

    def list_remote_agents(self):
        if not self.cards:
            return []
        remote_agent_info = []
        for card in self.cards.values():
            logger.info("=" * 100)
            logger.info(f"Found agent card: {card.model_dump(exclude_none=True)}")
            logger.info("=" * 100)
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
        task_id = state.get("task_id", None)
        context_id = state.get("context_id", None)
        message_id = state.get("message_id", str(uuid.uuid4()))

        # Reset task_id if the previous task is completed or session is inactive
        if not state.get("session_active", False) or (
            task_id
            and client.last_task
            and client.last_task.status.state == TaskState.completed
        ):
            task_id = None
            state["task_id"] = None
            state["context_id"] = None
            state["session_active"] = True
            logger.debug(
                f"Reset session for agent {agent_name}: task_id and context_id cleared"
            )

        request = MessageSendParams(
            message=Message(
                role="agent",
                parts=[TextPart(text=message)],
                message_id=message_id,
                context_id=context_id,
                task_id=task_id,
            ),
            configuration=MessageSendConfiguration(
                accepted_output_modes=["text", "text/plain", "image/png"]
            ),
        )

        max_retries = 3
        retry_delay = 2
        for attempt in range(max_retries):
            try:
                logger.debug(f"Sending request to {agent_name}: {request}")
                response = await client.send_message(
                    request, task_id, self.task_callback
                )
                logger.debug(f"Received response from {agent_name}: {response}")
                break
            except (httpx.ConnectError, httpx.TimeoutException) as e:
                logger.error(
                    f"Failed to connect to {agent_name} (attempt {attempt + 1}/{max_retries}): {e}",
                    exc_info=True,
                )
                if attempt < max_retries - 1:
                    await asyncio.sleep(retry_delay)
                    continue
                logger.error(
                    f"Max retries reached for {agent_name}. Giving up.", exc_info=True
                )
                state["session_active"] = False
                return [
                    TextPart(
                        text=f"Error: Unable to communicate with {agent_name}: {str(e)}"
                    )
                ]
            except JSONRPCError as e:
                if e.code == -32602 and "terminal state" in e.message:
                    logger.warning(f"Task in terminal state: {e.message}")
                    state["task_id"] = None
                    state["context_id"] = None
                    state["session_active"] = False
                    return [
                        TextPart(
                            text=f"Task completed or terminated: {e.message}. Please start a new task."
                        )
                    ]
                logger.error(f"JSON-RPC error from {agent_name}: {e}")
                state["session_active"] = False
                return [
                    TextPart(text=f"Error from sub-agent {agent_name}: {e.message}")
                ]

        if isinstance(response, JSONRPCError):
            logger.error(
                f"Sub-agent {agent_name} returned error: code={response.code}, message={response.message}"
            )
            state["session_active"] = False
            return [
                TextPart(text=f"Error from sub-agent {agent_name}: {response.message}")
            ]
        if isinstance(response, JSONRPCErrorResponse):
            logger.error(
                f"Sub-agent {agent_name} returned error: code={response.error.code}, message={response.error.message}"
            )
            if (
                response.error.code == -32602
                and "terminal state" in response.error.message
            ):
                logger.warning(f"Task in terminal state: {response.error.message}")
                state["task_id"] = None
                state["context_id"] = None
                state["session_active"] = False
                return [
                    TextPart(
                        text=f"Task completed or terminated: {response.error.message}. Please start a new task."
                    )
                ]
            state["session_active"] = False
            return [
                TextPart(
                    text=f"Error from sub-agent {agent_name}: {response.error.message}"
                )
            ]

        if isinstance(response, Message):
            state["context_id"] = (
                response.context_id if hasattr(response, "context_id") else context_id
            )
            state["task_id"] = (
                response.task_id
                if hasattr(response, "task_id") and response.task_id
                else task_id
            )
            return await convert_parts(response.parts, tool_context)

        task: Task = response
        logger.debug("Task received: %s", task)
        logger.debug(
            "Task details -> id: %s | state: %s | session: %s",
            getattr(task, "id", None),
            getattr(task.status, "state", None),
            getattr(task, "context_id", None),
        )

        # Update session state based on task status
        state["session_active"] = task.status.state not in [
            TaskState.completed,
            TaskState.canceled,
            TaskState.failed,
            TaskState.unknown,
        ]

        if task.context_id:
            state["context_id"] = task.context_id
        if task.id:
            state["task_id"] = task.id
        logger.debug(
            f"Updated state with task_id: {task.id}, context_id: {task.context_id}"
        )

        # Check task state and handle accordingly
        if task.status.state == TaskState.input_required:
            tool_context.actions.skip_summarization = True
            tool_context.actions.escalate = True
            state["session_active"] = True
        elif task.status.state in [TaskState.canceled, TaskState.failed]:
            state["task_id"] = None
            state["context_id"] = None
            raise ValueError(f"Agent {agent_name} task {task.id} {task.status.state}")
        elif task.status.state == TaskState.completed:
            state["task_id"] = None
            state["context_id"] = None
            state["session_active"] = False
            logger.debug(f"Cleared session for agent {agent_name} on task completion")

        response_parts = []
        # Only include the latest artifact for input-required state to match sub-agent behavior
        if task.status.state == TaskState.input_required and task.artifacts:
            latest_artifact = task.artifacts[-1]  # Get the most recent artifact
            converted = await convert_parts(latest_artifact.parts, tool_context)
            logger.debug(f"Converted latest artifact parts: {converted}")
            response_parts.extend(converted)
        elif task.status.message:
            converted = await convert_parts(task.status.message.parts, tool_context)
            logger.debug(f"Converted status message parts: {converted}")
            response_parts.extend(converted)
        elif task.artifacts:
            # For completed tasks, include all artifacts if needed
            for artifact in task.artifacts:
                converted = await convert_parts(artifact.parts, tool_context)
                logger.debug(f"Converted artifact parts: {converted}")
                response_parts.extend(converted)
        # Fallback to client.last_task.artifacts only for completed tasks
        if (
            not response_parts
            and task.status.state == TaskState.completed
            and client.last_task
            and client.last_task.artifacts
        ):
            latest_artifact = client.last_task.artifacts[-1]
            converted = await convert_parts(latest_artifact.parts, tool_context)
            logger.debug(f"Converted last_task artifact parts: {converted}")
            response_parts.extend(converted)

        try:
            state_dict = dict(state)
        except Exception:
            state_dict = getattr(state, "__dict__", str(state))

        logger.debug("Current state dict:\n%s", json.dumps(state_dict, indent=2))
        logger.debug("Response parts return from send_message: %s", response_parts)

        return response_parts

    async def close(self):
        for connection in self.remote_agent_connections.values():
            await connection.close()
        logger.info("Closed all remote agent connections")


async def create_master_agent() -> Tuple[Agent, "RoutingAgent"]:
    if not SUB_AGENT_URLS:
        logger.error("SUB_AGENT_URLS is empty or not set.")
        raise ValueError("No sub-agent URLs provided")
    routing_agent_instance = await RoutingAgent.create(
        remote_agent_addresses=SUB_AGENT_URLS
    )
    agent = routing_agent_instance.create_agent()
    return agent, routing_agent_instance
