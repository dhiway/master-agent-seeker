from collections.abc import Callable
from uuid import uuid4
import httpx
from a2a.client import A2AClient
from a2a.types import (
    AgentCard,
    JSONRPCErrorResponse,
    JSONRPCError,
    Message,
    MessageSendParams,
    SendMessageRequest,
    SendStreamingMessageRequest,
    Task,
    TaskArtifactUpdateEvent,
    TaskStatusUpdateEvent,
    TaskStatus,
    TaskState,
)
import logging
import os
import asyncio
from config import A2A_AUTH_ENABLED, SUB_AGENT_KEYS
from dotenv import load_dotenv

load_dotenv()
log_level = os.getenv("LOG_LEVEL", "INFO").upper()

numeric_level = getattr(logging, log_level, logging.INFO)

logger = logging.getLogger(__name__)
logger.setLevel(numeric_level)

ch = logging.StreamHandler()
ch.setLevel(numeric_level)
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
ch.setFormatter(formatter)

logger.addHandler(ch)

TaskCallbackArg = Task | TaskStatusUpdateEvent | TaskArtifactUpdateEvent
TaskUpdateCallback = Callable[[TaskCallbackArg, AgentCard], Task]


class RemoteAgentConnections:
    def __init__(self, agent_card: AgentCard, agent_url: str):
        self.client = httpx.AsyncClient(timeout=30)
        self.agent_client = A2AClient(self.client, agent_card, url=agent_url)
        self.card = agent_card
        self.pending_tasks = set()
        self.api_key = None
        self.last_task = None  # Store the last Task for accumulation
        if A2A_AUTH_ENABLED:
            normalized_url = agent_url.rstrip("/")
            self.api_key = SUB_AGENT_KEYS.get(normalized_url)
            if not self.api_key and any(
                "apiKey" in sec for sec in (agent_card.security or [])
            ):
                logger.warning(
                    f"No API key found for {agent_card.name} at {normalized_url}. Authentication may fail."
                )

    def get_agent(self) -> AgentCard:
        return self.card

    async def send_message(
        self,
        request: MessageSendParams,
        task_id: str | None,
        task_callback: TaskUpdateCallback | None,
    ) -> Task | Message | JSONRPCErrorResponse | JSONRPCError:
        logger.info(
            f"Sending message to {self.card.name} with task_id: {request.message.task_id or 'None'}"
        )
        request_id = task_id or str(uuid4())
        headers = {}
        if (
            A2A_AUTH_ENABLED
            and self.api_key
            and self.card.security
            and any("apiKey" in sec for sec in self.card.security)
        ):
            for scheme in self.card.security_schemes.values():
                if scheme.root.type == "apiKey" and scheme.root.in_ == "header":
                    headers[scheme.root.name] = self.api_key
                    logger.debug(
                        f"Added API key header for {self.card.name}: {scheme.root.name}"
                    )
                    break
        if headers:
            self.client.headers.update(headers)
        try:
            if self.card.capabilities.streaming:
                self.last_task = None
                try:
                    async with asyncio.timeout(60):
                        async for response in self.agent_client.send_message_streaming(
                            SendStreamingMessageRequest(id=request_id, params=request)
                        ):
                            logger.debug(f"Streaming response: {response}")
                            logger.debug("=======")
                            if not response.root.result:
                                logger.error(
                                    f"Streaming error: code={response.root.error.code}, message={response.root.error.message}"
                                )
                                if (
                                    response.root.error.code == -32602
                                    and "terminal state" in response.root.error.message
                                ):
                                    logger.warning(
                                        f"Task {request_id} is in terminal state: {response.root.error.message}"
                                    )
                                    if self.last_task:
                                        return self.last_task
                                    return JSONRPCError(
                                        code=response.root.error.code,
                                        message=response.root.error.message,
                                    )
                                return response.root.error
                            event = response.root.result
                            logger.debug(f"Event type: {type(event)}")
                            logger.debug(f"Event content: {event}")
                            if isinstance(event, Message):
                                logger.debug(f"Message parts: {event.parts}")
                                return event
                            if event:
                                callback = task_callback or self._default_task_callback
                                logger.debug(
                                    f"Invoking task callback with event: {event}"
                                )
                                task = callback(event, self.card)
                                logger.debug(f"Task callback returned: {task}")
                                self.last_task = task
                            if hasattr(event, "final") and event.final:
                                break
                    if self.last_task is None:
                        logger.error(
                            f"No valid Task returned from streaming for {self.card.name}"
                        )
                        raise ValueError(
                            f"No valid Task returned from streaming for {self.card.name}"
                        )
                    return self.last_task
                except asyncio.TimeoutError:
                    logger.error(f"Streaming timeout for {self.card.name}")
                    if self.last_task:
                        logger.debug(f"Returning last task: {self.last_task}")
                        return self.last_task
                    raise ValueError(
                        f"Streaming timeout and no valid Task for {self.card.name}"
                    )
            response = await self.agent_client.send_message(
                SendMessageRequest(id=request_id, params=request)
            )
            logger.debug(f"Non-streaming response: {response}")
            if isinstance(response.root, JSONRPCErrorResponse):
                logger.error(
                    f"Non-streaming error: code={response.root.error.code}, message={response.root.error.message}"
                )
                if response.root.error.code == 401:
                    logger.warning(
                        f"Authentication failed for {self.card.name}: Invalid or missing API key"
                    )
                if (
                    response.root.error.code == -32602
                    and "terminal state" in response.root.error.message
                ):
                    logger.warning(
                        f"Task {request_id} is in terminal state: {response.root.error.message}"
                    )
                    if self.last_task:
                        return self.last_task
                    return JSONRPCError(
                        code=response.root.error.code,
                        message=response.root.error.message,
                    )
                return response.root.error
            if isinstance(response.root.result, Message):
                return response.root.result
            if task_callback:
                task = task_callback(response.root.result, self.card)
                logger.debug(f"Task callback returned: {task}")
                if task is None:
                    logger.error(
                        f"Task callback returned None for non-streaming response"
                    )
                    raise ValueError(
                        f"Task callback returned None for non-streaming response"
                    )
                self.last_task = task
                return task
            return response.root.result
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 401:
                logger.warning(f"Authentication failed for {self.card.name}: {e}")
                return JSONRPCError(code=401, message="Invalid or missing API key")
            raise
        finally:
            if headers:
                self.client.headers.clear()

    def _default_task_callback(self, event: TaskCallbackArg, card: AgentCard) -> Task:
        """Default callback to convert events to Task objects."""
        if isinstance(event, TaskStatusUpdateEvent):
            task = Task(
                id=event.task_id,
                context_id=event.context_id,
                status=event.status,
                history=self.last_task.history if self.last_task else [],
                artifacts=self.last_task.artifacts if self.last_task else [],
                kind="task",
            )
        elif isinstance(event, Task):
            task = event
        elif isinstance(event, TaskArtifactUpdateEvent):
            status = (
                self.last_task.status
                if self.last_task and self.last_task.status
                else TaskStatus(state=TaskState.completed)
            )
            task = Task(
                id=event.task_id,
                context_id=event.context_id,
                status=status,
                history=self.last_task.history if self.last_task else [],
                artifacts=(
                    self.last_task.artifacts + [event.artifact]
                    if self.last_task and self.last_task.artifacts
                    else [event.artifact]
                ),
                kind="task",
            )
        else:
            logger.warning(f"Unhandled event type in default callback: {type(event)}")
            raise ValueError(f"Cannot process event type: {type(event)}")
        logger.debug(f"Task callback returned: {task}")
        self.last_task = task
        return task

    async def close(self):
        await self.client.aclose()
        logger.info(f"Closed connection for agent {self.card.name}")
