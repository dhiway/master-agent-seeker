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
)
import logging
import os
import json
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
    ) -> Task | Message | JSONRPCErrorResponse | JSONRPCError | None:
        logger.info(
            f"Sending message to {self.card.name} with task_id: {request.message.task_id or 'None'}"
        )
        # Use provided task_id or generate a new one for the request
        request_id = task_id or str(uuid4())

        # Check if sub-agent requires API key authentication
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

        # Update client headers with API key if required
        if headers:
            self.client.headers.update(headers)
        # logger.info("Headers: %s", headers)
        try:
            if self.card.capabilities.streaming:
                task = None
                async for response in self.agent_client.send_message_streaming(
                    SendStreamingMessageRequest(id=request_id, params=request)
                ):
                    logger.debug(f"Streaming response: {response}")
                    if not response.root.result:
                        logger.error(
                            f"Streaming error: code={response.root.error.code}, message={response.root.error.message}"
                        )
                        return response.root.error
                    event = response.root.result
                    if isinstance(event, Message):
                        return event
                    if task_callback and event:
                        task = task_callback(event, self.card)
                    if hasattr(event, "final") and event.final:
                        break
                return task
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
                return response.root.error
            if isinstance(response.root.result, Message):
                return response.root.result
            if task_callback:
                task_callback(response.root.result, self.card)
            return response.root.result
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 401:
                logger.warning(f"Authentication failed for {self.card.name}: {e}")
                return JSONRPCError(code=401, message="Invalid or missing API key")
            raise
        finally:
            # Reset headers to avoid reusing API key for other requests
            if headers:
                self.client.headers.clear()

    async def close(self):
        await self.client.aclose()
        logger.info(f"Closed connection for agent {self.card.name}")
