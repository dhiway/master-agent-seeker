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

logger = logging.getLogger(__name__)

TaskCallbackArg = Task | TaskStatusUpdateEvent | TaskArtifactUpdateEvent
TaskUpdateCallback = Callable[[TaskCallbackArg, AgentCard], Task]


class RemoteAgentConnections:
    def __init__(self, agent_card: AgentCard, agent_url: str):
        self.client = httpx.AsyncClient(timeout=30)
        self.agent_client = A2AClient(self.client, agent_card, url=agent_url)
        self.card = agent_card
        self.pending_tasks = set()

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
            return response.root.error
        if isinstance(response.root.result, Message):
            return response.root.result
        if task_callback:
            task_callback(response.root.result, self.card)
        return response.root.result

    async def close(self):
        await self.client.aclose()
        logger.info(f"Closed connection for agent {self.card.name}")
