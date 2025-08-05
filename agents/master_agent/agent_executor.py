import logging
import uuid

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import AgentCard, TaskState, TextPart
from a2a.utils.errors import ServerError
from google.adk.agents import Agent
from google.adk.runners import Runner
from google.genai import types as adk_types


DEFAULT_USER_ID = "a2a_master_agent"
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class MasterAdkAgentExecutor(AgentExecutor):
    def __init__(self, agent: Agent, agent_card: AgentCard, runner: Runner):
        self.agent = agent
        self._card = agent_card
        self.runner = runner
        self.session_service = runner.session_service

    async def execute(self, context: RequestContext, event_queue: EventQueue):
        task_id = context.task_id or str(uuid.uuid4())
        session_id = context.context_id or task_id

        updater = TaskUpdater(event_queue, task_id, session_id)

        if not context.current_task:
            await updater.update_status(TaskState.submitted)
        await updater.update_status(TaskState.working)

        user_input_parts = []
        for part in context.message.parts:
            if isinstance(part.root, TextPart) and part.root.text:
                user_input_parts.append(adk_types.Part(text=part.root.text))

        if not user_input_parts:
            raise ValueError("No valid text parts provided in the message.")

        user_content = adk_types.UserContent(parts=user_input_parts)


        user_content = adk_types.UserContent(parts=user_input_parts)

        session = await self._ensure_adk_session(session_id)

        try:
            async for event in self.runner.run_async(
                user_id=DEFAULT_USER_ID,
                session_id=session_id,
                new_message=user_content,
            ):
                if event.is_final_response():
                    final_parts = [
                        TextPart(text=part.text)
                        for part in event.content.parts
                        if part.text
                    ]
                    await updater.add_artifact(final_parts)
                    await updater.update_status(TaskState.completed, final=True)
                    break
                else:
                    intermediate_parts = [
                        TextPart(text=part.text)
                        for part in event.content.parts
                        if part.text
                    ]
                    await updater.update_status(
                        TaskState.working,
                        message=updater.new_agent_message(intermediate_parts),
                    )

        except Exception as e:
            logger.exception("Error running general_assistant:")
            await updater.failed(e)

    async def cancel(self, context: RequestContext, event_queue: EventQueue):
        # NOTE: Optional: implement if you want graceful cancellation
        raise ServerError("Cancellation not implemented for general_assistant.")

    async def _ensure_adk_session(self, session_id: str):
        session = await self.session_service.get_session(
            app_name=self.runner.app_name,
            user_id=DEFAULT_USER_ID,
            session_id=session_id,
        )
        if not session:
            session = await self.session_service.create_session(
                app_name=self.runner.app_name,
                user_id=DEFAULT_USER_ID,
                session_id=session_id,
                state={},
            )
            logger.info(f"Created ADK session: {session_id}")
        return session
