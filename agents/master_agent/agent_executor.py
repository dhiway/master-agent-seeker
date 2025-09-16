import logging
import uuid
import os
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import AgentCard, TaskState, TextPart, Message, Role
from google.adk.agents import Agent
from google.adk.runners import Runner
from google.genai import types as adk_types
from master_agent.agent import RoutingAgent

# Logging configuration
logger = logging.getLogger(__name__)

DEFAULT_USER_ID = os.getenv(
    "MASTER_AGENT_USER_ID", f"a2a_master_agent_{uuid.uuid4().hex}"
)


def extract_parts(event):
    """Extract TextPart(s) from event content, handling text + function_response."""
    results = []
    for part in event.content.parts:
        # Direct text
        if getattr(part, "text", None):
            results.append(TextPart(text=part.text))
        # Function response
        elif getattr(part, "function_response", None):
            resp = part.function_response.response
            if resp and "result" in resp:
                r = resp["result"]
                if isinstance(r, list):
                    results.extend([TextPart(text=str(x)) for x in r])
                else:
                    results.append(TextPart(text=str(r)))
    return results


class MasterAdkAgentExecutor:
    def __init__(self, agent: RoutingAgent, agent_card: AgentCard, runner: Runner):
        self.agent = agent
        self._card = agent_card
        self.runner = runner
        self.session_service = runner.session_service
        self.processed_event_ids = set()  # Track processed event IDs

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
        session = await self._ensure_adk_session(session_id)

        try:
            async for event in self.runner.run_async(
                user_id=DEFAULT_USER_ID,
                session_id=session_id,
                new_message=user_content,
            ):
                event_id = getattr(event, "id", None)
                if event_id in self.processed_event_ids:
                    logger.debug(f"Skipping duplicate event: {event_id}")
                    continue
                if event_id:
                    self.processed_event_ids.add(event_id)
                logger.debug(f"Processing event: {event}")
                if event.is_final_response():
                    final_parts = extract_parts(event)
                    logger.debug(f"Final parts extracted: {final_parts}")

                    task_status = TaskState.completed
                    actions = getattr(event, "actions", None)
                    if actions and getattr(actions, "state_delta", None):
                        state_delta = actions.state_delta
                        logger.debug(f"State delta: {state_delta}")
                        if state_delta.get("session_active", False):
                            task_status = TaskState.input_required
                        else:
                            task_status = TaskState.completed

                    await updater.add_artifact(final_parts)
                    await updater.update_status(
                        task_status,
                        final=(
                            task_status
                            in (TaskState.completed, TaskState.input_required)
                        ),
                    )
                    logger.debug(f"Final task_status: {task_status}")
                    if task_status in (TaskState.completed, TaskState.input_required):
                        break
                else:
                    intermediate_parts = [
                        TextPart(text=part.text)
                        for part in event.content.parts
                        if part.text
                    ]
                    logger.debug(f"Intermediate parts: {intermediate_parts}")
                    await updater.update_status(
                        TaskState.working,
                        message=updater.new_agent_message(intermediate_parts),
                    )
        except Exception as e:
            logger.error(f"Error running ADK runner: {str(e)}", exc_info=True)
            error_message = Message(
                message_id=str(uuid.uuid4()),
                role=Role.agent,
                parts=[TextPart(text=f"Error: {str(e)}")],
                context_id=session_id,
                task_id=task_id,
            )
            logger.debug(f"Constructed error message: {error_message}")
            await updater.failed(error_message)
        finally:
            self.processed_event_ids.clear()

    async def cancel(self, context: RequestContext, event_queue: EventQueue):
        raise ValueError("Cancellation not implemented for master agent.")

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
