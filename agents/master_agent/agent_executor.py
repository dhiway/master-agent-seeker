import logging
import uuid
import os
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import AgentCard, TaskState, TextPart, Message
from a2a.utils.errors import ServerError
from google.adk.agents import Agent
from google.adk.runners import Runner
from google.genai import types as adk_types

DEFAULT_USER_ID = os.getenv(
    "MASTER_AGENT_USER_ID", f"a2a_master_agent_{uuid.uuid4().hex}"
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)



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


class MasterAdkAgentExecutor(AgentExecutor):
    def __init__(self, agent: Agent, agent_card: AgentCard, runner: Runner):
        self.agent = agent
        self._card = agent_card
        self.runner = runner
        self.session_service = runner.session_service

    async def execute(self, context: RequestContext, event_queue: EventQueue):
        # Use existing context_id and task_id if provided in the request
        session_id = context.context_id or str(uuid.uuid4())
        task_id = context.task_id or str(uuid.uuid4())
        updater = TaskUpdater(event_queue, task_id, session_id)

        # Retrieve or create session with state
        session = await self._ensure_adk_session(session_id)
        state = session.state or {}

        # Check for active task in session state
        if (
            state.get("session_active")
            and state.get("task_id")
            and state.get("context_id")
        ):
            task_id = state["task_id"]
            session_id = state["context_id"]
            logger.info(
                f"Reusing active task: task_id={task_id}, context_id={session_id}"
            )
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

        try:
            async for event in self.runner.run_async(
                user_id=DEFAULT_USER_ID,
                session_id=session_id,
                new_message=user_content,
            ):
                # Update session state with task_id, context_id, and agent from tool calls
                if event.content and hasattr(event.content, "state"):
                    state.update(event.content.state)
                    await self.session_service.update_session(
                        app_name=self.runner.app_name,
                        user_id=DEFAULT_USER_ID,
                        session_id=session_id,
                        state=state,
                    )
                    logger.debug(f"Updated session state: {state}")

                if event.is_final_response():
                    final_parts = extract_parts(event)
                    await updater.add_artifact(final_parts)
                    # Only mark as completed if not waiting for input
                    if state.get("session_active", False):
                        await updater.update_status(TaskState.input_required)
                    else:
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
            error_msg = f"{e.__class__.__name__}: {e}"
            logger.exception("Error running master agent: %s", error_msg)
            await updater.failed(
                Message(
                    messageId=str(uuid.uuid4()),
                    role="agent",
                    parts=[TextPart(text=f"Master agent failed: {error_msg}")],
                )
            )

    async def cancel(self, context: RequestContext, event_queue: EventQueue):
        logger.warning("Cancellation requested but not supported for Master Agent.")
        raise ServerError("Cancellation is not supported for Master Agent.")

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
