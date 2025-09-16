import logging
import uuid

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import AgentCard, TaskState, TextPart, Message
from a2a.utils.errors import ServerError
from google.adk.agents import Agent
from google.adk.runners import Runner
from google.genai import types as adk_types
import json
from demo_agent.agent import DemoAgent
import re
import os

DEFAULT_USER_ID = "a2a_user_general"
log_level = os.getenv("LOG_LEVEL", "INFO").upper()

numeric_level = getattr(logging, log_level, logging.INFO)

logger = logging.getLogger(__name__)
logger.setLevel(numeric_level)

ch = logging.StreamHandler()
ch.setLevel(numeric_level)
formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
ch.setFormatter(formatter)

logger.addHandler(ch)


class DemoADKAgentExecutor:
    def __init__(self, agent: DemoAgent, agent_card: AgentCard, runner: Runner):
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

        user_query = user_input_parts[0].text
        logger.info(f"Processing user query: {user_query}")

        if hasattr(self.agent, "query_handler") and callable(self.agent.query_handler):
            logger.info("Using agent's custom query_handler")
            try:
                prompt = self.agent.query_handler(user_query, self.runner)
                logger.info(f"Passing prompt to runner: {prompt}")
                user_content = adk_types.UserContent(
                    parts=[adk_types.Part(text=prompt)]
                )
                session = await self._ensure_adk_session(session_id)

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
                        print("final_parts before processing:", final_parts)
                        logger.debug("final_parts before processing:", final_parts)
                        response_texts = [part.text for part in final_parts]
                        is_profile_creation = (
                            "create profile" in user_query.lower()
                            or "create profile" in prompt.lower()
                        )

                        # Check for JSON response with status
                        task_status = TaskState.completed
                        response_content = None
                        for text in response_texts:
                            # Strip Markdown code blocks
                            cleaned_text = re.sub(
                                r"^```json\s*|\s*```$", "", text, flags=re.MULTILINE
                            ).strip()
                            try:
                                json_obj = json.loads(cleaned_text)
                                if isinstance(json_obj, dict) and "status" in json_obj:
                                    status = json_obj.get("status")
                                    response_content = json_obj.get("response")
                                    if (
                                        status == "working"
                                        or status == "input-required"
                                    ):
                                        task_status = TaskState.input_required
                                    elif status == "completed":
                                        task_status = TaskState.completed
                                    # Only send the response text, not the full JSON
                                    final_parts = [
                                        TextPart(
                                            text=(
                                                response_content
                                                if isinstance(response_content, str)
                                                else json.dumps(response_content)
                                            )
                                        )
                                    ]
                                    break
                            except json.JSONDecodeError:
                                continue

                        # Fallback if no valid JSON status
                        if response_content is None:
                            for text in response_texts:
                                cleaned_text = re.sub(
                                    r"^```json\s*|\s*```$", "", text, flags=re.MULTILINE
                                ).strip()
                                try:
                                    json_obj = json.loads(cleaned_text)
                                    if (
                                        isinstance(json_obj, dict)
                                        and "profile" in json_obj
                                    ):
                                        task_status = TaskState.completed
                                        final_parts = [TextPart(text=cleaned_text)]
                                        break
                                except json.JSONDecodeError:
                                    if is_profile_creation and "?" in cleaned_text:
                                        task_status = TaskState.input_required
                                        final_parts = [TextPart(text=cleaned_text)]
                                        break
                                    else:
                                        task_status = TaskState.completed
                                        final_parts = [TextPart(text=cleaned_text)]
                                        break
                        await updater.add_artifact(final_parts)
                        # Always set status to input-required if that's the task_status
                        await updater.update_status(
                            (
                                TaskState.input_required
                                if task_status == TaskState.input_required
                                else task_status
                            ),
                            final=(
                                task_status
                                in (TaskState.completed, TaskState.input_required)
                            ),
                        )
                        if task_status in (
                            TaskState.completed,
                            TaskState.input_required,
                        ):
                            break
                    else:
                        intermediate_parts = [
                            TextPart(text=part.text)
                            for part in event.content.parts
                            if part.text
                        ]
                        await updater.update_status(
                            TaskState.input_required,
                            message=updater.new_agent_message(intermediate_parts),
                        )
            except Exception as e:
                logger.exception(f"Error in query_handler or AI processing: {e}")
                error_message = Message(parts=[TextPart(text=str(e))])
                await updater.failed(error_message)
        else:
            logger.info("Falling back to ADK runner")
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
                        response_texts = [part.text for part in final_parts]
                        is_profile_creation = "create profile" in user_query.lower()

                        task_status = TaskState.completed
                        response_content = None
                        for text in response_texts:
                            cleaned_text = re.sub(
                                r"^```json\s*|\s*```$", "", text, flags=re.MULTILINE
                            ).strip()
                            try:
                                json_obj = json.loads(cleaned_text)
                                if isinstance(json_obj, dict) and "status" in json_obj:
                                    status = json_obj.get("status")
                                    response_content = json_obj.get("response")
                                    if (
                                        status == "working"
                                        or status == "input-required"
                                    ):
                                        task_status = TaskState.input_required
                                    elif status == "completed":
                                        task_status = TaskState.completed
                                    # Only send the response text, not the full JSON
                                    final_parts = [
                                        TextPart(
                                            text=(
                                                response_content
                                                if isinstance(response_content, str)
                                                else json.dumps(response_content)
                                            )
                                        )
                                    ]
                                    break
                            except json.JSONDecodeError:
                                continue

                        if response_content is None:
                            for text in response_texts:
                                cleaned_text = re.sub(
                                    r"^```json\s*|\s*```$", "", text, flags=re.MULTILINE
                                ).strip()
                                try:
                                    json_obj = json.loads(cleaned_text)
                                    if (
                                        isinstance(json_obj, dict)
                                        and "profile" in json_obj
                                    ):
                                        task_status = TaskState.completed
                                        final_parts = [TextPart(text=cleaned_text)]
                                        break
                                except json.JSONDecodeError:
                                    if is_profile_creation and "?" in cleaned_text:
                                        task_status = TaskState.input_required
                                        final_parts = [TextPart(text=cleaned_text)]
                                        break
                                    else:
                                        task_status = TaskState.completed
                                        final_parts = [TextPart(text=cleaned_text)]
                                        break

                        await updater.add_artifact(final_parts)
                        await updater.update_status(
                            (
                                TaskState.input_required
                                if task_status == TaskState.input_required
                                else task_status
                            ),
                            final=(
                                task_status
                                in (TaskState.completed, TaskState.input_required)
                            ),
                        )
                        if task_status in (
                            TaskState.completed,
                            TaskState.input_required,
                        ):
                            break
                    else:
                        intermediate_parts = [
                            TextPart(text=part.text)
                            for part in event.content.parts
                            if part.text
                        ]
                        await updater.update_status(
                            TaskState.input_required,
                            message=updater.new_agent_message(intermediate_parts),
                        )
            except Exception as e:
                logger.exception(f"Error running ADK runner: {e}")
                error_message = Message(parts=[TextPart(text=str(e))])
                await updater.failed(error_message)

    async def cancel(self, context: RequestContext, event_queue: EventQueue):
        raise ValueError("Cancellation not implemented for general_assistant.")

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
