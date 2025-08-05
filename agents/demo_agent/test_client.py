# general_agent/test_client.py

import asyncio
import os
import traceback
from typing import Any, Dict
from uuid import uuid4

import httpx
from a2a.client import A2AClient
from a2a.types import (
    GetTaskRequest,
    GetTaskResponse,
    GetTaskSuccessResponse,
    MessageSendParams,
    SendMessageRequest,
    SendMessageResponse,
    SendMessageSuccessResponse,
    TaskQueryParams,
)
from dotenv import load_dotenv
import logging

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

AGENT_URL = os.getenv("GENERAL_ASSISTANT_A2A_URL", "http://localhost:8002")


def create_send_message_payload(
    text: str, task_id: str | None = None, context_id: str | None = None
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "message": {
            "role": "user",
            "parts": [{"text": text}],
            "messageId": uuid4().hex,
        },
    }
    if task_id:
        payload["message"]["taskId"] = task_id
    if context_id:
        payload["message"]["contextId"] = context_id
    return payload


def print_json_response(response: Any, description: str) -> None:
    logging.info(f"--- {description} ---")
    try:
        if hasattr(response, "model_dump_json"):
            logging.info(response.model_dump_json(exclude_none=True))
        elif hasattr(response, "root") and hasattr(response.root, "model_dump_json"):
            logging.info(response.root.model_dump_json(exclude_none=True))
        elif hasattr(response, "dict"):
            logging.info(response.dict(exclude_none=True))
        else:
            logging.info(str(response))
        print()
    except Exception as e:
        logging.error(f"Error printing response: {e}")
        logging.error(str(response))
        print()


async def _execute_and_poll_task(client: A2AClient, query: str, test_name: str) -> None:
    logging.info(f"\n--- Starting Test: {test_name} ---")
    logging.info(f"Query: {query}")

    send_payload = create_send_message_payload(text=query)
    request = SendMessageRequest(
        id=str(uuid4()), params=MessageSendParams(**send_payload)
    )

    logging.info("\n--- Sending Task ---")
    send_response: SendMessageResponse = await client.send_message(request)
    print_json_response(send_response, f"Send Task Response ({test_name})")

    if (
        not isinstance(send_response, SendMessageSuccessResponse)
        or not getattr(send_response, "result", None)
        or not isinstance(send_response.result, (dict,))
        or "id" not in send_response.result
    ):
        logging.warning(
            "Received non-success or invalid result from send_message. Aborting."
        )
        return

    agent_reply_data = send_response.result

    # FIXED: Correct task_id extraction using .id instead of .taskId
    extracted_task_id: str | None = getattr(agent_reply_data, "id", None)
    if not extracted_task_id:
        logging.info("Could not extract taskId from the agent's reply. Aborting.")
        print_json_response(
            agent_reply_data, "Agent's reply (send_response.result) for debugging"
        )
        return

    task_id: str = extracted_task_id
    logging.info(f"Task ID (from agent reply): {task_id}")
    logging.info("\n--- Querying Task Status ---")

    max_retries = 10
    retry_delay = 2  # seconds
    task_status = "unknown"

    for attempt in range(max_retries):
        get_request = GetTaskRequest(
            id=str(uuid4()), params=TaskQueryParams(id=task_id)
        )
        get_response: GetTaskResponse = await client.get_task(get_request)
        print_json_response(get_response, f"Get Task Response (Attempt {attempt + 1})")

        if isinstance(get_response, GetTaskSuccessResponse) and get_response.result:
            actual_task_result = get_response.result
            if actual_task_result.status:
                task_status = actual_task_result.status.state
                logging.info(f"Task State: {task_status}")
                if task_status in ["completed", "failed"]:
                    if task_status == "completed" and actual_task_result.artifacts:
                        logging.info("\n--- Final Artifacts ---")
                        for i, artifact_item in enumerate(actual_task_result.artifacts):
                            if isinstance(artifact_item, dict):
                                parts_list = artifact_item.get("parts")
                                if isinstance(parts_list, list):
                                    for j, part_data in enumerate(parts_list):
                                        if isinstance(part_data, dict):
                                            logging.info(f"  Artifact {i}, Part {j}:")
                                            for key, value in part_data.items():
                                                logging.info(f"    {key}: {value}")
                                        else:
                                            logging.info(
                                                f"  Artifact {i}, Part {j} (unexpected item type): {part_data}"
                                            )
                                else:
                                    logging.info(
                                        f"  Artifact {i} (no 'parts' list or not a list): {artifact_item}"
                                    )
                            else:
                                logging.info(
                                    f"  Artifact {i} (unexpected type, not a dict): {artifact_item}"
                                )
                        logging.info("✅ Test complete.")
                    elif task_status == "failed" and actual_task_result.status.message:
                        logging.info(
                            f"❌ Task Failed: {actual_task_result.status.message}"
                        )
                    break
            else:
                logging.info("GetTaskResponse result did not contain status.")
        else:
            logging.info(
                "GetTaskResponse was not successful or did not contain expected result structure."
            )

        if attempt < max_retries - 1 and task_status not in ["completed", "failed"]:
            logging.info(f"Task not final, retrying in {retry_delay}s...")
            await asyncio.sleep(retry_delay)
        elif task_status in ["completed", "failed"]:
            break
        else:
            logging.info("Max retries reached, task did not complete.")
            break


async def run_general_assistant_job_search_test(client: A2AClient) -> None:
    await _execute_and_poll_task(
        client,
        "I’m looking for a delivery or factory job. Can you help?",
        "General Assistant Job Search Test",
    )


async def run_general_assistant_skill_suggestion_test(client: A2AClient) -> None:
    await _execute_and_poll_task(
        client,
        "What kind of skills can I learn to get better blue-collar job opportunities?",
        "General Assistant Skill Suggestion Test",
    )


async def main() -> None:
    logging.info(f"Connecting to General Agent at {AGENT_URL}...")
    try:
        async with httpx.AsyncClient(timeout=60.0) as httpx_client:
            client = A2AClient(httpx_client=httpx_client, url=AGENT_URL)

            logging.info("Connection successful.")

            await run_general_assistant_job_search_test(client)
            await run_general_assistant_skill_suggestion_test(client)

    except httpx.ConnectError as e:
        logging.error(
            f"\n❌ Connection error: Could not connect to agent at {AGENT_URL}. Ensure the server is running."
        )
        logging.error(f"Details: {e}")
        traceback.print_exc()
    except Exception as e:
        logging.error(f"\n❌ An unexpected error occurred: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
