import logging
import uuid
import asyncio
import traceback
from starlette.requests import Request
from twilio.twiml.messaging_response import MessagingResponse
from twilio.twiml.voice_response import VoiceResponse, Gather
from master_agent.utils.twilio_handler import TwilioCallAPI
from master_agent.agent_executor import MasterAdkAgentExecutor
from a2a.types import Message, TextPart, Role
from a2a.server.events import EventQueue, EventConsumer, InMemoryQueueManager
from a2a.server.tasks import TaskManager, ResultAggregator, InMemoryTaskStore
from typing import Dict, Any, List
from datetime import datetime
from dataclasses import dataclass
from os import environ

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
logger.debug("Logger initialized for handlers.py with level DEBUG")


async def handle_event(data: dict):
    logger.info(f"Webhook received: {data}")
    # TODO:  webhook processing logic here
    return {"status": "processed", "received_data": data}


@dataclass
class CallSession:
    call_sid: str
    session_id: str
    phone_number: str
    status: str = "active"
    start_time: datetime = None
    conversation_history: List[Dict] = None
    language: str = "en-IN"

    def __post_init__(self):
        if self.start_time is None:
            self.start_time = datetime.now()
        if self.conversation_history is None:
            self.conversation_history = []


twilio_api = None
executor = None
active_calls: Dict[str, CallSession] = {}
queue_manager = InMemoryQueueManager()
task_store = InMemoryTaskStore()


def set_twilio_api(api: TwilioCallAPI):
    global twilio_api
    twilio_api = api
    logger.debug("Twilio API set for webhook handlers")


def set_executor(new_executor: MasterAdkAgentExecutor):
    global executor
    executor = new_executor
    logger.debug("Executor set for webhook handlers")


def _detect_language_from_text(text: str) -> str:
    if not text:
        return "en-IN"
    if any("\u0900" <= ch <= "\u097f" for ch in text):
        return "hi-IN"
    lower = text.lower()
    hindi_keywords = ["hindi", "हिंदी", "hindustani", "bharatiya"]
    return "hi-IN" if any(k in lower for k in hindi_keywords) else "en-IN"


def _voice_for_language(lang_code: str) -> str:
    return "Polly.Aditi" if lang_code == "hi-IN" else "Polly.Raveena"


def _norm(n: str) -> str:
    return (n or "").replace("whatsapp:", "").replace("+", "").strip()


async def send_to_master_agent(message_text: str, context_id: str, task_id: str) -> str:
    """Send a message to the Master Agent via the executor and handle task states."""
    if not executor:
        logger.error("Executor not set")
        return "Sorry, the system is not properly initialized."

    message = Message(
        role=Role.user,
        parts=[TextPart(text=message_text)],
        message_id=str(uuid.uuid4()),
        context_id=context_id,
        task_id=task_id,
    )

    request = type(
        "RequestContext",
        (),
        {
            "task_id": task_id,
            "context_id": context_id,
            "message": message,
            "current_task": None,
        },
    )()
    logger.debug(
        f"Created RequestContext: task_id={task_id}, context_id={context_id}, message_text={message_text}"
    )

    event_queue = await queue_manager.create_or_tap(task_id)
    if not event_queue:
        event_queue = EventQueue()
        logger.debug(f"Created new EventQueue for task_id={task_id}")

    try:
        task_manager = TaskManager(
            task_id=task_id,
            context_id=context_id,
            task_store=task_store,
            initial_message=message,
        )
        result_aggregator = ResultAggregator(task_manager)
        logger.debug(f"ResultAggregator methods: {dir(result_aggregator)}")

        producer_task = asyncio.create_task(executor.execute(request, event_queue))
        consumer = EventConsumer(event_queue)
        logger.debug(f"EventConsumer methods: {dir(consumer)}")

        response_text = None
        async for event in result_aggregator.consume_and_emit(consumer):
            logger.debug(f"Received event: kind={event.kind}, event={event}")

            # Handle artifact-update events
            if (
                event.kind == "artifact-update"
                and hasattr(event, "artifact")
                and event.artifact.parts
            ):
                parts = [
                    part.root.text
                    for part in event.artifact.parts
                    if hasattr(part.root, "text") and part.root.text
                ]
                if parts:
                    response_text = "\n".join(parts)
                    logger.debug(
                        f"Extracted response from artifact-update: {response_text}"
                    )
                    break

            # Handle status-update events
            if event.kind == "status-update" and hasattr(event, "status"):
                state = getattr(event.status, "state", None)
                logger.debug(f"Task status update: {state}")
                if event.status.message and event.status.message.parts:
                    parts = [
                        part.root.text
                        for part in event.status.message.parts
                        if hasattr(part.root, "text") and part.root.text
                    ]
                    if parts:
                        response_text = "\n".join(parts)
                        logger.debug(
                            f"Extracted response from status-update: {response_text}"
                        )
                        if state == "input-required" or event.final:
                            break

                if state == "completed":
                    if not response_text:
                        logger.debug("Task completed but no response text found")
                        response_text = "Task completed. How can I assist you further?"
                    break
                elif state == "input-required":
                    if not response_text:
                        logger.debug("Agent requested more input, no response text")
                        response_text = "Can you please clarify your request?"
                    break
                elif state == "failed":
                    logger.warning("Task failed")
                    response_text = (
                        "Sorry, something went wrong while processing your request."
                    )
                    break

            # Handle content events with function_response
            if hasattr(event, "content") and event.content.parts:
                for part in event.content.parts:
                    if (
                        hasattr(part, "function_response")
                        and part.function_response.response
                    ):
                        result = part.function_response.response.get("result", [])
                        if result and isinstance(result, list):
                            response_text = "\n".join(str(r) for r in result if r)
                            logger.debug(
                                f"Extracted response from function_response: {response_text}"
                            )
                            break
                if response_text:
                    break
        await producer_task

        if not response_text:
            logger.debug("No response extracted from events")
            response_text = "Hi, I am here to help you with your job search. How can I assist you today?"

        return response_text

    except Exception as e:
        logger.error(f"Error in executor: {e}\n{traceback.format_exc()}")
        return "Sorry, an error occurred."
    finally:
        try:
            logger.debug(f"Closing queue for task_id={task_id}")
            await asyncio.wait_for(queue_manager.close(task_id), timeout=10)
            logger.debug("Queue closed successfully")
        except asyncio.TimeoutError:
            logger.warning(f"Timeout closing queue for task_id={task_id}")
        except Exception as e:
            logger.error(f"Error closing queue: {e}\n{traceback.format_exc()}")


async def handle_whatsapp(request: Request) -> str:
    if not twilio_api:
        logger.error("Twilio API not initialized")
        return (
            MessagingResponse().message("System error: Twilio not initialized").to_xml()
        )

    twilio_response = MessagingResponse()
    form_data = await request.form()
    text_message = form_data.get("Body", "").strip()
    sender_number = form_data.get("From", "Unknown")
    media_url = form_data.get("MediaUrl0")
    media_type = form_data.get("MediaContentType0")

    logger.info(
        f"Received WhatsApp message from {sender_number}: {text_message[:50]}..."
    )
    logger.debug(f"Form data: {dict(form_data)}")

    session_id = f"whatsapp_{_norm(sender_number)}"
    if session_id not in [s.session_id for s in active_calls.values()]:
        call_session = CallSession(
            call_sid=f"whatsapp_{session_id}",
            session_id=session_id,
            phone_number=sender_number,
        )
        active_calls[call_session.call_sid] = call_session
    else:
        call_session = next(
            s for s in active_calls.values() if s.session_id == session_id
        )

    for _, sess in active_calls.items():
        if _norm(sess.phone_number) == _norm(sender_number) and sess.language:
            call_session.language = sess.language
            break

    if media_url and media_type:
        twilio_response.message(
            "Media received. Please send a text message or reply 'call' for a voice conversation."
            if call_session.language == "en-IN"
            else "मीडिया प्राप्त हुआ। कृपया टेक्स्ट संदेश भेजें या वॉइस बातचीत के लिए 'call' लिखें।"
        )
        return twilio_response.to_xml()

    if text_message:
        if text_message.lower() in ["hindi", "hin", "hi", "हिंदी", "हिन्दी"]:
            call_session.language = "hi-IN"
            twilio_response.message(
                "ठीक है! मैं हिंदी में बात करूँगा। क्या मैं आपको कॉल करूँ? 'yes' लिखें।"
            )
            return twilio_response.to_xml()
        elif text_message.lower() in ["english", "eng", "en"]:
            call_session.language = "en-IN"
            twilio_response.message(
                "Okay! I'll speak in English. Shall I call you now? Reply 'yes'."
            )
            return twilio_response.to_xml()

        if text_message.lower() in ["call", "हाँ", "ha", "haan"]:
            try:
                # Use base_url instead of url_root
                webhook_url = (
                    f"{str(request.base_url).rstrip('/')}/api/v1/webhook/voice"
                )
                call_sid = twilio_api.make_call(sender_number, webhook_url)
                call_session.call_sid = call_sid
                call_session.status = "call_initiated"
                active_calls[call_sid] = CallSession(
                    call_sid=call_sid,
                    session_id=str(uuid.uuid4()),
                    phone_number=sender_number,
                    language=call_session.language,
                )
                twilio_response.message(
                    "Great! I'm calling you now."
                    if call_session.language == "en-IN"
                    else "बहुत अच्छा! मैं आपको अभी कॉल कर रहा हूँ।"
                )
                logger.info(f"Call initiated for {sender_number}: {call_sid}")
                return twilio_response.to_xml()
            except Exception as e:
                logger.error(f"Error initiating call: {e}\n{traceback.format_exc()}")
                twilio_response.message(
                    "Sorry, I couldn't initiate the call. Try again later."
                    if call_session.language == "en-IN"
                    else "क्षमा करें, मैं कॉल शुरू नहीं कर सका। बाद में पुनः प्रयास करें।"
                )
                return twilio_response.to_xml()

        response_text = await send_to_master_agent(
            text_message, call_session.session_id, call_session.call_sid
        )
        call_session.conversation_history.append(
            {
                "user_input": text_message,
                "agent_response": response_text,
                "timestamp": datetime.now().isoformat(),
            }
        )
        call_session.language = (
            _detect_language_from_text(text_message)
            if call_session.language == "en-IN"
            else call_session.language
        )
        twilio_response.message(response_text)
        logger.debug(f"Sending response: {response_text}")
        return twilio_response.to_xml()

    twilio_response.message(
        "Hello! How can I assist you today? Send a message or reply 'call' for a voice conversation."
        if call_session.language == "en-IN"
        else "नमस्ते! मैं आपकी आज कैसे मदद कर सकता हूँ? संदेश भेजें या वॉइस बातचीत के लिए 'call' लिखें।"
    )
    return twilio_response.to_xml()


async def handle_voice(request: Request) -> str:
    if not twilio_api:
        logger.error("Twilio API not initialized")
        response = VoiceResponse()
        response.say("System error: Twilio not initialized")
        response.hangup()
        return response.to_xml()

    form_data = await request.form()
    call_sid = form_data.get("CallSid") or request.query_params.get("CallSid")
    call_status = form_data.get("CallStatus") or request.query_params.get("CallStatus")
    caller_number = form_data.get("From") or request.query_params.get("From", "")

    logger.debug(
        f"Voice webhook received: CallSid={call_sid}, CallStatus={call_status}"
    )

    if not call_sid:
        logger.error("Missing CallSid in voice webhook")
        response = VoiceResponse()
        response.say("Error: Invalid call.")
        response.hangup()
        return response.to_xml()

    if call_sid not in active_calls:
        session_id = str(uuid.uuid4())
        call_session = CallSession(
            call_sid=call_sid, session_id=session_id, phone_number=caller_number
        )
        for _, sess in active_calls.items():
            if _norm(sess.phone_number) == _norm(caller_number) and sess.language:
                call_session.language = sess.language
                break
        active_calls[call_sid] = call_session
    else:
        call_session = active_calls[call_sid]

    response = VoiceResponse()
    voice_id = _voice_for_language(call_session.language)
    lang = call_session.language

    if call_status in ["initiated", "ringing", "in-progress"]:
        greet_en = "Hello! How can I assist you today?"
        greet_hi = "नमस्ते! मैं आपकी आज कैसे मदद कर सकता हूँ?"
        response.say(
            greet_hi if lang == "hi-IN" else greet_en, voice=voice_id, language=lang
        )
        gather = Gather(
            input="speech",
            action=f"/api/v1/webhook/process-speech/{call_sid}",
            method="POST",
            speech_timeout="auto",
            speech_model="phone_call",
            language=lang,
        )
        response.append(gather)
        didnt_hear_en = "I didn't hear anything. Please speak again."
        didnt_hear_hi = "मुझे कुछ सुनाई नहीं दिया। कृपया फिर से बोलें।"
        response.say(
            didnt_hear_hi if lang == "hi-IN" else didnt_hear_en,
            voice=voice_id,
            language=lang,
        )
        return response.to_xml()

    if call_status == "completed":
        call_session.status = "call_completed"
        twilio_api.send_whatsapp_message(
            call_session.phone_number,
            (
                "Thank you for calling! You can continue our conversation on WhatsApp."
                if call_session.language == "en-IN"
                else "कॉल करने के लिए धन्यवाद! आप व्हाट्सएप पर हमारी बातचीत जारी रख सकते हैं।"
            ),
        )
        return response.to_xml()

    return response.to_xml()


async def process_speech(request: Request) -> str:
    if not twilio_api:
        logger.error("Twilio API not initialized")
        response = VoiceResponse()
        response.say("System error: Twilio not initialized")
        response.hangup()
        return response.to_xml()

    call_sid = request.path_params.get("call_sid")
    if call_sid not in active_calls:
        logger.error(f"Call session not found: {call_sid}")
        response = VoiceResponse()
        response.say("Session expired. Please call again.")
        response.hangup()
        return response.to_xml()

    call_session = active_calls[call_sid]
    form_data = await request.form()
    speech_result = form_data.get("SpeechResult")
    voice_id = _voice_for_language(call_session.language)
    lang = call_session.language

    logger.debug(f"Processing speech: CallSid={call_sid}, SpeechResult={speech_result}")

    if not speech_result:
        response = VoiceResponse()
        miss_en = "I didn't catch that. Could you please repeat?"
        miss_hi = "मैं समझ नहीं पाया। क्या आप दोबारा बोलेंगे?"
        response.say(
            miss_hi if lang == "hi-IN" else miss_en, voice=voice_id, language=lang
        )
        gather = Gather(
            input="speech",
            action=f"/api/v1/webhook/process-speech/{call_sid}",
            method="POST",
            speech_timeout="auto",
            speech_model="phone_call",
            language=lang,
        )
        response.append(gather)
        return response.to_xml()

    response_text = await send_to_master_agent(
        speech_result, call_session.session_id, call_sid
    )
    call_session.conversation_history.append(
        {
            "user_input": speech_result,
            "agent_response": response_text,
            "timestamp": datetime.now().isoformat(),
        }
    )

    response = VoiceResponse()
    response.say(response_text, voice=voice_id, language=lang)
    gather = Gather(
        input="speech",
        action=f"/api/v1/webhook/process-speech/{call_sid}",
        method="POST",
        speech_timeout="auto",
        speech_model="phone_call",
        language=lang,
    )
    response.append(gather)
    return response.to_xml()


async def call_status(request: Request) -> Dict[str, str]:
    form_data = await request.form()
    call_sid = form_data.get("CallSid") or request.query_params.get("CallSid")
    call_status = form_data.get("CallStatus") or request.query_params.get("CallStatus")
    logger.info(f"Call status update: {call_sid} - {call_status}")

    if call_sid in active_calls:
        call_session = active_calls[call_sid]
        call_session.status = call_status
        if call_status == "completed" and twilio_api:
            twilio_api.send_whatsapp_message(
                call_session.phone_number,
                (
                    "Thank you for calling! You can continue our conversation on WhatsApp."
                    if call_session.language == "en-IN"
                    else "कॉल करने के लिए धन्यवाद! आप व्हाट्सएप पर हमारी बातचीत जारी रख सकते हैं।"
                ),
            )

    return {"status": "received"}
