from starlette.responses import JSONResponse, Response
from starlette.requests import Request
from starlette.routing import Route
from master_agent.webhook.handlers import (
    handle_event,
    handle_whatsapp,
    handle_voice,
    process_speech,
    call_status,
)


async def webhook_event(request: Request):
    data = await request.json()
    result = "ok"
    result = await handle_event(data)
    return JSONResponse(result)


async def webhook_health(request: Request):
    return JSONResponse({"status": "ok"})


async def whatsapp_webhook(request: Request):
    result = await handle_whatsapp(request)
    return Response(content=result, media_type="application/xml")


async def voice_webhook(request: Request):
    result = await handle_voice(request)
    return Response(content=result, media_type="application/xml")


async def process_speech_webhook(request: Request):
    result = await process_speech(request)
    return Response(content=result, media_type="application/xml")


async def call_status_webhook(request: Request):
    result = await call_status(request)
    return JSONResponse(result)


routes = [
    Route("/api/v1/webhook/health", webhook_health, methods=["GET"]),
    Route("/api/v1/webhook/event", webhook_event, methods=["POST"]),
    Route("/api/v1/webhook/whatsapp", whatsapp_webhook, methods=["POST"]),
    Route("/api/v1/webhook/voice", voice_webhook, methods=["POST", "GET"]),
    Route(
        "/api/v1/webhook/process-speech/{call_sid}",
        process_speech_webhook,
        methods=["POST", "GET"],
    ),
    Route("/api/v1/webhook/call-status", call_status_webhook, methods=["POST"]),
]
