from starlette.responses import JSONResponse
from starlette.requests import Request
from starlette.routing import Route
from master_agent.webhook.handlers import handle_event


async def webhook_event(request: Request):
    data = await request.json()
    result = await handle_event(data)
    return JSONResponse(result)


async def webhook_health(request: Request):
    return JSONResponse({"status": "ok"})


routes = [
    Route("/api/v1/webhook/event", webhook_event, methods=["POST"]),
    Route("/api/v1/webhook/health", webhook_health, methods=["GET"]),
]
