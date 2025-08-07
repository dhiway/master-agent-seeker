from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
import os

EXCLUDED_PATHS = {
    "/.well-known/agent-card.json",
    "/.well-known/agent.json",
}


class APIKeyAuthMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, api_key: str):
        super().__init__(app)
        self.api_key = api_key

    async def dispatch(self, request: Request, call_next):
        print("function called")
        if request.url.path in EXCLUDED_PATHS:
            return await call_next(request)
        print("request", request)
        print(request.body)
        print(request.headers)
        request_api_key = request.headers.get("x-api-key")
        if not request_api_key or request_api_key != self.api_key:
            return JSONResponse(
                {"error": "Unauthorized: Invalid or missing API key."},
                status_code=401,
            )
        return await call_next(request)
