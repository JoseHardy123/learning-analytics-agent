"""Single-user server. Deny remote hosts without an explicit password."""
import base64
import hmac
import os
from urllib.parse import urlsplit

from starlette.datastructures import Headers, QueryParams
from starlette.responses import JSONResponse

LOCAL = {"127.0.0.1", "localhost", "::1"}
MAX_UPLOAD_BYTES = 500 * 1024 * 1024


class Access:
    def __init__(self, app, student):
        self.app = app
        self.student = student
        self.password = os.getenv("LEARNING_AGENT_PASSWORD")

    async def __call__(self, scope, receive, send):
        if scope["type"] not in {"http", "websocket"}:
            return await self.app(scope, receive, send)
        ws = scope["type"] == "websocket"
        headers = Headers(scope=scope)
        host = headers.get("host", "").lower()
        origin = headers.get("origin")
        params = QueryParams(scope.get("query_string", b""))

        async def reject(code, detail):
            if ws:
                return await send({"type": "websocket.close", "code": 1008})
            extra = {"WWW-Authenticate": 'Basic realm="Learning Agent", charset="UTF-8"'} if code == 401 else {}
            return await JSONResponse({"detail": detail}, code, headers=extra)(scope, receive, send)

        if headers.get("sec-fetch-site") == "cross-site" and (ws or scope.get("method") == "POST"):
            return await reject(403, "不接受跨站请求")
        if origin and origin not in {"http://" + host, "https://" + host}:
            return await reject(403, "不接受跨站请求")
        if self.password:
            token = base64.b64encode(("agent:" + self.password).encode()).decode()
            if not hmac.compare_digest(headers.get("authorization", "").encode(), ("Basic " + token).encode()):
                return await reject(401, "需要登录")
        else:
            peer = (scope.get("client") or ("",))[0]
            if peer not in LOCAL or urlsplit("//" + host).hostname not in LOCAL:
                return await reject(403, "默认只允许本机访问")
        if any(s != self.student for s in params.getlist("student")):
            return await reject(403, "该实例只允许配置的学习者")
        if scope.get("method") in {"POST", "PUT", "PATCH"}:
            length = headers.get("content-length", "")
            if not length.isdecimal() or "transfer-encoding" in headers:
                return await reject(411, "需要 Content-Length")
            limit = MAX_UPLOAD_BYTES + 65536 if scope["path"] == "/api/jobs" else 65536
            if int(length) > limit:
                return await reject(413, "请求体过大")
        return await self.app(scope, receive, send)
