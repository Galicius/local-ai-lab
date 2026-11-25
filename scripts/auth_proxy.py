#!/usr/bin/env python3
"""Password gate in front of a localhost web app, for exposing it through a tunnel.

Usage: auth_proxy.py <listen-port> <upstream-url> <password-file>
Binds to 127.0.0.1 only. Streams HTTP and WebSocket traffic after a cookie login.
"""
import asyncio, hashlib, hmac, html, sys, time
from pathlib import Path

import aiohttp
from aiohttp import web

PORT, UPSTREAM, PWFILE = int(sys.argv[1]), sys.argv[2].rstrip("/"), sys.argv[3]
PASSWORD = Path(PWFILE).read_text().strip()
if len(PASSWORD) < 16:
    raise SystemExit("refusing to start: password shorter than 16 characters")
COOKIE = "localai_session"
TOKEN = hmac.new(PASSWORD.encode(), b"localai-session", hashlib.sha256).hexdigest()
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding", "upgrade", "content-length"}
FORM = """<!doctype html><meta name=viewport content="width=device-width,initial-scale=1"><title>Sign in</title>
<style>body{font:16px system-ui;display:grid;place-items:center;min-height:90vh;margin:0 16px}input,button{font:inherit;padding:.6em;width:100%%;box-sizing:border-box;margin-top:.5em}</style>
<form method=post action=/__login><b>Password</b>%s<input type=password name=password autofocus required autocomplete=current-password><input type=hidden name=next value="%s"><button>Sign in</button></form>"""
failures = []


def authed(req):
    return hmac.compare_digest(req.cookies.get(COOKIE, ""), TOKEN)


def safe_next(target):
    return target if target.startswith("/") and not target.startswith("//") else "/"


async def login(req):
    now = time.time()
    failures[:] = [t for t in failures if now - t < 60]
    if len(failures) >= 10:
        return web.Response(status=429, text="Too many attempts. Wait a minute.")
    data = await req.post()
    if hmac.compare_digest(str(data.get("password", "")).encode(), PASSWORD.encode()):
        resp = web.HTTPSeeOther(safe_next(str(data.get("next", "/"))))
        resp.set_cookie(COOKIE, TOKEN, httponly=True, secure=req.headers.get("X-Forwarded-Proto") == "https", samesite="Lax", max_age=30 * 86400)
        return resp
    failures.append(now)
    await asyncio.sleep(1)
    return web.Response(status=401, content_type="text/html", text=FORM % ("<p>Wrong password.</p>", html.escape(safe_next(str(data.get("next", "/"))), quote=True)))


def upstream_headers(req):
    out = {k: v for k, v in req.headers.items() if k.lower() not in HOP and k.lower() != "cookie"}
    kept = [f"{k}={v}" for k, v in req.cookies.items() if k != COOKIE]
    if kept:
        out["Cookie"] = "; ".join(kept)
    return out


async def relay_ws(req, session):
    theirs = web.WebSocketResponse(heartbeat=30, max_msg_size=0)
    await theirs.prepare(req)
    skip = ("sec-websocket", "upgrade", "connection", "cookie", "origin")
    headers = {k: v for k, v in req.headers.items() if not k.lower().startswith(skip)}
    async with session.ws_connect(UPSTREAM + req.path_qs, headers=headers, origin=req.headers.get("Origin"), max_msg_size=0) as ours:
        async def pump(src, dst):
            async for m in src:
                if m.type == aiohttp.WSMsgType.TEXT:
                    await dst.send_str(m.data)
                elif m.type == aiohttp.WSMsgType.BINARY:
                    await dst.send_bytes(m.data)
                else:
                    break
            await dst.close()

        tasks = [asyncio.create_task(pump(theirs, ours)), asyncio.create_task(pump(ours, theirs))]
        _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
    return theirs


async def handle(req):
    if req.path == "/__login" and req.method == "POST":
        return await login(req)
    if not authed(req):
        if req.method == "GET" and "text/html" in req.headers.get("Accept", ""):
            return web.Response(status=401, content_type="text/html", text=FORM % ("", html.escape(safe_next(req.path_qs), quote=True)))
        return web.Response(status=401, text="Unauthorized")
    session = req.app["session"]
    if req.headers.get("Upgrade", "").lower() == "websocket":
        return await relay_ws(req, session)
    body = req.content if req.can_read_body else None
    async with session.request(req.method, UPSTREAM + req.path_qs, headers=upstream_headers(req), data=body, allow_redirects=False) as up:
        resp = web.StreamResponse(status=up.status, reason=up.reason)
        for k, v in up.headers.items():
            if k.lower() not in HOP:
                resp.headers.add(k, v)
        await resp.prepare(req)
        async for chunk in up.content.iter_any():
            await resp.write(chunk)
        await resp.write_eof()
        return resp


async def session_ctx(app):
    app["session"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None), auto_decompress=False, connector=aiohttp.TCPConnector(limit=0))
    yield
    await app["session"].close()


app = web.Application(client_max_size=2**31)
app.cleanup_ctx.append(session_ctx)
app.router.add_route("*", "/{tail:.*}", handle)
web.run_app(app, host="127.0.0.1", port=PORT, print=None)
