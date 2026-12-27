"""Session-scoped SO-101 bridge. No credentials or job traffic go through Morpheus hosting."""
import asyncio
import json
import os
import re
import secrets
import sys
import webbrowser

from aiohttp import web
import torch

from . import server

PRODUCTION = "https://morpheus-swart.vercel.app"
RAILWAY = "https://morpheus-production-0cbad816.up.railway.app"


def bridge(origin, token, port):
    if origin not in (PRODUCTION, RAILWAY) and not re.fullmatch(r"http://(localhost|127\.0\.0\.1):\d+", origin):
        raise ValueError("Unknown website origin")
    owned = set()
    prefix = server.PREFIX

    @web.middleware
    async def paired(request, handler):
        if request.host != f"127.0.0.1:{port}" or request.headers.get("Origin") != origin:
            raise web.HTTPForbidden()
        path = request.path
        method = request.headers.get("Access-Control-Request-Method") if request.method=="OPTIONS" else request.method
        match = re.fullmatch(prefix+r"/([0-9a-f]{24})(/policy)?", path)
        creating = path==prefix and method=="POST"
        if not (creating or (path==prefix+"/compute" and method=="GET") or
                (match and match[1] in owned and (method=="GET" or (not match[2] and method=="POST")))):
            raise web.HTTPForbidden()
        cors = {"Access-Control-Allow-Origin": origin, "Vary":"Origin",
                "Access-Control-Allow-Methods":"GET, POST, OPTIONS",
                "Access-Control-Allow-Headers":"Authorization, Content-Type, X-Morpheus-Run",
                "Access-Control-Allow-Private-Network":"true","Cache-Control":"no-store"}
        if request.method=="OPTIONS":
            return web.Response(status=204, headers=cors)
        if not secrets.compare_digest(request.headers.get("Authorization","").encode(), ("Bearer "+token).encode()):
            raise web.HTTPForbidden()
        # Only the authenticated request reaches the existing local-only handler.
        local = request.clone(headers={k:v for k,v in request.headers.items()
                                       if k.lower() not in {"origin","authorization"}})
        try:
            if creating:
                data = await local.json()
                if not isinstance(data,dict) or data.get("robot")!="so101" or data.get("room","lab")!="lab":
                    raise web.HTTPForbidden()
            response = await handler(local)
            if creating and response.status==202:
                owned.add(json.loads(response.body)["id"])
        except web.HTTPException as exc:
            response = web.json_response({"error":exc.reason},status=exc.status)
        except ValueError:
            response = web.json_response({"error":"Invalid request."},status=400)
        response.headers.update(cors)
        return response

    app = server.app(arm_only=True)
    app.middlewares.insert(0, paired)
    return app


async def serve(origin, device):
    import socket
    torch.set_num_threads(1)
    token = secrets.token_hex(32)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
        runner = web.AppRunner(bridge(origin,token,port),access_log=None)
        await runner.setup()
        try:
            await web.SockSite(runner,sock).start()
            print("Opening Morpheus. Allow local network access if prompted. Keep this window open and press Ctrl+C to disconnect.",flush=True)
            url = f"{origin}/?view=train&robot=so101#pair={port}.{token}.{device}"
            if not webbrowser.open(url):
                print("Open this private pairing link on this computer only:",url, flush=True)
            await asyncio.Event().wait()
        finally:
            await runner.cleanup()


if __name__=="__main__":
    os.environ.pop("MORPHEUS_WORKERS",None)
    try:
        asyncio.run(serve(sys.argv[1],sys.argv[2]))
    except KeyboardInterrupt:
        pass
