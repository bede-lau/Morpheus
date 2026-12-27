"""Session-scoped SO-101 bridge. No credentials or job traffic go through Morpheus hosting."""
import asyncio
import json
import os
import re
import secrets
import sys
import webbrowser

from aiohttp import ClientSession, ClientTimeout, web
import torch

from . import server

PRODUCTION = "https://morpheus-swart.vercel.app"
RAILWAY = "https://morpheus-production-0cbad816.up.railway.app"


def bridge(origin, token, port, *, local_viewer=False):
    if origin not in (PRODUCTION, RAILWAY) and not re.fullmatch(r"http://(localhost|127\.0\.0\.1):\d+", origin):
        raise ValueError("Unknown website origin")
    if local_viewer and origin not in (PRODUCTION, RAILWAY):
        raise ValueError("The local viewer requires a production build")
    static_origin = origin
    if local_viewer:
        origin = f"http://127.0.0.1:{port}"
    owned = set()
    prefix = server.PREFIX

    @web.middleware
    async def paired(request, handler):
        if request.host != f"127.0.0.1:{port}":
            raise web.HTTPForbidden()
        # The optional local viewer serves only public build assets. Never relay API
        # requests, headers, credentials, query strings or redirects to the website.
        if local_viewer and request.method == "GET" and public_asset(request.path):
            return await static_file(static_origin, request.path)
        # Browsers omit Origin on same-origin GET. The bearer is still mandatory.
        same_read = local_viewer and request.method == "GET" and "Origin" not in request.headers
        if not same_read and request.headers.get("Origin") != origin:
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


def public_asset(path):
    return path in {"/", "/favicon.svg", "/site.webmanifest"} or bool(re.fullmatch(
        r"/assets/[A-Za-z0-9_.-]+\.(js|css|wasm|glb|json|woff2?|webp|png|svg|jpg)", path))


async def static_file(origin, path):
    async with ClientSession(timeout=ClientTimeout(total=45)) as client:
        async with client.get(origin + path, allow_redirects=False) as response:
            if response.status != 200:
                raise web.HTTPBadGateway()
            return web.Response(body=await response.read(), headers={
                "Content-Type": response.headers["Content-Type"],
                "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
                "Cache-Control": "no-store" if path == "/" else "private, max-age=3600",
            })


async def serve(origin, device, *, local_viewer=False):
    import socket
    torch.set_num_threads(1)
    token = secrets.token_hex(32)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
        runner = web.AppRunner(bridge(origin,token,port,local_viewer=local_viewer),access_log=None)
        await runner.setup()
        try:
            await web.SockSite(runner,sock).start()
            print("Opening Morpheus. Allow local network access if prompted. Keep this window open and press Ctrl+C to disconnect.",flush=True)
            if local_viewer:
                origin = f"http://127.0.0.1:{port}"
            url = f"{origin}/?view=train&robot=so101#pair={port}.{token}.{device}"
            if not webbrowser.open(url):
                print("Open this private pairing link on this computer only:",url, flush=True)
            await asyncio.Event().wait()
        finally:
            await runner.cleanup()


if __name__=="__main__":
    os.environ.pop("MORPHEUS_WORKERS",None)
    try:
        asyncio.run(serve(sys.argv[1],sys.argv[2],local_viewer="--local-viewer" in sys.argv[3:]))
    except KeyboardInterrupt:
        pass
