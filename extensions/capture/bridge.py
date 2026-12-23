"""MCP over stdio. Transfer IDs and structured measurements, never large scan bytes."""

from typing import Literal

import httpx
from mcp.server.fastmcp import FastMCP

from .store import PORT

mcp = FastMCP("Morpheus Capture")
BASE = f"http://127.0.0.1:{PORT}"


async def api(path="", data=None):
    async with httpx.AsyncClient(base_url=BASE, timeout=300, trust_env=False) as client:
        r = await client.request("GET" if data is None else "POST", "/api" + path, json=data)
        if r.is_error:
            raise ValueError(r.json().get("error", "Request failed"))
        return r.json()


@mcp.tool()
async def list_captures() -> dict:
    """List processed captures, inbox file names, active work and import errors."""
    return await api()


@mcp.tool()
async def import_scan(
    name: str, up: Literal["y-down", "y-up", "z-up"] = "y-down", desk: bool = False
) -> dict:
    """Import an existing inbox filename, optionally changing its source up axis."""
    return await api("/import", {"name": name, "up": up, "desk": desk})


@mcp.tool()
async def inspect_scan(id: str, offset: int = 0) -> dict:
    """Inspect 25 collision proposals at a time. Unconfirmed values are in source units."""
    from .store import directory

    directory(id)
    result = await api("/" + id + "/state")
    scene = result["scene"]
    scene["total"] = len(scene["objects"])
    scene["objects"] = scene["objects"][max(0, offset) : max(0, offset) + 25]
    return {
        "scene": scene,
        "trials": (result["run"] or {}).get("trials"),
        "viewer": BASE + "/?id=" + id,
    }


@mcp.tool()
async def confirm_measurements(
    id: str, revision: str, width: float, edits: dict, reviewed: bool
) -> dict:
    """Use only after human review. Width is measured room X span in m. Supply ALL overrides by object ID, with full size [x,y,z], position, label or enabled."""
    if not reviewed:
        raise ValueError("Explicit geometry review required.")
    return await api("/review", {"id": id, "revision": revision, "width": width, "edits": edits})


@mcp.tool()
async def train_go2(id: str, revision: str, target: str | None = None) -> dict:
    """Fit and verify a simulated approach to an optional reviewed obstacle ID. No hardware."""
    return await api("/train", {"id": id, "revision": revision, "target": target})


@mcp.tool()
async def train_so101(
    id: str, revision: str, target: str, instruction: str, mass: float, bowl: str | None = None
) -> dict:
    """Start desk pick and place. Use reviewed object IDs and mass in grams. Omit bowl for a simulated one."""
    return await api(
        "/arm",
        {
            "id": id,
            "revision": revision,
            "target": target,
            "bowl": bowl,
            "instruction": instruction,
            "mass": mass,
        },
    )


@mcp.tool()
async def so101_progress(id: str) -> dict:
    """Read live progress, current practice result and final test outcomes."""
    from .store import directory

    directory(id)
    state = await api("/" + id + "/arm")
    if not state:
        return {"status": "idle"}
    state.pop("before", None)
    state.get("episode", {}).pop("frames", None)
    return state


@mcp.tool()
async def stop_so101(id: str, job: str) -> dict:
    """Stop the specified SO-101 training job."""
    return await api("/stop-arm", {"id": id, "job": job})


if __name__ == "__main__":
    mcp.run(transport="stdio")
