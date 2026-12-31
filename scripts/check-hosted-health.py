"""Check the deployed Railway and Vercel health endpoints against a release SHA."""

import argparse
from http.client import HTTPException, HTTPSConnection
import json
import re
import sys


TARGETS = (
    ("Railway", "morpheus-production-0cbad816.up.railway.app"),
    ("Vercel", "morpheus-swart.vercel.app"),
)


def check(name, host, expected, connect):
    # Send one direct request. Redirects must fail rather than changing the target.
    connection = connect(host, timeout=10)
    try:
        connection.request("GET", "/api/health")
        response = connection.getresponse()
        if response.status != 200:
            return f"HTTP {response.status}"
        revision = response.getheader("X-Morpheus-Revision", "")
        if not re.fullmatch(r"[a-f0-9]{40}", revision):
            return "missing or invalid X-Morpheus-Revision"
        if revision != expected:
            return f"revision {revision}, expected {expected}"
        if name == "Vercel" and response.getheader("X-Morpheus-Backend") != "railway":
            return "expected X-Morpheus-Backend: railway"
        body = response.read(65537)
        if len(body) > 65536:
            return "oversized health response"
        try:
            payload = json.loads(body)
        except (ValueError, RecursionError):
            return "invalid health JSON"
        if not isinstance(payload, dict) or payload.get("status") != "ready":
            return "health status is not ready"
    finally:
        connection.close()


def main(argv=None, *, connect=HTTPSConnection):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha", required=True, help="Full 40-character Git commit SHA")
    expected = parser.parse_args(argv).expected_sha.lower()
    if not re.fullmatch(r"[0-9a-f]{40}", expected):
        parser.error("--expected-sha must be a full 40-character hexadecimal Git commit SHA")
    failed = False
    for name, host in TARGETS:
        try:
            error = check(name, host, expected, connect)
        except TimeoutError:
            error = "timed out"
        except (OSError, HTTPException) as exc:
            error = f"request failed ({type(exc).__name__})"
        if error:
            failed = True
            print(f"{name}: {error}", file=sys.stderr)
        else:
            print(f"{name}: ready at {expected}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
