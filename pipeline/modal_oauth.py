"""Short, visitor-bound OAuth sessions for the single-replica Railway trainer."""
import base64
import hashlib
import json
import os
import re
import secrets
import threading
import time
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

API = "https://modal.com/api/oauth/"
REDIRECT = "https://morpheus-swart.vercel.app/?view=train&robot=so101&compute=modal-cloud"
GPUS = ("L4", "L40S", "A10", "A100-40GB", "A100-80GB", "H100", "RTX-PRO-6000")


def digest(value):
    return base64.urlsafe_b64encode(hashlib.sha256(value.encode()).digest()).rstrip(b"=").decode()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def exchange(client, key, endpoint, **params):
    import jwt
    from cryptography.hazmat.primitives.serialization import load_pem_private_key
    private = load_pem_private_key(key.encode(), password=None)
    if private.key_size < 3072:
        raise ValueError("Invalid signing key")
    jwk = jwt.algorithms.RSAAlgorithm.to_jwk(private.public_key(), as_dict=True)
    kid = digest(json.dumps({k: jwk[k] for k in ("e", "kty", "n")}, separators=(",", ":")))
    now = int(time.time())
    assertion = jwt.encode(dict(iss=client, sub=client, aud=API+"token", iat=now, exp=now+60,
                                jti=secrets.token_hex(16)), private, algorithm="RS256", headers={"kid": kid})
    body = urlencode(dict(client_id=client, client_assertion=assertion,
                          client_assertion_type="urn:ietf:params:oauth:client-assertion-type:jwt-bearer",
                          **params)).encode()
    with build_opener(NoRedirect).open(Request(API+endpoint, data=body), timeout=12) as response:
        return json.loads(response.read(16384)) if endpoint == "token" else {}


class Sessions:
    def __init__(self):
        self.lock = threading.Lock()
        self.pending, self.grants = {}, {}
        self.box = None

    def _expire(self):
        for records in (self.pending, self.grants):
            for owner, entry in list(records.items()):
                if entry[0] <= time.monotonic():
                    del records[owner]

    def request(self, owner, method, data):
        client = os.getenv("MORPHEUS_MODAL_CLIENT_ID", "")
        key = os.getenv("MORPHEUS_MODAL_SIGNING_KEY", "")
        enabled = bool(re.fullmatch(r"oc-[a-zA-Z0-9]+", client) and key and os.getenv("MORPHEUS_ARM_PYTHON"))
        if not enabled:
            return (200, {"enabled": False}) if method == "GET" else (503, {"error": "Modal sign-in is unavailable."})
        if method == "POST" and not isinstance(data, dict):
            return 400, {"error": "Expected a Modal action."}
        action = data.get("action") if method == "POST" else "status"
        with self.lock:
            self._expire()
            grant = self.grants.get(owner)
            if action == "status":
                return 200, dict(enabled=True, workspace=grant[1] if grant else None,
                                 connection=grant[3] if grant else None, gpus=GPUS)
            if action == "authorize" and not grant:
                if len(self.pending) >= 256 or len(self.grants) >= 128:
                    return 429, {"error": "Sign-in is busy. Try again later."}
                state, verifier = secrets.token_urlsafe(32), secrets.token_urlsafe(48)
                self.pending[owner] = time.monotonic()+600, state, verifier
                query = urlencode(dict(response_type="code", client_id=client, redirect_uri=REDIRECT,
                                       code_challenge=digest(verifier), code_challenge_method="S256",
                                       scope="contributor", state=state))
                return 200, {"url": API+"authorize?"+query}
            if action == "complete":
                pending = self.pending.get(owner)
                state, code = data.get("state"), data.get("code")
                if (not pending or not isinstance(state, str) or not secrets.compare_digest(state.encode(), pending[1].encode())
                        or not isinstance(code, str) or not 0 < len(code) <= 4096):
                    return 400, {"error": "Sign-in expired or belongs to another browser. Start again."}
                del self.pending[owner]
            elif action == "disconnect" and grant:
                del self.grants[owner]
            else:
                return 400, {"error": "Refresh the page and retry the Modal action."}
        # Keep network I/O outside both the session and training locks.
        try:
            if action == "disconnect":
                exchange(client, key, "revoke", token_type_hint="refresh_token", token=self.box.decrypt(grant[2]).decode())
                return 200, dict(enabled=True, workspace=None, gpus=GPUS)
            result = exchange(client, key, "token", code=code, code_verifier=pending[2],
                              redirect_uri=REDIRECT, grant_type="authorization_code")
            from cryptography.fernet import Fernet
            name, refresh = result["workspace_name"], result["refresh_token"]
            if not isinstance(name, str) or not name or not refresh.startswith("ak-"):
                raise ValueError
            with self.lock:
                if self.box is None:
                    self.box = Fernet(Fernet.generate_key())
                connection = secrets.token_hex(16)
                self.grants[owner] = time.monotonic()+3600, name, self.box.encrypt(refresh.encode()), connection
            return 200, dict(enabled=True, workspace=name, connection=connection, gpus=GPUS)
        except Exception:
            msg = ("Disconnected locally. Revoke Morpheus under Modal External connections." if action == "disconnect"
                   else "Modal authorization failed. Check workspace access and try signing in again.")
            return 502, {"error": msg}

    def credentials(self, owner, connection):
        with self.lock:
            self._expire()
            grant = self.grants.get(owner)
            if grant and grant[3] == connection:
                return dict(refresh=self.box.decrypt(grant[2]).decode(),
                            client=os.environ["MORPHEUS_MODAL_CLIENT_ID"],
                            key=os.environ["MORPHEUS_MODAL_SIGNING_KEY"])


sessions = Sessions()
