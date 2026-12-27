"""User-funded Modal jobs. No account, real tokens or GPU spend in these tests."""
import json
import sys
from urllib.parse import parse_qs, urlparse

import pytest

from pipeline import hosted_arm, modal_oauth as oauth
from test_railway_gateway import A, B, MemoryBlob, call, enable, service
from test_hosted_arm import PATH, START, wait

AUTH = PATH + "/modal"
CLOUD = dict(device="modal-cloud", gpu="L4", environment="main", connection="stale", consent=True, sensor="state")


@pytest.fixture
def connected(service, monkeypatch):
    enable(monkeypatch)
    monkeypatch.setattr(hosted_arm, "jobs", hosted_arm.Jobs())
    monkeypatch.setattr(oauth, "sessions", oauth.Sessions())
    monkeypatch.setenv("MORPHEUS_ARM_PYTHON", sys.executable)
    monkeypatch.setenv("MORPHEUS_MODAL_CLIENT_ID", "oc-test")
    monkeypatch.setenv("MORPHEUS_MODAL_SIGNING_KEY", "test-only")
    calls = []

    def exchange(client, key, endpoint, **params):
        calls.append((endpoint, params))
        return {"workspace_name": "robotics", "refresh_token": "ak-test-only"}

    monkeypatch.setattr(oauth, "exchange", exchange)
    return calls


def login():
    url = call(AUTH, body={"action": "authorize"})[2]["url"]
    assert url.startswith(oauth.API + "authorize?")
    query = parse_qs(urlparse(url).query)
    assert query["redirect_uri"] == [oauth.REDIRECT] and query["code_challenge_method"] == ["S256"]
    return query, dict(action="complete", state=query["state"][0], code="code-test")


def test_disabled_without_credentials(connected, monkeypatch):
    monkeypatch.delenv("MORPHEUS_MODAL_SIGNING_KEY")
    assert call(AUTH)[2] == {"enabled": False}
    assert call(AUTH, body={"action": "authorize"})[0] == 503
    assert call(PATH, body=dict(START, setup=CLOUD))[0] == 401


def test_oauth_bound_to_visitor_single_use_and_private(connected):
    assert call(AUTH, None)[0] == 401
    assert call(AUTH, body={"action": "authorize"}, HTTP_ORIGIN="https://elsewhere.example")[0] == 403
    query, callback = login()
    assert call(AUTH, B, callback)[0] == 400
    assert call(AUTH, body=dict(callback, state="bad"))[0] == 400
    assert not connected
    status, _, result = call(AUTH, body=callback)
    assert status == 200 and result["workspace"] == "robotics"
    assert "test-only" not in str(result) and "test-only" not in str(oauth.sessions.grants)
    assert call(AUTH, body=callback)[0] == 400
    assert query["code_challenge"] == [oauth.digest(connected[0][1]["code_verifier"])]
    assert call(AUTH, B)[2]["workspace"] is None
    assert call(AUTH, body={"action": "disconnect"})[0] == 200
    assert connected[-1] == ("revoke", dict(token="ak-test-only", token_type_hint="refresh_token"))
    assert not oauth.sessions.grants and not MemoryBlob.sessions


def test_job_needs_matching_account_and_explicit_consent(connected, monkeypatch):
    _, callback = login()
    assert call(AUTH, body=callback)[0] == 200
    assert call(PATH, B, dict(START, setup=CLOUD))[0] == 401
    for change in (dict(consent=False), dict(gpu="any"), dict(environment="../../"), dict(key="bad")):
        assert call(PATH, body=dict(START, setup={**CLOUD, **change}))[0] == 400
    # An old consent must not bill a newly connected workspace in a different tab.
    assert call(PATH, body=dict(START, setup=CLOUD))[0] == 401
    connection = call(AUTH)[2]["connection"]
    observed = []
    monkeypatch.setattr(hosted_arm.jobs, "_process", lambda job, python, payload: observed.append(payload))
    code, _, job = call(PATH, body=dict(START, setup=dict(CLOUD, connection=connection)))
    assert code == 202
    result = wait(PATH + "/" + job["id"])
    assert observed[0]["cloud"]["credentials"]["refresh"] == "ak-test-only"
    assert observed[0]["cloud"]["gpu"] == "L4"
    assert "test-only" not in str(result) and not MemoryBlob.sessions


def test_assertion_signed_and_token_exchange(monkeypatch):
    import io
    import jwt
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.hazmat.primitives import serialization
    key = rsa.generate_private_key(public_exponent=65537, key_size=3072)
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption()).decode()

    class Endpoint:
        def open(self, request, timeout):
            assert request.full_url == oauth.API + "token"
            params = parse_qs(request.data.decode())
            token = params["client_assertion"][0]
            assert len(jwt.get_unverified_header(token)["kid"]) == 43
            claims = jwt.decode(token, key.public_key(), algorithms=["RS256"], audience=oauth.API+"token")
            assert claims["iss"] == claims["sub"] == "oc-test"
            assert claims["exp"] - claims["iat"] == 60
            return io.BytesIO(b'{"ok": true}')

    monkeypatch.setattr(oauth, "build_opener", lambda *_: Endpoint())
    assert oauth.exchange("oc-test", pem, "token") == {"ok": True}


def test_modal_stream_is_bounded_and_reverified(monkeypatch):
    from pipeline.training import compute, hosted_modal as cloud, hosted_ppo, so101_ppo as ppo
    assert list(cloud.decode_events(['{"x"', ':1}\n{}\n'])) == [{"x": 1}, {}]
    for chunks in (["{}"], ["x" * 524289], ["{}\n" * 44]):
        with pytest.raises(ValueError):
            list(cloud.decode_events(chunks))
    actor = ppo.network()
    policy = compute.policy(actor, "state")
    frame = [0.] * 14

    def events(account, payload):
        assert "test-only" not in json.dumps(payload)
        for step in range(41):
            yield dict(point=dict(update=step, episodes=step*48, placed=8, lifted=8, trials=8),
                       clip=dict(frames=[frame], placed=True, bowl=[0, 0], update=step))
        yield dict(policy=policy, best=7, results=[{"placed": True}] * 24)

    monkeypatch.setattr(cloud, "events", events)
    output = []
    hosted_ppo.run(dict(sensor="state", trial=False, cloud={"credentials": "test-only"}), output.append)
    assert len(output) == 42 and output[-1]["best"] == 7
    assert len(output[-1]["results"]) == 24
    assert not all(row["placed"] for row in output[-1]["results"])


def test_sdk_boundary_never_sends_grant_or_signing_key_to_sandbox(monkeypatch):
    from unittest.mock import MagicMock
    from pipeline.training import hosted_modal as cloud
    sdk = MagicMock()
    box = sdk.Sandbox.create.return_value
    box.stdout = iter(['{"hardware":"test"}\n'])
    box.returncode = 0
    monkeypatch.setitem(sys.modules, "modal", sdk)
    config = dict(credentials=dict(client="oc-test", refresh="ak-test-only", key="signing-test"),
                  gpu="L4", environment="isolated")
    payload = dict(format="morpheus.so101.ppo.v1", seed=17, sensor="state", hosted=True, updates=40)
    assert list(cloud.events(config, payload)) == [dict(hardware="test")]
    sdk.Client.from_oauth_credentials.assert_called_once_with("ak-test-only", oauth_client_id="oc-test",
                                                             oauth_jwt_key="signing-test")
    args = sdk.Sandbox.create.call_args.kwargs
    assert args["timeout"] == 900 and args["block_network"] and args["gpu"] == "L4"
    assert sdk.App.lookup.call_args.kwargs["environment_name"] == "isolated"
    assert "secrets" not in args and "env" not in args
    assert json.loads(box.stdin.write.call_args.args[0]) == payload
    box.terminate.assert_called_once()


def test_personal_token_no_oauth_or_persistence(connected, monkeypatch):
    monkeypatch.delenv("MORPHEUS_MODAL_CLIENT_ID")
    setup = {**CLOUD, "device": "modal-token"}
    del setup["connection"]
    credentials = dict(tokenId="ak-test-synthetic", tokenSecret="as-test-synthetic")
    request = dict(START, setup=setup, credentials=credentials)
    for change in (dict(consent=False), dict(gpu="any"), dict(environment="../"), dict(connection="bad"),
                   dict(credentials=credentials)):
        assert call(PATH, body=dict(request, setup={**setup, **change}))[0] == 400
    for invalid in (None, {}, {"tokenId": 42}, {**credentials, "tokenSecret": "bad\nkey"},
                    {**credentials, "key": "extra"}):
        assert call(PATH, body=dict(request, credentials=invalid))[0] == 400
    assert call(PATH, body=dict(START, credentials=credentials))[0] == 400
    assert call(PATH, body=request, HTTP_ORIGIN="https://other.example")[0] == 403
    observed = []
    monkeypatch.setattr(hosted_arm.jobs, "_process", lambda job, python, payload: observed.append(payload))
    code, _, job = call(PATH, body=request)
    assert code == 202 and job["arm"]["setup"] == setup
    path = PATH + "/" + job["id"]
    result = wait(path)
    assert call(path, B)[0] == 404
    assert observed[0]["cloud"]["credentials"] == credentials
    assert "test-synthetic" not in str((job, result, hosted_arm.jobs.runs))
    assert not connected and not oauth.sessions.grants and not MemoryBlob.sessions


def test_personal_token_only_authenticates_sdk(monkeypatch):
    from unittest.mock import MagicMock
    from pipeline.training import hosted_modal as cloud
    sdk = MagicMock()
    box = sdk.Sandbox.create.return_value
    box.stdout = iter(['{"hardware":"L4"}\n'])
    box.returncode = 0
    monkeypatch.setitem(sys.modules, "modal", sdk)
    config = dict(credentials=dict(tokenId="ak-test", tokenSecret="as-test"), gpu="L4", environment="main")
    payload = dict(sensor="state", hosted=True)
    assert list(cloud.events(config, payload)) == [dict(hardware="L4")]
    sdk.Client.from_credentials.assert_called_once_with("ak-test", "as-test")
    sdk.Client.from_oauth_credentials.assert_not_called()
    assert json.loads(box.stdin.write.call_args.args[0]) == payload
    assert "as-test" not in str(sdk.Sandbox.create.call_args)
    box.terminate.assert_called_once()
