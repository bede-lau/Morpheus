import copy
import hashlib
import io
import json
import os
import unittest
from unittest.mock import patch
from wsgiref.util import setup_testing_defaults

import pipeline.room_mesh  # noqa: F401 - reads its paths before the hosted app changes them for a server
from pipeline.visitor_blob import SnapshotConflict

with patch.dict(os.environ):        # the hosted app sets paths of a server, which other tests must not get
    from api.morpheus import app


class MemoryBlob:
    sessions = {}

    def load(self, key):
        data, tag = self.sessions.get(key, ({}, None))
        return copy.deepcopy(data), tag

    def save(self, key, data, tag):
        actual = self.sessions.get(key, ({}, None))[1]
        if actual != tag:
            raise SnapshotConflict
        self.sessions[key] = (copy.deepcopy(data), (tag or 0) + 1)


class VercelAdapterTest(unittest.TestCase):
    def setUp(self):
        MemoryBlob.sessions.clear()

    def request(self, path, visitor=None, body=None):
        environment = {}
        setup_testing_defaults(environment)
        environment.update(PATH_INFO="/api/morpheus", QUERY_STRING=f"__morpheus_route={path}",
                           HTTP_HOST="morpheus.vercel.app")
        if visitor:
            environment["HTTP_X_MORPHEUS_VISITOR"] = visitor
        if body is not None:
            raw = json.dumps(body).encode()
            environment.update(REQUEST_METHOD="POST", CONTENT_TYPE="application/json",
                               CONTENT_LENGTH=str(len(raw)))
            environment["wsgi.input"] = io.BytesIO(raw)
        status = []
        with patch("api.morpheus.VisitorBlob", MemoryBlob):
            payload = b"".join(app(environment, lambda code, headers: status.append((code, dict(headers)))))
        return int(status[0][0][:3]), status[0][1], json.loads(payload)

    def test_replay_persists_across_invocations_and_visitors_are_isolated(self):
        visitor_a, visitor_b = "a" * 64, "b" * 64
        self.assertEqual(self.request("tasks")[0], 401)
        status, headers, data = self.request("tasks/plan", visitor_a, {"task": "Counter reach", "robot": "g1"})
        self.assertEqual(status, 200)
        self.assertEqual(headers["Cache-Control"], "no-store")
        expected = data["results"]["g1"]
        self.assertEqual(self.request("environments/kitchen/replays/g1", visitor_a)[2], expected)
        self.assertNotEqual(self.request("environments/kitchen/replays/g1", visitor_b)[2], expected)
        self.assertEqual(set(MemoryBlob.sessions), {hashlib.sha256(visitor_a.encode()).hexdigest()})
