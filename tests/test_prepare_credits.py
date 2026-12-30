import json

import pytest

from pipeline.training.prepare import _credit_jobs


def test_only_self_credited_local_models_skip_revision_validation(tmp_path):
    meta = tmp_path / "prepared/morpheus_book/metadata.json"
    meta.parent.mkdir(parents=True)
    local = dict(revision="1", attribution="Morpheus", license="CC0-1.0")
    meta.write_text(json.dumps(local))
    assert list(_credit_jobs(tmp_path)) == []
    meta.write_text(json.dumps(dict(local, attribution="Other")))
    with pytest.raises(ValueError, match="Invalid SimReady revision"):
        list(_credit_jobs(tmp_path))
    meta.write_text(json.dumps(dict(local, license="CC-BY", revision="a"*40)))
    [(url, destination)] = _credit_jobs(tmp_path)
    assert "a"*40 in url and destination == tmp_path / "source/morpheus_book/.metadata/LICENSE.txt"
