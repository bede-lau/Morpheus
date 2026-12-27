"""Properties of the offline retrieval comparison. No model downloads."""
from pathlib import Path
import runpy

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")
pytest.importorskip("mujoco")
from pipeline.training.vision_match import Appearance, CropMatcher

bench = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/benchmark-encoders.py"))


def descriptors(rng, n):
    x = rng.normal(size=(3,n,8))
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


@given(st.integers(0, 2**32-1), st.integers(1,32), st.integers(1,32))
def test_patch_similarity_is_symmetric_bounded_and_order_invariant(seed,n,m):
    rng = np.random.default_rng(seed)
    a,b = descriptors(rng,n), descriptors(rng,m)
    compare = bench["similarity"]
    score = compare(a,b)
    assert -1 <= score <= 1
    assert score == pytest.approx(compare(b,a))
    assert score == pytest.approx(compare(a[:,::-1],b))
    assert compare(a,a) == pytest.approx(1.)


@given(st.integers(0, 2**32-1))
def test_pooled_score_matches_the_live_three_view_rule(seed):
    rng = np.random.default_rng(seed)
    a,b = descriptors(rng,1), descriptors(rng,1)
    actual = bench["similarity"](a,b)
    pair = [Appearance(v[:,0],np.ones(1)) for v in (a,b)]
    assert actual == pytest.approx(pair[0].compare(pair[1])[0])


@pytest.mark.parametrize("value", [float("nan"),float("inf"),-float("inf")])
def test_rejects_invalid_scores(value):
    with pytest.raises(ValueError):
        bench["rank"]({"a":value,"b":.1})
    with pytest.raises(ValueError):
        bench["similarity"]([np.array([[value]])],[np.ones((1,1))])


def test_no_tie_break_from_label_order():
    for keys in ["ab","ba"]:
        winner,_ = bench["rank"](dict.fromkeys(keys,.9))
        assert winner is None


def test_framing_identical_to_live_matcher():
    class Stub:
        dtype = torch.float32
        def get_image_features(self,pixel_values):
            return torch.ones((len(pixel_values),1))

    matcher = CropMatcher.__new__(CropMatcher)
    matcher.device,matcher.model = "cpu",Stub()
    color = Image.fromarray(np.random.default_rng(4).integers(0,256,(512,512,3),dtype=np.uint8))
    box = [.01,.15,.1,.08]
    rows,cols = np.mgrid[29:44,2:21]
    pixels,masks = bench["crops"](color,box,rows,cols,192)
    assert torch.equal(pixels,matcher.encode(color,box)[0])
    assert all(0 < mask.sum() < 196 for mask in masks)


@settings(max_examples=12,deadline=None)
@given(st.integers(0,1000))
def test_rotary_encoding_keeps_special_tokens_and_preserves_norm(seed):
    generator = torch.Generator().manual_seed(seed)
    model = bench["SigLino70"].__new__(bench["SigLino70"])
    angles = torch.randn(196,8,16,generator=generator)
    model.rotation = torch.polar(torch.ones_like(angles),angles)
    x = torch.randn(1,201,8,64,generator=generator)
    raw = torch.nn.functional.rms_norm(x,(64,))
    result = model.rotate(x).transpose(1,2)
    torch.testing.assert_close(result[:,:5],raw[:,:5])
    torch.testing.assert_close(result[:,:,:,:32],raw[:,:,:,:32])
    torch.testing.assert_close(result.norm(dim=-1),raw.norm(dim=-1))


def test_refuse_unpinned_weights(tmp_path):
    pytest.importorskip("safetensors")
    path = tmp_path/"weights.safetensors"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError,match="Unexpected SigLino"):
        bench["SigLino70"](path)
