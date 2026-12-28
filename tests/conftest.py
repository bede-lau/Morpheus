import pytest

# These files script the earlier two-model selector with stand-in models. It is still selectable, so they still hold for it.
CASCADE = {"test_semantic_competition_monotone","test_semantic_competition_relative","test_semantic_competitor_calibration",
           "test_semantic_cross_skill","test_semantic_cross_view_rival","test_semantic_joint_weak",
           "test_semantic_memory_refutation","test_semantic_relief","test_semantic_rgb_conflict",
           "test_semantic_weak_grounded_rgb"}


@pytest.fixture(autouse=True)
def earlier_selector(request, monkeypatch):
    if request.module.__name__.rpartition(".")[2] in CASCADE:
        from pipeline.training import semantic_perception
        monkeypatch.setattr(semantic_perception,"SELECTOR","cascade")
