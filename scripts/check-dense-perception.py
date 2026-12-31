"""Run the offline dense perception smoke gate with Python 3.12 and requirements-vision.txt.

Run python scripts/check-dense-perception.py from the checkout. The checks use
synthetic RGB-D views, temporary SQLite databases and stand-in naming models.
Every selected case must pass. This does not measure recognition accuracy,
camera latency or calibrated room performance.
"""

import argparse
import os
import sys
from pathlib import Path

# Select individual functions so a deleted regression fails collection and a
# future test that needs a model or a private scan cannot join by accident.
CASES = (
    # Boundary geometry and persisted measurements
    "tests/test_pr55_boundary_recovery.py::test_recover_skipped_extreme_without_replacing_old_rays",
    "tests/test_pr55_boundary_recovery.py::test_rejected_tips_leave_the_plate_intact",
    "tests/test_pr55_boundary_layers.py::test_witnessed_boundary_needs_connection_to_the_plate",
    # Provisional names, changing pixels and independent caption votes
    "tests/test_crop_ranking_binding.py::test_tentative_feature_does_not_follow_gradual_drift",
    "tests/test_crop_ranking_binding.py::test_stale_batch_abstains_on_first_confirmation",
    "tests/test_joint_panel_guard.py::test_reused_singles_match_direct_guarded_votes_before_aliasing",
    "tests/test_joint_panel_guard.py::test_single_reuse_rejects_bad_source_votes",
    # Moved objects, opt-in behavior, contested IDs and restart safety
    "tests/test_surface_footprints.py::test_recall_is_opt_in",
    "tests/test_surface_footprints.py::test_missed_nomination_needs_the_same_two_view_evidence",
    "tests/test_pr57_nomination_rivals.py::test_cropped_wings_cannot_hide_a_shape_rival_from_recall",
    "tests/test_pr57_upper_fit.py::test_real_striped_copy_outscores_upper_retry",
    "tests/test_preview_policy_change.py::test_quarantined_neighbor_cannot_leave_a_measurement_after_restart",
)


class RequiredCases:
    """Pytest normally exits successfully even if a parameter was skipped."""

    def __init__(self):
        self.passed = set()
        self.incomplete = set()

    def pytest_runtest_logreport(self, report):
        if report.skipped or hasattr(report, "wasxfail"):
            self.incomplete.add(report.nodeid)
        elif report.when == "call" and report.passed:
            self.passed.add(report.nodeid.partition("[")[0])


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    sys.path.insert(0, str(root))
    # Avoid inheriting local filters, networked reporting plugins and model downloads.
    os.environ.pop("PYTEST_ADDOPTS", None)
    os.environ.pop("PYTEST_PLUGINS", None)
    os.environ.update(
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    import pytest

    audit = RequiredCases()
    status = pytest.main(
        ["--rootdir=.", "-q", "--tb=short", "-p", "no:cacheprovider", *CASES],
        plugins=[audit],
    )
    if status:
        return int(status)
    incomplete = (set(CASES) - audit.passed) | audit.incomplete
    if incomplete:
        print(
            "Required smoke checks did not pass",
            *sorted(incomplete),
            sep="\n",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
