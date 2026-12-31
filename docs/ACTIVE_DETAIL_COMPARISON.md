# Offline active-detail comparison

Use the independent 65-frame simulation captures and matching live reports
from [blind temporal grading](BLIND_TEMPORAL_GRADING.md). Generate the
request plan from the archived native captures, then regenerate into a
new root with `render-two-gaps.py --detail-plan`. It captures genuine
3× readouts through `render-temporal-rgb` at the same camera state as each
selected native exposure. Do not use `render-continuous.py` to regenerate a
two-gap capture: it follows a different trajectory.

```sh
d=$(mktemp -d)
s=scripts/compare-active-detail.py
python3 "$s" plan --root "$ARCHIVE" --reports "$REPORTS" > "$d/requests.json" &&
python3 scripts/render-two-gaps.py --root "$d/regenerated" --detail-plan "$d/requests.json" \
  --views go2 --sets 0 &&
python3 "$s" stage --root "$d/regenerated" --reports "$REPORTS" --output "$d/staged" &&
python3 "$s" caption --staged "$d/staged" --model "$LOCAL_MODEL" --output "$d/captions" &&
python3 "$s" grade --root "$d/regenerated" --archive-root "$ARCHIVE" --reports "$REPORTS" \
  --staged "$d/staged" --captions "$d/captions" > detail-results.json
```

The example assumes a one-clip archive. Match the archive's exact views,
sets, route, object names, texture flag and local simulator configuration.
The plan must contain all selected clip keys, including clips with zero
requests. Multiple different tracks requesting one exposure share one
detail readout. Each complete clip is published by rename, never over an
existing clip. Use `--archive-root` for regenerated captures: grading
rejects any difference in native RGB pixels or dimensions at any of the
65 exposures, or any byte difference in `truth.json`.

`plan` reads native RGB and the display track boxes and weak-evidence flags,
not sidecars or truth. It processes frames in order; a request uses the
current box and a preceding stable observation. The fixed limits are two
requests per stable segment, at least four frames apart with box diversity,
and 24 requests per clip. Failed requests use budget. Gaps, weak evidence,
overlap or detected appearance discontinuities reset a segment; votes are
not carried between segments even when IDs are reused. RGB cannot identify
an indistinguishable replacement.

Both arms caption only fulfilled pairs, with identical exposure, crop
geometry and temporal prompt. The existing 224px caption input format
is applied to each source crop, not substituted for a detail readout. Both
arms withhold duplicate crop pairs. `caption --baseline-captions PATH`
can reuse an existing native report only if it matches this comparison's
exact staged observations, prompt, and checkpoint path. Generally the
older quality-selected baseline used different exposures and cannot be reused.

Registration and common-upscale detection are conservative pixel checks,
not authentication of the renderer, camera, or model. The verifier also
rechecks dimensions, digests, caption contracts, and ownership. Unavailable
or invalid detail is excluded from both arms, never replaced by native
pixels; the report counts planned, fulfilled, rejected, and captioned
requests separately. Missing pairs do not measure a treatment effect.
No truth or model is needed to plan or stage; only grading reads truth.
Keep local inputs and outputs out of Git.

Synthetic reproduction (scripted captions, not a real naming result):
`python3 -m pytest tests/test_active_detail_comparison.py`.
