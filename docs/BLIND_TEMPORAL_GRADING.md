# Blind temporal-context grading

Use the saved **independent two-gap** simulation captures accepted by
`scripts/grade-track-views.py` and one matching live report arm (for example,
the `temporal/` directory from `scripts/revisit-occupied.py replay --independent`).
The capture root contains `CAMERA-0/` and/or `CAMERA-1/` directories with
`0.png` through `64.png` and the original `truth.json`. The report directory
has one `CAMERA-N.json` per capture. Use `--require-ten` at grading time to
require both clips from each of the ten designated cameras.

```sh
# Set these to existing local paths. STAGED must not already exist.
python3 scripts/inspect-track-views.py --root "$CAPTURES" --reports "$REPORTS" \
  --output "$STAGED" --temporal-context

# Optional if you already have the matching temporal caption JSON.
# Only use an existing local offline MLX model, on its configured machine.
python3 scripts/name-camera-crops.py --model "$LOCAL_MODEL" --images "$STAGED" \
  --json "$CAPTIONS" --temporal-context

python3 scripts/grade-temporal-context.py --root "$CAPTURES" --reports "$REPORTS" \
  --manifest "$STAGED/manifest.json" --captions "$CAPTIONS"
```

Stage from the RGB frames and display tracks only. Give the captioner the
staging directory, not the capture or report directory. Keep truth labels
and the locked name canonicalizer on the grading side. Keep all inputs and
outputs local and out of Git. The grader itself never loads a model.

The grader reruns selection and crop extraction from the capture, verifies
the staged RGB PNGs and every caption row, then independently matches track
boxes to truth across the **entire** run. The caption format encodes the
pixel SHA-256 in each `views[].crop` basename rather than in a separate
`pixels_sha256` field; each referenced PNG must decode to 224×224 RGB. The
prompt hash and vote record are checked for consistency, not attested proof
that a particular model ran. Missing or altered report rows are errors, not
model abstentions.

Each clip has six opportunities: two target slots × initial, first return,
and second return. The continuous third object is a control, not a target.
On each opportunity the earliest completed, cleanly bound two-view
agreement is scored, strictly, against the existing canonical label.
`missing` means no run independently binds to the opportunity; `abstentions`
includes bound runs with no usable two-view agreement (including singleton,
occluded, weak, and disagreeing runs). A two-view proposal from a run with
disputed evidence, no continuous owner, or no enclosing phase is `unbound`.
`false_acceptance` is the count of wrong bound decisions plus unbound
two-view proposals. These are grader decisions, not enrollment events.
`provisional_suggestions` counts all non-unknown caption groups separately,
including singleton and control suggestions; exact spelling can earn strict
evaluation credit from eligible two-view evidence but never validates an
instance or enrolls a name. `validated_enrollments` is always zero.

For a model-free, synthetic check:

```sh
python3 -m pytest tests/test_grade_temporal_context.py
```
