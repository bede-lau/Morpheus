# Offline crop × prompt ablation

Use the same independent two-gap captures and matching live reports as
[blind temporal grading](BLIND_TEMPORAL_GRADING.md). With existing local
`CAPTURES`, `REPORTS`, and offline MLX `LOCAL_MODEL`, run from the repository:

```sh
lab=$(mktemp -d)
ablate=scripts/ablate-temporal-context.py
python3 "$ablate" stage --root "$CAPTURES" --reports "$REPORTS" --output "$lab/staged" &&
python3 "$ablate" caption --staged "$lab/staged" --model "$LOCAL_MODEL" --output "$lab/captions" &&
python3 "$ablate" grade --root "$CAPTURES" --reports "$REPORTS" --staged "$lab/staged" \
  --captions "$lab/captions" > ablation-results.json
```

Only the caption step needs MLX or a pre-existing local checkpoint. Stage
without truth and give the caption step only staged pixels/manifests and the
model path. Grade against the full capture root; add `--require-ten` to
enforce the complete camera set. Keep captures, crops and outputs out of Git.

The four arms cross current wide padding (0.35, minimum 8 px) with tight
padding (0.08, minimum 2 px), and the current temporal instruction with the
existing neutral noun prompt. Quality selection runs once per clip. Both
crops use those exact selected frame indices and boxes. If either padding
makes two selected exposures pixel-identical, all arms withhold that run
without picking replacement frames. The report counts these shared
exclusions explicitly; if there are any, the wide-temporal arm cannot be
compared directly with standalone baseline totals without that caveat.

The grader reconstructs the shared and per-padding manifests, verifies
224×224 pixel digests and each arm's instruction hash and caption records,
then recomputes ownership. The same strict and provisional rules apply to
every arm; none can enroll a name. Caption report metadata is consistency
evidence, not attestation of the model weights or execution.

`arms` contains totals by camera and `all`. `comparisons` compares each arm
with wide-temporal and shows the crop effect at each fixed prompt and
prompt effect at each fixed padding. Each comparison counts paired changes
over the same clip/target/phase opportunities, including exact gains and
losses, wrong-name gains and losses, and transitions into or out of
abstention. Unbound proposals are paired separately by clip/run ID;
false-acceptance gains and losses sum the corresponding changes in wrong
bound decisions and unbound proposals. Read gains and losses separately:
a net change of zero can conceal both.
