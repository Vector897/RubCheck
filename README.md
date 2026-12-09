# RubCheck

Real-time verification of the WHO six-step hand rub on a PineaCam (Axera AX630C).
It reports whether someone is rubbing, for how long, whether they stopped, and which of the
six steps were actually performed. All inference runs on the board.

## Measured results

Ground-truthed on-device evaluation: the board announces each step on a fixed schedule, the
person follows it, and the camera captures and classifies live. Ground truth comes from the
schedule, not from recollection. 308 samples, 8 classes (no-hands + six steps + other),
chance level 12.5%.

| | Accuracy |
|---|---|
| Single frame | **88.6%** |
| 9-frame vote (1.8 s window) | **92.9%** |

Held-out offline set, same protocol and camera position: 82.9% single-frame, 89.6% voted.
Unconstrained natural hand-washing motion: 68.1% single-frame, 75.2% voted.

Runtime: 60 fps display, 5 Hz classification. The classifier head is one 1000×8 matrix
multiply.

## Where this is used

Hand hygiene is audited today by sending a trained observer to stand and watch. Direct
observation is the WHO gold standard, which is exactly why it is expensive, intermittent, and
distorted by the Hawthorne effect — people wash differently when they know someone is
watching. A fixed device watches every event, costs nothing per observation, and produces a
record that can be checked afterwards.

| Setting | What the device is for |
|---|---|
| Hospital wards, ICU | Compliance auditing at the point of care; evidence for accreditation |
| Operating theatre | Scrub-in technique, where step coverage matters more than total time |
| Care homes, eldercare | Staff with high turnover and little time for repeat training |
| Central kitchens, food service | HACCP hand-washing checkpoints |
| Pharmaceutical and electronics cleanrooms | Gowning-room hand preparation |
| Teaching hospitals, nursing schools | Technique coaching with immediate feedback, and objective sign-off |
| Laboratories | Biosafety routine before and after handling samples |

The same shape of problem — "a human performs a fixed multi-step manual procedure, and
someone needs to know whether each step actually happened" — appears well beyond hand
hygiene: glove donning and doffing, equipment pre-use checks, assembly and torque sequences,
sample handling. Nothing in this pipeline is specific to hands; see *Reuse* below.

## Why this is worth deploying

**It replaces a person, not a form.** The cost of hand-hygiene auditing is the observer's
time. One device watches a single dispenser continuously, which an observer cannot.

**Running cost is zero.** Inference is entirely on the board: no tokens, no API calls, no
network required at run time. A site can deploy where there is no reliable network, and the
operating cost after purchase is electricity.

**Nothing identifiable leaves the device.** Only numbers are written — durations, counts, a
pass flag. No images are stored or transmitted. In a hospital that is the difference between
a procurement conversation and a data-protection review.

**The output is auditable evidence, not a score.** Each session yields per-step seconds, the
longest unbroken stretch, and the interruption count. An inspector can ask "show me last
Tuesday's night shift" and get rows, not an aggregate someone computed.

**It coaches as well as measures.** The six-box progress bar is live, so the person sees
which step they have not completed while they can still do it. Measuring compliance and
improving it are usually separate products; here they are the same device.

## Reuse

The method transfers to any fine-grained manual procedure, and the expensive parts are
already solved:

- **The capture protocol is the contribution.** "Hold the discriminative contact shape and rub
  with small movements" is what took this task from 30.5% to 83.5%. The same reasoning applies
  to any procedure whose steps are motions rather than poses: label the stable contact
  configuration, not the full motion cycle.
- **Frozen trunk plus linear head.** No fine-tuning, no model conversion, no Pulsar2. Adapting
  to a new procedure means recording a few hundred frames per class and refitting a 31 KB
  matrix — minutes on a laptop, not GPU hours.
- **The pipeline is eight scripts.** Capture with guidance, clean, augment, extract, fit,
  export, evaluate on-device. A new procedure reuses all of them unchanged; only the class
  list and the spoken prompts change.
- **Per-site retraining is practical.** Because refitting is this cheap, a site can train on
  its own staff, its own lighting, and its own mounting position instead of hoping a shipped
  model generalises — which the 68.1% natural-motion number shows is the honest risk.

## How it works

Two layers.

**The baseline layer** only judges things that are unambiguous in an image: are hands
present, are they moving, how long has the rubbing accumulated, how many interruptions.
It touches nothing uncertain, which is why it is reliable.

**The step layer** decides which of the six steps is happening. It classifies at 5 Hz with a
9-frame sliding vote, and credits a step as complete once its accumulated time passes a
threshold.

Features come from a frozen MobileNetV2 running on the board's NPU (1000-dim). The head is a
linear discriminant analysis fitted on those features. Standardisation and LDA are both
linear, so they fold into a single matrix:

```
scores = ((x - mean) / scale) @ coef.T + intercept
       = x @ W + b,   W = (coef / scale).T,   b = intercept - (mean/scale) @ coef.T
```

The folded head reproduces scikit-learn's predictions exactly, sample for sample, and weighs
31 KB. **No model-conversion toolchain is needed** — no Pulsar2, no online conversion.
Inference is one NPU forward pass plus one numpy matmul.

## What we learned

**The bottleneck was labels, not the model.** The first attempt, capturing natural
hand-washing motion and labelling every frame with its step, scored 30.5%. Each WHO step is a
continuous motion that sweeps through many hand shapes: two frames 1.5 seconds apart inside
one "step 4" recording showed interlocked hands, then two open palms. Labelling every frame
of a 24-second take with a single class is wrong for a large fraction of those frames.

Changing the capture protocol to "hold the discriminative contact shape and rub with small
movements, do not complete the full motion cycle" raised it to 83.5% — same board, same
features, same head.

**Offline metrics and the online implementation must agree on sampling rate.** The offline
evaluation voted over 9 frames sampled at 5 Hz, a 1.8-second window. The camera runs at
60 fps, where 9 frames span 0.15 seconds; adjacent frames are nearly identical, so voting
does nothing to decorrelate errors. The offline number was simply unreachable in the first
implementation. Only running it on the board exposed this.

**Camera angle can erase the discriminative feature.** Viewed from directly overhead, the
thumb being gripped in step 5 is hidden inside the gripping hand. Tilting the mount forward
to about 45° fixed it.

**We tested cloud escalation instead of assuming it.** The obvious architecture is: the local
model handles easy frames, uncertain ones escalate to a cloud VLM. The LDA margin separates
cleanly — correct predictions have a median top1−top2 margin of 16.4, wrong ones 4.0 — so a
threshold of 4.0 isolates the frames the local model is unsure about. On exactly those frames
the local head scored 6/16 and MiniCPM-V-4.7-35B-A3B scored 3/16. The cloud was half as good
as the local model precisely where the local model was weakest, so escalation was not shipped.
Cost was never the blocker: one 640×480 frame costs about 1050 tokens at 0.8 s round trip.

MiniCPM-V was genuinely useful elsewhere: as an independent verifier during enrollment it
caught two labelling errors a human missed — a "step 5" that was actually a fist bump, and a
"step 4" performed with both palms open. `collect.py ref` now asks it to check every reference
pose before that pose is accepted as the site's standard. It is advisory, not a gate: at 37.5%
zero-shot it would otherwise block operators over its own mistakes.

Measured on a full six-step enrollment: it confirmed steps 2, 3, 4 and 5, and flagged 1 and 6.
Inspecting the images showed both flags were false alarms — the poses were correct. **Step 6
(fingertips rotating in the opposite palm) it has never once read correctly**, answering 4, 5
and 2 on three separate attempts; it consistently mistakes the upturned receiving palm for the
back of a hand. Treat a step-6 flag as noise.

## Known limits

- Accuracy drops to 68.1% (75.2% voted) on unconstrained natural motion. The model is trained
  on a constrained protocol and transfer has a cost.
- Steps 4 and 6 press the discriminative contact surface *between* the hands, where no
  external camera can see it. The offline confusion matrix shows 36 of 94 step-4 frames going
  to step 6; the ground-truthed on-device run showed none. **The two measurements disagree and
  we are not drawing a conclusion from either alone.**
- On-device errors concentrate in the frames at the start of each segment, before the hands
  are in position.
- The offline voting numbers are optimistic at step transitions, because the evaluation's
  voting window never crosses a class boundary.
- This is a technique-coaching and audit tool. It does not diagnose and does not certify.

## Running it

```bash
# on the board
systemctl stop launcher
python3 rubcheck.py 20 3        # require 20 s total, 3 s per step
systemctl start launcher
```

Each completed session appends one record to `sessions.jsonl`:

```json
{"累计揉搓秒": 36.1, "最长连续秒": 36.1, "中断次数": 0,
 "各步秒数": {"掌心": 5.7, "手背": 5.1, "指缝": 6.1,
              "指背": 9.2, "拇指": 4.8, "指尖": 4.4},
 "完成步数": 6, "时长达标": true, "六步齐全": true}
```

Keys, in order: total rubbing seconds, longest unbroken stretch, interruptions, seconds per
step (palm-to-palm, back of hand, interlaced fingers, finger backs, thumb, fingertips), steps
completed, duration threshold met, all six steps present. The log is written in Chinese
because that is the deployment language; the field order is fixed.

Pass a third argument to record the composed screen at that frame rate, then encode on the
board and fetch the file:

```bash
python3 rubcheck.py 20 3 10
python3 encode_rec.py 10 /root/rubcheck/demo.mp4
```

### Reproducing the model

```bash
# on the board — capture, clean, augment, extract features
python3 collect.py ref                    # reference pose per step, shown during countdown
python3 collect.py all train_c            # constrained protocol, 8 classes × 24 s
python3 collect.py all test_c
python3 collect.py all test_n             # natural motion, held out for transfer only
python3 fit_presence.py "train_c" test_c 120
python3 clean_frames.py "train_c,test_c,test_n"
python3 augment.py train_c                # refuses to run on a test round
python3 extract_feats.py "train_c,train_c_aug,test_c,test_n"

# on a workstation — fit, compare, export the 31 KB head
python src/fit_head.py
python src/export_head.py
python src/margin_check.py

# back on the board — ground-truthed evaluation
python3 live_eval.py 8
```

Augmentation mirrors horizontally and rotates ±10°. Mirroring is legitimate here: steps 2, 4,
5 and 6 are asymmetric, and the WHO protocol itself asks for the hands to swap roles, so a
mirrored sample corresponds to a real half of the procedure. Rotation scales up by 1.16 before
rotating and crops back, so no blank corners appear — the test set has none, and a model will
happily learn that artefact as a cue.

## Files

| File | Purpose |
|---|---|
| `rubcheck.py` | Main program, both layers |
| `live_eval.py` | Ground-truthed on-device evaluation |
| `collect.py` | Capture with on-screen and spoken guidance; constrained and natural protocols |
| `fit_presence.py` | Hands / no-hands prototype classifier |
| `clean_frames.py` | Drop frames where the hands are not yet in position |
| `augment.py` | Training-set augmentation; refuses test rounds |
| `extract_feats.py` | 1000-dim features on the board |
| `fit_head.py` | Compare heads on held-out sets |
| `export_head.py` | Fold scaler + LDA into one matrix |
| `margin_check.py` | Does the confidence margin separate right from wrong answers |
| `encode_rec.py` | Encode recorded screen frames to mp4 on the board |
| `make_voice_pc.ps1` | Synthesise the Chinese voice prompts |

Spoken prompts are synthesised on a workstation rather than on the board: the board runs in
vNPU mode and `/root/models/melotts/` ships only the full-NPU decoder, so `nn.MeloTTS` fails
to load.

## Hardware

PineaCam (Sipeed MaixCAM2), Axera AX630C, 1 GB variant — 512 MB for Linux, 512 MB CMM for
NPU/ISP, 447 MB visible. SC850SL sensor, M12 manual-focus fixed lens. Mounted above the
dispenser, tilted roughly 45° toward the hands.
