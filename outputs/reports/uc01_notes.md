# UC-01 Notes: Classify the Driver's Behavior

Owners: Abbas Ankouni, Ali Yahya. Last updated December 2, 2026.

## Current status

Done. `classify_driver(image_path, image_type)` in `src/models/classify.py` gives one
overall result: safe and alert, distracted, drowsy, or unable to determine (BR-01).
It works with both models: UC-03 (`baseline.keras`) and UC-04
(`drowsiness_mobilenetv2_finetuned.keras`, shared by Ali outside Git).

## How it works

The user picks the image type when uploading. Each model only runs on the kind of
image it was trained on.

| Image type | Distraction (UC-03) | Drowsiness (UC-04) |
| `cabin` (whole driver seat, like State Farm) | Runs | Not checked |
| `face` (face close-up, like FL3D) | Not checked | Runs |

`combine` turns the model results into one answer:

| Distraction | Drowsiness | Overall |
| distracted | anything but drowsy | distracted (specific behavior if clear) |
| safe | alert, not checked, or could not be checked | safe and alert |
| not checked | alert | safe and alert |
| any | drowsy | drowsy, unless distraction is more confident (then the other is noted) |
| unable to determine | not drowsy | unable to determine |
| not checked | could not be checked | unable to determine |

- A drowsiness "unable to determine" counts as "could not be checked," so it never
  overrides a confident distraction result.
- A distraction "unable to determine" stays "unable." An alert face never makes an
  unreadable cabin photo look safe.
- When the specific behavior is unclear, only the general category is reported (BR-03).
- Every result has `headline`, `confidence`, and a plain-language `message` that says
  which checks ran and ends with "This is an estimate, not a guaranteed result." (BR-04, BR-05, NFR-02)
- Errors (bad image type, no image, model unavailable) return `error`, `headline`, and
  `message` (exception flows 6.1 and 6.2).

## Why the user picks the image type

Both models are confidently wrong on images unlike their training data, and the
confidence thresholds do not catch it:

- A yawning FL3D face sent to the distraction model came back
  "Reaching behind, 99.6%" (should have been Yawning).

Automatic routing with a face detector was tested and rejected
(OpenCV Haar cascade, 100 random test images per dataset):

| Dataset | Face found | Face size when found |
| State Farm (cabin, side view) | 9 of 100 | about 2% of the image |
| FL3D (face close-ups) | 35 of 100 | about 51% of the image |

It missed 91% of side-view faces, and the few it found were too small to crop
usefully. It also missed 65% of FL3D close-ups, which would have sent them to the
distraction model. Letting the user choose is the only option that guarantees each
model sees the right kind of image.

## Tests

- `python -m src.evaluation.test_uc01_rules`: 29 checks, all pass. Covers the decision
  rules, headlines, image routing (with stand-in models), and error cases.
- Real models, December 2, 2026:
  - State Farm radio image as `cabin`: "Operating the radio" (98%), drowsiness not checked
  - FL3D yawning face as `face`: "Yawning" (93%), distraction not checked

## Limitations (for the report)

- One photo gets only one check. A cabin photo is not checked for drowsiness, and a
  face close-up is not checked for distraction.
- Drowsiness on cabin photos is untested. No available dataset has drowsiness labels
  on cabin photos.
- FL3D is night footage and State Farm is daytime. Neither model was tested on the other condition.
- Results depend on the user choosing the correct image type.
- The "both detected" rule (report the more confident result, mention the other) is
  kept for future use. With image-type routing, both models never run on the same photo.

## Hand-off to UC-02 and UC-05 (Aaron)

The app calls `classify_driver(image_path, image_type)` and displays `headline`,
`confidence`, and `message`. On errors, it shows `message`, with `details` in an
expander. Code was sent to Aaron on December 2, 2026.