"""Checks the UC-01 rules and image routing with made-up model outputs.
No real model is used, so it runs in seconds.
Run:  python -m src.evaluation.test_uc01_rules
"""
from src.models import classify
from src.models.classify import combine

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"\n         {detail}" if detail else ""))


def D(category, conf, behavior=None, status="specific"):
    return {"category": category, "confidence": conf, "behavior": behavior, "status": status}


def Z(category, conf, behavior=None):
    return {"category": category, "confidence": conf, "behavior": behavior}


UNSURE_D = D("unable to determine", 0.5, status="unable")
UNREADABLE_FACE = Z("unable to determine", 0.4)
GENERAL_D = D("distracted", 0.8, "Distracted (specific behavior unclear)", status="distracted_general")

# ---- Part 1: decision rules (combine) ----
print("=== Part 1: decision rules ===")
cases = [
    ("safe, drowsiness not checked", D("safe", 0.9, "Safe driving"), None, "safe and alert"),
    ("safe and alert", D("safe", 0.9, "Safe driving"), Z("alert", 0.8), "safe and alert"),
    ("texting only", D("distracted", 0.91, "Texting (right hand)"), Z("alert", 0.9), "distracted"),
    ("distracted, behavior unclear", GENERAL_D, None, "distracted"),
    ("yawning only", D("safe", 0.9, "Safe driving"), Z("drowsy", 0.84, "Yawning"), "drowsy"),
    ("both, drowsy more confident", D("distracted", 0.7, "Drinking"), Z("drowsy", 0.9, "Yawning"), "drowsy"),
    ("both, distracted more confident", D("distracted", 0.95, "Drinking"), Z("drowsy", 0.8, "Yawning"), "distracted"),
    ("distraction model unsure", UNSURE_D, Z("alert", 0.9), "unable to determine"),
    ("safe, face could not be read", D("safe", 0.9, "Safe driving"), UNREADABLE_FACE, "safe and alert"),
    ("texting, face could not be read", D("distracted", 0.9, "Texting (left hand)"), UNREADABLE_FACE, "distracted"),
    ("face photo, yawning", None, Z("drowsy", 0.93, "Yawning"), "drowsy"),
    ("face photo, alert", None, Z("alert", 0.9), "safe and alert"),
    ("face photo, face unreadable", None, UNREADABLE_FACE, "unable to determine"),
]
for name, d, z, expected in cases:
    r = combine(d, z)
    ok = (r["overall"] == expected and r["confidence"] is not None
          and "estimate" in r["message"] and r["headline"])
    check(f"{name}: {r['overall']}", ok, f"{r['headline']} | {r['message']}")

check("BR-03: an unclear behavior is not reported as specific", combine(GENERAL_D, None)["behavior"] is None)
check("Unreadable face says 'could not be checked'",
      "could not be checked" in combine(D("safe", 0.9, "Safe driving"), UNREADABLE_FACE)["message"])
check("Face photo says distraction was not checked",
      "Distraction was not checked" in combine(None, Z("drowsy", 0.93, "Yawning"))["message"])

# ---- Part 2: headlines the app will show ----
print("\n=== Part 2: headlines ===")
headlines = [
    (D("distracted", 0.91, "Texting (right hand)"), None, "Texting (right hand)"),
    (GENERAL_D, None, "Distracted (specific behavior unclear)"),
    (None, Z("drowsy", 0.8), "Drowsy (specific behavior unclear)"),
    (None, Z("drowsy", 0.9, "Possible microsleep"), "Possible microsleep"),
    (D("safe", 0.9, "Safe driving"), None, "Safe and alert"),
    (UNSURE_D, None, "Unable to determine"),
]
for d, z, expected in headlines:
    got = combine(d, z)["headline"]
    check(f"headline '{expected}'", got == expected, f"got '{got}'")

# ---- Part 3: image routing (fake models stand in for the real ones) ----
print("\n=== Part 3: image routing ===")
calls = []


def fake_distraction(path):
    calls.append("distraction")
    return D("distracted", 0.95, "Operating the radio")


def fake_drowsiness(path):
    calls.append("drowsiness")
    return Z("drowsy", 0.93, "Yawning")


classify.predict_distraction = fake_distraction
classify.get_drowsiness = fake_drowsiness
real_file = __file__  # any file that exists works as a stand-in image

calls.clear()
r = classify.classify_driver(real_file, "cabin")
check("cabin photo runs ONLY the distraction model",
      calls == ["distraction"] and r["drowsiness_checked"] == "not checked", r.get("message", ""))

calls.clear()
r = classify.classify_driver(real_file, "face")
check("face close-up runs ONLY the drowsiness model",
      calls == ["drowsiness"] and r["distraction_checked"] == "not checked", r.get("message", ""))

r = classify.classify_driver(real_file, "selfie")
check("unknown image type is rejected", r.get("error") == "bad_image_type", r.get("message", ""))

r = classify.classify_driver("no_such_file.jpg", "cabin")
check("6.1 missing image", r.get("error") == "no_image", r.get("message", ""))

classify.get_drowsiness = lambda path: None
r = classify.classify_driver(real_file, "face")
check("6.2 face photo but drowsiness code missing", r.get("error") == "model_unavailable", r.get("message", ""))


def broken_model(path):
    raise OSError("model file not found")


classify.predict_distraction = broken_model
r = classify.classify_driver(real_file, "cabin")
check("6.2 model file missing or broken", r.get("error") == "model_unavailable", r.get("message", ""))
check("every error result has a headline and message",
      all(k in r for k in ("headline", "message")))

print("\nAll UC-01 checks passed." if failures == 0 else f"\n{failures} check(s) FAILED.")