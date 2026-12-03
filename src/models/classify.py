"""
UC-01 Classify the Driver's Behavior.

Combines UC-03 (distraction) and UC-04 (drowsiness) into ONE overall result:
safe and alert, distracted, drowsy, or unable to determine (BR-01).

Each model only runs on the kind of image it was trained on, so the caller
says which kind of image it is:
  "cabin"  whole driver seat (like State Farm)  -> distraction model only
  "face"   close-up of the face (like FL3D)      -> drowsiness model only

In code:       from src.models.classify import classify_driver
               classify_driver("path/to/image.jpg", "cabin")
Command line:  python -m src.models.classify path/to/image.jpg cabin
"""
import json
import sys
from pathlib import Path

from src.models.predict import predict_distraction

ESTIMATE_NOTE = "This is an estimate, not a guaranteed result."  # BR-05
IMAGE_TYPES = ("cabin", "face")


def get_drowsiness(image_path):
    """UC-04 result from Ali's model, or None if his code is not available.

    Ali's file src/models/predict_drowsiness.py provides
    predict_drowsiness(image_path) returning:
      {"category": "alert" | "drowsy" | "unable to determine",
       "behavior": "Yawning" | "Possible microsleep" | None,
       "confidence": number from 0 to 1}
    """
    try:
        from src.models.predict_drowsiness import predict_drowsiness
    except ImportError:
        return None
    return predict_drowsiness(image_path)


def _result(overall, source):
    behavior = source.get("behavior")
    if source.get("status") == "distracted_general":
        behavior = None  # BR-03: general category only, no guessing
    return {"overall": overall, "behavior": behavior, "confidence": source["confidence"]}


def _status(model_result):
    """How far a model got: 'checked', 'not checked' (not run),
    or 'could not be checked' (ran, but said unable to determine)."""
    if model_result is None:
        return "not checked"
    if model_result["category"] == "unable to determine":
        return "could not be checked"
    return "checked"


def _headline(r):
    """Short title for the app to show in large text."""
    if r["overall"] == "unable to determine":
        return "Unable to determine"
    if r["overall"] == "safe and alert":
        return "Safe and alert"
    if r["behavior"]:
        return r["behavior"]
    return f"{r['overall'].capitalize()} (specific behavior unclear)"  # BR-03


def _message(r):
    """Plain-language result for a non-technical user (NFR-02)."""
    pct = f"{r['confidence']:.0%} confidence"
    if r["overall"] == "unable to determine":
        text = "Unable to determine the driver's behavior from this image. Try a clearer image of the driver."
    elif r["overall"] == "safe and alert":
        text = f"The driver appears safe and alert ({pct})."
    elif r["behavior"]:
        text = f"{r['behavior']} detected ({pct})."
    else:
        text = f"The driver appears {r['overall']}, but the specific behavior is unclear ({pct})."
    if r.get("also_detected"):
        text += f" The driver may also be {r['also_detected']}."
    for name, status in (("Distraction", r["distraction_checked"]), ("Drowsiness", r["drowsiness_checked"])):
        if r["overall"] == "unable to determine" and name == "Distraction":
            continue  # the 'unable' sentence already covers it
        if status == "not checked":
            text += f" {name} was not checked."
        elif status == "could not be checked":
            text += f" {name} could not be checked from this image."
    return f"{text} {ESTIMATE_NOTE}"


def combine(distraction, drowsiness):
    """The UC-01 decision rules. Either input can be None (that model was not run)."""
    d_status, z_status = _status(distraction), _status(drowsiness)
    d_cat = distraction["category"] if distraction else "not checked"
    # A drowsiness 'unable' (face not readable) counts as not checked, so it cannot
    # overrule a confident distraction result. A distraction 'unable' stays 'unable'.
    z_cat = drowsiness["category"] if z_status == "checked" else "not checked"
    is_distracted = d_cat == "distracted"
    is_drowsy = z_cat == "drowsy"

    if is_distracted and is_drowsy:
        # Both found: report the more confident one, mention the other
        main, other = (distraction, "distracted"), (drowsiness, "drowsy")
        if drowsiness["confidence"] > distraction["confidence"]:
            main, other = other, main
        result = _result(main[1], main[0])
        result["also_detected"] = other[1]
    elif is_drowsy:
        result = _result("drowsy", drowsiness)
    elif is_distracted:
        result = _result("distracted", distraction)
    elif d_cat == "safe" and z_cat in ("alert", "not checked"):
        conf = distraction["confidence"]
        if z_cat == "alert":
            conf = min(conf, drowsiness["confidence"])  # only as sure as the less sure model
        result = {"overall": "safe and alert", "behavior": None, "confidence": round(conf, 3)}
    elif d_cat == "not checked" and z_cat == "alert":
        # Face close-up: distraction was not run, but the driver looks alert
        result = {"overall": "safe and alert", "behavior": None, "confidence": drowsiness["confidence"]}
    else:
        conf = (distraction or drowsiness or {"confidence": 0.0})["confidence"]
        result = {"overall": "unable to determine", "behavior": None, "confidence": conf}

    result["distraction_checked"] = d_status
    result["drowsiness_checked"] = z_status
    result["headline"] = _headline(result)
    result["message"] = _message(result)
    return result


def _error(code, headline, message, details=None):
    """Result for when no analysis could be done. 'overall' is None."""
    result = {"overall": None, "error": code, "headline": headline, "message": message}
    if details:
        result["details"] = details
    return result


def classify_driver(image_path, image_type):
    """Full UC-01 flow. image_type is 'cabin' or 'face'."""
    if image_type not in IMAGE_TYPES:
        return _error("bad_image_type", "Unknown image type",
                      f"Image type must be one of {IMAGE_TYPES}, got {image_type!r}.")
    path = Path(image_path)
    if not path.is_file():  # 6.1 No image is available
        return _error("no_image", "No image",
                      "No image found. Please upload a driver image first.")
    try:  # 6.2 AI model cannot be used
        if image_type == "cabin":
            distraction, drowsiness = predict_distraction(path), None
        else:
            distraction, drowsiness = None, get_drowsiness(path)
            if drowsiness is None:
                raise RuntimeError("Drowsiness model code (predict_drowsiness.py) is not available.")
    except Exception as e:
        return _error("model_unavailable", "Analysis unavailable",
                      "The analysis cannot be done right now. Please try again later.", str(e))
    result = combine(distraction, drowsiness)
    result["image_type"] = image_type
    result["details"] = {"distraction": distraction, "drowsiness": drowsiness}
    return result


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python -m src.models.classify <image_path> <cabin|face>")
        sys.exit(1)
    print(json.dumps(classify_driver(sys.argv[1], sys.argv[2]), indent=2))