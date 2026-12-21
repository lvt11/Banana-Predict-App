# app.py - Banana Sweetness Check (CNN embedding + NN + LogisticRegression)
#
# Pipeline:
#   Stage 0: NearestNeighbors checks whether the object is a banana (threshold from val)
#   Stage 1: LogisticRegression predicts 5 classes:
#            unripe / ripe_slightly / ripe_sweet / overripe / rotten
#   Stage 2: low-confidence predictions -> 'uncertain' (ask user to retake)
#
# Endpoints:
#   GET  /          -> serve static/index.html
#   POST /predict   -> single photo analysis
#   POST /compareN  -> 1..10 photos, returns per-photo results + best pick

from pathlib import Path

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse

from fitur import embedding_dari_array

BASE = Path(__file__).parent
app = FastAPI()

# ---------------------------------------------------------------------------
# Load model package (NN + threshold + LogisticRegression + class names)
# ---------------------------------------------------------------------------
package = joblib.load(BASE / "model.joblib")
nn = package["nn"]
THRESHOLD = float(package["threshold"])
clf = package["clf"]
CLASSES = package["classes"]          # ["unripe","ripe_slightly","ripe_sweet","overripe","rotten"]

LABEL = {
    "unripe": "Unripe / Not sweet",
    "ripe_slightly": "Slightly sweet",
    "ripe_sweet": "Sweet",
    "overripe": "Very sweet",
    "rotten": "Rotten / Spoiled",
}

ADVICE = {
    "unripe": {
        "status": "Unripe / Not sweet",
        "eat_within": "4-6 days (room temperature)",
        "best_for": ["Fried banana", "Boiled banana", "Banana chips"],
        "tip": "Put it in a paper bag with an apple or ripe banana to speed up ripening.",
    },
    "ripe_slightly": {
        "status": "Slightly sweet",
        "eat_within": "2-3 days",
        "best_for": ["Banana bread", "Pancakes", "Fried banana", "Smoothie"],
        "tip": "Good for cooking or baking because the texture is still firm.",
    },
    "ripe_sweet": {
        "status": "Sweet",
        "eat_within": "1-2 days",
        "best_for": ["Eat fresh", "Smoothie", "Cereal", "Milkshake"],
        "tip": "Store in the fridge to slow down ripening if you are not eating it today.",
    },
    "overripe": {
        "status": "Very sweet",
        "eat_within": "Today or tomorrow",
        "best_for": ["Smoothie", "Banana bread", "Milkshake"],
        "tip": "Eat soon, or peel and freeze it for later smoothies.",
    },
    "rotten": {
        "status": "Rotten / Spoiled",
        "eat_within": "Do not eat",
        "best_for": [],
        "tip": "This banana looks spoiled. Check for mold and bad smell. Do not consume.",
    },
}

ADVICE_NOT_BANANA = {
    "status": "Not a banana",
    "eat_within": "-",
    "best_for": [],
    "tip": "This photo does not look like a banana. Please upload a clear photo of a banana with plain background and even light.",
}

ADVICE_UNCERTAIN = {
    "status": "Not sure",
    "eat_within": "-",
    "best_for": [],
    "tip": "The model is not confident. Please retake the photo with better lighting and a plain background.",
}

# confidence below this -> 'uncertain' (ask user to retake)
CONF_THRESHOLD = 0.50


# ---------------------------------------------------------------------------
# Core analyzer
# ---------------------------------------------------------------------------
def analyze_cv_image(img):
    warnings = []

    # Glare and darkness checks are kept as soft warnings only
    if img.mean() < 60:
        warnings.append("The photo is too dark. Try a brighter spot.")

    # Compute embedding (576-d, L2-normalized)
    emb = embedding_dari_array(img).reshape(1, -1)

    # ---- Stage 0: is it a banana? ----
    dist, _ = nn.kneighbors(emb, n_neighbors=1)
    d = float(dist[0, 0])
    if d > THRESHOLD:
        return {
            "condition": "not_banana",
            "label": "Not a banana",
            "confidence": None,
            "distance": round(d, 3),
            "warnings": warnings,
            "advice": ADVICE_NOT_BANANA,
        }

    # ---- Stage 1: 5-class classification ----
    proba = clf.predict_proba(emb)[0]
    idx = int(np.argmax(proba))
    conf = float(proba[idx])
    cls = CLASSES[idx]

    # ---- Stage 2: low confidence -> ask to retake ----
    if conf < CONF_THRESHOLD:
        return {
            "condition": "uncertain",
            "label": "Not sure - please retake",
            "confidence": round(conf, 2),
            "distance": round(d, 3),
            "warnings": warnings,
            "advice": ADVICE_UNCERTAIN,
        }

    return {
        "condition": cls,
        "label": LABEL[cls],
        "confidence": round(conf, 2),
        "distance": round(d, 3),
        "warnings": warnings,
        "advice": ADVICE[cls],
    }


# ---------------------------------------------------------------------------
# Upload helper
# ---------------------------------------------------------------------------
def decode_upload(data):
    if len(data) > 10 * 1024 * 1024:
        return None, "Photo is too large (max 10 MB)."
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None, "The file is not a valid image."
    return img, None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img, err = decode_upload(await file.read())
    if err:
        return {"error": err}
    return analyze_cv_image(img)


MAX_COMPARE = 10

# classes considered "edible and ranked" for picking the sweetest
RANKED = ("ripe_slightly", "ripe_sweet", "overripe")


@app.post("/compareN")
async def compare_n(files: list[UploadFile] = File(...)):
    if len(files) > MAX_COMPARE:
        return {"error": f"Maximum {MAX_COMPARE} photos allowed."}
    if len(files) < 1:
        return {"error": "No photos provided."}

    results = []
    for i, f in enumerate(files, start=1):
        img, err = decode_upload(await f.read())
        if err:
            return {"error": f"Photo {i}: {err}"}
        r = analyze_cv_image(img)
        r["index"] = i
        results.append(r)

    valid = [r for r in results if r["condition"] in RANKED]
    not_banana = [r["index"] for r in results if r["condition"] == "not_banana"]
    uncertain = [r["index"] for r in results if r["condition"] == "uncertain"]
    rotten = [r["index"] for r in results if r["condition"] == "rotten"]
    unripe = [r["index"] for r in results if r["condition"] == "unripe"]

    best_idx = 0
    if not valid:
        summary = "No edible ripe bananas detected."
    else:
        # pick by class order (overripe > ripe_sweet > ripe_slightly),
        # tie-break by confidence
        rank = {c: i for i, c in enumerate(RANKED)}
        best_idx = max(
            valid,
            key=lambda r: (rank[r["condition"]], r["confidence"])
        )["index"]
        if len(valid) > 1:
            summary = f"Banana #{best_idx} is the sweetest and most ripe."
        else:
            summary = f"Banana #{best_idx} is the only edible ripe banana."

    if not_banana:
        ids = ", ".join(f"#{i}" for i in not_banana)
        summary += f" Photo(s) {ids} do not look like a banana - please retake."
    if uncertain:
        ids = ", ".join(f"#{i}" for i in uncertain)
        summary += f" Photo(s) {ids} are not clear enough - please retake."
    if rotten:
        ids = ", ".join(f"#{i}" for i in rotten)
        summary += f" Photo(s) {ids} look rotten - do not eat."
    if unripe:
        ids = ", ".join(f"#{i}" for i in unripe)
        summary += f" Photo(s) {ids} are still unripe."

    for r in results:
        r["is_best"] = (best_idx != 0 and r["index"] == best_idx)

    return {"bananas": results, "best": best_idx, "summary": summary}