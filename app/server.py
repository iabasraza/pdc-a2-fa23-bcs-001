import json
import time
from pathlib import Path

import torch
from flask import Flask, jsonify, request, send_file
from PIL import Image, ImageOps
from torchvision import models

artifacts = Path("/artifacts")
metrics = json.loads((artifacts / "metrics.json").read_text())
checkpoint = torch.load(artifacts / "model.pt", map_location="cpu", weights_only=True)
classes = checkpoint["classes"]
if checkpoint["metrics"] != metrics or len(set(classes)) != 101:
    raise ValueError("Packaged model and metrics do not match")
model = models.resnet50(num_classes=len(classes))
model.load_state_dict(checkpoint["state_dict"])
model.eval()
preprocess = models.ResNet50_Weights.IMAGENET1K_V2.transforms()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
benchmark = json.loads((Path(__file__).parent / "training_benchmark.json").read_text())


@app.get("/")
def home():
    return send_file(Path(__file__).parent / "index.html")


@app.get("/model-info")
def model_info():
    return jsonify(metrics=metrics, training_benchmark=benchmark)


@app.errorhandler(413)
def too_large(error):
    return jsonify(error="Upload an image smaller than 16 MB"), 413


@app.get("/accuracy")
def accuracy():
    return jsonify(metrics)


@app.post("/predict")
def predict():
    started = time.perf_counter()
    upload = request.files.get("image")
    if upload is None:
        return jsonify(error="Submit a multipart file named image"), 400
    try:
        with Image.open(upload.stream) as image:
            if image.width * image.height > 25_000_000:
                return jsonify(error="Image is too large"), 400
            tensor = preprocess(ImageOps.exif_transpose(image).convert("RGB")).unsqueeze(0)
    except (OSError, ValueError, Image.DecompressionBombError):
        return jsonify(error="Invalid image"), 400
    with torch.inference_mode():
        confidence, index = model(tensor).softmax(1)[0].max(0)
    response = jsonify(label=classes[index.item()], confidence=confidence.item())
    response.headers["X-Prediction-Time-Ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
    return response
