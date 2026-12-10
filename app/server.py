import json
from pathlib import Path

import torch
from flask import Flask, jsonify, request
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


@app.get("/accuracy")
def accuracy():
    return jsonify(metrics)


@app.post("/predict")
def predict():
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
    return jsonify(label=classes[index.item()], confidence=confidence.item())
