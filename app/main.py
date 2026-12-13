import io
import json
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import models, transforms

HERE = Path(__file__).parent
METRICS = json.loads((HERE / "metrics.json").read_text())

ckpt = torch.load(HERE / "model.pt", map_location="cpu")
CLASSES = ckpt["classes"]
model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(ckpt["state_dict"])
model.eval()

# identical to EVAL_TF in kaggle/train.py
TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = FastAPI(title="Food-101 classifier")


@app.get("/accuracy")
def accuracy():
    return METRICS


@app.post("/predict")
def predict(image: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(image.file.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "not a readable image")
    with torch.inference_mode():
        prob = model(TF(img).unsqueeze(0)).softmax(1)[0]
    conf, idx = prob.max(0)
    return {"label": CLASSES[int(idx)], "confidence": round(float(conf), 4)}
