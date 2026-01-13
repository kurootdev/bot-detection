import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import DistilBertTokenizer

from src.models.bert_model import BotDetector

app = FastAPI()

# -------------------------
# Load model & tokenizer
# -------------------------
DEVICE = torch.device("cpu")

tokenizer = DistilBertTokenizer.from_pretrained(
    "distilbert-base-uncased"
)

model = BotDetector()
model.load_state_dict(
    torch.load("model.pth", map_location=DEVICE)
)
model.to(DEVICE)
model.eval()


# -------------------------
# Request schema
# -------------------------
class CommentRequest(BaseModel):
    comment: str


# -------------------------
# Routes
# -------------------------
@app.get("/")
def root():
    return {"status": "Bot Detection API is running"}


@app.post("/predict")
def predict(req: CommentRequest):
    inputs = tokenizer(
        req.comment,
        truncation=True,
        padding="max_length",
        max_length=64,
        return_tensors="pt"
    )

    with torch.no_grad():
        logits = model(
            inputs["input_ids"].to(DEVICE),
            inputs["attention_mask"].to(DEVICE),
        )

        prob = torch.sigmoid(logits).item()

    return {"bot_probability": round(prob, 4)}
