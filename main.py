from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from typing import List, Dict
import uvicorn
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Vietnamese Sentiment Analysis API",
    description="API để phân tích sentiment của văn bản tiếng Việt",
    version="1.0.0",
)

MODEL = None
TOKENIZER = None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABEL_MAP = {0: "NEGATIVE", 1: "POSITIVE"}


class TextInput(BaseModel):
    text: str = Field(
        ..., min_length=1, max_length=1000, example="Thầy giảng bài rất hay và dễ hiểu"
    )


class BatchTextInput(BaseModel):
    texts: List[str] = Field(..., min_items=1, max_items=100)


class SentimentResponse(BaseModel):
    text: str
    sentiment: str
    confidence: float
    scores: Dict[str, float]
    processing_time: float


class BatchSentimentResponse(BaseModel):
    results: List[SentimentResponse]
    total_processing_time: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    timestamp: str


def load_model(model_path: str = "phobert-sentiment-model"):
    global MODEL, TOKENIZER

    try:
        logger.info(f"Loading model from {model_path}...")
        TOKENIZER = AutoTokenizer.from_pretrained(model_path)
        MODEL = AutoModelForSequenceClassification.from_pretrained(model_path)
        MODEL.to(DEVICE)
        MODEL.eval()
        logger.info(f"✅ Model loaded successfully on {DEVICE}")
    except Exception as e:
        logger.error(f"❌ Error loading model: {e}")
        raise


def predict_sentiment(text: str) -> Dict:
    start_time = datetime.now()

    inputs = TOKENIZER(
        text, return_tensors="pt", padding=True, truncation=True, max_length=256
    ).to(DEVICE)

    with torch.no_grad():
        outputs = MODEL(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

    pred_label = int(probs.argmax())
    confidence = float(probs[pred_label])

    processing_time = (datetime.now() - start_time).total_seconds()

    result = {
        "text": text,
        "sentiment": LABEL_MAP[pred_label],
        "confidence": confidence,
        "scores": {
            "NEGATIVE": float(probs[0]),
            "POSITIVE": float(probs[1]),
        },
        "processing_time": processing_time,
    }

    return result


@app.on_event("startup")
async def startup_event():
    load_model()


@app.get("/", response_model=HealthResponse)
async def root():
    return {
        "status": "healthy",
        "model_loaded": MODEL is not None,
        "device": str(DEVICE),
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    return {
        "status": "healthy",
        "model_loaded": True,
        "device": str(DEVICE),
        "timestamp": datetime.now().isoformat(),
    }


@app.post("/predict", response_model=SentimentResponse)
async def predict(input_data: TextInput):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        result = predict_sentiment(input_data.text)
        logger.info(
            f"Predicted: {result['sentiment']} (confidence: {result['confidence']:.3f})"
        )
        return result
    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchSentimentResponse)
async def predict_batch(input_data: BatchTextInput):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start_time = datetime.now()

    try:
        results = []
        for text in input_data.texts:
            result = predict_sentiment(text)
            results.append(result)

        total_time = (datetime.now() - start_time).total_seconds()

        logger.info(
            f"Batch prediction completed: {len(results)} texts in {total_time:.3f}s"
        )

        return {"results": results, "total_processing_time": total_time}
    except Exception as e:
        logger.error(f"Error during batch prediction: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/custom")
async def predict_custom(text: str):
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        result = predict_sentiment(text)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True, log_level="info")
