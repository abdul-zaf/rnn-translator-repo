import os
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from RNN_translation import (
    Vocab, Encoder, AttentionDecoder,
    load_checkpoint, translate_beam, translate_greedy,
    DEFAULT_CONFIG
)

app = FastAPI(title="RNN Translator API")

# Load model at startup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT   = os.getenv("CHECKPOINT", "checkpoint.pt")

encoder = decoder = src_vocab = tgt_vocab = cfg = None

@app.on_event("startup")
def load_model():
    global encoder, decoder, src_vocab, tgt_vocab, cfg
    if not os.path.exists(CKPT):
        raise RuntimeError(f"Checkpoint not found: {CKPT}. Train the model first.")
    encoder, decoder, _, _, src_vocab, tgt_vocab, _, cfg = \
        load_checkpoint(CKPT, device)
    print(f"Model loaded from {CKPT}")

# Request / Response schemas 
class TranslateRequest(BaseModel):
    text: str
    mode: str = "beam"   # "beam" or "greedy"

class TranslateResponse(BaseModel):
    input: str
    translation: str
    mode: str

# Routes 
@app.get("/")
def root():
    return {"status": "ok", "message": "RNN Translator is running"}

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": encoder is not None}

@app.post("/translate", response_model=TranslateResponse)
def translate(req: TranslateRequest):
    if encoder is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    if req.mode == "beam":
        result = translate_beam(
            req.text, encoder, decoder,
            src_vocab, tgt_vocab, device,
            beam_width=cfg.get("beam_width", 3)
        )
    else:
        result = translate_greedy(
            req.text, encoder, decoder,
            src_vocab, tgt_vocab, device
        )

    return TranslateResponse(input=req.text, translation=result, mode=req.mode)