
from fastapi import FastAPI
from pydantic import BaseModel

from inference import translate_sentence, tokenize

app = FastAPI(
    title="Attention Visualizer API",
    description="English to French translation with Bahdanau Attention",
    version="1.0"
)


class TranslationRequest(BaseModel):
    sentence: str


@app.get("/")
def home():
    return {
        "message": "Attention Visualizer API is running!"
    }


@app.post("/translate")
def translate_api(request: TranslationRequest):

    if not request.sentence.strip():
        return {
            "error": "Please enter an English sentence"
        }

    translation, attention = translate_sentence(
        request.sentence
    )

    source_tokens = tokenize(request.sentence)[:39] + ["<EOS>"]

    return {
        "english": request.sentence,
        "french": translation,
        "source_tokens": source_tokens,
        "target_tokens": translation.split(),
        "attention_weights": attention.tolist()
    }
