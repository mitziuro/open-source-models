"""Model server that runs the original Hugging Face files with PyTorch on CPU.

It answers the same API as the Java model server in serving/, so clients do not see which
one runs a model:

  POST /v1/models/<MODEL_NAME>:predict   {"instances":[{"text": "..."}]}
                                         {"instances":[{"audioBase64": "<WAV>"}]}
       text-classification  -> {"predictions":[{"scores":{"<label>": 0.97, ...}}]}
       translation          -> {"predictions":[{"translatedText": "..."}]}
       audio-classification -> {"predictions":[{"scores":{"<label>": 0.97, ...}}]}
  GET  /actuator/health, /actuator/health/readiness, /actuator/health/liveness

Scores follow the Java server: one logit -> sigmoid, several -> softmax, labels from
id2label in config.json. Translation is greedy (one beam) with the target language token
forced first, like the ONNX/Triton decoder, but with the KV cache of generate().

Environment (same names as serving/):
  MODEL_NAME, MODEL_TYPE (text-classification | translation | audio-classification),
  MODEL_PATH (folder with the original Hugging Face files, default /models),
  MODEL_SOURCE_LANGUAGE (default ron_Latn), MODEL_TARGET_LANGUAGE (default eng_Latn),
  MODEL_API_KEY, MODEL_MAX_CONCURRENCY (4), MODEL_MAX_QUEUE (64), MODEL_QUEUE_TIMEOUT (30s),
  MODEL_MAX_NEW_TOKENS (256, translation), MODEL_THREADS (PyTorch threads, default: all CPUs
  of the container).
"""
import base64
import hmac
import io
import logging
import os
import re
import threading
import wave

import numpy as np
import torch
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

log = logging.getLogger("transformers-server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

TARGET_SAMPLE_RATE = 16000
MAX_TEXT = 16000
MAX_AUDIO_BASE64 = 4000000


def duration_seconds(value):
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(ms|s|m)?\s*", value or "")
    if not match:
        raise ValueError(f"Invalid duration: {value!r} (expected e.g. 30s, 500ms, 1m)")
    number, unit = float(match.group(1)), match.group(2) or "s"
    return number / 1000 if unit == "ms" else number * 60 if unit == "m" else number


def probabilities(logits):
    logits = logits.double()
    return torch.sigmoid(logits) if logits.numel() == 1 else torch.softmax(logits, dim=-1)


def labelled(values, config):
    labels = {int(key): value for key, value in (config.id2label or {}).items()}
    return {labels.get(index, f"label_{index}"): float(value) for index, value in enumerate(values.tolist())}


def decode_wav_mono_16k(data):
    """WAV PCM -> mono float32 at 16 kHz, linear resampling (as WavAudioDecoder.java)."""
    try:
        with wave.open(io.BytesIO(data)) as wav:
            channels, width, rate = wav.getnchannels(), wav.getsampwidth(), wav.getframerate()
            raw = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError) as error:
        raise ValueError("Invalid audio or unsupported format (WAV PCM expected)") from error
    if width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        bytes3 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = bytes3[:, 0] | (bytes3[:, 1] << 8) | (bytes3[:, 2] << 16)
        values = np.where(values & 0x800000, values - 0x1000000, values)
        samples = values.astype(np.float32) / 8388608.0
    elif width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {width} bytes")
    frames = len(samples) // channels
    mono = samples[: frames * channels].reshape(frames, channels).mean(axis=1)
    if rate == TARGET_SAMPLE_RATE or len(mono) < 2:
        return mono.astype(np.float32)
    length = int(round(len(mono) * TARGET_SAMPLE_RATE / rate))
    positions = np.linspace(0, len(mono) - 1, num=max(length, 1))
    return np.interp(positions, np.arange(len(mono)), mono).astype(np.float32)


class TextClassifier:
    expects_audio = False

    def __init__(self, path):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()

    def predict(self, text, audio):
        inputs = self.tokenizer(text, truncation=True, max_length=512, return_tensors="pt")
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0]
        return {"scores": labelled(probabilities(logits), self.model.config)}


class Translator:
    expects_audio = False

    def __init__(self, path):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        source = os.environ.get("MODEL_SOURCE_LANGUAGE", "ron_Latn")
        target = os.environ.get("MODEL_TARGET_LANGUAGE", "eng_Latn")
        self.tokenizer = AutoTokenizer.from_pretrained(path, src_lang=source)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path).eval()
        self.target_id = self.tokenizer.convert_tokens_to_ids(target)
        if self.target_id == self.tokenizer.unk_token_id:
            raise ValueError(f"Unknown target language token {target}")
        self.max_new_tokens = int(os.environ.get("MODEL_MAX_NEW_TOKENS", "256"))

    def predict(self, text, audio):
        inputs = self.tokenizer(text, truncation=True, max_length=512, return_tensors="pt")
        with torch.inference_mode():
            output = self.model.generate(**inputs, forced_bos_token_id=self.target_id, num_beams=1,
                                         do_sample=False, max_new_tokens=self.max_new_tokens)
        return {"translatedText": self.tokenizer.decode(output[0], skip_special_tokens=True).strip()}


class AudioClassifier:
    expects_audio = True

    def __init__(self, path):
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
        self.extractor = AutoFeatureExtractor.from_pretrained(path)
        self.model = AutoModelForAudioClassification.from_pretrained(path).eval()

    def predict(self, text, audio):
        try:
            data = base64.b64decode(audio, validate=True)
        except ValueError as error:
            raise ValueError("audioBase64 is not valid base64") from error
        samples = decode_wav_mono_16k(data)
        inputs = self.extractor(samples, sampling_rate=TARGET_SAMPLE_RATE, return_tensors="pt")
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0]
        return {"scores": labelled(torch.softmax(logits.double(), dim=-1), self.model.config)}


MODELS = {"text-classification": TextClassifier, "translation": Translator,
          "audio-classification": AudioClassifier}


class Instance(BaseModel):
    text: str | None = Field(default=None, max_length=MAX_TEXT)
    audioBase64: str | None = Field(default=None, max_length=MAX_AUDIO_BASE64)


class Request(BaseModel):
    instances: list[Instance] = Field(min_length=1, max_length=1)


class Server:
    def __init__(self):
        self.name = os.environ["MODEL_NAME"]
        kind = os.environ.get("MODEL_TYPE", "text-classification")
        if kind not in MODELS:
            raise ValueError(f"Unknown MODEL_TYPE {kind!r}; expected one of {', '.join(MODELS)}")
        threads = os.environ.get("MODEL_THREADS")
        if threads:
            torch.set_num_threads(int(threads))
        self.api_key = os.environ.get("MODEL_API_KEY", "")
        self.permits = threading.BoundedSemaphore(max(1, int(os.environ.get("MODEL_MAX_CONCURRENCY", "4"))))
        self.max_queue = int(os.environ.get("MODEL_MAX_QUEUE", "64"))
        self.queue_timeout = duration_seconds(os.environ.get("MODEL_QUEUE_TIMEOUT", "30s"))
        self.waiting = 0
        self.lock = threading.Lock()
        self.model = None
        path = os.environ.get("MODEL_PATH", "/models")
        log.info("Loading %s (%s) from %s, %d PyTorch threads", self.name, kind, path, torch.get_num_threads())
        self.model = MODELS[kind](path)
        log.info("Model %s loaded", self.name)

    def acquire(self):
        with self.lock:
            if self.waiting >= self.max_queue:
                raise HTTPException(429, "Model busy")
            self.waiting += 1
        try:
            if not self.permits.acquire(timeout=self.queue_timeout):
                raise HTTPException(429, "Model busy")
        finally:
            with self.lock:
                self.waiting -= 1


server = Server()
app = FastAPI(title="open-source-models transformers server", docs_url=None, redoc_url=None, openapi_url=None)


@app.post("/v1/models/{name}:predict")
def predict(name: str, request: Request, x_api_key: str = Header(default="")):
    if server.api_key and not hmac.compare_digest(server.api_key.encode(), x_api_key.encode()):
        raise HTTPException(401)
    if name != server.name:
        raise HTTPException(404, "Model not loaded here")
    instance = request.instances[0]
    value = instance.audioBase64 if server.model.expects_audio else instance.text
    if value is None or not value.strip():
        raise HTTPException(400, "Missing model input")
    server.acquire()
    try:
        return {"predictions": [server.model.predict(instance.text, instance.audioBase64)]}
    except ValueError as error:
        raise HTTPException(400, "Invalid model input") from error
    finally:
        server.permits.release()


def up():
    return JSONResponse({"status": "UP"})


app.add_api_route("/actuator/health", up, methods=["GET"])
app.add_api_route("/actuator/health/readiness", up, methods=["GET"])
app.add_api_route("/actuator/health/liveness", up, methods=["GET"])
