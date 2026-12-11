#!/usr/bin/env python3
"""Send one real request to every enabled model in the values files; never print the API key."""
import argparse
import base64
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
import wave

import modelconfig

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--host", default="127.0.0.1", help="server address (default 127.0.0.1, i.e. run on the server)")
parser.add_argument("--namespace", default="kubeflow-user-example-com")
parser.add_argument("--only", action="append", metavar="MODEL", help="test only this model (repeatable)")
parser.add_argument("--values", action="append", default=[], help="environment values file merged on top of the chart values (repeatable)")
args = parser.parse_args()

try:
    models = modelconfig.load(args.namespace, args.values)
except modelconfig.ConfigError as error:
    sys.exit(str(error))
if args.only:
    unknown = set(args.only) - set(models)
    if unknown:
        sys.exit(f"Not an enabled model: {', '.join(sorted(unknown))}")
    models = {model: models[model] for model in args.only}

key = os.environ.get("MODEL_API_KEY")
if not key:
    raw = subprocess.check_output([
        "kubectl", "get", "secret", "open-source-models-api", "-n", args.namespace,
        "-o", "jsonpath={.data.api-key}"])
    key = base64.b64decode(raw).decode().strip()

audio = io.BytesIO()
with wave.open(audio, "wb") as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(16000)
    wav.writeframes(b"\0\0" * 32000)
INPUTS = {
    "text-classification": {"text": "Bună ziua, mulțumesc pentru ajutor!"},
    "translation": {"text": "Bună ziua, mulțumesc pentru ajutor!"},
    "audio-classification": {"audioBase64": base64.b64encode(audio.getvalue()).decode()},
}

for name, settings in models.items():
    port, kind = settings["hostPort"], settings["type"]
    url = f"http://{args.host}:{port}/v1/models/{name}:predict"
    request = urllib.request.Request(url, data=json.dumps({"instances": [INPUTS[kind]]}).encode(),
        headers={"Content-Type": "application/json", "X-Api-Key": key})
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.load(response)["predictions"][0]
    if kind == "translation":
        assert isinstance(result.get("translatedText"), str) and result["translatedText"].strip(), name
    else:
        scores = result["scores"]
        assert scores and all(isinstance(v, (float, int)) and 0 <= v <= 1 for v in scores.values()), name
        for label in settings.get("expectLabels", []):
            assert label in scores, f"{name}: label {label} missing from {sorted(scores)}"
    print(f"PASS {name} port={port} latency_ms={int((time.monotonic()-start)*1000)}")
