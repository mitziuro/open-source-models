# open-source-models

A GPU model server for open-source Hugging Face models, plus the models themselves. Each
model runs as its own service (one container per model), so services can be added,
removed and scaled independently, e.g. as KServe InferenceServices on Kubeflow.

The repository contains both the **original Hugging Face files** (for reference,
re-export, and for vLLM/SGLang) and the **ONNX exports** (for ONNX Runtime and Triton), for
every model. Two of the models state no license on Hugging Face: read
[Licenses](#licenses) before you redistribute them.

| Model (URL name) | Hugging Face | License | In this repository |
|---|---|---|---|
| `toxic_multilingual` | [unitary/multilingual-toxic-xlm-roberta](https://huggingface.co/unitary/multilingual-toxic-xlm-roberta) | Apache-2.0 | original + ONNX |
| `sentiment_multilingual` | [cardiffnlp/twitter-xlm-roberta-base-sentiment](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment) | none stated | original + ONNX (private use only) |
| `emotion_multilingual` | [j-hartmann/emotion-english-distilroberta-base](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) | none stated | original + ONNX (private use only) |
| `translation` (Romanian → English) | [facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M) | CC-BY-NC-4.0 | original + ONNX |
| `voice_emotion` | [superb/wav2vec2-base-superb-er](https://huggingface.co/superb/wav2vec2-base-superb-er) | Apache-2.0 | original + ONNX |

Model files keep the licenses of their authors (see [Licenses](#licenses)).
**NLLB-200 is licensed for non-commercial use only (CC-BY-NC-4.0).**

## Layout

```
huggingface/<org>/<model>/   original files from Hugging Face, at the pinned commit
<model>/                     ONNX export loaded by the server (one folder per model)
serving/                     model server: Java 21, Spring Boot; runs the model with ONNX Runtime
                             GPU (CUDA 12.5), or is the API adapter in front of Triton/vLLM/SGLang
transformers/                Python server (FastAPI + PyTorch CPU) that runs the original
                             huggingface/ files directly, same API, no ONNX export
exporter/                    Docker image: converts a Hugging Face model to ONNX (optimum), and
                             builds the Triton greedy decoder of the translation model
Dockerfile                   image of the model server
```

Deployment tooling (Helm chart, scripts, environment configuration) is not part of this
repository: any setup that builds `Dockerfile` and runs one container per model works.

Weights are stored with Git LFS (about 13 GB). To clone only the code, use
`GIT_LFS_SKIP_SMUDGE=1 git clone ...`, then `git lfs pull --include "toxic_multilingual/*"` for
what you need, or download the models from Hugging Face and export them with `exporter/`.

GitHub LFS stores at most 2 GB per file, so two items differ in form, not in content,
from a plain export or download:

- `translation/decoder_model.onnx` keeps its weights in two external data files
  (`decoder_model.onnx_data`, `decoder_model_2.onnx_data`) instead of one 2.9 GB file.
  ONNX Runtime outputs are bit-identical to the single-file export.
- `huggingface/facebook/nllb-200-distilled-600M/` holds the weights as two
  `model-0000N-of-00002.safetensors` shards instead of the 2.46 GB `pytorch_model.bin`.
  The tensors are identical, and the folder loads with `AutoModelForSeq2SeqLM.from_pretrained`.

## API

```bash
# text classification: a score per label
curl -s http://<server>:7000/v1/models/toxic_multilingual:predict \
  -H "Content-Type: application/json" -H "X-Api-Key: $MODEL_API_KEY" \
  -d '{"instances":[{"text":"Bună ziua!"}]}'
# {"predictions":[{"scores":{"toxic":0.05, ...}}]}

# translation Romanian -> English
curl -s http://<server>:7003/v1/models/translation:predict \
  -H "Content-Type: application/json" -H "X-Api-Key: $MODEL_API_KEY" \
  -d '{"instances":[{"text":"Mulțumesc pentru ajutor."}]}'
# {"predictions":[{"translatedText":"Thank you for your help."}]}

# emotion in speech: WAV PCM, base64
curl -s http://<server>:7004/v1/models/voice_emotion:predict \
  -H "Content-Type: application/json" -H "X-Api-Key: $MODEL_API_KEY" \
  -d "{\"instances\":[{\"audioBase64\":\"$(base64 < sample.wav | tr -d '\n')\"}]}"

# health (no key needed): 200 once the model is loaded
curl -s http://<server>:7000/actuator/health
```

- Each request carries exactly one instance: at most 16,000 characters of text or
  4,000,000 characters of base64.
- `X-Api-Key` is required when the server has `MODEL_API_KEY` set. A wrong key gives 401.
- Each model runs up to `MODEL_MAX_CONCURRENCY` inferences in parallel (default 4).
  Extra requests wait in a queue (`MODEL_MAX_QUEUE` 64, `MODEL_QUEUE_TIMEOUT` 30s) and get
  429 only when the queue is full or the wait times out.

## Run one model locally

```bash
git lfs pull --include "toxic_multilingual/*"
docker build -t open-source-model-server .
docker run --rm -p 7000:8080 --gpus all \
  -e MODEL_NAME=toxic_multilingual -e MODEL_TYPE=text-classification -e MODEL_PATH=/models \
  -v "$PWD/toxic_multilingual:/models:ro" open-source-model-server
```

Without a GPU, drop `--gpus all` and add `-e GPU_REQUIRED=false`: ONNX Runtime then runs
on the CPU. Without `MODEL_API_KEY`, the server asks for no key.

## Inference runtimes: ONNX Runtime, Triton, vLLM, SGLang

The API above stays the same whatever runs the model. `MODEL_BACKEND` chooses it:

| `MODEL_BACKEND` | What runs the model | Model types | Files it needs |
|---|---|---|---|
| `onnx` (default) | ONNX Runtime inside the model server | all | the ONNX folder |
| `triton` | NVIDIA Triton (`onnxruntime` backend), KServe v2 HTTP protocol | all | the ONNX folder |
| `vllm` | vLLM `/classify` (raw logits, `use_activation: false`) | text-classification | `huggingface/<org>/<model>` |
| `sglang` | SGLang `--is-embedding`, `/v1/embeddings` returns the classifier logits | text-classification, XLM-RoBERTa only | `huggingface/<org>/<model>` |

With `triton`, `vllm` or `sglang` the model server is an adapter: it still reads the
tokenizer and `config.json` from `MODEL_PATH`, tokenizes, calls the runtime at
`MODEL_BACKEND_URL` (default `http://127.0.0.1:8000`, timeout `MODEL_BACKEND_TIMEOUT`,
default 60s) and turns its logits into the same scores (softmax, or sigmoid for a single
logit). The runtime is usually a second container in the same pod; the server's
`/actuator/health/readiness` is up only when the runtime answers.

Which runtime each model supports:

| Model | onnx | triton | vllm | sglang |
|---|---|---|---|---|
| `toxic_multilingual` (XLM-RoBERTa) | yes | yes | yes | yes |
| `sentiment_multilingual` (XLM-RoBERTa) | yes | yes | yes | yes |
| `emotion_multilingual` (DistilRoBERTa) | yes | yes | yes | no: SGLang has no `RobertaForSequenceClassification` |
| `translation` (NLLB, encoder-decoder) | yes | yes | no | no |
| `voice_emotion` (wav2vec2) | yes | yes | no | no |

Triton model repository, one per service (the files are the ONNX exports; hardlinks work):

```
model/1/model.onnx            text and audio classification: inputs input_ids,
model/config.pbtxt            attention_mask (or input_values), output logits
encoder/1/model.onnx          translation: last_hidden_state
decoder/1/model.onnx          translation: decoder_model.onnx with a greedy head,
decoder/1/decoder_model*.onnx_data   built by exporter/triton_decoder.py (output next_token)
```

with `config.pbtxt` = `backend: "onnxruntime"`, `max_batch_size: 0`, one `KIND_GPU`
instance. `triton_decoder.py` adds a Slice of the last position and an ArgMax to the
decoder, so only the next token id crosses HTTP instead of the full vocabulary logits; the
external weight files are referenced, not copied.

## Original models without ONNX: `transformers/`

`transformers/` is a second implementation of the same API in Python: it loads the
original files from `huggingface/<org>/<model>` with Hugging Face Transformers and runs
them with PyTorch on CPU. No ONNX export, no Triton, no GPU. One container per model, like
the Java server.

```bash
docker build -t spica-transformers-server transformers/
docker run --rm -p 8080:8080 \
  -v "$PWD/huggingface/unitary/multilingual-toxic-xlm-roberta:/models:ro" \
  -e MODEL_NAME=toxic_multilingual -e MODEL_TYPE=text-classification \
  -e MODEL_API_KEY=secret spica-transformers-server
```

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_NAME` | (required) | name in the URL, `/v1/models/<name>:predict` |
| `MODEL_TYPE` | (required) | `text-classification`, `translation` or `audio-classification` |
| `MODEL_PATH` | `/models` | folder with the original Hugging Face files |
| `MODEL_API_KEY` | empty (no check) | value expected in `X-Api-Key` |
| `MODEL_SOURCE_LANGUAGE` / `MODEL_TARGET_LANGUAGE` | `ron_Latn` / `eng_Latn` | translation languages (NLLB codes) |
| `MODEL_MAX_NEW_TOKENS` | `256` | translation output limit (greedy decoding) |
| `MODEL_THREADS` | PyTorch default | CPU threads used by one request |
| `MODEL_MAX_CONCURRENCY` / `MODEL_MAX_QUEUE` / `MODEL_QUEUE_TIMEOUT` | `4` / `64` / `30` s | parallel requests, waiting requests (HTTP 429 above it) |

Scores are the same as the ONNX exports (largest difference 0.0001 on the test
sentences), and the translations are identical. Measured on 24 CPU cores: classification
20 to 30 ms, voice emotion about 120 ms, translation of one sentence about 0.4 s with 12
threads (about 1.1 s with 4).

## Development

```bash
mvn -f serving/pom.xml verify                               # needs JDK 21
```

The tests (HTTP contract, the Triton binary protocol against a fake server) do not load
weights and need no GPU.

## Licenses

- The code in this repository (everything except the model files) is under the Apache
  License 2.0; see [LICENSE](LICENSE).
- Model weights, tokenizers and configs keep the licenses of their authors.
  [NOTICE.md](NOTICE.md) lists the authors, sources, commits and license terms of each model.
