# open-source-models

GPU inference services for open-source Hugging Face models, served as ONNX on
Kubeflow/KServe. Each model is its own service with its own port, so services
can be added, removed and scaled independently.

The repository contains both the **original Hugging Face files** (for reference and
re-export) and the **ONNX exports** the server loads, for every model whose license
allows redistribution. Models without a stated license are listed with their Hugging
Face link only: the deploy script downloads them and converts them to ONNX on the server.

| Port | Service | Model (URL name) | Hugging Face | License | In this repository |
|---|---|---|---|---|---|
| 7000 | `osm-toxic` | `toxic_multilingual` | [unitary/multilingual-toxic-xlm-roberta](https://huggingface.co/unitary/multilingual-toxic-xlm-roberta) | Apache-2.0 | original + ONNX |
| 7001 | `osm-sentiment` | `sentiment_multilingual` | [cardiffnlp/twitter-xlm-roberta-base-sentiment](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment) | none stated | link only, fetched at deploy |
| 7002 | `osm-emotion` | `emotion_multilingual` | [j-hartmann/emotion-english-distilroberta-base](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) | none stated | link only, fetched at deploy |
| 7003 | `osm-translation` | `translation` (Romanian → English) | [facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M) | CC-BY-NC-4.0 | original + ONNX |
| 7004 | `osm-voice` | `voice_emotion` | [superb/wav2vec2-base-superb-er](https://huggingface.co/superb/wav2vec2-base-superb-er) | Apache-2.0 | original + ONNX |

Model files keep the licenses of their authors (see [Licenses](#licenses)).
**NLLB-200 is licensed for non-commercial use only (CC-BY-NC-4.0).**

## Layout

```
huggingface/<org>/<model>/   original files from Hugging Face, at the pinned commit
<model>/                     ONNX export loaded by the server (one folder per model)
serving/                     model server: Java 21, Spring Boot, ONNX Runtime GPU (CUDA 12.5)
exporter/                    Docker image that converts a Hugging Face model to ONNX (optimum)
helm/open-source-models/     Helm chart: one KServe InferenceService per model, and the model list
deploy.py, undeploy.py       build + deploy over SSH, or on the server with --on-server
smoke-test.py                one real request to every deployed model
modelconfig.py               reads and validates the model list
```

Weights are stored with Git LFS (about 10 GB). To clone only the code, use
`GIT_LFS_SKIP_SMUDGE=1 git clone ...`, then `git lfs pull --include "toxic_multilingual/*"` for
what you need, or let the deploy download the models from Hugging Face.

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
# text classification (ports 7000-7002): a score per label
curl -s http://<server>:7000/v1/models/toxic_multilingual:predict \
  -H "Content-Type: application/json" -H "X-Api-Key: $MODEL_API_KEY" \
  -d '{"instances":[{"text":"Bună ziua!"}]}'
# {"predictions":[{"scores":{"toxic":0.05, ...}}]}

# translation Romanian -> English (port 7003)
curl -s http://<server>:7003/v1/models/translation:predict \
  -H "Content-Type: application/json" -H "X-Api-Key: $MODEL_API_KEY" \
  -d '{"instances":[{"text":"Mulțumesc pentru ajutor."}]}'
# {"predictions":[{"translatedText":"Thank you for your help."}]}

# emotion in speech (port 7004): WAV PCM, base64
curl -s http://<server>:7004/v1/models/voice_emotion:predict \
  -H "Content-Type: application/json" -H "X-Api-Key: $MODEL_API_KEY" \
  -d "{\"instances\":[{\"audioBase64\":\"$(base64 < sample.wav | tr -d '\n')\"}]}"

# health (no key needed): 200 once the model is loaded
curl -s http://<server>:7000/actuator/health
```

- Each request carries exactly one instance: at most 16,000 characters of text or
  4,000,000 characters of base64.
- `X-Api-Key` is required when the server has `MODEL_API_KEY` set. The chart always sets
  it from the `open-source-models-api` Secret. A wrong key gives 401.
- Each model runs up to `inference.maxConcurrency` inferences in parallel (default 4).
  Extra requests wait in a queue (`maxQueue` 64, `queueTimeout` 30s) and get 429 only
  when the queue is full or the wait times out.

## Run one model locally (no Kubernetes)

```bash
git lfs pull --include "toxic_multilingual/*"
docker build -t open-source-model-server .
docker run --rm -p 7000:8080 --gpus all \
  -e MODEL_NAME=toxic_multilingual -e MODEL_TYPE=text-classification -e MODEL_PATH=/models \
  -v "$PWD/toxic_multilingual:/models:ro" open-source-model-server
```

Without a GPU, drop `--gpus all` and add `-e GPU_REQUIRED=false`: ONNX Runtime then runs
on the CPU. Without `MODEL_API_KEY`, the server asks for no key.

## Deploy to Kubeflow / KServe

Requirements on the GPU server:

- Docker with the NVIDIA runtime;
- K3s or another Kubernetes, with KServe;
- Helm;
- a `nvidia` RuntimeClass;
- the target namespace (default `kubeflow-user-example-com`);
- free host ports 7000-7100.

No sudo is needed, because images go through a local registry container on `127.0.0.1:5000`.

```bash
python3 -m pip install pyyaml               # the scripts' only dependency
python3 deploy.py --list                    # validate and print the model list

# from a laptop: copies the repository to the server and deploys there
MODELS_REMOTE=user@gpu-server IMAGE_TAG=v1 python3 deploy.py

# on the server itself
IMAGE_TAG=v1 python3 deploy.py --on-server

# configuration change only: no rebuild, over the current release
MODELS_REMOTE=user@gpu-server IMAGE_TAG=v1 python3 deploy.py --deploy-only --skip-import

MODELS_REMOTE=user@gpu-server python3 undeploy.py --yes
```

What `deploy.py` does:

1. Copies the repository to `~/open-source-models/releases/<tag>` on the server.
   `MODELS_HOME` changes the base directory, and `huggingface/` is not copied.
2. Prepares the weights of every enabled model, taking the first that works:
   - real files from the checkout;
   - Git LFS pointers resolved from an earlier release by SHA256, as hardlinks that take
     no extra disk space;
   - an earlier export of the same source;
   - a fresh download from Hugging Face, converted to ONNX by `exporter/`.
3. Builds the server image (the build runs the tests) and checks the GPU.
4. Pushes the image to the local registry and creates the API key Secret if it is missing.
5. Runs `helm upgrade --install`, which creates, updates and deletes the services to
   match the model list.
6. Waits for every service to be Ready and runs `smoke-test.py`.

Environment variables:

| Variable | Meaning |
|---|---|
| `IMAGE_TAG` | release tag |
| `MODELS_REMOTE` | `user@host` of the GPU server |
| `MODELS_HOME` | base directory on the server (default `~/open-source-models`) |
| `NAMESPACE` | target namespace (default `kubeflow-user-example-com`) |
| `RELEASE` | Helm release (default `open-source-models`) |
| `IMAGE_REGISTRY` | default `localhost:5000`; empty means import into K3s containerd, which needs sudo |
| `HF_TOKEN` | gated models only |
| `KUBECONFIG` | default `/etc/rancher/k3s/k3s.yaml` |

Options: `--build-only`, `--deploy-only`, `--skip-import`, `--no-fetch`,
`--refetch <model>`, `--values <file>`.

Rollback: `helm rollback open-source-models -n <namespace> <revision>`.

## Adding, changing or removing a model

The model list is the `models:` section of `helm/open-source-models/values.yaml`:

```yaml
models:
  my_model:                        # model name in the URL and default folder
    type: text-classification      # text-classification | translation | audio-classification
    name: osm-my-model             # InferenceService name
    hostPort: 7005                 # unique, 7000-7100
    source: https://huggingface.co/<org>/<model>
    revision: "<commit>"           # pinned for a reproducible export (default main)
```

Then run `deploy.py`, which downloads and converts the model automatically. To remove a
model, set `enabled: false` and deploy again. Helm deletes the service and frees the port.

| Field | Meaning |
|---|---|
| `enabled` | `false` removes the service (default `true`) |
| `type` | `text-classification`, `translation` or `audio-classification` |
| `name` | InferenceService name; KServe builds `<name>-predictor-<namespace>`, at most 63 characters |
| `hostPort` | port on the server, unique, 7000-7100 |
| `source`, `revision` | Hugging Face link and commit, used when the files are missing |
| `sourceLanguage`, `targetLanguage` | translation only: NLLB codes (`ron_Latn`; default target `eng_Latn`) |
| `folder` | a folder other than the key (two services can share files) |
| `task` | `optimum` export task, when the type's default does not fit |
| `resources` | Kubernetes requests/limits other than the defaults |
| `expectLabels` | labels that `smoke-test.py` requires in the answer |

Environment files passed with `--values` are merged on top of the chart's values the way
Helm merges them. For example, `environments/my-server.yaml` could hold `externalHost`,
`nodeName`, `consumerNamespace` and your own model list. A model left out keeps the
chart's entry, and `enabled: false` or `<key>: null` removes it. The scripts compute the
merged list exactly like Helm.

Files each type needs in its folder:

| `type` | Files |
|---|---|
| `text-classification` | `model.onnx`, `tokenizer.json`, `config.json` |
| `translation` | `encoder_model.onnx`, `decoder_model.onnx` (+ external data), `tokenizer.json`, `config.json` |
| `audio-classification` | `model.onnx`, `config.json` |

## Development

```bash
mvn -f serving/pom.xml verify                               # needs JDK 21
helm lint helm/open-source-models --set image.tag=test,modelRoot=/models
```

The HTTP contract tests do not load weights and need no GPU.

## Licenses

- The code in this repository (everything except the model files) is under the Apache
  License 2.0; see [LICENSE](LICENSE).
- Model weights, tokenizers and configs keep the licenses of their authors.
  [NOTICE.md](NOTICE.md) lists the authors, sources, commits and license terms of each model.
