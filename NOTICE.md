# Third-party models

The model files in this repository are redistributed unchanged in content. Only the format
was converted: the ONNX exports were made with Hugging Face `optimum`, and the NLLB weights
were split into safetensors shards. Each model keeps the license of its authors, and those
terms apply to its files, not the Apache-2.0 license of the code.

## unitary/multilingual-toxic-xlm-roberta

- Source: https://huggingface.co/unitary/multilingual-toxic-xlm-roberta
- Commit: `4ad6f5c104d9ce813a1a2f33cac0c5b579ef6ee5`
- Files: `huggingface/unitary/multilingual-toxic-xlm-roberta/` (original), `toxic_multilingual/` (ONNX)
- License: Apache License 2.0
- Authors: Unitary (Detoxify), https://github.com/unitaryai/detoxify

## facebook/nllb-200-distilled-600M

- Source: https://huggingface.co/facebook/nllb-200-distilled-600M
- Commit: `f8d333a098d19b4fd9a8b18f94170487ad3f821d`
- Files: `huggingface/facebook/nllb-200-distilled-600M/` (original, weights as safetensors
  shards), `translation/` (ONNX, Romanian source language set in the tokenizer)
- License: Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0),
  https://creativecommons.org/licenses/by-nc/4.0/. **Non-commercial use only.**
- Authors: Meta AI, NLLB Team, "No Language Left Behind: Scaling Human-Centered Machine
  Translation" (2022), https://arxiv.org/abs/2207.04672
- Changes: the format only. The weights were resharded into safetensors, and the ONNX
  decoder's external data was split into two files. Tensor values are unchanged.

## superb/wav2vec2-base-superb-er

- Source: https://huggingface.co/superb/wav2vec2-base-superb-er
- Commit: `441a7599c3b22107314dcbd9166621c5c83f2cc5`
- Files: `huggingface/superb/wav2vec2-base-superb-er/` (original), `voice_emotion/` (ONNX)
- License: Apache License 2.0
- Authors: SUPERB benchmark, https://superbbenchmark.org/

## Included without a stated license (private use only)

These models state no license on Hugging Face, so all rights stay with their authors.
Their files are kept here only because this repository is private. **Do not make this
repository public or share these files** without the authors' permission. Removing
`huggingface/cardiffnlp`, `huggingface/j-hartmann`, `sentiment_multilingual/` and
`emotion_multilingual/` is enough, because `deploy.py` downloads both models from the
source when their folders are missing.

- cardiffnlp/twitter-xlm-roberta-base-sentiment
  (https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment), commit
  `f2f1202b1bdeb07342385c3f807f9c07cd8f5cf8`. Files:
  `huggingface/cardiffnlp/twitter-xlm-roberta-base-sentiment/` (original),
  `sentiment_multilingual/` (ONNX)
- j-hartmann/emotion-english-distilroberta-base
  (https://huggingface.co/j-hartmann/emotion-english-distilroberta-base), commit
  `0e1cd914e3d46199ed785853e12b57304e04178b`. Files:
  `huggingface/j-hartmann/emotion-english-distilroberta-base/` (original),
  `emotion_multilingual/` (ONNX)
