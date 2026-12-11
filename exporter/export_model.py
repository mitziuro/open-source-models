"""Export one Hugging Face model to the ONNX files open-source-model-server expects.

Runs inside the exporter image. Writes to <out>.partial and renames it to <out> only
when everything succeeded, so a failed export never leaves a half-written model.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi
from optimum.exporters.onnx import main_export
from transformers import AutoFeatureExtractor, AutoTokenizer

# Optimum task per model type: translation without past key values, since the server
# runs the plain decoder (decoder_model.onnx) step by step.
TASKS = {
    "text-classification": "text-classification",
    "translation": "text2text-generation",
    "audio-classification": "audio-classification",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--type", required=True, choices=sorted(TASKS))
    parser.add_argument("--task")
    parser.add_argument("--source-language")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    token = os.environ.get("HF_TOKEN") or None

    commit = HfApi().model_info(args.repo, revision=args.revision, token=token).sha
    work = args.out.with_name(args.out.name + ".partial")
    shutil.rmtree(work, ignore_errors=True)
    task = args.task or TASKS[args.type]
    print(f"Exporting {args.repo}@{commit} ({task}) ...", flush=True)
    main_export(args.repo, output=work, task=task, revision=commit, token=token, do_validation=False)

    if args.type == "audio-classification":
        AutoFeatureExtractor.from_pretrained(args.repo, revision=commit, token=token).save_pretrained(work)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.repo, revision=commit, token=token)
        if not tokenizer.is_fast:
            sys.exit(f"{args.repo} has no fast tokenizer (tokenizer.json); the Java server cannot load it")
        if args.source_language:
            # NLLB-style tokenizers prepend the source language token; fix it at export time.
            tokenizer.src_lang = args.source_language
        tokenizer.save_pretrained(work)

    import optimum, transformers  # noqa: E401 - versions recorded for reproducibility
    (work / "source.json").write_text(json.dumps({
        "repo": args.repo, "revision": args.revision, "commit": commit, "type": args.type,
        "task": task, "sourceLanguage": args.source_language,
        "transformers": transformers.__version__, "optimum": optimum.__version__ if hasattr(optimum, "__version__") else None,
    }, indent=2) + "\n")
    shutil.rmtree(args.out, ignore_errors=True)
    work.rename(args.out)
    print(f"Exported to {args.out}", flush=True)


if __name__ == "__main__":
    main()
