"""Reads and validates the model list: the "models" section of the chart's values.yaml,
with environment values files merged on top exactly the way Helm merges them. Used by
deploy.py and smoke-test.py, so they see the same models Helm deploys."""
import re
import sys
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover - depends on the machine
    sys.exit("PyYAML is required: pip install pyyaml (Debian/Ubuntu: apt install python3-yaml, "
             "Alpine: apk add py3-yaml)")

ROOT = Path(__file__).resolve().parent
CHART_VALUES = ROOT / "helm" / "open-source-models" / "values.yaml"
PORT_RANGE = range(7000, 7101)
HF_SOURCE = re.compile(r"(?:https://huggingface\.co/)?([A-Za-z0-9][\w.-]*/[\w.-]+?)/?")
# Files each model type needs in its folder; the first one is the main ONNX graph.
REQUIRED_FILES = {
    "text-classification": ["model.onnx", "tokenizer.json", "config.json"],
    "translation": ["encoder_model.onnx", "decoder_model.onnx", "tokenizer.json", "config.json"],
    "audio-classification": ["model.onnx", "config.json"],
}


class ConfigError(Exception):
    pass


def huggingface_repo(settings):
    """'org/name' from the model's source (a huggingface.co link or a bare repo id), or None."""
    match = HF_SOURCE.fullmatch(settings.get("source") or "")
    return match.group(1) if match else None


def merge(base, override):
    """Helm's values merge: maps merge key by key, null deletes a key, anything else replaces."""
    result = dict(base)
    for key, value in override.items():
        if value is None:
            result.pop(key, None)
        elif isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = value
    return result


def merged_models(values_files=()):
    """The "models" map after merging the chart defaults with each values file in order."""
    values = {}
    for path in (CHART_VALUES, *values_files):
        try:
            loaded = yaml.safe_load(Path(path).read_text()) or {}
        except (OSError, yaml.YAMLError) as error:
            raise ConfigError(f"Cannot read {path}: {error}") from error
        if not isinstance(loaded, dict):
            raise ConfigError(f"{path}: must be a YAML mapping")
        values = merge(values, loaded)
    models = values.get("models") or {}
    if not isinstance(models, dict):
        raise ConfigError("models: must be a mapping of model name to settings")
    return models


def load(namespace=None, values_files=()):
    """Return {model: settings} for the enabled models, with 'folder' always filled in.

    Raises ConfigError listing every problem found, so a bad entry is reported before
    anything is built or deployed.
    """
    models = merged_models(values_files)
    problems, enabled, names, ports = [], {}, {}, {}
    # KServe builds the host "<name>-predictor-<namespace>", limited to 63 characters.
    max_name = 63 - len("-predictor-") - len(namespace) if namespace else 63
    for model, settings in models.items():
        if not isinstance(settings, dict):
            problems.append(f"{model}: must be an object")
            continue
        if not settings.get("enabled", True):
            continue
        settings = dict(settings, folder=settings.get("folder", model))
        if not re.fullmatch(r"[a-z0-9][a-z0-9_]*", model):
            problems.append(f"{model}: model key must be lowercase letters, digits and underscores")
        if settings.get("type") not in REQUIRED_FILES:
            problems.append(f"{model}: type must be one of {', '.join(REQUIRED_FILES)}")
        name = settings.get("name", "")
        if not re.fullmatch(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?", name):
            problems.append(f"{model}: name must be a DNS label (lowercase letters, digits, dashes)")
        elif len(name) > max_name:
            problems.append(f"{model}: name '{name}' has {len(name)} characters, the maximum"
                            f"{' in namespace ' + namespace if namespace else ''} is {max_name}")
        elif name in names:
            problems.append(f"{model}: name '{name}' is already used by {names[name]}")
        names.setdefault(name, model)
        port = settings.get("hostPort")
        if not isinstance(port, int) or port not in PORT_RANGE:
            problems.append(f"{model}: hostPort must be a number between "
                            f"{PORT_RANGE.start} and {PORT_RANGE.stop - 1}")
        elif port in ports:
            problems.append(f"{model}: hostPort {port} is already used by {ports[port]}")
        ports.setdefault(port, model)
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", settings["folder"]):
            problems.append(f"{model}: folder must be a plain directory name")
        if settings.get("source") and not huggingface_repo(settings):
            problems.append(f"{model}: source must be https://huggingface.co/<org>/<model> or <org>/<model>")
        for key in ("revision", "sourceLanguage", "task"):
            if key in settings and not re.fullmatch(r"[A-Za-z0-9_.-]+", str(settings[key])):
                problems.append(f"{model}: {key} must be a plain identifier")
        enabled[model] = settings
    if not enabled and not problems:
        problems.append("no enabled model")
    if problems:
        raise ConfigError("Invalid model list (models: in values.yaml):\n  " + "\n  ".join(problems))
    return enabled


def disabled_folders(values_files=()):
    """Folders of models switched off or removed; they need not be copied to the server."""
    models = merged_models(values_files)
    defaults = merged_models()
    # A model listed in the chart but deleted (null) by an environment file is unused too.
    models = {**{key: dict(value, enabled=False) for key, value in defaults.items() if key not in models
                 and isinstance(value, dict)}, **models}
    used = {s.get("folder", m) for m, s in models.items() if isinstance(s, dict) and s.get("enabled", True)}
    return sorted({s.get("folder", m) for m, s in models.items()
                   if isinstance(s, dict) and not s.get("enabled", True)} - used)
