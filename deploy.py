#!/usr/bin/env python3
"""Build the model server image and deploy the models listed under "models:" in
helm/open-source-models/values.yaml to Kubeflow/KServe with Helm. To add, remove or change a
model, edit that list (or an environment values file) and run this script again: Helm
creates, updates and deletes the services to match.

Run from a laptop it copies the repository to the server and re-runs itself there;
with --on-server it does the work locally. Only the Python standard library is used.

--values adds environment values files (e.g. environments/my-server.yaml), merged on top of the chart's values.yaml the way Helm merges them, model list
included; the files are copied to the server with the release.

Environment:
  IMAGE_TAG       release tag (default: UTC timestamp); use a new one for every version
  MODELS_REMOTE   SSH target, user@host of the GPU server (required unless --on-server)
  MODELS_HOME     directory on the server for releases and caches (default ~/open-source-models)
  NAMESPACE       Kubernetes namespace (default kubeflow-user-example-com)
  RELEASE         Helm release name (default open-source-models)
  REMOTE_DIR      release directory on the server (default .../releases/<tag>)
  IMAGE_REGISTRY  registry K3s pulls from (default localhost:5000, no sudo needed);
                  set it to "" to import straight into K3s containerd (needs sudo)
  MODEL_SOURCE    directory holding the real weights when the checkout has Git LFS pointers;
                  on the server the other release directories are searched too (every file
                  is checked against the SHA256 in its pointer before it is used)
  HF_TOKEN        Hugging Face token, only for gated or private models

Model files are looked for, in order: real files in the checkout, Git LFS pointers resolved
from an earlier release, a folder exported earlier from the same Hugging Face source, and
finally a fresh export from the model's "source" setting (exporter/, on the server).
  KUBECONFIG      default /etc/rancher/k3s/k3s.yaml
"""
import argparse
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import modelconfig

ROOT = Path(__file__).resolve().parent
# On the server: releases/<tag> (one directory per deployed version) and hf-cache/.
MODELS_HOME = Path(os.environ.get("MODELS_HOME") or Path.home() / "open-source-models")
RELEASES = MODELS_HOME / "releases"
# Hugging Face downloads are cached here so a re-export does not download again.
HF_CACHE = MODELS_HOME / "hf-cache"
EXPORTER = ROOT / "exporter"
# Where external configuration files are placed inside a release directory.
CONFIG_DIR = ".env-config"
CHART = ROOT / "helm" / "open-source-models"
LOCAL_REGISTRY = "localhost:5000"
REGISTRY_CONTAINER = "osm-registry"
API_SECRET = "open-source-models-api"


def fail(message, code=1):
    print(message, file=sys.stderr)
    sys.exit(code)


def run(*command, quiet=False):
    """Run a command and stop the deployment if it fails."""
    subprocess.run([str(part) for part in command], check=True,
                   stdout=subprocess.DEVNULL if quiet else None)


def succeeds(*command):
    return subprocess.run([str(part) for part in command], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0


def output(*command):
    return subprocess.run([str(part) for part in command], check=True, stdout=subprocess.PIPE,
                          text=True).stdout


def settings():
    tag = os.environ.get("IMAGE_TAG") or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    config = {
        "tag": tag,
        "remote": os.environ.get("MODELS_REMOTE", ""),
        "namespace": os.environ.get("NAMESPACE", "kubeflow-user-example-com"),
        "release": os.environ.get("RELEASE", "open-source-models"),
        # Relative paths are relative to the SSH user's home directory on the server.
        "remote_dir": os.environ.get("REMOTE_DIR",
                                     f"{os.environ.get('MODELS_HOME') or 'open-source-models'}/releases/{tag}"),
        # Unset means the local registry; an explicitly empty value means "no registry".
        "registry": os.environ.get("IMAGE_REGISTRY", LOCAL_REGISTRY),
    }
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", config["tag"]):
        fail("Invalid IMAGE_TAG", 2)
    if not re.fullmatch(r"(/?[a-zA-Z0-9_.-]+/)*releases/[a-zA-Z0-9_.-]+", config["remote_dir"]) \
            or ".." in config["remote_dir"].split("/"):
        fail("Invalid versioned REMOTE_DIR: it must end in .../releases/<tag>", 2)
    if config["remote"] and not re.fullmatch(r"([a-zA-Z0-9_.-]+@)?[a-zA-Z0-9_.:-]+", config["remote"]):
        fail("Invalid MODELS_REMOTE", 2)
    for key in ("namespace", "release"):
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", config[key]):
            fail(f"Invalid {key.upper()}", 2)
    if not re.fullmatch(r"([a-zA-Z0-9.-]+(:[0-9]+)?)?", config["registry"]):
        fail("Invalid IMAGE_REGISTRY", 2)
    return config


def run_on_remote(config, models, args, values_files):
    """Copy the repository to the server and run this script there."""
    remote, remote_dir = config["remote"], config["remote_dir"]
    if not remote:
        fail("Set MODELS_REMOTE=user@gpu-server (or run on the server with --on-server)", 2)
    run("ssh", remote, f"mkdir -p {shlex.quote(remote_dir)}")
    # Git LFS pointers must never replace real weights already present in the release
    # directory: everything else is synced normally, pointers only where the file is missing
    # (the server then resolves them from MODEL_SOURCE).
    folders = sorted({settings["folder"] for settings in models.values()})
    pointers = [str(path.relative_to(ROOT)) for folder in folders
                for path in sorted((ROOT / folder).glob("*")) if is_lfs_pointer(path)]
    # huggingface/ holds the original (PyTorch) weights for reference; the server only needs ONNX.
    excludes = ["--exclude=.git/", "--exclude=serving/target/", "--exclude=.deploy/",
                "--exclude=__pycache__/", "--exclude=/huggingface/"]
    # Models switched off in the model list are not copied.
    excludes += [f"--exclude=/{folder}/" for folder in modelconfig.disabled_folders(values_files)]
    run("rsync", "-az", *excludes, *[f"--exclude=/{pointer}" for pointer in pointers],
        f"{ROOT}/", f"{remote}:{remote_dir}/")
    if pointers:
        print(f"{len(pointers)} model files are Git LFS pointers here; existing server copies are kept.")
        subprocess.run(["rsync", "-az", "--ignore-existing", "--files-from=-", f"{ROOT}/",
                        f"{remote}:{remote_dir}/"], input="\n".join(pointers), text=True, check=True)
    # Environment values files travel with the release, so the server deploys exactly the
    # configuration that was validated here.
    remote_names = [f"values-{index}.yaml" for index in range(1, len(values_files) + 1)]
    run("ssh", remote, f"rm -rf {shlex.quote(remote_dir)}/{CONFIG_DIR} && "
                       f"mkdir -p {shlex.quote(remote_dir)}/{CONFIG_DIR}")
    for source, name in zip(values_files, remote_names):
        run("rsync", "-a", source, f"{remote}:{remote_dir}/{CONFIG_DIR}/{name}")
    flags = ["--on-server"]
    for name in remote_names:
        flags += ["--values", f"{CONFIG_DIR}/{name}"]
    if args.deploy_only:
        flags.append("--deploy-only")
    if args.build_only:
        flags.append("--build-only")
    if args.skip_import:
        flags.append("--skip-import")
    if args.no_fetch:
        flags.append("--no-fetch")
    for model in args.refetch:
        flags += ["--refetch", model]
    # Forward only validated configuration, never credentials through command arguments.
    env = {"IMAGE_TAG": config["tag"], "NAMESPACE": config["namespace"], "RELEASE": config["release"]}
    if os.environ.get("MODELS_HOME"):
        env["MODELS_HOME"] = os.environ["MODELS_HOME"]
    if "IMAGE_REGISTRY" in os.environ:
        env["IMAGE_REGISTRY"] = config["registry"]
    if os.environ.get("MODEL_SOURCE"):
        if not re.fullmatch(r"/[a-zA-Z0-9_./-]+", os.environ["MODEL_SOURCE"]):
            fail("Invalid MODEL_SOURCE", 2)
        env["MODEL_SOURCE"] = os.environ["MODEL_SOURCE"]
    assignments = " ".join(f"{key}={shlex.quote(value)}" for key, value in env.items())
    command = f"cd {shlex.quote(remote_dir)} && {assignments} python3 deploy.py {' '.join(flags)}"
    sys.exit(subprocess.run(["ssh", "-t", remote, command]).returncode)


def is_lfs_pointer(path):
    if not path.is_file():
        return False
    with open(path, "rb") as stream:
        return b"git-lfs.github.com/spec" in stream.read(100)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def candidate_sources():
    """Directories that may already hold model files: MODEL_SOURCE, then other releases, newest first."""
    explicit = [Path(os.environ["MODEL_SOURCE"])] if os.environ.get("MODEL_SOURCE") else []
    others = []
    if RELEASES.is_dir():
        others = sorted((path for path in RELEASES.iterdir() if path.is_dir() and path.resolve() != ROOT),
                        key=lambda path: path.stat().st_mtime, reverse=True)
    return explicit + others


def link_or_copy(source, target):
    # Weights are mounted read-only and never changed in place, so releases can share one
    # copy on disk instead of duplicating gigabytes per tag.
    if target.exists() or target.is_symlink():
        target.unlink()
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def is_complete(folder, kind):
    return all((folder / name).is_file() and (folder / name).stat().st_size > 0
               and not is_lfs_pointer(folder / name) for name in modelconfig.REQUIRED_FILES[kind])


def export_key(settings):
    """What makes two exports interchangeable: same Hugging Face source and options."""
    return {"repo": modelconfig.huggingface_repo(settings), "revision": settings.get("revision", "main"),
            "type": settings["type"], "sourceLanguage": settings.get("sourceLanguage"),
            "task": settings.get("task")}


def matches_export(folder, settings):
    try:
        recorded = json.loads((folder / "source.json").read_text())
    except (OSError, ValueError):
        return False
    wanted = export_key(settings)
    if wanted["task"] is None:
        recorded = dict(recorded, task=None)
    return all(recorded.get(key) == value for key, value in wanted.items())


def resolve_pointers(folder, settings, sources):
    """Replace Git LFS pointers with SHA256-identical files from an earlier release."""
    for weight in sorted(folder.iterdir()):
        if not is_lfs_pointer(weight):
            continue
        expected = re.search(r"^oid sha256:([0-9a-f]{64})$", weight.read_text(), re.MULTILINE)
        for root in sources:
            candidate = root / settings["folder"] / weight.name
            if expected and candidate.is_file() and not is_lfs_pointer(candidate) \
                    and sha256(candidate) == expected.group(1):
                link_or_copy(candidate, weight)
                break
        else:
            return False
    return True


def reuse_export(folder, settings, sources):
    """Link a folder exported earlier from the same Hugging Face source and options."""
    for root in sources:
        candidate = root / settings["folder"]
        if candidate.is_dir() and matches_export(candidate, settings) and is_complete(candidate, settings["type"]):
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True)
            for path in candidate.iterdir():
                if path.is_file():
                    link_or_copy(path, folder / path.name)
            print(f"Reused {settings['folder']} exported earlier in {root.name}")
            return True
    return False


def exporter_image():
    """Build the exporter image once per version of its files."""
    digest = hashlib.sha256()
    for path in sorted(EXPORTER.iterdir()):
        if path.is_file():
            digest.update(path.name.encode() + path.read_bytes())
    image = f"open-source-model-exporter:{digest.hexdigest()[:12]}"
    if not succeeds("docker", "image", "inspect", image):
        run("docker", "build", "-t", image, EXPORTER)
    return image


def export_from_huggingface(model, settings):
    repo = modelconfig.huggingface_repo(settings)
    folder = ROOT / settings["folder"]
    print(f"Downloading {model} from https://huggingface.co/{repo} and exporting it to ONNX ...")
    HF_CACHE.mkdir(parents=True, exist_ok=True)
    command = ["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
               "-e", "HOME=/tmp", "-e", "HF_HOME=/hf-cache", "-v", f"{HF_CACHE}:/hf-cache",
               "-v", f"{ROOT}:/release"]
    if os.environ.get("HF_TOKEN"):
        command += ["-e", "HF_TOKEN"]  # passed from the environment, never on the command line
    command += [exporter_image(), "--repo", repo, "--revision", settings.get("revision", "main"),
                "--type", settings["type"], "--out", f"/release/{settings['folder']}"]
    if settings.get("sourceLanguage"):
        command += ["--source-language", settings["sourceLanguage"]]
    if settings.get("task"):
        command += ["--task", settings["task"]]
    run(*command)
    if not folder.is_dir():
        fail(f"Export of {model} produced no folder {folder}")


def prepare_models(models, fetch=True, refetch=()):
    """Make sure every enabled model has its files in this release, downloading if needed."""
    sources = candidate_sources()
    for model, settings in models.items():
        folder = ROOT / settings["folder"]
        has_source = modelconfig.huggingface_repo(settings) is not None
        if model in refetch:
            if not has_source:
                fail(f"--refetch {model}: it has no Hugging Face source")
            export_from_huggingface(model, settings)
        elif folder.is_dir() and is_complete(folder, settings["type"]):
            pass
        elif folder.is_dir() and resolve_pointers(folder, settings, sources) and is_complete(folder, settings["type"]):
            pass
        elif has_source and reuse_export(folder, settings, sources):
            pass
        elif not has_source:
            fail(f"Model {model}: files missing in {folder} and no \"source\" in its settings to download "
                 "them from; run git lfs pull or add the Hugging Face link")
        elif not fetch:
            fail(f"Model {model}: files missing in {folder}; rerun without --no-fetch to download them")
        else:
            export_from_huggingface(model, settings)
        for required in modelconfig.REQUIRED_FILES[settings["type"]]:
            path = folder / required
            if not path.is_file() or path.stat().st_size == 0 or is_lfs_pointer(path):
                fail(f"Model {model} ({settings['type']}): missing {path}")


def publish_image(config, image, do_import):
    """Hand the image to K3s and return the (repository, pullPolicy) the chart must use."""
    registry, tag = config["registry"], config["tag"]
    if registry:
        # A localhost registry needs no sudo: containerd pulls from localhost over plain HTTP.
        repository = f"{registry}/open-source-model-server"
        if do_import:
            running = output("docker", "ps", "--format", "{{.Names}}").split()
            if registry == LOCAL_REGISTRY and REGISTRY_CONTAINER not in running:
                if not succeeds("docker", "start", REGISTRY_CONTAINER):
                    run("docker", "run", "-d", "--name", REGISTRY_CONTAINER, "--restart", "unless-stopped",
                        "-p", "127.0.0.1:5000:5000", "-v", "osm-registry-data:/var/lib/registry",
                        "registry:2")
            run("docker", "tag", image, f"{repository}:{tag}")
            run("docker", "push", f"{repository}:{tag}")
        return repository, "IfNotPresent"
    # No registry: import straight into the K3s containerd store, which requires sudo.
    if do_import:
        archive = ROOT / ".deploy" / "image.tar"
        run("docker", "save", image, "-o", archive)
        try:
            run("sudo", "k3s", "ctr", "images", "import", archive)
        finally:
            archive.unlink(missing_ok=True)
    return "dev.local/open-source-model-server", "Never"


def ensure_api_secret(namespace):
    if succeeds("kubectl", "get", "secret", API_SECRET, "-n", namespace):
        return
    key_file = ROOT / ".deploy" / "model-api-key"
    descriptor = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        stream.write(secrets.token_hex(32))
    run("kubectl", "create", "secret", "generic", API_SECRET, "-n", namespace,
        f"--from-file=api-key={key_file}")


def deploy_on_server(config, models, args, values_files):
    os.environ.setdefault("KUBECONFIG", "/etc/rancher/k3s/k3s.yaml")
    tag, namespace, release = config["tag"], config["namespace"], config["release"]
    image = f"dev.local/open-source-model-server:{tag}"

    prepare_models(models, fetch=not args.no_fetch, refetch=set(args.refetch))
    if not args.deploy_only:
        run("docker", "build", "-t", image, ROOT)
    if args.build_only:
        print(f"Built {image}. Deploy: IMAGE_TAG={tag} python3 {ROOT}/deploy.py --on-server --deploy-only")
        return

    # Do not touch the running release when new GPU containers cannot start.
    run("docker", "run", "--rm", "--gpus", "all", "--entrypoint", "nvidia-smi", image, quiet=True)
    run("kubectl", "get", "namespace", namespace, quiet=True)
    run("kubectl", "get", "crd", "inferenceservices.serving.kserve.io", quiet=True)
    (ROOT / ".deploy").mkdir(exist_ok=True)

    repository, pull_policy = publish_image(config, image, not args.skip_import)
    ensure_api_secret(namespace)

    values = (f"image.tag={tag},image.repository={repository},"
              f"image.pullPolicy={pull_policy},modelRoot={ROOT}")
    # The chart's values.yaml holds the default model list; environment files are merged on
    # top by Helm, which creates, updates and deletes InferenceServices to match.
    value_args = [arg for path in values_files for arg in ("-f", path)]
    run("helm", "lint", CHART, *value_args, "--set-string", values)
    run("helm", "upgrade", "--install", release, CHART, "-n", namespace,
        *value_args, "--set-string", values, "--wait", "--timeout", "15m")

    # Helm --wait alone does not wait for readiness of custom resources.
    # Wait for the services the model list asks for; ones removed from it are deleted by Helm.
    names = [settings["name"] for settings in models.values()]
    for name in names:
        run("kubectl", "wait", "-n", namespace, "--for=condition=Ready",
            f"inferenceservice/{name}", "--timeout=900s")
        run("kubectl", "rollout", "status", "-n", namespace,
            f"deployment/{name}-predictor", "--timeout=900s")

    run(sys.executable, ROOT / "smoke-test.py", "--host", "127.0.0.1", "--namespace", namespace,
        *[arg for path in values_files for arg in ("--values", path)])
    print(f"All {len(names)} GPU model services are ready in {namespace} (image {repository}:{tag}).")
    print(f"Rollback: helm rollback {release} -n {namespace} <revision>")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--on-server", action="store_true", help="run here; skip SSH and rsync")
    parser.add_argument("--build-only", action="store_true", help="prepare weights and image, do not deploy")
    parser.add_argument("--deploy-only", action="store_true", help="reuse an existing image, do not build")
    parser.add_argument("--skip-import", action="store_true", help="the image is already available to K3s")
    parser.add_argument("--list", action="store_true", help="validate the model list, print it and exit")
    parser.add_argument("--no-fetch", action="store_true",
                        help="never download from Hugging Face; fail if model files are missing")
    parser.add_argument("--refetch", action="append", default=[], metavar="MODEL",
                        help="download and export this model again from Hugging Face (repeatable)")
    parser.add_argument("--values", type=Path, action="append", default=[],
                        help="environment values file merged on top of the chart's values.yaml (repeatable)")
    args = parser.parse_args()
    if args.build_only and args.deploy_only:
        parser.error("--build-only and --deploy-only exclude each other")
    config = settings()
    values_files = [path.resolve() for path in args.values]
    for path in values_files:
        if not path.is_file():
            fail(f"Configuration file not found: {path}", 2)
    try:
        models = modelconfig.load(config["namespace"], values_files)
    except modelconfig.ConfigError as error:
        fail(str(error), 2)
    unknown = set(args.refetch) - set(models)
    if unknown:
        fail(f"--refetch: not an enabled model: {', '.join(sorted(unknown))}", 2)
    if args.list:
        for model, entry in models.items():
            repo = modelconfig.huggingface_repo(entry)
            link = f"https://huggingface.co/{repo}" if repo else "-"
            print(f"{entry['hostPort']}  {entry['name']:<28} {entry['type']:<21} {model:<24} {link}")
        return
    try:
        if args.on_server:
            deploy_on_server(config, models, args, values_files)
        else:
            run_on_remote(config, models, args, values_files)
    except subprocess.CalledProcessError as error:
        fail(f"Command failed ({error.returncode}): {' '.join(map(str, error.cmd))}", error.returncode or 1)


if __name__ == "__main__":
    main()
