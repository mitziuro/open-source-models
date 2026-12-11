#!/usr/bin/env python3
"""Remove the open-source-models Helm release; model files, images and the API secret are kept.

Run from a laptop it executes itself on the server over SSH; with --on-server it runs here.
Nothing is changed without --yes. Only the Python standard library is used.

Environment: MODELS_REMOTE (user@host, required unless --on-server), NAMESPACE (default
kubeflow-user-example-com), RELEASE (default open-source-models), KUBECONFIG.
"""
import argparse
import os
import re
import shlex
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--on-server", action="store_true", help="run here; skip SSH")
    parser.add_argument("--yes", action="store_true", help="confirm stopping the model APIs")
    args = parser.parse_args()

    remote = os.environ.get("MODELS_REMOTE", "")
    namespace = os.environ.get("NAMESPACE", "kubeflow-user-example-com")
    release = os.environ.get("RELEASE", "open-source-models")
    for value in (namespace, release):
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", value):
            sys.exit(2)

    if not args.yes:
        print(f"This stops the model APIs in Helm release {release}, namespace {namespace}.", file=sys.stderr)
        print("Rerun with --yes to confirm. Model files, images and API secret are preserved.", file=sys.stderr)
        sys.exit(2)

    if not args.on_server:
        if not remote:
            sys.exit("Set MODELS_REMOTE=user@gpu-server (or run on the server with --on-server)")
        # The script is sent over stdin, so it works without a checkout on the server.
        command = (f"NAMESPACE={shlex.quote(namespace)} RELEASE={shlex.quote(release)} "
                   "python3 - --on-server --yes")
        with open(__file__, "rb") as script:
            sys.exit(subprocess.run(["ssh", remote, command], stdin=script).returncode)

    os.environ.setdefault("KUBECONFIG", "/etc/rancher/k3s/k3s.yaml")
    try:
        subprocess.run(["helm", "uninstall", release, "-n", namespace, "--wait", "--timeout", "15m",
                        "--ignore-not-found"], check=True)
        # Confirm the release's KServe resources have been removed.
        selector = f"app.kubernetes.io/part-of=open-source-models,app.kubernetes.io/instance={release}"
        subprocess.run(["kubectl", "wait", "-n", namespace, "--for=delete",
                        "inferenceservices.serving.kserve.io", "-l", selector, "--timeout=300s"], check=True)
    except subprocess.CalledProcessError as error:
        print(f"Command failed ({error.returncode}): {' '.join(error.cmd)}", file=sys.stderr)
        sys.exit(error.returncode or 1)
    print(f"Removed release {release}. Model assets, images and open-source-models-api secret are preserved.")


if __name__ == "__main__":
    main()
