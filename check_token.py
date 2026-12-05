"""Compare the GitHub token in local .env with the one Modal's secret gives the service.

Prints only length, the type prefix (ghp_ or gith) and a short hash -- never the token itself.

    set -a && source .env && set +a && python3 -m modal run check_token.py
"""
import hashlib
import os

import modal

app = modal.App("k8s-token-check")
image = modal.Image.debian_slim().pip_install("requests")


def fingerprint(t):
    return f"len={len(t)} prefix={t[:4]!r} sha={hashlib.sha256(t.encode()).hexdigest()[:8]}"


def github_status(t):
    import requests
    r = requests.post("https://api.github.com/graphql", json={"query": "{ viewer { login } }"},
                      headers={"Authorization": f"bearer {t}"}, timeout=30)
    return r.status_code


@app.function(image=image, secrets=[modal.Secret.from_name("k8s-router")])
def remote_check():
    t = os.environ.get("GITHUB_TOKEN", "")
    return fingerprint(t), github_status(t)


@app.local_entrypoint()
def main():
    t = os.environ.get("GITHUB_TOKEN", "")
    print("local .env :", fingerprint(t), "github", github_status(t))
    fp, status = remote_check.remote()
    print("modal secret:", fp, "github", status)
