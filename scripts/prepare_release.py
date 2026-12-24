"""Audit and fingerprint the Git-eligible preview files without editing the index."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

MANIFEST = "RELEASE_MANIFEST.json"
VERSION = "v0.1.0-alpha"
MAX_BYTES = 1024 * 1024
FIXTURE_IMAGES = {"docs/screenshots/fixture-overview.png", "docs/screenshots/fixture-network.png"}
PRIVATE_ROOTS = {"artifacts", "results", "build", "dist"}
ARTIFACT_SUFFIXES = {".csv", ".parquet", ".sqlite", ".sqlite3", ".db", ".zip", ".gz", ".7z", ".pkl",
                     ".joblib", ".pt", ".pth", ".ckpt", ".safetensors", ".npy", ".npz", ".whl",
                     ".key", ".pem", ".p12", ".pfx", ".log", ".har", ".ipynb"}
PRIVATE_FILENAMES = {".npmrc", ".pypirc", ".netrc", ".git-credentials", "kaggle.json", "credentials.json"}
SECRET_SIGNATURES = (
    r"-----BEGIN (?:RSA |OPENSSH |EC |DSA |ENCRYPTED )?PRIVATE KEY-----",
    r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b",
    r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    r"\b(?:xox[baprs]-[A-Za-z0-9-]{20,}|sk-(?:proj-)?[A-Za-z0-9_-]{25,})\b",
    r"https?://[^/\s:@]+:[^/\s@]+@",
    r"(?i)(?:api[_-]?key|access[_-]?token|password|client[_-]?secret)\s*[:=]\s*[\"'][A-Za-z0-9_/+\-=]{24,}[\"']",
)


def entries(root: Path) -> list[str]:
    files = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=root)
    return sorted(set(files.decode("utf-8").split("\0")) - {"", MANIFEST})


def validate_screenshot(content: bytes) -> None:
    if not content.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Invalid PNG fixture")
    offset = 8
    while offset + 12 <= len(content):
        size = int.from_bytes(content[offset:offset+4], "big")
        chunk = content[offset+4:offset+8]
        offset += size + 12
        if offset > len(content) or chunk not in {b"IHDR", b"IDAT", b"IEND"}:
            raise ValueError("Fixture screenshot has an unexpected PNG chunk")
        if chunk == b"IEND" and offset == len(content):
            return
    raise ValueError("Fixture screenshot is incomplete")


def validated_inventory(root: Path) -> list[dict]:
    result = []
    for name in entries(root):
        path = root / name
        allowed_metadata = name.startswith("datasets/metadata/") and path.suffix == ".json"
        if (path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve())
                or name.split("/")[0] in PRIVATE_ROOTS or
                (name.startswith("datasets/") and not allowed_metadata)
                or path.suffix.lower() in ARTIFACT_SUFFIXES or path.name.lower() in PRIVATE_FILENAMES
                or (path.name.startswith(".env") and name != ".env.example")
                or path.stat().st_size > MAX_BYTES):
            raise ValueError(f"Unexpected file in release candidate: {name}")
        content = path.read_bytes()
        if name in FIXTURE_IMAGES:
            validate_screenshot(content)
        else:
            content = content.replace(b"\r\n", b"\n")
            source = content.decode("utf-8-sig")
            if any(re.search(pattern, source) for pattern in SECRET_SIGNATURES):
                raise ValueError(f"Potential credential in release candidate: {name}")
        result.append({"path": name, "bytes": len(content),
                       "sha256": hashlib.sha256(content).hexdigest()})
    return result


def manifest(root: Path) -> dict:
    files = validated_inventory(root)
    return {
        "release": VERSION, "python_distribution_version": "0.1.0a0", "license": "MIT",
        "status": "local source candidate pending approval", "manifest_self_hash_excluded": True, "text_hash_line_endings": "LF",
        "scope": "Code, configuration, aggregate benchmark summaries and synthetic fixture screenshots",
        "excluded": ["raw and processed research records", "trained checkpoints and predictions",
                     "private review state and logs", "environments and third-party dependencies"],
        "file_count": len(files), "total_bytes": sum(entry["bytes"] for entry in files),
        "files": files,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    output = root / MANIFEST
    candidate = manifest(root)
    if args.verify:
        if candidate != json.loads(output.read_text(encoding="utf-8")):
            raise SystemExit("Release manifest does not match candidate files")
    else:
        output.write_text(json.dumps(candidate, indent=2) + "\n", encoding="utf-8")
    print(f"{candidate['file_count']} files, {candidate['total_bytes']} bytes")
