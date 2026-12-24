"""Acquire the exact official Elliptic++ release identified by Git LFS hashes."""
import json
import shutil
import sys
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from scripts.acquire_phase2 import extract_member, sha


def acquire(archive: Path, raw: Path, inventory: Path, record: Path):
    expected = {PurePosixPath(path).name: value for path, value in
                json.loads(inventory.read_text(encoding="utf-8"))["elliptic_plus"]["pointers"].items()}
    raw.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(raw.parent).free < 3 * 1024**3:
        raise OSError("At least 3 GiB free required to stage Elliptic++")
    with ZipFile(archive) as package:
        names = {member.filename for member in package.infolist()}
        required = {f"Elliptic++ Dataset/{name}" for name in expected}
        if not required <= names:
            raise ValueError("Expected official Elliptic++ CSV members missing")
        items = {}
        for name, info in expected.items():
            remote = f"Elliptic++ Dataset/{name}"
            member = package.getinfo(remote)
            with package.open(member) as handle:
                if b"," not in handle.readline(4096) or b"," not in handle.readline(4096):
                    raise ValueError(f"{name} does not contain CSV data")
            digest = extract_member(package, remote, raw / name, info["expected_bytes"])
            if digest != info["expected_sha256"]:
                raise ValueError(f"{name} does not match the publisher Git LFS SHA-256")
            items[name] = {"bytes": member.file_size, "crc32": f"{member.CRC:08x}", "sha256": digest}
            print(name, "publisher hash matched", flush=True)
    result = {"source": "https://github.com/git-disl/EllipticPlusPlus", "archive": archive.name,
              "archive_sha256": sha(archive), "publisher_lfs_hash_match": True, "files": items}
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    acquire(
        Path(sys.argv[1]),
        Path("datasets/raw/elliptic-plus"),
        Path("docs/audits/datasets/phase2_manifest.json"),
        Path("datasets/metadata/elliptic-plus-acquisition.json"),
    )
