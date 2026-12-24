"""Acquire only inventoried dataset members from the local Downloads folder."""
import argparse
import hashlib
import json
import shutil
import stat
import tempfile
from pathlib import Path
from zipfile import ZipFile

BUFFER = 4 * 1024 * 1024


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract_member(archive, name, target, expected_bytes):
    matches = [member for member in archive.infolist() if member.filename == name]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {name}")
    member = matches[0]
    kind = stat.S_IFMT(member.external_attr >> 16)
    if kind not in (0, stat.S_IFREG) or member.is_dir() or member.file_size != expected_bytes:
        raise ValueError(f"Unexpected ZIP metadata for {name}")
    if target.exists():
        if not target.is_file() or target.is_symlink() or target.stat().st_size != expected_bytes:
            raise FileExistsError(target)
        with archive.open(member) as src:
            expected = hashlib.file_digest(src, "sha256").hexdigest()
        if sha(target) != expected:
            raise ValueError(f"Existing copy does not match the archive: {target}")
        return expected
    target.parent.mkdir(parents=True, exist_ok=True)
    checksum = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        staging = Path(temporary) / "member"
        with archive.open(member) as src, staging.open("xb") as dst:
            for chunk in iter(lambda: src.read(BUFFER), b""):
                checksum.update(chunk)
                dst.write(chunk)
        if staging.stat().st_size != expected_bytes:
            raise ValueError(f"Truncated ZIP member: {name}")
        staging.rename(target)
    return checksum.hexdigest()


def acquire(downloads, raw, metadata, selection):
    ibm = selection == "ibm-aml"
    source = downloads / ("archive (1).zip" if ibm else "dataset-20261223T060908Z-1-001.zip")
    before = source.stat()
    folder = raw / selection
    destination = folder / ("HI-Small_Trans.csv" if ibm else selection)
    raw.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(raw).free < (6 if selection == "tsocial" else 2) * 1024**3:
        raise OSError("Insufficient disk space for extraction")
    with ZipFile(source) as archive:
        inventory = {m.filename: {"bytes": m.file_size, "crc32": f"{m.CRC:08x}"}
                     for m in archive.infolist()}
        if ibm:
            digest = extract_member(archive, destination.name, destination, 475664283)
            nested = None
        else:
            zip_bytes, graph_bytes = {"tfinance": (78068255, 682904644),
                                      "tsocial": (744239223, 4110300257)}[selection]
            with tempfile.TemporaryDirectory(dir=raw) as temp:
                member = Path(temp) / f"{selection}.zip"
                nested_hash = extract_member(archive, f"dataset/{member.name}", member, zip_bytes)
                with ZipFile(member) as inner:
                    digest = extract_member(inner, selection, destination, graph_bytes)
                    nested = {"sha256": nested_hash, "member_crc32": f"{inner.getinfo(selection).CRC:08x}"}
    print(f"{selection} member verified {digest}", flush=True)
    archive_digest = sha(source)
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Source archive changed during acquisition")
    record = {"dataset": selection, "archive": source.name, "archive_bytes": before.st_size,
              "archive_sha256": archive_digest, "archive_inventory": inventory,
              "nested_archive": nested, "file": destination.as_posix(),
              "bytes": destination.stat().st_size, "sha256": digest}
    metadata.mkdir(parents=True, exist_ok=True)
    path = metadata / f"{selection}-acquisition.json"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=metadata, delete=False) as temp:
        json.dump(record, temp, indent=2)
        pending = Path(temp.name)
    pending.replace(path)
    print(path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("ibm-aml", "tfinance", "tsocial"))
    parser.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    args = parser.parse_args()
    acquire(args.downloads, Path("datasets/raw"), Path("datasets/metadata"), args.dataset)
