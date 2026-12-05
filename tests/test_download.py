import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from my_assistant.data.download import download_massive, sha256_file

MEMBER = "1.1/data/es-ES.jsonl"
CONTENT = b'{"utt": "hola", "intent": "general_greet", "partition": "train"}\n'
SHA = hashlib.sha256(CONTENT).hexdigest()


def _make_tar(path: Path, member: str = MEMBER, content: bytes = CONTENT) -> None:
    """Crea un tarball .tar.gz con un único fichero."""
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo(member)
        info.size = len(content)
        tar.addfile(info, io.BytesIO(content))


class _FakeFetch:
    """Sustituye a la descarga real: copia un tarball local y cuenta las llamadas."""

    def __init__(self, **tar_kwargs):
        self.calls = 0
        self.tar_kwargs = tar_kwargs

    def __call__(self, url: str, target: Path) -> None:
        self.calls += 1
        _make_tar(target, **self.tar_kwargs)


def test_download_extracts_and_verifies(tmp_path):
    dest = tmp_path / "raw" / "es-ES.jsonl"
    fetch = _FakeFetch()
    assert download_massive(dest, sha256=SHA, fetch=fetch) == dest
    assert dest.read_bytes() == CONTENT
    assert sha256_file(dest) == SHA
    assert fetch.calls == 1


def test_download_is_idempotent(tmp_path):
    dest = tmp_path / "es-ES.jsonl"
    fetch = _FakeFetch()
    download_massive(dest, sha256=SHA, fetch=fetch)
    download_massive(dest, sha256=SHA, fetch=fetch)
    assert fetch.calls == 1
    download_massive(dest, sha256=SHA, fetch=fetch, force=True)
    assert fetch.calls == 2


def test_download_replaces_corrupt_file(tmp_path):
    dest = tmp_path / "es-ES.jsonl"
    dest.write_bytes(b"corrupto")
    download_massive(dest, sha256=SHA, fetch=_FakeFetch())
    assert dest.read_bytes() == CONTENT


def test_download_rejects_bad_checksum(tmp_path):
    dest = tmp_path / "es-ES.jsonl"
    with pytest.raises(ValueError, match="SHA-256"):
        download_massive(dest, sha256="0" * 64, fetch=_FakeFetch())
    assert not dest.exists()


def test_download_rejects_missing_member(tmp_path):
    with pytest.raises(ValueError, match="no contiene"):
        download_massive(tmp_path / "x.jsonl", sha256=SHA, fetch=_FakeFetch(member="otro.jsonl"))


def test_cli_download_reports_errors(monkeypatch, tmp_path):
    """La CLI devuelve 1 (sin traza) si la descarga falla."""
    from my_assistant import cli

    def boom(dest, force=False):
        raise OSError("sin red")

    monkeypatch.setenv("RAW_DATA_PATH", str(tmp_path / "es-ES.jsonl"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr("my_assistant.data.download.download_massive", boom)
    assert cli.main(["download"]) == 1
