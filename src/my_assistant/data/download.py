"""Descarga reproducible del dataset Amazon MASSIVE (locale es-ES).

Los datos no se versionan en Git: este módulo baja el tarball oficial de MASSIVE 1.1
(CC BY 4.0), extrae solo ``es-ES.jsonl`` y comprueba su SHA-256 antes de guardarlo.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import tarfile
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path

logger = logging.getLogger(__name__)

MASSIVE_URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
ES_MEMBER = "1.1/data/es-ES.jsonl"
ES_SHA256 = "310462a79fa181ff83c643a8d356c7b8155fd37a25e80a77ba3ca9b29305c4a5"

Fetcher = Callable[[str, Path], None]


def sha256_file(path: Path) -> str:
    """Calcula el SHA-256 de un fichero leyéndolo por bloques.

    Args:
        path: Fichero a comprobar.

    Returns:
        El hash en hexadecimal.
    """
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_url(url: str, target: Path, timeout: float = 120.0) -> None:
    """Descarga ``url`` en ``target`` por streaming (sin cargarlo entero en memoria).

    Args:
        url: URL a descargar.
        target: Fichero de destino.
        timeout: Segundos máximos de espera de la conexión.
    """
    with urllib.request.urlopen(url, timeout=timeout) as resp, target.open("wb") as out:  # noqa: S310
        shutil.copyfileobj(resp, out, length=1 << 20)


def download_massive(
    dest: Path,
    *,
    url: str = MASSIVE_URL,
    member: str = ES_MEMBER,
    sha256: str = ES_SHA256,
    force: bool = False,
    fetch: Fetcher = _fetch_url,
) -> Path:
    """Descarga MASSIVE y deja ``es-ES.jsonl`` verificado en ``dest``.

    Si ``dest`` ya existe con el hash correcto no descarga nada (idempotente).

    Args:
        dest: Ruta final del ``.jsonl``.
        url: URL del tarball oficial.
        member: Ruta del fichero dentro del tarball.
        sha256: Hash esperado del fichero extraído.
        force: Descargar aunque el fichero ya exista y sea correcto.
        fetch: Función que descarga una URL a un fichero (inyectable en tests).

    Returns:
        La ruta ``dest``.

    Raises:
        ValueError: Si el tarball no contiene ``member`` o el hash no coincide.
    """
    dest = Path(dest)
    if dest.exists() and not force:
        if sha256_file(dest) == sha256:
            logger.info("%s ya existe y su SHA-256 es correcto; no se descarga", dest)
            return dest
        logger.warning("%s existe pero su SHA-256 no coincide; se vuelve a descargar", dest)

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tar_path = Path(tmp) / "massive.tar.gz"
        logger.info("Descargando %s", url)
        fetch(url, tar_path)

        extracted = Path(tmp) / "extracted.jsonl"
        with tarfile.open(tar_path, "r:gz") as tar:
            try:
                src = tar.extractfile(member)
            except KeyError:
                src = None
            if src is None:
                raise ValueError(f"El tarball no contiene {member}")
            with src, extracted.open("wb") as out:
                shutil.copyfileobj(src, out)

        digest = sha256_file(extracted)
        if digest != sha256:
            raise ValueError(f"SHA-256 inesperado para {member}: {digest} (esperado {sha256})")
        shutil.move(str(extracted), dest)

    logger.info("Guardado %s (SHA-256 verificado)", dest)
    return dest
