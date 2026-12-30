"""Lee `content/`: Markdown con cabecera YAML -> `CatalogDocument`. Falla ante cualquier archivo inválido."""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path
from typing import Any

import yaml

from chatbot.application.dto import CatalogDocument, DocumentStatus, DocumentType
from chatbot.domain.models import Emotion

_FIELDS = frozenset({"titulo", "tipo", "fuente", "version", "emociones_objetivo", "estrategia_id", "estado"})


class ContentError(Exception):
    """Carpeta o archivo de contenido inválido."""


def load_content(directory: str | Path, *, strategy_ids: Collection[str]) -> tuple[CatalogDocument, ...]:
    root = Path(directory)
    if not root.is_dir():
        raise ContentError(f"No existe la carpeta de contenido: {root}")
    paths = sorted(p for p in root.rglob("*.md") if p.name != "README.md")
    if not paths:
        raise ContentError(f"No hay documentos en {root}")
    return tuple(_load_file(path, strategy_ids) for path in paths)


def _load_file(path: Path, strategy_ids: Collection[str]) -> CatalogDocument:
    header, body = _split(path)
    missing = _FIELDS - header.keys()
    unknown = header.keys() - _FIELDS
    if missing or unknown:
        raise ContentError(
            f"{path}: cabecera inválida (faltan: {sorted(missing)}; sobran: {sorted(map(str, unknown))})"
        )
    for name in ("titulo", "fuente", "version"):
        if not isinstance(header[name], str) or not header[name].strip():
            raise ContentError(f"{path}: '{name}' debe ser un texto no vacío")
    emotions = header["emociones_objetivo"]
    if not isinstance(emotions, list):
        raise ContentError(f"{path}: 'emociones_objetivo' debe ser una lista")
    try:
        document_type = DocumentType(header["tipo"])
        status = DocumentStatus(header["estado"])
        targets = frozenset(Emotion(e) for e in emotions)
    except ValueError as exc:
        raise ContentError(f"{path}: {exc}") from exc

    strategy = header["estrategia_id"]
    if document_type is DocumentType.TECNICA:
        if strategy not in strategy_ids:
            raise ContentError(f"{path}: 'estrategia_id' no está en el catálogo de estrategias")
    elif strategy is not None:
        raise ContentError(f"{path}: solo las técnicas llevan 'estrategia_id'")
    if document_type is not DocumentType.INSTITUCIONAL and not targets:
        raise ContentError(f"{path}: falta al menos una emoción objetivo")

    return CatalogDocument(
        titulo=header["titulo"],
        texto=body,
        tipo=document_type,
        fuente=header["fuente"],
        version=header["version"],
        emociones_objetivo=targets,
        estrategia_id=strategy,
        estado=status,
    )


def _split(path: Path) -> tuple[dict[str, Any], str]:
    text = path.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ContentError(f"{path}: falta la cabecera YAML")
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        raise ContentError(f"{path}: la cabecera YAML no se cierra") from None
    try:
        header = yaml.safe_load("\n".join(lines[1:end]))
    except yaml.YAMLError as exc:
        raise ContentError(f"{path}: YAML inválido") from exc
    if not isinstance(header, dict):
        raise ContentError(f"{path}: la cabecera debe ser un mapa")
    body = "\n".join(lines[end + 1 :]).strip()
    if not body:
        raise ContentError(f"{path}: el documento no tiene texto")
    return header, body
