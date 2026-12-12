"""Resolve cited slide PDFs without exposing arbitrary local files."""
from pathlib import Path


def resolve_slide_pdf(directory: Path, name: str) -> Path | None:
    if not name or Path(name).name != name or '/' in name or '\\' in name:
        return None
    if not name.lower().endswith('.pdf'):
        return None
    root = directory.resolve()
    candidate = (root / name).resolve()
    if candidate.parent != root or not candidate.is_file():
        return None
    return candidate
