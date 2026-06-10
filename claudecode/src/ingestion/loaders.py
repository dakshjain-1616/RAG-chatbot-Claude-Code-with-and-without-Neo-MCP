"""Multi-format document loaders."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator


@dataclass
class Document:
    content: str
    source: str
    metadata: dict = field(default_factory=dict)


def _load_txt(path: Path) -> Iterator[Document]:
    text = path.read_text(encoding="utf-8", errors="replace")
    yield Document(content=text, source=str(path), metadata={"type": "text"})


def _load_markdown(path: Path) -> Iterator[Document]:
    text = path.read_text(encoding="utf-8", errors="replace")
    yield Document(content=text, source=str(path), metadata={"type": "markdown"})


def _load_pdf(path: Path) -> Iterator[Document]:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ImportError("pypdf is required for PDF loading: pip install pypdf")

    reader = PdfReader(str(path))
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            yield Document(
                content=text,
                source=str(path),
                metadata={"type": "pdf", "page": i + 1, "total_pages": len(reader.pages)},
            )


def _load_docx(path: Path) -> Iterator[Document]:
    try:
        from docx import Document as DocxDocument
    except ImportError:
        raise ImportError("python-docx required: pip install python-docx")

    doc = DocxDocument(str(path))
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    yield Document(content=text, source=str(path), metadata={"type": "docx"})


def _load_html(path: Path) -> Iterator[Document]:
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        raise ImportError("beautifulsoup4 required: pip install beautifulsoup4")

    html = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    yield Document(content=text, source=str(path), metadata={"type": "html"})


def _load_csv(path: Path) -> Iterator[Document]:
    rows = []
    with path.open(encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(json.dumps(row, ensure_ascii=False))
    text = "\n".join(rows)
    yield Document(content=text, source=str(path), metadata={"type": "csv", "rows": len(rows)})


def _load_json(path: Path) -> Iterator[Document]:
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    text = json.dumps(data, indent=2, ensure_ascii=False)
    yield Document(content=text, source=str(path), metadata={"type": "json"})


_LOADERS = {
    ".txt": _load_txt,
    ".md": _load_markdown,
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".html": _load_html,
    ".htm": _load_html,
    ".csv": _load_csv,
    ".json": _load_json,
}

SUPPORTED_EXTENSIONS = set(_LOADERS.keys())


def load_document(path: str | Path) -> list[Document]:
    path = Path(path)
    ext = path.suffix.lower()
    loader = _LOADERS.get(ext)
    if loader is None:
        raise ValueError(f"Unsupported file type: {ext}. Supported: {sorted(SUPPORTED_EXTENSIONS)}")
    return list(loader(path))


def load_directory(directory: str | Path, recursive: bool = True) -> list[Document]:
    directory = Path(directory)
    docs: list[Document] = []
    pattern = "**/*" if recursive else "*"
    for path in sorted(directory.glob(pattern)):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                docs.extend(load_document(path))
            except Exception as e:
                print(f"  Warning: could not load {path}: {e}")
    return docs
