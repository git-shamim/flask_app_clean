import io
import os
import tempfile
import logging
from typing import Union

from werkzeug.datastructures import FileStorage

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def _read_bytes_from_filestorage(file_storage: FileStorage, max_bytes: int) -> bytes:
    """
    Return the raw bytes from a Flask/Werkzeug FileStorage.
    Ensures stream pointer is at start and enforces a max size guard.
    """
    stream = getattr(file_storage, "stream", None)
    try:
        if stream is not None:
            stream.seek(0)
            raw = stream.read()
        else:
            # fall back to read() directly
            raw = file_storage.read()
    except Exception as e:
        # last resort: try reading via file descriptor if present
        logger.debug("Primary read failed (%s). Trying fallback read. %s", type(e), e)
        try:
            file_storage.stream.seek(0)
            raw = file_storage.stream.read()
        except Exception as e2:
            logger.exception("Failed to read FileStorage: %s", e2)
            raise

    if isinstance(raw, str):
        raw = raw.encode("utf-8")

    if max_bytes and len(raw) > max_bytes:
        raise ValueError(f"File size exceeds max allowed bytes ({max_bytes})")

    return raw


def _read_bytes_from_path(path: str, max_bytes: int) -> bytes:
    with open(path, "rb") as fh:
        raw = fh.read()
    if max_bytes and len(raw) > max_bytes:
        raise ValueError(f"File size exceeds max allowed bytes ({max_bytes})")
    return raw


def _normalize_input(obj: Union[FileStorage, bytes, str], max_bytes: int) -> tuple[bytes, str]:
    """
    Normalize the incoming object into (raw_bytes, filename_lower).
    obj can be:
      - FileStorage (from Flask `request.files['file']`)
      - bytes (raw content)
      - str (local filesystem path)
    """
    if isinstance(obj, FileStorage):
        filename = (getattr(obj, "filename", "") or "").lower()
        raw = _read_bytes_from_filestorage(obj, max_bytes)
        return raw, filename

    if isinstance(obj, bytes):
        return obj, ""

    if isinstance(obj, str):
        # treat as file path
        if not os.path.exists(obj):
            raise FileNotFoundError(f"Path not found: {obj}")
        filename = os.path.basename(obj).lower()
        raw = _read_bytes_from_path(obj, max_bytes)
        return raw, filename

    raise TypeError("Unsupported input type. Expected FileStorage, bytes, or path string.")


def _extract_pdf_text(raw_bytes: bytes) -> str:
    """
    Extract text from PDF bytes using available parsers.
    Order:
      1) PyPDF2 (in base deps)
      2) pdfplumber (optional)
    """
    pages = []
    try:
        from PyPDF2 import PdfReader
        reader = PdfReader(io.BytesIO(raw_bytes))
        for page in reader.pages:
            text = page.extract_text() or ""
            if text:
                pages.append(text)
        if pages:
            return "\n".join(pages)
    except Exception:
        logger.debug("PyPDF2 PDF extraction failed", exc_info=True)

    try:
        import pdfplumber  # optional
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            for p in pdf.pages:
                text = p.extract_text() or ""
                if text:
                    pages.append(text)
        if pages:
            return "\n".join(pages)
    except Exception:
        logger.debug("pdfplumber PDF extraction failed", exc_info=True)

    return ""


def _extract_docx_text(raw_bytes: bytes) -> str:
    """
    Extract text from DOCX bytes using available parsers.
    Order:
      1) python-docx (in base deps)
      2) docx2txt (optional)
    """
    try:
        import docx
        doc = docx.Document(io.BytesIO(raw_bytes))
        text = "\n".join(p.text for p in doc.paragraphs if p.text)
        if text.strip():
            return text
    except Exception:
        logger.debug("python-docx extraction failed", exc_info=True)

    try:
        import docx2txt  # optional
        with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
            tmp.write(raw_bytes)
            tmp.flush()
            tmp_path = tmp.name
        try:
            return (docx2txt.process(tmp_path) or "").strip()
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                logger.debug("Could not remove temp docx: %s", tmp_path)
    except Exception:
        logger.debug("docx2txt extraction failed", exc_info=True)
        return ""


def extract_text_from_file(obj: Union[FileStorage, bytes, str],
                           max_bytes: int = 50 * 1024 * 1024) -> str:
    """
    Extract text from an uploaded file, raw bytes, or local file path.

    :param obj: FileStorage | bytes | str (path)
    :param max_bytes: maximum bytes to accept (default 50MB)
    :return: extracted text (empty string on recoverable failure)
    """
    try:
        raw_bytes, filename = _normalize_input(obj, max_bytes)
    except Exception as e:
        logger.exception("Failed to normalize input: %s", e)
        return ""

    try:
        if filename.endswith(".pdf"):
            return _extract_pdf_text(raw_bytes)

        elif filename.endswith(".docx"):
            return _extract_docx_text(raw_bytes)

        elif filename.endswith(".doc"):
            # Legacy .doc (binary Word) is not supported without extra system tools.
            return ""

        elif filename.endswith(".txt") or filename == "":
            # For plain text or when filename isn't provided, attempt utf-8 decode with fallbacks
            try:
                return raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                try:
                    return raw_bytes.decode("latin-1")
                except Exception:
                    return raw_bytes.decode("utf-8", errors="ignore")

        else:
            # Unknown extension — try best-effort decode
            try:
                return raw_bytes.decode("utf-8")
            except Exception:
                logger.debug("Unknown extension and utf-8 decode failed for file: %s", filename)
                return ""

    except Exception as e:
        logger.exception("Failed to extract text from %s: %s", filename, e)
        return ""
