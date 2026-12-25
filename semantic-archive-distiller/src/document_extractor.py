"""Bounded multi-format document extractor with deny-path filtering, size cap, and timeout guard.

Supports .pdf (PyMuPDF/fitz), .docx/.xlsx (pure-stdlib zipfile + xml.etree.ElementTree),
.csv, .txt, .md, .html/.htm, .json, .zip, and UTF-8 extensionless text files.
Enforces strict deny-list path filtering, maximum file-size cap, and per-file timeout
guards so FUSE/NTFS mounts never stall extraction.
"""
from __future__ import annotations

import csv
import hashlib
import html as _html
import io
import json
import os
import re
import signal
import time
import xml.etree.ElementTree as _ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fitz

from grid_config import NodeGrid, load_grid, package_root

HTML_TAG_RE = re.compile(r"<[^>]+>")
SCRIPT_STYLE_RE = re.compile(r"<(?:script|style)[^>]*>.*?</(?:script|style)>", re.IGNORECASE | re.DOTALL)
WHITESPACE_RE = re.compile(r"\s+")


class ExtractionTimeoutError(TimeoutError):
    """Raised when reading or parsing a single file exceeds per_file_timeout_sec."""


@dataclass
class ExtractedDocument:
    """Raw extracted document prior to PII firewalling."""

    doc_id: str
    rel_path: str
    collection: str
    extension: str
    size_bytes: int
    raw_sha256: str
    text: str
    title: str
    extraction_ms: float


@dataclass
class ExtractionSummary:
    """Telemetry produced during a bounded directory or archive extraction scan."""

    documents: list[ExtractedDocument] = field(default_factory=list)
    skipped_denied: int = 0
    skipped_oversize: int = 0
    skipped_unsupported: int = 0
    skipped_timeout: int = 0
    skipped_error: int = 0
    total_scanned: int = 0


class DocumentExtractor:
    """Bounded multi-format file reader governed by NodeGrid constraints."""

    def __init__(self, grid: NodeGrid | None = None, root: Path | None = None) -> None:
        self.root = root or package_root()
        self.grid = grid or load_grid(self.root / "config" / "node_grid.json")
        self.cell = self.grid.active_cell
        self.cfg = self.grid.extractor
        self.allowed_exts = {str(e).lower() for e in self.cfg["allowed_extensions"]}
        self.deny_tokens = tuple(str(t).lower() for t in self.cfg["deny_path_tokens"])
        self.max_file_bytes = int(self.cell["max_file_bytes"])
        self.timeout_sec = int(self.cell["per_file_timeout_sec"])
        self.max_files = int(self.cell["max_files_per_scan"])
        self.max_text_chars = int(self.cfg["max_text_chars_per_doc"])

    def is_denied_path(self, path: Path) -> bool:
        low = str(path).lower()
        return any(tok in low for tok in self.deny_tokens)

    def _check_deadline(self, deadline: float) -> None:
        if time.monotonic() > deadline:
            raise ExtractionTimeoutError("Per-file extraction deadline exceeded")

    def _looks_like_text(self, sample: bytes) -> bool:
        if not sample:
            return False
        if b"\x00" in sample:
            return False
        try:
            decoded = sample.decode("utf-8")
        except UnicodeDecodeError:
            return False
        printable = sum(1 for ch in decoded if ch.isprintable() or ch in "\r\n\t")
        ratio = float(printable) / float(max(1, len(decoded)))
        return ratio >= float(self.cfg["min_printable_ratio"])

    def _extract_pdf(self, data: bytes, deadline: float) -> str:
        parts: list[str] = []
        max_pages = int(self.cfg["max_pdf_pages"])
        doc = fitz.open(stream=data, filetype="pdf")
        try:
            limit = min(doc.page_count, max_pages)
            for idx in range(limit):
                self._check_deadline(deadline)
                parts.append(doc.load_page(idx).get_text("text"))
                if sum(len(p) for p in parts) >= self.max_text_chars:
                    break
        finally:
            doc.close()
        return "\n".join(parts)

    def _extract_docx(self, data: bytes, deadline: float) -> str:
        parts: list[str] = []
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            xml_targets = [
                name
                for name in zf.namelist()
                if name == "word/document.xml"
                or name.startswith("word/header")
                or name.startswith("word/footer")
                or name == "word/footnotes.xml"
            ]
            for name in xml_targets:
                self._check_deadline(deadline)
                raw_xml = zf.read(name)
                root = _ET.fromstring(raw_xml)
                para_chunks: list[str] = []
                for elem in root.iter():
                    tag = elem.tag.split("}")[-1]
                    if tag == "t" and elem.text:
                        para_chunks.append(elem.text)
                    elif tag in ("p", "br", "tr"):
                        para_chunks.append("\n")
                parts.append("".join(para_chunks))
        return "\n".join(parts)

    def _extract_xlsx(self, data: bytes, deadline: float) -> str:
        lines: list[str] = []
        max_rows = int(self.cfg["xlsx_max_rows_per_sheet"])
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            shared: list[str] = []
            if "xl/sharedStrings.xml" in zf.namelist():
                self._check_deadline(deadline)
                sroot = _ET.fromstring(zf.read("xl/sharedStrings.xml"))
                for si in sroot.iter():
                    if si.tag.split("}")[-1] == "si":
                        txt = "".join(
                            t.text for t in si.iter() if t.tag.split("}")[-1] == "t" and t.text
                        )
                        shared.append(txt)
            sheets = sorted(
                n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
            )
            for sheet_name in sheets:
                self._check_deadline(deadline)
                sroot = _ET.fromstring(zf.read(sheet_name))
                row_count = 0
                for elem in sroot.iter():
                    if elem.tag.split("}")[-1] != "row":
                        continue
                    row_vals: list[str] = []
                    for cell in elem:
                        if cell.tag.split("}")[-1] != "c":
                            continue
                        ctype = cell.attrib.get("t", "")
                        val_text = ""
                        for child in cell:
                            ctag = child.tag.split("}")[-1]
                            if ctag == "v" and child.text is not None:
                                if ctype == "s":
                                    idx = int(child.text)
                                    val_text = shared[idx] if 0 <= idx < len(shared) else child.text
                                else:
                                    val_text = child.text
                            elif ctag == "is":
                                val_text = "".join(
                                    t.text for t in child.iter() if t.tag.split("}")[-1] == "t" and t.text
                                )
                        if val_text:
                            row_vals.append(val_text)
                    if row_vals:
                        lines.append(" | ".join(row_vals))
                        row_count += 1
                    if row_count >= max_rows:
                        break
        return "\n".join(lines)

    def _extract_csv(self, data: bytes) -> str:
        max_rows = int(self.cfg["csv_max_rows"])
        text = data.decode("utf-8", errors="replace")
        reader = csv.reader(io.StringIO(text))
        rows: list[str] = []
        for idx, row in enumerate(reader):
            if idx >= max_rows:
                break
            non_empty = [c.strip() for c in row if c.strip()]
            if non_empty:
                rows.append(" | ".join(non_empty))
        return "\n".join(rows)

    def _extract_html(self, data: bytes) -> str:
        raw = data.decode("utf-8", errors="replace")
        cleaned = SCRIPT_STYLE_RE.sub(" ", raw)
        cleaned = HTML_TAG_RE.sub(" ", cleaned)
        cleaned = _html.unescape(cleaned)
        return WHITESPACE_RE.sub(" ", cleaned).strip()

    def _extract_json(self, data: bytes) -> str:
        raw = data.decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return raw
        parts: list[str] = []

        def _walk(obj: Any) -> None:
            if len(parts) >= self.max_text_chars:
                return
            if isinstance(obj, dict):
                for k, v in obj.items():
                    parts.append(str(k))
                    _walk(v)
            elif isinstance(obj, list):
                for item in obj:
                    _walk(item)
            elif obj is not None:
                parts.append(str(obj))

        _walk(parsed)
        return " ".join(parts)

    def _extract_zip(self, data: bytes, deadline: float) -> str:
        max_entries = int(self.cfg["max_zip_entries"])
        max_member = int(self.cfg["max_zip_member_bytes"])
        parts: list[str] = []
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            count = 0
            for info in zf.infolist():
                self._check_deadline(deadline)
                if info.is_dir() or info.file_size > max_member:
                    continue
                if self.is_denied_path(Path(info.filename)):
                    continue
                ext = Path(info.filename).suffix.lower()
                if ext not in self.allowed_exts or ext == ".zip":
                    continue
                member_bytes = zf.read(info.filename)
                member_txt = self._dispatch_bytes(member_bytes, ext, deadline)
                if member_txt.strip():
                    parts.append(member_txt)
                    count += 1
                if count >= max_entries:
                    break
        return "\n\n".join(parts)

    def _dispatch_bytes(self, data: bytes, ext: str, deadline: float) -> str:
        if ext == ".pdf":
            return self._extract_pdf(data, deadline)
        if ext == ".docx":
            return self._extract_docx(data, deadline)
        if ext == ".xlsx":
            return self._extract_xlsx(data, deadline)
        if ext == ".csv":
            return self._extract_csv(data)
        if ext in (".html", ".htm"):
            return self._extract_html(data)
        if ext == ".json":
            return self._extract_json(data)
        if ext == ".zip":
            return self._extract_zip(data, deadline)
        if ext in (".txt", ".md"):
            return data.decode("utf-8", errors="replace")
        if ext == "":
            probe_len = int(self.cfg["extensionless_probe_bytes"])
            if self._looks_like_text(data[:probe_len]):
                return data.decode("utf-8", errors="replace")
        return ""

    def extract_file(self, path: Path, base_dir: Path, collection: str = "default") -> ExtractedDocument | None:
        """Extract one bounded file with per-file timeout protection."""
        t0 = time.monotonic()
        deadline = t0 + float(self.timeout_sec)

        def _alarm_handler(_signum: int, _frame: Any) -> None:
            raise ExtractionTimeoutError(f"Timed out after {self.timeout_sec}s")

        use_alarm = hasattr(signal, "SIGALRM") and os.getpid() > 0
        prev_handler = None
        if use_alarm:
            try:
                prev_handler = signal.signal(signal.SIGALRM, _alarm_handler)
                signal.alarm(self.timeout_sec)
            except ValueError:
                use_alarm = False

        try:
            stat = path.stat()
            if stat.st_size > self.max_file_bytes:
                return None
            ext = path.suffix.lower()
            if ext and ext not in self.allowed_exts:
                return None
            data = path.read_bytes()
            self._check_deadline(deadline)
            raw_sha = hashlib.sha256(data).hexdigest()
            text = self._dispatch_bytes(data, ext, deadline)
            if not text or not text.strip():
                return None
            text = text[: self.max_text_chars].strip()
            try:
                rel = str(path.resolve().relative_to(base_dir.resolve()))
            except ValueError:
                rel = path.name
            hash_len = int(self.grid.scale["hash_prefix_len"])
            doc_id = f"doc_{raw_sha[:hash_len]}"
            ms = (time.monotonic() - t0) * float(self.grid.scale["ms_per_sec"])
            return ExtractedDocument(
                doc_id=doc_id,
                rel_path=rel,
                collection=collection,
                extension=ext or ".txt",
                size_bytes=stat.st_size,
                raw_sha256=raw_sha,
                text=text,
                title=path.stem,
                extraction_ms=round(ms, int(self.grid.scale["decimal_places_ms"])),
            )
        finally:
            if use_alarm:
                signal.alarm(0)
                if prev_handler is not None:
                    signal.signal(signal.SIGALRM, prev_handler)

    def scan_roots(
        self,
        roots: list[tuple[Path, str]],
        max_files_override: int | None = None,
    ) -> ExtractionSummary:
        """Bounded walk over approved root directories with strict deny-list & size guards."""
        summary = ExtractionSummary()
        file_limit = max_files_override if max_files_override is not None else self.max_files
        max_depth = int(self.cfg["max_walk_depth"])
        seen_hashes: set[str] = set()

        for root_dir, collection in roots:
            if len(summary.documents) >= file_limit:
                break
            if not root_dir.exists():
                continue
            root_resolved = root_dir.resolve()
            base_depth = len(root_resolved.parts)
            for dirpath, dirnames, filenames in os.walk(root_resolved):
                cur_path = Path(dirpath)
                depth = len(cur_path.parts) - base_depth
                # Prune denied subdirectories immediately before descending.
                dirnames[:] = sorted(
                    d for d in dirnames if not self.is_denied_path(cur_path / d)
                )
                if depth >= max_depth:
                    dirnames[:] = []
                for fname in sorted(filenames):
                    if len(summary.documents) >= file_limit:
                        break
                    fpath = cur_path / fname
                    summary.total_scanned += 1
                    if self.is_denied_path(fpath):
                        summary.skipped_denied += 1
                        continue
                    ext = fpath.suffix.lower()
                    if ext and ext not in self.allowed_exts:
                        summary.skipped_unsupported += 1
                        continue
                    try:
                        size = fpath.stat().st_size
                    except OSError:
                        summary.skipped_error += 1
                        continue
                    if size == 0 or size > self.max_file_bytes:
                        summary.skipped_oversize += 1
                        continue
                    try:
                        extracted = self.extract_file(fpath, root_resolved, collection=collection)
                    except ExtractionTimeoutError:
                        summary.skipped_timeout += 1
                        continue
                    except Exception:
                        summary.skipped_error += 1
                        continue
                    if extracted is None:
                        summary.skipped_unsupported += 1
                        continue
                    if extracted.raw_sha256 in seen_hashes:
                        continue
                    seen_hashes.add(extracted.raw_sha256)
                    summary.documents.append(extracted)
        return summary
