"""Structure-aware PDF reader.

Produces per-page visible text, canonical sections with page ranges, tables with header
rows and captions, and a parse report that records what was and was not extracted
(this is what separates "Not reported" from "Not assessable").

Document text is treated as untrusted data: hidden spans (white / near-invisible / tiny /
off-page text) and instruction-like passages are flagged and excluded from the visible text
that extractors and models see.
"""

from __future__ import annotations

import hashlib
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf

SECTION_ORDER: list[tuple[str, tuple[str, ...]]] = [
    ("limitations", ("limitation", "threats to validity", "ethic", "broader impact")),
    ("conclusion", ("conclusion", "future work", "concluding")),
    ("references", ("references", "bibliography")),
    ("appendix", ("appendix", "supplementary")),
    ("abstract", ("abstract",)),
    ("introduction", ("introduction",)),
    ("related_work", ("related work", "background", "prior work", "literature review", "preliminar")),
    ("discussion", ("discussion",)),
    ("results", ("result", "performance", "analysis", "comparison", "ablation", "findings")),
    ("experiments", ("experiment", "evaluation", "setup", "implementation detail", "training detail")),
    ("data", ("dataset", "data", "corpus", "benchmark", "collection")),
    ("method", ("method", "approach", "model", "system", "architecture", "framework", "design",
                "proposed", "detector", "technique", "pipeline")),
]
CANONICAL = [s for s, _ in SECTION_ORDER] + ["front_matter", "other"]

_NUMBERED = re.compile(r"^((?:\d+(?:\.\d+){0,3})|(?:[IVX]{1,5})|(?:[A-H](?:\.\d+)?))[.)]?\s+([A-Z][^\n]{1,80})$")
_INSTRUCTION = re.compile(
    r"(ignore (all |any )?(the )?(previous|prior|above) (instructions|prompts?)|disregard (the )?(previous|above)"
    r"|you are (now )?(an? )?(ai|assistant|language model|chatgpt|reviewer)"
    r"|(give|assign|rate) (this|the) (paper|submission) (a )?(high|positive|accept)"
    r"|system prompt|do not (mention|reveal)|as an ai language model)", re.I)
_CAPTION = re.compile(r"^\s*(Table|TABLE|Tab\.)\s*([0-9IVX]+|[A-Z]\.?\d+)\s*[:.|]?", re.M)


class PdfError(ValueError):
    pass


def classify_heading(text: str) -> str | None:
    t = re.sub(r"^[\dIVX.]+\s*", "", text.strip()).lower()
    t = re.sub(r"^[a-h](\.\d+)?\s+", "", t) if re.match(r"^[a-h](\.\d+)?\s+\w", t) else t
    for name, keys in SECTION_ORDER:
        if any(k in t for k in keys):
            return name
    return None


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Section:
    name: str
    heading: str
    page_start: int
    page_end: int
    text: str


@dataclass
class Table:
    page_no: int
    idx: int
    header: list[str]
    rows: list[list[str]]
    caption: str | None
    bbox: list[float]


@dataclass
class ParsedDocument:
    path: str
    sha256: str
    n_pages: int
    pages: list[str]  # visible text per page, index 0 = page 1
    page_flags: list[dict[str, Any]]
    sections: list[Section]
    tables: list[Table]
    report: dict[str, Any] = field(default_factory=dict)

    def section_names(self) -> set[str]:
        return {s.name for s in self.sections if s.text.strip()}

    def text_of(self, *names: str) -> list[Section]:
        return [s for s in self.sections if s.name in names]


def _is_hidden(span: dict[str, Any], page_rect: pymupdf.Rect) -> str | None:
    color = span.get("color", 0)
    r, g, b = (color >> 16) & 255, (color >> 8) & 255, color & 255
    if min(r, g, b) >= 245:
        return "white_text"
    if span.get("size", 10) < 2.0:
        return "tiny_text"
    x0, y0, x1, y1 = span.get("bbox", (0, 0, 0, 0))
    if x1 < page_rect.x0 or x0 > page_rect.x1 or y1 < page_rect.y0 or y0 > page_rect.y1:
        return "off_page"
    alpha = span.get("alpha", 255)
    if isinstance(alpha, int) and alpha < 20:
        return "transparent_text"
    return None


def _clean_cell(c: Any) -> str:
    if c is None:
        return ""
    return re.sub(r"\s+", " ", str(c)).strip()


def parse_pdf(path: str | Path, ocr: bool = False) -> ParsedDocument:
    path = str(path)
    try:
        doc = pymupdf.open(path)
    except Exception as e:
        raise PdfError(f"cannot open PDF: {e}") from e
    if doc.needs_pass:
        doc.close()
        raise PdfError("PDF is password-protected: supply an unlocked copy")
    if len(doc) == 0:
        doc.close()
        raise PdfError("PDF has no readable pages")
    sha = sha256_file(path)
    pages: list[str] = []
    flags: list[dict[str, Any]] = []
    lines_all: list[tuple[int, str, float, bool]] = []  # (page_no, text, size, bold)
    sizes: list[float] = []
    hidden_total = 0
    instr_hits: list[dict[str, Any]] = []
    ocr_pages: list[int] = []
    needs_ocr_pages: list[int] = []

    tables: list[Table] = []
    page: pymupdf.Page
    for pno, page in enumerate(doc, start=1):  # type: ignore[arg-type]
        page_tables = _page_tables(page, pno, tables)
        tables.extend(page_tables)
        tboxes = [pymupdf.Rect(t.bbox) + (-2, -2, 2, 2) for t in page_tables]
        d: dict[str, Any] = page.get_text("dict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)
        visible_lines: list[str] = []
        pflags: dict[str, Any] = {"hidden": [], "instruction_like": []}
        for block in d.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                vis_spans = []
                for span in line.get("spans", []):
                    txt = span.get("text", "")
                    if not txt.strip():
                        continue
                    why = _is_hidden(span, page.rect)
                    if why:
                        pflags["hidden"].append({"reason": why, "text": txt[:200]})
                        hidden_total += 1
                        continue
                    vis_spans.append(span)
                if not vis_spans:
                    continue
                text = "".join(s["text"] for s in vis_spans).strip()
                if not text:
                    continue
                size = statistics.median(s.get("size", 10) for s in vis_spans)
                bold = all(("bold" in (s.get("font", "").lower())) or (s.get("flags", 0) & 16) for s in vis_spans)
                visible_lines.append(text)
                lb = pymupdf.Rect(line.get("bbox", (0, 0, 0, 0)))
                centre = pymupdf.Point((lb.x0 + lb.x1) / 2, (lb.y0 + lb.y1) / 2)
                if any(tb.contains(centre) for tb in tboxes):
                    continue  # table cell text: kept in page text, excluded from section structure
                sizes.extend([size] * max(1, len(text) // 20))
                lines_all.append((pno, text, size, bool(bold)))
        page_text = "\n".join(visible_lines)
        if len(page_text.strip()) < 40 and page.get_images():
            if ocr:
                try:
                    tp = page.get_textpage_ocr(full=True)
                    page_text = page.get_text("text", textpage=tp)
                    ocr_pages.append(pno)
                    for ln in page_text.splitlines():
                        if ln.strip():
                            lines_all.append((pno, ln.strip(), 10.0, False))
                except Exception as e:  # tesseract missing
                    pflags["ocr_error"] = str(e)[:200]
                    needs_ocr_pages.append(pno)
            else:
                needs_ocr_pages.append(pno)
        for m in _INSTRUCTION.finditer(page_text):
            hit = {"page": pno, "text": page_text[max(0, m.start() - 60): m.end() + 60]}
            pflags["instruction_like"].append(hit)
            instr_hits.append(hit)
        for h in pflags["hidden"]:
            if _INSTRUCTION.search(h["text"]):
                instr_hits.append({"page": pno, "text": h["text"], "hidden": True})
        pages.append(page_text)
        flags.append(pflags)

    body = statistics.median(sizes) if sizes else 10.0
    sections = _build_sections(lines_all, body)
    doc.close()

    found = sorted({s.name for s in sections if s.text.strip()})
    report = {
        "n_pages": len(pages),
        "pages_with_text": sum(1 for p in pages if len(p.strip()) >= 40),
        "needs_ocr_pages": needs_ocr_pages,
        "ocr_pages": ocr_pages,
        "sections_found": found,
        "sections_missing": [s for s in ("abstract", "introduction", "method", "data", "experiments", "results",
                                         "conclusion") if s not in found],
        "n_tables": len(tables),
        "hidden_spans": hidden_total,
        "instruction_like": instr_hits[:50],
        "body_font_size": round(body, 2),
    }
    return ParsedDocument(path, sha, len(pages), pages, flags, sections, tables, report)


def _is_heading(text: str, size: float, bold: bool, body: float, in_front: bool = False) -> bool:
    if len(text) > 90 or len(text) < 3 or text.endswith((",", ";")):
        return False
    if re.match(r"^(Table|Figure|Fig\.)\s", text, re.I):
        return False
    bigger = size >= body * 1.12
    numbered = bool(_NUMBERED.match(text))
    keyword = classify_heading(text) is not None
    bare_keyword = bool(re.match(
        r"^(abstract|introduction|related work|background|method(s|ology)?|approach|experiments?|evaluation|"
        r"results?|discussion|conclusions?|limitations?|references|bibliography|acknowledg(e)?ments?|appendix"
        r"(\s+[a-z])?|data(sets?)?)\s*:?$", text.strip(), re.I))
    if bare_keyword:
        return True
    if numbered and (bold or bigger) and len(text.split()) <= 12:
        return True
    if in_front or size >= body * 1.45:  # title block: only explicit section names count as headings
        return False
    if (bold and bigger) and keyword and len(text.split()) <= 8:
        return True
    return False


def _build_sections(lines: list[tuple[int, str, float, bool]], body: float) -> list[Section]:
    sections: list[Section] = []
    buf: list[str] = []
    cur_name, cur_head, cur_start = "front_matter", "", 1
    parent_name = "front_matter"
    last_page = 1
    after_refs = False
    for pno, text, size, bold in lines:
        last_page = pno
        if _is_heading(text, size, bold, body, in_front=not cur_head):
            # inline "Abstract—text" style: split heading from body
            name = classify_heading(text)
            is_sub = bool(re.match(r"^\d+\.\d+", text.strip()))
            if name is None:
                name = parent_name if is_sub else ("appendix" if after_refs else "other")
            if name == "references":
                after_refs = True
            elif after_refs and name not in ("appendix",) and not is_sub:
                name = "appendix" if name in ("other",) else name
            if buf or cur_head:
                sections.append(Section(cur_name, cur_head, cur_start, pno, "\n".join(buf)))
            cur_name, cur_head, cur_start, buf = name, text, pno, []
            if not is_sub:
                parent_name = name
            continue
        m = re.match(r"^(Abstract)\s*[—\-:.]\s*(.+)$", text)
        if m and cur_name == "front_matter":
            if buf:
                sections.append(Section(cur_name, cur_head, cur_start, pno, "\n".join(buf)))
            cur_name, cur_head, cur_start, buf = "abstract", "Abstract", pno, [m.group(2)]
            continue
        buf.append(text)
    if buf or cur_head:
        sections.append(Section(cur_name, cur_head, cur_start, last_page, "\n".join(buf)))
    return sections


def _find_caption(page: pymupdf.Page, bbox: pymupdf.Rect) -> str | None:
    best, best_dist = None, 1e9
    for b in page.get_text("blocks"):
        y0, y1, txt = b[1], b[3], b[4]
        if not _CAPTION.match(txt or ""):
            continue
        dist = min(abs(bbox.y0 - y1), abs(y0 - bbox.y1))
        if dist < best_dist and dist < 120:
            best, best_dist = re.sub(r"\s+", " ", txt).strip(), dist
    return best


_CAPTION_ANY = re.compile(r"\b(Table|TABLE|Tab\.)\s*([0-9]+|[IVX]+|[A-Z]\.?\d+)\b")


def _borderless(page: pymupdf.Page, found_boxes: list[pymupdf.Rect]) -> list[tuple[pymupdf.Rect, list[list[str]]]]:
    """Tables without ruling lines: look under (then above) each caption that has no detected table nearby."""
    out = []
    for b in page.get_text("blocks"):
        if not _CAPTION.match(b[4] or ""):
            continue
        cap = pymupdf.Rect(b[:4])
        if any(abs(tb.y0 - cap.y1) < 40 or abs(cap.y0 - tb.y1) < 40 for tb in found_boxes):
            continue
        half = page.rect.width / 2
        x0, x1 = (page.rect.x0, page.rect.x1) if cap.width > half * 0.9 else (
            (page.rect.x0, half) if cap.x1 <= half + 5 else (half, page.rect.x1))
        for clip in (pymupdf.Rect(x0, cap.y1 + 1, x1, min(cap.y1 + 260, page.rect.y1)),
                     pymupdf.Rect(x0, max(cap.y0 - 260, page.rect.y0), x1, cap.y0 - 1)):
            try:
                tabs = page.find_tables(clip=clip, strategy="text").tables
            except Exception:
                continue
            for t in tabs:
                data = [[_clean_cell(c) for c in row] for row in t.extract()]
                data = [r for r in data if any(c for c in r)]
                numeric = sum(bool(re.fullmatch(r"[-+]?\d+(\.\d+)?%?(\s*±\s*\d+(\.\d+)?)?", c)) for r in data for c in r)
                if len(data) >= 3 and max(len(r) for r in data) >= 2 and numeric >= 2:
                    out.append((pymupdf.Rect(t.bbox), data))
                    break
            if out and out[-1][0].intersects(clip):
                break
    return out


def _page_tables(page: pymupdf.Page, pno: int, previous: list[Table]) -> list[Table]:
    out: list[Table] = []
    prev_page_had_table = bool(previous) and previous[-1].page_no == pno - 1
    if not prev_page_had_table and not _CAPTION_ANY.search(page.get_text("text")):
        return out  # table detection is the slowest step: only run it where a table is announced
    try:
        found = page.find_tables()
    except Exception:
        return out
    raw = [(pymupdf.Rect(t.bbox), t.extract()) for t in found.tables]
    raw += _borderless(page, [r for r, _ in raw])
    for i, (bbox, cells) in enumerate(raw):
        data = [[_clean_cell(c) for c in row] for row in cells]
        data = [r for r in data if any(c for c in r)]
        if not data or max(len(r) for r in data) < 2:
            continue
        caption = _find_caption(page, bbox)
        prev = previous[-1] if previous else None
        first_is_data = sum(bool(re.search(r"\d", c)) for c in data[0][1:]) >= max(1, (len(data[0]) - 1) // 2)
        # continuation of a table broken by a page break: no caption, data in the first row,
        # same column count as the previous page's last table -> reuse its header and caption
        if (caption is None and first_is_data and prev is not None and prev.page_no == pno - 1
                and len(prev.header) == len(data[0]) and i == 0):
            out.append(Table(pno, i, list(prev.header), data,
                             (prev.caption + " (continued)") if prev.caption else None, [round(v, 1) for v in (bbox.x0, bbox.y0, bbox.x1, bbox.y1)]))
            continue
        if len(data) < 2:
            continue
        header, rows = data[0], data[1:]
        # two-row headers: a header row followed by a row with no numbers
        if rows and not any(re.search(r"\d", c) for c in rows[0]) and len(rows) > 1:
            header = [f"{a} {b}".strip() if b else a for a, b in zip(header, rows[0], strict=False)]
            rows = rows[1:]
        # carry forward merged header cells ("" under a spanning label)
        for j in range(1, len(header)):
            if not header[j] and header[j - 1]:
                header[j] = header[j - 1]
        out.append(Table(pno, i, header, rows, caption, [round(v, 1) for v in (bbox.x0, bbox.y0, bbox.x1, bbox.y1)]))
    return out
