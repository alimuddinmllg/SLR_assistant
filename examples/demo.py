"""Full pipeline demo on a generated six-paper corpus (no network needed).

    python examples/demo.py OUT_DIR

Creates OUT_DIR/demo.slr.sqlite and OUT_DIR/export/report.html. The corpus mimics the
situations the design summary cares about: variants split at the wrong level, internal vs
cross-dataset F1, a pairwise-ranking task, a hidden prompt injection, a scanned paper,
two-column and borderless tables.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from slr_assistant import appraisal as A  # noqa: E402
from slr_assistant import claims as CL  # noqa: E402
from slr_assistant import gaps as G  # noqa: E402
from slr_assistant import ranking as R  # noqa: E402
from slr_assistant import screening as S  # noqa: E402
from slr_assistant.db import Store, now  # noqa: E402
from slr_assistant.dedup import dedup  # noqa: E402
from slr_assistant.export.report import export_all  # noqa: E402
from slr_assistant.extract.pipeline import extract_report  # noqa: E402
from slr_assistant.ingest import ingest_pdf  # noqa: E402
from slr_assistant.models import GapClaim, Protocol  # noqa: E402
from slr_assistant.protocol import save_protocol  # noqa: E402

import pdfgen  # noqa: E402

PAPERS = [
    ("a", "PDFGuard: Detecting Prompt Injection in PDF Documents", 2024, "pdfgen.paper_a"),
    ("b", "Robust Cross-Source Evaluation of PDF Prompt-Injection Detectors", 2025, "pdfgen.paper_b"),
    ("c", "Ranking Pairs of Clean and Injected PDFs with Contrastive Embeddings", 2025, "pdfgen.paper_c"),
    ("tc", "LayoutShield: Layout-Aware Injection Detection", 2025, "pdfgen.paper_twocol_booktabs"),
    ("bl", "Borderless Table Paper on Injection Detection", 2023, "pdfgen.paper_borderless"),
    ("scan", "A Scanned Workshop Paper on Hidden Prompt Injection in Documents", 2023, None),
]


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    pdf_dir = out / "pdfs"
    pdf_dir.mkdir(exist_ok=True)
    db = out / "demo.slr.sqlite"
    for f in out.glob("demo.slr.sqlite*"):
        f.unlink()
    s = Store(db)
    s.init_project("Demo: PDF prompt-injection SLR")
    save_protocol(s, Protocol(**json.loads((ROOT / "examples/protocol_prompt_injection.json").read_text())))
    run = s.insert("search_run", source="demo_corpus", query_sent="generated demo corpus", executed_at=now(),
                   status="ok", kind="import", n_results=len(PAPERS))
    for key, title, year, _ in PAPERS:
        s.insert("record", search_run_id=run, source="demo", title=title, year=year, authors=["Demo Author " + key],
                 abstract=f"{title}. Prompt injection detection for PDF documents.")
    dedup(s)
    for key, title, _year, fn in PAPERS:
        path = pdf_dir / f"{key}.pdf"
        if fn:
            eval(fn)(path)  # noqa: S307 - fixed local names only
        else:
            pdfgen.paper_scanned(path, pdf_dir)
        rid = s.scalar("SELECT id FROM report WHERE title=?", (title,))
        ingest_pdf(s, rid, path)
        st = extract_report(s, rid)
        print(f"{key:5s} {st}")
        A.auto_appraise(s, s.scalar("SELECT study_id FROM report WHERE id=?", (rid,)))
    R.rank_all(s)
    S.suggest(s)
    for r in s.query("SELECT id FROM report"):
        S.decide(s, r["id"], "include", "reviewer1")
        S.decide(s, r["id"], "include", "reviewer2")
        S.decide(s, r["id"], "include", "reviewer1", stage="full_text")
    b = s.one("SELECT * FROM evidence WHERE field='f1' AND row_header='Ours' AND col_header LIKE 'Cross%'")
    a = s.one("SELECT * FROM evidence WHERE field='f1' AND row_header='PDFGuard (ours)'")
    CL.approve_claim(s, CL.add_claim(s, f"The strongest cross-source result is F1 {b['value']}, well below internal-split "
                                        f"results such as {a['value']}, which come from a random split over derived variants.",
                                     [b["id"], a["id"]], "RQ2: generalisation"), "reviewer1")
    g1 = G.create_gap(s, 1, GapClaim(population="benign scientific PDFs that discuss prompt injection",
                                     condition="independent source cross-dataset", comparator="PDF prompt-injection detectors",
                                     outcome="false positive rate"),
                      "Measure FPR on 2,000 benign arXiv papers about prompt injection from a source unseen in training; 8 GB GPU",
                      "Closed if two independent studies report FPR on such documents")
    g2 = G.create_gap(s, 0, GapClaim(population="scanned non-English PDFs (Indonesian)", condition="OCR text layer",
                                     comparator="layout-aware detectors", outcome="recall"),
                      "Build 500 scanned Indonesian PDFs with CrackedPDFs templates and test 3 detectors; 16 GB GPU",
                      "Closed if any study reports recall on scanned non-English PDFs")
    for g in (g1, g2):
        r = G.investigate(s, g)
        print(f"G{g}: strength {r['strength']:.2f} feasibility {r['feasibility']:.2f} suggested {r['suggested_status']}")
    paths = export_all(s, out / "export")
    print("report:", paths["report.html"])


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "demo_out"))
