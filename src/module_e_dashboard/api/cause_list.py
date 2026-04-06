"""
╔══════════════════════════════════════════════════════════════════╗
║  LegalAI · Module E Dashboard · api/cause_list.py                ║
║                                                                  ║
║  Cause List Generation API                                       ║
║  Produces AI-prioritised daily hearing schedules.                ║
║                                                                  ║
║  Endpoints                                                       ║
║  ─────────────────────────────────────────────────────────────  ║
║  POST /api/generate-cause-list     Generate for date + court     ║
║  GET  /api/cause-list/{date}       Retrieve (or generate) list   ║
║  GET  /api/cause-list/export/{date} Export as PDF-ready JSON     ║
╚══════════════════════════════════════════════════════════════════╝
"""

import logging
from datetime import datetime
from typing   import Optional

import sys
from pathlib import Path
_SRC = Path(__file__).resolve().parent.parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from fastapi import APIRouter, HTTPException, Query, Form
from fastapi.responses import JSONResponse

from module_b_scoring.priority_calculator import PriorityCalculator

logger      = logging.getLogger("legalai.cause_list")
router      = APIRouter()
_priority   = PriorityCalculator()

PRIORITY_ORDER = ["IMMEDIATE", "CRITICAL", "HIGH", "MEDIUM", "LOW", "ROUTINE"]

# Listing recommendation text keyed by level
LISTING_NOTES: dict[str, str] = {
    "IMMEDIATE": "⚠ Immediate hearing required — custody exceeds or approaches max sentence",
    "CRITICAL":  "Urgent listing — no legal representation or approaching custody limit",
    "HIGH":      "Priority listing recommended — elevated urgency or importance score",
    "MEDIUM":    "Standard expedited listing",
    "LOW":       "Routine listing — no immediate concerns identified",
    "ROUTINE":   "Deferred listing acceptable — resolved or low-complexity matter",
}


# ════════════════════════════════════════════════════════════════
#  Data Loader
# ════════════════════════════════════════════════════════════════

def load_cases() -> list[dict]:
    try:
        from data_pipeline.bail_data_loader import BailDatasetLoader
        return BailDatasetLoader().load_data().head(200).to_dict("records")
    except Exception as exc:
        logger.debug("Using demo data: %s", exc)
        return _demo_cases()


def _demo_cases() -> list[dict]:
    return [
        {"case_id":"C001","case_number":"CRL.A. 1234/2023","court":"Supreme Court","case_title":"State v. Ram Singh","case_type":"criminal","days_in_custody":400,"max_sentence_days":365,"has_lawyer":False,"section":"302 IPC"},
        {"case_id":"C002","case_number":"BAIL. 456/2023",  "court":"Delhi HC",      "case_title":"Shyam Lal v. State of Delhi","case_type":"bail","days_in_custody":180,"max_sentence_days":730,"has_lawyer":True,"section":"439 CrPC"},
        {"case_id":"C003","case_number":"CIVIL. 789/2022", "court":"Bombay HC",     "case_title":"ABC Corp. v. XYZ Ltd.","case_type":"civil","days_in_custody":0,"max_sentence_days":0,"has_lawyer":True,"section":"Specific Relief Act"},
        {"case_id":"C004","case_number":"WP. 101/2023",    "court":"Supreme Court", "case_title":"PIL — Prison Reform Trust v. Union","case_type":"constitutional","days_in_custody":0,"max_sentence_days":0,"has_lawyer":True,"section":"Article 21"},
        {"case_id":"C005","case_number":"CRL.A. 2210/2023","court":"Allahabad HC",  "case_title":"Meena Devi v. State of UP","case_type":"criminal","days_in_custody":510,"max_sentence_days":365,"has_lawyer":False,"section":"498A IPC"},
        {"case_id":"C006","case_number":"BAIL. 881/2023",  "court":"Madras HC",     "case_title":"Rajan Pillai v. State of Kerala","case_type":"bail","days_in_custody":95,"max_sentence_days":300,"has_lawyer":False,"section":"437 CrPC"},
        {"case_id":"C007","case_number":"WP. 344/2022",    "court":"Delhi HC",      "case_title":"Anwar Hussain v. State of Maharashtra","case_type":"constitutional","days_in_custody":0,"max_sentence_days":0,"has_lawyer":True,"section":"Article 19"},
        {"case_id":"C008","case_number":"CRL.A. 3311/2023","court":"Bombay HC",     "case_title":"State of Maharashtra v. Priya Nair","case_type":"criminal","days_in_custody":200,"max_sentence_days":730,"has_lawyer":True,"section":"307 IPC"},
        {"case_id":"C009","case_number":"CIVIL. 120/2023", "court":"Delhi HC",      "case_title":"Rakesh Kumar v. Delhi Housing Board","case_type":"civil","days_in_custody":0,"max_sentence_days":0,"has_lawyer":True,"section":"Transfer of Property Act"},
        {"case_id":"C010","case_number":"BAIL. 991/2023",  "court":"Supreme Court", "case_title":"Kaveri Bai v. State of MP","case_type":"bail","days_in_custody":320,"max_sentence_days":365,"has_lawyer":False,"section":"439 CrPC"},
        {"case_id":"C011","case_number":"WP. 567/2023",    "court":"Bombay HC",     "case_title":"Citizens Forum v. Municipal Corp.","case_type":"constitutional","days_in_custody":0,"max_sentence_days":0,"has_lawyer":True,"section":"Article 14"},
        {"case_id":"C012","case_number":"CRL.A. 4452/2023","court":"Delhi HC",      "case_title":"State of Delhi v. Suresh Goswami","case_type":"criminal","days_in_custody":160,"max_sentence_days":300,"has_lawyer":False,"section":"376 IPC"},
    ]


# ════════════════════════════════════════════════════════════════
#  Core Builder
# ════════════════════════════════════════════════════════════════

def _build_cause_list(
    date:      str,
    court:     Optional[str],
    max_cases: int,
) -> dict:
    """
    Score all cases, filter by court, sort by priority score, group by
    priority level, and assemble the full cause-list response object.
    """
    cases = load_cases()
    if court:
        cases = [c for c in cases if c.get("court") == court]

    # Score every case
    scored: list[dict] = []
    for c in cases:
        try:
            p = _priority.calculate_priority(c)
        except Exception as exc:
            logger.warning("Priority error for %s: %s", c.get("case_id"), exc)
            p = {
                "priority_score":   0,
                "priority_level":   "ROUTINE",
                "urgency":          {"level": "LOW"},
                "importance":       {"level": "LOW"},
                "requires_legal_aid": not c.get("has_lawyer", True),
                "listing_recommendation": "Manual review required",
            }
        scored.append({
            # Case identifiers
            "case_id":          c.get("case_id", ""),
            "case_number":      c.get("case_number", "Unknown"),
            "case_title":       c.get("case_title", "Unknown"),
            "court":            c.get("court", "Unknown"),
            "case_type":        c.get("case_type", "unknown"),
            "section":          c.get("section", ""),
            # Priority data
            "priority_score":   p["priority_score"],
            "priority_level":   p["priority_level"],
            "urgency_level":    p["urgency"]["level"],
            "importance_level": p["importance"]["level"],
            "requires_legal_aid": p["requires_legal_aid"],
            "listing_note":     LISTING_NOTES.get(p["priority_level"], ""),
            # Undertrial data
            "days_in_custody":  c.get("days_in_custody", 0) or 0,
            "max_sentence_days": c.get("max_sentence_days", 0) or 0,
            "has_lawyer":       c.get("has_lawyer", True),
        })

    # Sort descending by score then limit
    scored.sort(key=lambda x: x["priority_score"], reverse=True)
    scored = scored[:max_cases]

    # Group by priority level
    groups: dict[str, list] = {level: [] for level in PRIORITY_ORDER}
    for idx, item in enumerate(scored, start=1):
        level = item["priority_level"]
        if level not in groups:
            level = "ROUTINE"
        groups[level].append({**item, "list_position": idx})

    # Remove empty groups
    groups = {k: v for k, v in groups.items() if v}

    # Summary flags
    unrepresented_count  = sum(1 for x in scored if not x["has_lawyer"])
    immediate_count      = len(groups.get("IMMEDIATE", []))
    exceeds_sentence     = sum(
        1 for x in scored
        if x["days_in_custody"] > 0
        and x["max_sentence_days"] > 0
        and x["days_in_custody"] > x["max_sentence_days"]
    )

    return {
        "date":          date,
        "court":         court or "All Courts",
        "total_cases":   len(scored),
        "generated_at":  datetime.now().isoformat(),
        "version":       "2.0.0",
        "summary": {
            "immediate_cases":        immediate_count,
            "unrepresented_count":    unrepresented_count,
            "custody_exceeds_count":  exceeds_sentence,
            "has_urgent_items":       immediate_count > 0 or unrepresented_count > 0,
        },
        "by_priority":   groups,
    }


# ════════════════════════════════════════════════════════════════
#  POST /api/generate-cause-list
# ════════════════════════════════════════════════════════════════

@router.post(
    "/generate-cause-list",
    summary="Generate AI-prioritised cause list",
)
async def generate_cause_list(
    date:      str           = Form(...,     description="Hearing date (YYYY-MM-DD or DD-MM-YYYY)"),
    court:     Optional[str] = Form(None,   description="Filter to specific court (blank = all)"),
    max_cases: int           = Form(50,     description="Maximum number of cases to list"),
):
    """
    Generate a prioritised cause list for the given date and court.

    Cases are scored with Module B (PriorityCalculator) and grouped into
    IMMEDIATE → ROUTINE buckets. The response includes a summary of urgent
    flags (custody exceedance, unrepresented defendants).

    - `date` — ISO 8601 date (YYYY-MM-DD) or Indian format (DD-MM-YYYY)
    - `court` — optional court filter; omit for all courts
    - `max_cases` — cap on total listed cases (default 50, max 200)
    """
    max_cases = min(max_cases, 200)
    try:
        return _build_cause_list(date, court, max_cases)
    except Exception as exc:
        logger.error("Cause list generation failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}")


# ════════════════════════════════════════════════════════════════
#  GET /api/cause-list/{date}
# ════════════════════════════════════════════════════════════════

@router.get(
    "/cause-list/{date}",
    summary="Retrieve cause list for a date (generated on the fly)",
)
async def get_cause_list_by_date(
    date:      str,
    court:     Optional[str] = Query(None),
    max_cases: int           = Query(50, ge=1, le=200),
):
    """
    Retrieve the cause list for `date` and optional `court`.

    In production this endpoint would first check a database cache
    (keyed on date + court) before generating. Currently generates fresh.
    """
    try:
        return _build_cause_list(date, court, max_cases)
    except Exception as exc:
        logger.error("Cause list retrieval failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {exc}")


# ════════════════════════════════════════════════════════════════
#  GET /api/cause-list/export/{date}
# ════════════════════════════════════════════════════════════════

@router.get(
    "/cause-list/export/{date}",
    summary="Export cause list as structured JSON for PDF rendering",
)
async def export_cause_list(
    date:      str,
    court:     Optional[str] = Query(None),
    max_cases: int           = Query(50, ge=1, le=200),
):
    """
    Returns the cause list in an export-friendly JSON envelope.

    Adds `export_metadata` with rendering hints for a PDF generator
    (e.g. WeasyPrint, Puppeteer) or an email template.
    """
    payload = _build_cause_list(date, court, max_cases)
    payload["export_metadata"] = {
        "exported_at":      datetime.now().isoformat(),
        "format":           "json",
        "suggested_title":  f"Cause List — {date} — {court or 'All Courts'}",
        "letterhead":       "Supreme Court of India / Cause List Generator",
        "footer":           "Generated by LegalAI Case Triage System v2.0 · Confidential",
        "priority_legend":  {
            level: LISTING_NOTES[level] for level in PRIORITY_ORDER
        },
    }
    return JSONResponse(content=payload)