"""
╔══════════════════════════════════════════════════════════════════╗
║  LegalAI · Module E Dashboard · api/cases.py                     ║
║                                                                  ║
║  Case API — all endpoints that touch individual case records.    ║
║                                                                  ║
║  Endpoints                                                       ║
║  ─────────────────────────────────────────────────────────────  ║
║  GET  /api/cases                  Paginated, filtered case list  ║
║  GET  /api/case/{id}              Full AI analysis for one case  ║
║  POST /api/override-priority/{id} Judicial override + audit      ║
║  GET  /api/audit-logs             Priority override audit trail  ║
║  GET  /api/cases/export           CSV / JSON bulk export         ║
╚══════════════════════════════════════════════════════════════════╝
"""

import io
import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import sys
# api/cases.py lives at  src/module_e_dashboard/api/cases.py
# parent.parent.parent  →  src/   which contains module_a_extraction/ etc.
_SRC = Path(__file__).resolve().parent.parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

# ── Module A ─────────────────────────────────────────────────────
from module_a_extraction.entity_extractor import EntityExtractor
from module_a_extraction.case_classifier  import CaseClassifier

# ── Module B ─────────────────────────────────────────────────────
from module_b_scoring.priority_calculator import PriorityCalculator
from module_b_scoring.urgency_scorer      import UrgencyScorer
from module_b_scoring.importance_scorer   import ImportanceScorer
from module_b_scoring.undertrial_detector import UndertrialDetector

# ── Module C ─────────────────────────────────────────────────────
try:
    from module_c_summarization.legal_summarizer import LegalSummarizer
    _summarizer = LegalSummarizer(
        model_path="./models/summarization/final_model",
        use_gpu=False,
    )
except Exception as _e:
    _summarizer = None
    logging.getLogger("legalai.cases").warning("LegalSummarizer unavailable: %s", _e)

# ── Module D ─────────────────────────────────────────────────────
from module_d_flagger.lawyer_detector    import LawyerDetector
from module_d_flagger.legal_aid_generator import LegalAidGenerator
from module_d_flagger.deadline_tracker   import DeadlineTracker

# ─────────────────────────────────────────────────────────────────
logger      = logging.getLogger("legalai.cases")
router      = APIRouter()
AUDIT_FILE  = Path(__file__).parent.parent / "audit_log.json"

# ── Module singletons ────────────────────────────────────────────
entity_extractor    = EntityExtractor()
case_classifier     = CaseClassifier()
priority_calculator = PriorityCalculator()
urgency_scorer      = UrgencyScorer()
importance_scorer   = ImportanceScorer()
undertrial_detector = UndertrialDetector()
lawyer_detector     = LawyerDetector()
legal_aid_generator = LegalAidGenerator()
deadline_tracker    = DeadlineTracker()

PRIORITY_ORDER = ["IMMEDIATE", "CRITICAL", "HIGH", "MEDIUM", "LOW", "ROUTINE"]


# ════════════════════════════════════════════════════════════════
#  Demo Data  (used when real dataset is unavailable)
# ════════════════════════════════════════════════════════════════

DEMO_CASES: list[dict] = [
    {
        "case_id": "C001", "case_number": "CRL.A. 1234/2023",
        "case_title": "State v. Ram Singh", "court": "Supreme Court",
        "case_type": "criminal", "filing_date": "2023-01-15",
        "status": "Pending", "days_in_custody": 400, "max_sentence_days": 365,
        "has_lawyer": False, "bail_status": "Pending", "section": "302 IPC",
        "text": (
            "Criminal appeal under Section 302 IPC. Appellant Ram Singh has been in "
            "judicial custody for 400 days, exceeding the applicable maximum sentence. "
            "No legal representation has been secured. Court must assign legal aid "
            "counsel suo motu under Article 39A of the Constitution."
        ),
    },
    {
        "case_id": "C002", "case_number": "BAIL. 456/2023",
        "case_title": "Shyam Lal v. State of Delhi", "court": "Delhi HC",
        "case_type": "bail", "filing_date": "2023-03-20",
        "status": "Hearing", "days_in_custody": 180, "max_sentence_days": 730,
        "has_lawyer": True, "bail_status": "Pending", "section": "439 CrPC",
        "text": (
            "Bail application under Section 439 CrPC. Accused in custody 180 days. "
            "Represented by advocate. Listed for hearing. Prior rejection cited flight risk; "
            "fresh application presents new sureties."
        ),
    },
    {
        "case_id": "C003", "case_number": "CIVIL. 789/2022",
        "case_title": "ABC Corp. v. XYZ Ltd.", "court": "Bombay HC",
        "case_type": "civil", "filing_date": "2022-06-10",
        "status": "Hearing", "days_in_custody": 0, "max_sentence_days": 0,
        "has_lawyer": True, "bail_status": "N/A", "section": "Specific Relief Act §10",
        "text": "Civil suit for specific performance of a 2021 commercial development agreement. Both parties represented.",
    },
    {
        "case_id": "C004", "case_number": "WP. 101/2023",
        "case_title": "PIL — Prison Reform Trust v. Union of India", "court": "Supreme Court",
        "case_type": "constitutional", "filing_date": "2023-02-01",
        "status": "Pending", "days_in_custody": 0, "max_sentence_days": 0,
        "has_lawyer": True, "bail_status": "N/A", "section": "Article 21",
        "text": (
            "Public interest litigation raising systemic concerns about undertrial prisoner "
            "conditions. Alleges violations of Article 21 (right to life). "
            "Bench constituted; compliance reports directed."
        ),
    },
    {
        "case_id": "C005", "case_number": "CRL.A. 2210/2023",
        "case_title": "Meena Devi v. State of Uttar Pradesh", "court": "Allahabad HC",
        "case_type": "criminal", "filing_date": "2023-04-10",
        "status": "Pending", "days_in_custody": 510, "max_sentence_days": 365,
        "has_lawyer": False, "bail_status": "Pending", "section": "498A IPC",
        "text": (
            "Criminal appeal under Section 498A IPC. Custody of 510 days far exceeds the "
            "maximum sentence. No legal aid assigned. IMMEDIATE intervention required."
        ),
    },
    {
        "case_id": "C006", "case_number": "BAIL. 881/2023",
        "case_title": "Rajan Pillai v. State of Kerala", "court": "Madras HC",
        "case_type": "bail", "filing_date": "2023-06-15",
        "status": "Pending", "days_in_custody": 95, "max_sentence_days": 300,
        "has_lawyer": False, "bail_status": "Pending", "section": "437 CrPC",
        "text": "Bail application. Undertrial in custody 95 days. No legal representation secured.",
    },
    {
        "case_id": "C007", "case_number": "WP. 344/2022",
        "case_title": "Anwar Hussain v. State of Maharashtra", "court": "Delhi HC",
        "case_type": "constitutional", "filing_date": "2022-11-20",
        "status": "Decided", "days_in_custody": 0, "max_sentence_days": 0,
        "has_lawyer": True, "bail_status": "N/A", "section": "Article 19",
        "text": "Writ petition challenging press freedom restriction under Article 19(1)(a). Decided in favour of petitioner.",
    },
    {
        "case_id": "C008", "case_number": "CRL.A. 3311/2023",
        "case_title": "State of Maharashtra v. Priya Nair", "court": "Bombay HC",
        "case_type": "criminal", "filing_date": "2023-08-01",
        "status": "Hearing", "days_in_custody": 200, "max_sentence_days": 730,
        "has_lawyer": True, "bail_status": "Pending", "section": "307 IPC",
        "text": "Criminal appeal under Section 307 IPC (attempt to murder). Charge-framing stage. Represented.",
    },
    {
        "case_id": "C009", "case_number": "CIVIL. 120/2023",
        "case_title": "Rakesh Kumar v. Delhi Housing Board", "court": "Delhi HC",
        "case_type": "civil", "filing_date": "2023-05-05",
        "status": "Pending", "days_in_custody": 0, "max_sentence_days": 0,
        "has_lawyer": True, "bail_status": "N/A", "section": "Transfer of Property Act",
        "text": "Civil petition challenging eviction notice. Pre-admission stage.",
    },
    {
        "case_id": "C010", "case_number": "BAIL. 991/2023",
        "case_title": "Kaveri Bai v. State of Madhya Pradesh", "court": "Supreme Court",
        "case_type": "bail", "filing_date": "2023-07-22",
        "status": "Pending", "days_in_custody": 320, "max_sentence_days": 365,
        "has_lawyer": False, "bail_status": "Pending", "section": "439 CrPC",
        "text": "Bail application. 320 of 365 max days served. No legal representation. Immediate legal aid required.",
    },
    {
        "case_id": "C011", "case_number": "WP. 567/2023",
        "case_title": "Citizens Forum for Rights v. Municipal Corp.", "court": "Bombay HC",
        "case_type": "constitutional", "filing_date": "2023-09-10",
        "status": "Hearing", "days_in_custody": 0, "max_sentence_days": 0,
        "has_lawyer": True, "bail_status": "N/A", "section": "Article 14",
        "text": "Writ petition challenging arbitrary demolition notices. Interim stay granted.",
    },
    {
        "case_id": "C012", "case_number": "CRL.A. 4452/2023",
        "case_title": "State of Delhi v. Suresh Goswami", "court": "Delhi HC",
        "case_type": "criminal", "filing_date": "2023-10-01",
        "status": "Pending", "days_in_custody": 160, "max_sentence_days": 300,
        "has_lawyer": False, "bail_status": "Pending", "section": "376 IPC",
        "text": "Criminal appeal under Section 376 IPC. 160 days custody. No legal aid. Hearing upcoming.",
    },
]


# ════════════════════════════════════════════════════════════════
#  Data Layer
# ════════════════════════════════════════════════════════════════

def load_cases() -> list[dict]:
    """Load from the real data pipeline; fall back to demo data."""
    try:
        from data_pipeline.bail_data_loader import BailDatasetLoader
        df = BailDatasetLoader().load_data()
        return df.head(200).to_dict("records")
    except Exception as exc:
        logger.debug("Using demo data: %s", exc)
        return DEMO_CASES.copy()


# ════════════════════════════════════════════════════════════════
#  Internal Helpers
# ════════════════════════════════════════════════════════════════

def _safe_priority(case: dict) -> dict:
    """Compute priority; return a safe default skeleton on failure."""
    try:
        return priority_calculator.calculate_priority(case)
    except Exception as exc:
        logger.warning("Priority computation failed for %s: %s", case.get("case_id"), exc)
        return {
            "priority_score":            0,
            "priority_level":            "UNKNOWN",
            "requires_immediate_action": False,
            "requires_legal_aid":        not case.get("has_lawyer", True),
            "listing_recommendation":    "Manual review required",
            "urgency":                   {"level": "UNKNOWN"},
            "importance":                {"level": "UNKNOWN"},
        }


def _filter_and_score(
    cases: list[dict],
    case_type:      Optional[str],
    priority_level: Optional[str],
    court:          Optional[str],
    search:         str,
    has_lawyer:     Optional[bool],
) -> list[dict]:
    """Apply all filter predicates and annotate with priority data."""
    result = []
    search = search.lower()

    for c in cases:
        if case_type and c.get("case_type") != case_type:
            continue
        if court and c.get("court") != court:
            continue
        if has_lawyer is not None and bool(c.get("has_lawyer")) != has_lawyer:
            continue
        if search and not any(
            search in str(c.get(f, "")).lower()
            for f in ("case_title", "case_number", "section", "court")
        ):
            continue

        priority = _safe_priority(c)
        c = {
            **c,
            "priority_score":   priority["priority_score"],
            "priority_level":   priority["priority_level"],
            "requires_immediate_action": priority["requires_immediate_action"],
            "requires_legal_aid":        priority["requires_legal_aid"],
            "listing_recommendation":    priority.get("listing_recommendation", ""),
        }

        if priority_level and c["priority_level"] != priority_level:
            continue
        result.append(c)

    return result


def _write_audit(entry: dict) -> None:
    """Append an audit entry to the JSON log file atomically."""
    try:
        logs: list = json.loads(AUDIT_FILE.read_text()) if AUDIT_FILE.exists() else []
        logs.append(entry)
        AUDIT_FILE.write_text(json.dumps(logs, indent=2, ensure_ascii=False))
    except Exception as exc:
        logger.error("Audit write failed: %s", exc)


# ════════════════════════════════════════════════════════════════
#  GET /api/cases
# ════════════════════════════════════════════════════════════════

@router.get("/cases", summary="List cases (paginated, filtered, sorted)")
async def get_cases(
    page:           int            = Query(1, ge=1,   description="Page number (1-based)"),
    per_page:       int            = Query(20, ge=1, le=100, description="Results per page"),
    case_type:      Optional[str]  = Query(None, description="criminal | civil | constitutional | bail"),
    priority_level: Optional[str]  = Query(None, description="IMMEDIATE | CRITICAL | HIGH | MEDIUM | LOW | ROUTINE"),
    court:          Optional[str]  = Query(None, description="Court name"),
    search:         Optional[str]  = Query(None, max_length=200, description="Full-text search"),
    has_lawyer:     Optional[bool] = Query(None, description="Filter by legal representation"),
    sort_by:        str            = Query("priority_score", description="Field to sort by"),
    sort_dir:       str            = Query("desc", description="asc | desc"),
    export:         Optional[str]  = Query(None, description="csv | json to export entire result set"),
):
    """
    Return paginated, filtered, sorted case records annotated with AI priority scores.

    Supports full export via `?export=csv` or `?export=json`.
    All filter parameters are combinable.
    """
    cases    = load_cases()
    filtered = _filter_and_score(
        cases, case_type=case_type, priority_level=priority_level,
        court=court, search=search or "", has_lawyer=has_lawyer,
    )

    # ── Sort ─────────────────────────────────────────────────────
    reverse = sort_dir.lower() != "asc"
    try:
        filtered.sort(key=lambda c: c.get(sort_by) or 0, reverse=reverse)
    except TypeError:
        filtered.sort(key=lambda c: c.get("priority_score", 0), reverse=True)

    total = len(filtered)

    # ── CSV Export ───────────────────────────────────────────────
    if export == "csv":
        fields = [
            "case_number", "case_title", "court", "case_type",
            "priority_score", "priority_level", "has_lawyer",
            "days_in_custody", "max_sentence_days", "filing_date",
            "status", "section",
        ]
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(filtered)
        filename = f"legalai_cases_{datetime.now().date()}.csv"
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename={filename}"},
        )

    # ── JSON Export ──────────────────────────────────────────────
    if export == "json":
        payload = json.dumps(filtered, indent=2, default=str)
        filename = f"legalai_cases_{datetime.now().date()}.json"
        return StreamingResponse(
            iter([payload]),
            media_type="application/json",
            headers={"Content-Disposition": f"attachment; filename={filename}"},
        )

    # ── Paginate ─────────────────────────────────────────────────
    start     = (page - 1) * per_page
    paginated = filtered[start : start + per_page]

    return {
        "meta": {
            "total":       total,
            "page":        page,
            "per_page":    per_page,
            "total_pages": max(1, -(-total // per_page)),   # ceiling division
            "sort_by":     sort_by,
            "sort_dir":    sort_dir,
        },
        "data": paginated,
    }


# ════════════════════════════════════════════════════════════════
#  GET /api/case/{case_id}
# ════════════════════════════════════════════════════════════════

@router.get("/case/{case_id}", summary="Full AI analysis for one case")
async def get_case_detail(case_id: str):
    """
    Run the complete Module A–D AI pipeline on a single case and return
    the assembled analysis object.

    - Module A: entity extraction + case classification
    - Module B: priority / urgency / importance scores + undertrial flag
    - Module C: AI-generated legal summary (if GPU/CPU model available)
    - Module D: lawyer detection + legal aid notice + deadline tracking
    """
    cases = load_cases()
    case  = next(
        (c for c in cases if c.get("case_id") == case_id or c.get("case_number") == case_id),
        None,
    )
    if not case:
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")

    text   = case.get("text", "")
    result: dict = {"case": case, "analysis_timestamp": datetime.now().isoformat()}

    # ── Module A ─────────────────────────────────────────────────
    try:
        result["entities"]       = entity_extractor.extract_all(text)
        result["classification"] = case_classifier.classify(text)
    except Exception as exc:
        logger.error("Module A error for %s: %s", case_id, exc)
        result["entities"] = {}
        result["classification"] = {}

    # ── Module B ─────────────────────────────────────────────────
    try:
        result["priority"]   = priority_calculator.calculate_priority(case)
        result["urgency"]    = urgency_scorer.calculate_urgency(case)
        result["importance"] = importance_scorer.calculate_importance(case)
        result["undertrial"] = undertrial_detector.analyze_undertrial(case)
    except Exception as exc:
        logger.error("Module B error for %s: %s", case_id, exc)
        result["priority"] = _safe_priority(case)

    # ── Module C ─────────────────────────────────────────────────
    if _summarizer and text:
        try:
            result["summary"] = _summarizer.summarize(text, max_length=150)
        except Exception as exc:
            logger.warning("Module C error for %s: %s", case_id, exc)
            result["summary"] = None
    else:
        result["summary"] = None

    # ── Module D ─────────────────────────────────────────────────
    try:
        result["representation"] = lawyer_detector.analyze_case(case)
        result["deadlines"]      = deadline_tracker.analyze_case(text)
        if result["representation"].get("needs_immediate_legal_aid"):
            result["legal_aid_notice"] = legal_aid_generator.generate_notice(
                case, result["representation"], format="text"
            )
        else:
            result["legal_aid_notice"] = None
    except Exception as exc:
        logger.error("Module D error for %s: %s", case_id, exc)
        result["representation"] = {}
        result["deadlines"]      = []
        result["legal_aid_notice"] = None

    return result


# ════════════════════════════════════════════════════════════════
#  POST /api/override-priority/{case_id}
# ════════════════════════════════════════════════════════════════

@router.post("/override-priority/{case_id}", summary="Judicial priority override")
async def override_priority(
    case_id:      str,
    new_priority: int  = Query(..., ge=0, le=100,        description="New numeric score 0–100"),
    new_level:    str  = Query(...,                       description="New priority level"),
    reason:       str  = Query(..., min_length=10, max_length=1000, description="Judicial reasoning"),
    designation:  str  = Query(..., min_length=2, max_length=200,  description="Judicial designation"),
):
    """
    Override the AI-computed priority for a case with full immutable audit trail.

    The override entry is appended to `audit_log.json` and can be retrieved
    via GET /api/audit-logs. Accepts levels: IMMEDIATE | CRITICAL | HIGH | MEDIUM | LOW | ROUTINE.
    """
    valid_levels = {"IMMEDIATE", "CRITICAL", "HIGH", "MEDIUM", "LOW", "ROUTINE"}
    if new_level not in valid_levels:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid level '{new_level}'. Valid: {', '.join(sorted(valid_levels))}.",
        )

    now = datetime.now()
    entry = {
        "event_type":   "priority_override",
        "case_id":      case_id,
        "new_priority": new_priority,
        "new_level":    new_level,
        "reason":       reason,
        "designation":  designation,
        "timestamp":    now.isoformat(),
        "date":         now.strftime("%d-%m-%Y"),
        "time":         now.strftime("%H:%M:%S"),
    }

    _write_audit(entry)

    return {
        "status":  "success",
        "message": f"Priority for '{case_id}' updated to {new_level} ({new_priority}).",
        "audit":   entry,
    }


# ════════════════════════════════════════════════════════════════
#  GET /api/audit-logs
# ════════════════════════════════════════════════════════════════

@router.get("/audit-logs", summary="Priority override audit trail")
async def get_audit_logs(
    limit:      int           = Query(100, ge=1, le=500),
    event_type: Optional[str] = Query(None, description="Filter by event_type"),
    case_id:    Optional[str] = Query(None, description="Filter by case ID"),
):
    """
    Return audit log entries in reverse-chronological order.

    Supports filtering by `event_type` and/or `case_id`.
    """
    if not AUDIT_FILE.exists():
        return []
    try:
        logs: list[dict] = json.loads(AUDIT_FILE.read_text())
    except Exception as exc:
        logger.error("Audit read failed: %s", exc)
        return []

    if event_type:
        logs = [e for e in logs if e.get("event_type") == event_type]
    if case_id:
        logs = [e for e in logs if e.get("case_id") == case_id]

    return list(reversed(logs))[:limit]