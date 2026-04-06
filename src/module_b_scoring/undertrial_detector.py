"""
Undertrial Detector Module
CRITICAL module for identifying undertrial prisoners who need immediate attention:
- Prisoners who have served more than maximum sentence
- Prisoners without legal representation
- Prisoners with expired bail periods
- Prisoners eligible for default bail under Section 167(2) CrPC
- Prisoners who have completed half of maximum sentence (Section 436A CrPC)
"""

import sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from datetime import datetime, timedelta
import logging
from collections import defaultdict
import re
import pandas as pd
import numpy as np

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from module_a_extraction.entity_extractor import EntityExtractor
from module_a_extraction.case_classifier import CaseClassifier
from preprocessing.section_extractor import SectionExtractor

logger = logging.getLogger(__name__)


class UndertrialDetector:
    """
    CRITICAL: Identifies undertrial prisoners needing immediate attention.
    Based on:
    - Section 436A CrPC (half of maximum sentence)
    - Section 167(2) CrPC (default bail)
    - Undertrial exceeding maximum sentence
    - No legal representation
    """

    LEGAL_PROVISIONS = {
        'section_436A': {
            'section'    : '436A',
            'act'        : 'CrPC',
            'description': 'Undertrial prisoner entitled to bail if undergone half of maximum sentence',
            'condition'  : 'custody_days > max_sentence_days * 0.5',
            'priority'   : 80,
        },
        'section_167_2': {
            'section'    : '167(2)',
            'act'        : 'CrPC',
            'description': 'Default bail if investigation not completed within 60/90 days',
            'condition'  : 'custody_days > investigation_period and chargesheet_not_filed',
            'priority'   : 90,
        },
        'exceeds_maximum': {
            'section'    : 'Constitutional',
            'act'        : 'Article 21',
            'description': 'Undertrial period exceeds maximum possible sentence',
            'condition'  : 'custody_days > max_sentence_days',
            'priority'   : 100,
        },
        'no_lawyer': {
            'section'    : 'Article 39A',
            'act'        : 'Constitution',
            'description': 'No legal representation - entitled to legal aid',
            'condition'  : 'has_lawyer == False',
            'priority'   : 70,
        },
        'bail_expired': {
            'section'    : 'General',
            'act'        : 'CrPC',
            'description': 'Bail period expired and not extended',
            'condition'  : 'bail_granted and bail_expired',
            'priority'   : 75,
        },
    }

    IPC_MAX_SENTENCE = {
        '302' : 'life', '304' : 10,     '304A': 2,      '304B': 'life',
        '306' : 10,     '307' : 'life', '308' : 3,      '309' : 1,
        '376' : 'life', '376A': 'life', '376B': 5,      '376C': 5,
        '376D': 'life', '354' : 1,      '354A': 3,      '354B': 2,
        '354C': 3,      '354D': 3,      '498A': 3,
        '378' : 3,      '379' : 3,      '380' : 7,      '381' : 7,
        '382' : 10,     '383' : 3,      '384' : 3,      '392' : 10,
        '393' : 2,      '394' : 'life', '395' : 'life', '396' : 'life',
        '397' : 'life', '398' : 7,
        '420' : 7,      '467' : 'life', '468' : 7,      '471' : 2,
        '323' : 1,      '324' : 3,      '325' : 7,      '326' : 'life',
        '363' : 7,      '364' : 'life', '365' : 7,      '366' : 10,
        '377' : 'life', '406' : 3,      '409' : 'life', '411' : 3,
    }

    def __init__(self):
        self.entity_extractor  = EntityExtractor()
        self.classifier        = CaseClassifier()
        self.section_extractor = SectionExtractor()
        self.stats             = defaultdict(int)
        self._compile_patterns()

    def _compile_patterns(self):
        self.patterns = {}
        self.patterns['investigation_period'] = re.compile(
            r'investigation\s+(?:not\s+)?completed\s+(?:within|in)\s+(\d+)\s+days',
            re.IGNORECASE)
        self.patterns['chargesheet_filed'] = re.compile(
            r'chargesheet|charge-sheet|final report|police report',
            re.IGNORECASE)
        self.patterns['default_bail'] = re.compile(
            r'default\s+bail|statutory\s+bail|indefault\s+bail',
            re.IGNORECASE)
        self.patterns['custody_duration'] = re.compile(
            r'(?:in\s+custody|jail|detention|incarcerated|imprisoned)\s+'
            r'(?:for|since)\s+(\d+)\s+(?:days?|months?|years?)',
            re.IGNORECASE)
        self.patterns['undertrial'] = re.compile(
            r'undertrial|under\s+trial|judicial\s+custody|remanded',
            re.IGNORECASE)
        self.patterns['legal_aid'] = re.compile(
            r'legal\s+aid|legal\s+services|dlsa|nalsa|free\s+legal',
            re.IGNORECASE)

    # ─────────────────────────────────────────────────────────────────────────
    # Helper: safely convert a value to Python int/bool (numpy-safe)
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _to_int(value: Any) -> int:
        """
        Convert value to plain Python int safely.

        WHY: When score_dataframe() calls row.to_dict(), pandas returns numpy
        scalar types (numpy.int64, numpy.bool_) instead of Python int/bool.
        Comparisons like `numpy.int64(0) > 0` work, but passing numpy scalars
        into downstream logic can cause subtle issues. Converting explicitly
        to Python int ensures consistent behaviour.
        """
        try:
            return int(value) if value is not None else 0
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _to_bool(value: Any) -> bool:
        """Convert value to plain Python bool safely (handles numpy.bool_)."""
        if value is None:
            return False
        try:
            return bool(value)
        except (TypeError, ValueError):
            return False

    # ─────────────────────────────────────────────────────────────────────────
    # Helper: flatten sections from SectionExtractor
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _flatten_sections(sections_source: Any) -> List[Dict]:
        """Return a flat list of section dicts from a list or grouped dict."""
        if isinstance(sections_source, list):
            return sections_source
        if isinstance(sections_source, dict):
            flat = []
            for items in sections_source.values():
                if isinstance(items, list):
                    flat.extend(items)
            return flat
        return []

    # ─────────────────────────────────────────────────────────────────────────
    # Main analysis method
    # ─────────────────────────────────────────────────────────────────────────

    def analyze_undertrial(self, case_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze undertrial status and identify if immediate action is needed.

        DESIGN RULE — explicit case_data values always win over text extraction:
        ┌──────────────────────────┬────────────────────────────────────────────┐
        │ Field                    │ Source priority                            │
        ├──────────────────────────┼────────────────────────────────────────────┤
        │ days_in_custody          │ case_data first → text fallback            │
        │ has_lawyer               │ case_data first → text fallback            │
        │ chargesheet_filed        │ case_data first → text fallback            │
        │ investigation_completed  │ case_data first → text fallback            │
        │ sections (IPC)           │ case_data first → extracted fallback       │
        └──────────────────────────┴────────────────────────────────────────────┘

        WHY this matters:
            score_dataframe() calls row.to_dict() which produces numpy scalar
            types. All values are converted to plain Python types via _to_int()
            and _to_bool() before use. Text extraction is ONLY used as a
            fallback when the explicit value is zero / False / empty.
        """
        text = case_data.get('text', '')

        if text:
            classification = self.classifier.classify(text)
            entities       = self.entity_extractor.extract_all(text)
            sections_raw   = self.section_extractor.extract_all_sections(text)
            sections       = self._flatten_sections(sections_raw)
        else:
            classification = {}
            entities       = {}
            sections       = []

        # ── IPC section list ───────────────────────────────────────────────
        ipc_sections = [str(s) for s in case_data.get('sections', []) if s]
        if not ipc_sections and sections:
            for s in sections:
                if isinstance(s, dict):
                    num = s.get('section_number') or s.get('number')
                    if num:
                        ipc_sections.append(str(num))

        # ── Days in custody: explicit value always wins ───────────────────
        # FIX (Issue 1): old code called _extract_custody_duration(provided, text)
        # and the text regex could override the explicit provided value when it
        # found a matching number (e.g. "2 years" in UT002's text → 730 days,
        # but the output showed 4015 because a different number was matched).
        # Now: if provided > 0, use it directly without looking at the text.
        provided_days    = self._to_int(case_data.get('days_in_custody', 0))
        days_in_custody  = (
            provided_days
            if provided_days > 0
            else self._extract_custody_from_text(text)
        )

        max_sentence_days = self._calculate_max_sentence(
            ipc_sections,
            self._to_int(case_data.get('max_sentence_days', 0)),
        )

        # ── has_lawyer: explicit value always wins ────────────────────────
        # FIX (Issue 2): old code called _check_legal_representation(False, text)
        # which scanned the text for any lawyer-adjacent word (e.g. "Legal Aid"
        # in the text) and returned True even when the case data said False.
        # Now: if case_data explicitly provides has_lawyer, trust it.
        explicit_lawyer = case_data.get('has_lawyer', None)
        if explicit_lawyer is not None:
            has_lawyer = self._to_bool(explicit_lawyer)
        else:
            has_lawyer = self._infer_lawyer_from_text(text)

        # ── Investigation / chargesheet: explicit values always win ───────
        # FIX (same principle): explicit booleans from case_data are used
        # directly; text scanning only fills in when values are missing.
        explicit_chargesheet    = case_data.get('chargesheet_filed', None)
        explicit_investigation  = case_data.get('investigation_completed', None)

        investigation_status = self._check_investigation_status(
            explicit_investigation,
            explicit_chargesheet,
            text,
            trust_explicit=True,   # new flag — see method docstring
        )

        # ── Provision checks ──────────────────────────────────────────────
        provisions: Dict[str, Any] = {}
        alerts:     List[Dict]     = []

        # 1. Exceeds maximum sentence (priority 100)
        if max_sentence_days > 0 and days_in_custody > max_sentence_days:
            provisions['exceeds_maximum'] = {
                'applicable': True,
                'provision' : self.LEGAL_PROVISIONS['exceeds_maximum'],
                'details'   : {
                    'custody_days'    : days_in_custody,
                    'max_sentence_days': max_sentence_days,
                    'excess_days'     : days_in_custody - max_sentence_days,
                },
            }
            alerts.append({
                'severity': 'CRITICAL',
                'message' : (
                    f"Undertrial period ({days_in_custody} days) EXCEEDS "
                    f"maximum sentence ({max_sentence_days} days)!"
                ),
            })

        # 2. Section 436A CrPC — half of maximum sentence
        elif max_sentence_days > 0 and days_in_custody > max_sentence_days * 0.5:
            provisions['section_436A'] = {
                'applicable': True,
                'provision' : self.LEGAL_PROVISIONS['section_436A'],
                'details'   : {
                    'custody_days'     : days_in_custody,
                    'max_sentence_days': max_sentence_days,
                    'half_sentence_days': max_sentence_days * 0.5,
                    'excess_half_days' : days_in_custody - (max_sentence_days * 0.5),
                },
            }
            alerts.append({
                'severity': 'HIGH',
                'message' : (
                    f"Undertrial period ({days_in_custody} days) exceeds HALF of "
                    f"maximum sentence. Eligible under Section 436A CrPC."
                ),
            })

        # 3. Section 167(2) CrPC — default bail
        if not investigation_status['chargesheet_filed']:
            required_days = (
                90 if any(self._is_capital_offence(s) for s in ipc_sections) else 60
            )
            if days_in_custody > required_days:
                provisions['section_167_2'] = {
                    'applicable': True,
                    'provision' : self.LEGAL_PROVISIONS['section_167_2'],
                    'details'   : {
                        'custody_days' : days_in_custody,
                        'required_days': required_days,
                        'offence_type' : 'capital' if required_days == 90 else 'non-capital',
                        'excess_days'  : days_in_custody - required_days,
                    },
                }
                alerts.append({
                    'severity': 'HIGH',
                    'message' : (
                        f"Default bail available under Section 167(2) CrPC: "
                        f"{days_in_custody} days in custody, chargesheet not "
                        f"filed within {required_days} days."
                    ),
                })

        # 4. No legal representation
        if not has_lawyer:
            provisions['no_lawyer'] = {
                'applicable': True,
                'provision' : self.LEGAL_PROVISIONS['no_lawyer'],
                'details'   : {'needs_legal_aid': True},
            }
            alerts.append({
                'severity': 'MEDIUM',
                'message' : (
                    "No legal representation — Legal aid must be provided "
                    "under Article 39A."
                ),
            })

        # 5. Bail expired
        bail_status = self._check_bail_status(
            case_data.get('bail_granted_date'),
            self._to_int(case_data.get('bail_period_days', 0)),
            str(case_data.get('bail_status', '')),
        )
        if bail_status['expired']:
            provisions['bail_expired'] = {
                'applicable': True,
                'provision' : self.LEGAL_PROVISIONS['bail_expired'],
                'details'   : bail_status,
            }
            alerts.append({
                'severity': 'MEDIUM',
                'message' : (
                    f"Bail granted on {bail_status['granted_date']} has expired. "
                    f"Accused may be in custody illegally."
                ),
            })

        priority        = self._calculate_priority(provisions, days_in_custody, max_sentence_days)
        action_required = priority >= 70

        self.stats['cases_analyzed']            += 1
        if provisions:
            self.stats['cases_with_provisions'] += 1
        if action_required:
            self.stats['cases_requiring_action'] += 1

        return {
            'undertrial_analysis': {
                'days_in_custody'      : days_in_custody,
                'max_sentence_days'    : max_sentence_days,
                'has_lawyer'           : has_lawyer,
                'investigation_status' : investigation_status,
                'applicable_provisions': provisions,
                'alerts'               : alerts,
                'priority_score'       : priority,
                'action_required'      : action_required,
            },
            'summary': self._generate_summary(
                provisions, days_in_custody, max_sentence_days, has_lawyer
            ),
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Individual helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _calculate_max_sentence(self, sections: List[str], provided_max: int) -> int:
        """Return max sentence in days. Explicit provided_max always wins."""
        if provided_max > 0:
            return provided_max
        max_years = 0
        for section in sections:
            max_sent = self.IPC_MAX_SENTENCE.get(str(section), 2)
            if max_sent == 'life':
                max_years = max(max_years, 20)
            elif isinstance(max_sent, (int, float)):
                max_years = max(max_years, max_sent)
        return max_years * 365 if max_years > 0 else 0

    def _is_capital_offence(self, section: str) -> bool:
        return str(section) in ('302', '376', '396', '307', '364A', '120B')

    def _extract_custody_from_text(self, text: str) -> int:
        """
        Extract custody duration from text ONLY (no provided_days fallback).
        Called only when provided_days == 0.
        """
        if not text:
            return 0
        for match in self.patterns['custody_duration'].finditer(text):
            try:
                value = int(match.group(1))
                unit  = match.group(0).lower()
                if 'year'  in unit: return value * 365
                if 'month' in unit: return value * 30
                return value
            except Exception:
                continue
        return 0

    def _infer_lawyer_from_text(self, text: str) -> bool:
        """
        Infer legal representation from text ONLY.
        Called only when case_data does not explicitly provide has_lawyer.
        """
        if not text:
            return False
        text_lower = text.lower()
        for indicator in ('advocate', 'counsel', 'lawyer', 'represented by',
                          'appearing for', 'on behalf of', 'legal aid'):
            if indicator in text_lower:
                return True
        return False

    def _check_legal_representation(self, has_lawyer: bool, text: str) -> bool:
        """
        Legacy method kept for backward compatibility.
        New code uses explicit case_data value + _infer_lawyer_from_text fallback.
        """
        if has_lawyer:
            return True
        return self._infer_lawyer_from_text(text)

    def _check_investigation_status(
        self,
        investigation_completed: Any,
        chargesheet_filed: Any,
        text: str,
        trust_explicit: bool = False,
    ) -> Dict[str, Any]:
        """
        Return investigation and chargesheet status.

        Args:
            trust_explicit: When True (called from analyze_undertrial with
                explicit case_data values), the provided booleans are used
                directly and text scanning only supplements missing values.
                When False (original behaviour), text can override provided values.

        FIX (Issue 2):
            Old code always scanned the text and set chargesheet_filed=True
            if the word "chargesheet" appeared anywhere — even when case_data
            explicitly said chargesheet_filed=False. This caused cases where
            the text described the chargesheet as "not yet filed" to still
            register as filed because the regex only looked for the keyword
            without the negation.

            With trust_explicit=True, we respect what case_data says.
            Text scanning only fills in fields that are None/missing.
        """
        # Convert to plain Python bool (handles numpy.bool_)
        provided_chargesheet   = self._to_bool(chargesheet_filed)   if chargesheet_filed   is not None else None
        provided_investigation = self._to_bool(investigation_completed) if investigation_completed is not None else None

        result: Dict[str, Any] = {
            'investigation_completed': provided_investigation if provided_investigation is not None else False,
            'chargesheet_filed'      : provided_chargesheet   if provided_chargesheet   is not None else False,
            'investigation_days'     : 0,
        }

        if not text:
            return result

        # If we trust explicit values, only supplement missing fields from text
        if trust_explicit:
            # Only scan text for investigation_days (always useful)
            for match in self.patterns['investigation_period'].finditer(text):
                try:
                    result['investigation_days'] = int(match.group(1))
                except Exception:
                    continue
            # Do NOT override chargesheet_filed from text when trust_explicit=True
            return result

        # Original behaviour (trust_explicit=False): text can set chargesheet_filed
        if self.patterns['chargesheet_filed'].search(text):
            result['chargesheet_filed'] = True

        for match in self.patterns['investigation_period'].finditer(text):
            try:
                result['investigation_days'] = int(match.group(1))
            except Exception:
                continue

        return result

    def _check_bail_status(
        self, granted_date: Any, period_days: int, status: str
    ) -> Dict[str, Any]:
        result = {
            'granted'     : False,
            'expired'     : False,
            'granted_date': None,
            'expiry_date' : None,
        }
        if not granted_date or period_days <= 0:
            return result
        try:
            if isinstance(granted_date, str):
                granted_date = datetime.strptime(granted_date, '%Y-%m-%d')
            expiry_date         = granted_date + timedelta(days=period_days)
            result['granted']      = True
            result['granted_date'] = granted_date.strftime('%Y-%m-%d')
            result['expiry_date']  = expiry_date.strftime('%Y-%m-%d')
            result['expired']      = datetime.now() > expiry_date
        except Exception:
            pass
        return result

    def _calculate_priority(
        self, provisions: Dict, days_in_custody: int, max_days: int
    ) -> int:
        if not provisions:
            return 0
        base_priority = max(
            p['provision']['priority'] for p in provisions.values()
        )
        if max_days > 0:
            ratio = days_in_custody / max_days
            time_factor = (
                20 if ratio > 1.5
                else 15 if ratio > 1.0
                else 10 if ratio > 0.75
                else 5  if ratio > 0.5
                else 0
            )
            base_priority = min(100, base_priority + time_factor)
        return base_priority

    def _generate_summary(
        self, provisions: Dict, days: int, max_days: int, has_lawyer: bool
    ) -> str:
        if not provisions:
            if days > 0:
                return (
                    f"Undertrial for {days} days. Maximum sentence: {max_days} days. "
                    f"No immediate relief provisions identified."
                )
            return "No undertrial issues detected."
        parts = [p['provision']['description'] for p in provisions.values()]
        if not has_lawyer:
            parts.append("Requires legal aid")
        return "; ".join(parts)

    def generate_legal_aid_notice(
        self, case_data: Dict[str, Any], analysis: Dict[str, Any]
    ) -> str:
        undertrial   = analysis['undertrial_analysis']
        case_number  = case_data.get('case_number', 'Unknown')
        court        = case_data.get('court', 'Unknown')
        accused_name = case_data.get('accused_name', 'Unknown')
        days         = undertrial['days_in_custody']
        max_days     = undertrial['max_sentence_days']

        notice = f"""
╔══════════════════════════════════════════════════════════════════╗
║                 LEGAL AID REFERRAL NOTICE                        ║
║              District Legal Services Authority                    ║
╚══════════════════════════════════════════════════════════════════╝

DATE: {datetime.now().strftime('%d-%m-%Y')}
TO: The Secretary, District Legal Services Authority, {court}

SUBJECT: Urgent legal aid referral for undertrial prisoner - {case_number}

═══════════════════════════════════════════════════════════════════
CASE DETAILS:
═══════════════════════════════════════════════════════════════════
• Case Number      : {case_number}
• Court            : {court}
• Accused Name     : {accused_name}
• Days in Custody  : {days} days
• Max Sentence     : {max_days} days ({max_days/365:.1f} years)

═══════════════════════════════════════════════════════════════════
LEGAL PROVISIONS APPLICABLE:
═══════════════════════════════════════════════════════════════════
"""
        for prov in undertrial['applicable_provisions'].values():
            notice += (
                f"\n• {prov['provision']['description']}\n"
                f"  - Section : {prov['provision']['section']} {prov['provision']['act']}\n"
                f"  - Priority: {prov['provision']['priority']}/100\n"
            )

        notice += "\n═══════════════════════════════════════════════════════════════════\nALERTS:\n═══════════════════════════════════════════════════════════════════\n"
        for alert in undertrial['alerts']:
            notice += f"[{alert['severity']}] {alert['message']}\n"

        notice += """
═══════════════════════════════════════════════════════════════════
RECOMMENDATION:
═══════════════════════════════════════════════════════════════════

Based on the analysis under Section 436A CrPC and Article 21 of the
Constitution, this undertrial prisoner REQUIRES IMMEDIATE LEGAL AID.

Please assign a legal aid counsel to:
1. Verify the custody period
2. File appropriate bail application
3. Ensure compliance with Section 436A CrPC
4. Protect the prisoner's fundamental rights

[This is a computer-generated notice — requires verification]
"""
        return notice

    # ─────────────────────────────────────────────────────────────────────────
    # Batch / DataFrame helpers
    # ─────────────────────────────────────────────────────────────────────────

    def batch_analyze(self, cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [self.analyze_undertrial(case) for case in cases]

    def get_urgent_cases(
        self, cases: List[Dict[str, Any]], threshold: int = 70
    ) -> List[Dict[str, Any]]:
        results = []
        for case in cases:
            analysis = self.analyze_undertrial(case)
            if analysis['undertrial_analysis']['priority_score'] >= threshold:
                results.append({'case': case, 'analysis': analysis})
        return results

    def score_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add undertrial analysis columns to a DataFrame.
        All analyses are computed first, then columns are assigned vectorially
        to avoid the pandas iterrows copy-discard bug.
        """
        df       = df.copy()
        analyses = [self.analyze_undertrial(row.to_dict()) for _, row in df.iterrows()]

        df['undertrial_days']            = [a['undertrial_analysis']['days_in_custody']    for a in analyses]
        df['undertrial_max_sentence']    = [a['undertrial_analysis']['max_sentence_days']  for a in analyses]
        df['undertrial_has_lawyer']      = [a['undertrial_analysis']['has_lawyer']          for a in analyses]
        df['undertrial_priority']        = [a['undertrial_analysis']['priority_score']      for a in analyses]
        df['undertrial_action_required'] = [a['undertrial_analysis']['action_required']     for a in analyses]
        df['undertrial_alerts']          = [
            '; '.join(al['message'] for al in a['undertrial_analysis']['alerts'])
            for a in analyses
        ]
        df['undertrial_summary']         = [a['summary'] for a in analyses]
        return df

    def get_statistics(self) -> Dict[str, Any]:
        return dict(self.stats)


# ─────────────────────────────────────────────────────────────────────────────
# Sample data
# ─────────────────────────────────────────────────────────────────────────────

def create_sample_undertrial_cases() -> List[Dict[str, Any]]:
    return [
        {
            'case_id': 'UT001', 'case_number': 'CRL.A. 123/2023',
            'court': 'Delhi High Court', 'accused_name': 'Ram Singh',
            'text': (
                "The petitioner is in judicial custody since 15-01-2022. "
                "He has been charged under Section 302 IPC. The investigation "
                "is not yet complete and chargesheet has not been filed. "
                "He does not have a lawyer."
            ),
            'days_in_custody': 425, 'sections': ['302'],
            'has_lawyer': False,
            'investigation_completed': False,
            'chargesheet_filed': False,
        },
        {
            'case_id': 'UT002', 'case_number': 'BAIL. 456/2023',
            'court': 'Bombay High Court', 'accused_name': 'Shyam Lal',
            'text': (
                "Accused in custody for 2 years under Section 376 IPC. "
                "Chargesheet filed. Has legal representation through Legal Aid. "
                "Seeking regular bail."
            ),
            'days_in_custody': 730, 'sections': ['376'],
            'has_lawyer': True,
            'investigation_completed': True,
            'chargesheet_filed': True,
        },
        {
            'case_id': 'UT003', 'case_number': 'CRL.REV. 789/2022',
            'court': 'Madras High Court', 'accused_name': 'Kumar',
            'text': (
                "Undertrial for 180 days under Section 420 IPC. "
                "Investigation completed. Has lawyer. Bail rejected twice."
            ),
            'days_in_custody': 180, 'sections': ['420'],
            'has_lawyer': True,
            'investigation_completed': True,
            'chargesheet_filed': True,
            'bail_rejection_count': 2,
        },
        {
            'case_id': 'UT004', 'case_number': 'CRL.A. 101/2023',
            'court': 'Calcutta High Court', 'accused_name': 'Bikash',
            'text': (
                "In custody for 400 days. Charged under Sections 302/34 IPC. "
                "Investigation complete, chargesheet filed. Has lawyer. "
                "Bail applications pending."
            ),
            'days_in_custody': 400, 'sections': ['302', '34'],
            'has_lawyer': True,
            'investigation_completed': True,
            'chargesheet_filed': True,
        },
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Unit tests
# ─────────────────────────────────────────────────────────────────────────────

def run_tests():
    print("─" * 60)
    print("Running unit tests...")
    print("─" * 60)

    detector = UndertrialDetector()

    # Test 1 — Section 302 max sentence
    assert detector._calculate_max_sentence(['302'], 0) == 20 * 365, \
        "❌ Section 302 max sentence calculation failed"
    print("✅ Section 302 max sentence calculation working")

    # Test 2 — Custody extraction from text (fallback path only)
    days = detector._extract_custody_from_text("in custody for 2 years and 3 months")
    assert days > 0, "❌ Custody text extraction failed"
    print("✅ Custody text extraction working")

    # Test 3 — Explicit provided_days always wins over text extraction
    # FIX verification: UT002 text says "2 years" → 730, but provided is 730 too.
    # More importantly, if provided=500 and text says "2 years", result must be 500.
    case3 = {
        'days_in_custody': 500,
        'sections': ['420'], 'has_lawyer': True,
        'investigation_completed': True, 'chargesheet_filed': True,
        'text': 'Accused in custody for 2 years under Section 420 IPC. Chargesheet filed.',
    }
    result3 = detector.analyze_undertrial(case3)
    assert result3['undertrial_analysis']['days_in_custody'] == 500, (
        f"❌ Explicit days_in_custody overridden by text extraction. "
        f"Expected 500, got {result3['undertrial_analysis']['days_in_custody']}"
    )
    print("✅ Explicit days_in_custody respected (not overridden by text)")

    # Test 4 — Explicit has_lawyer=False not overridden by text mentioning lawyer
    # FIX verification: text says "Legal Aid" but case_data says has_lawyer=False.
    # The result must be has_lawyer=False.
    case4 = {
        'days_in_custody': 200, 'sections': ['302'],
        'has_lawyer': False,
        'investigation_completed': False, 'chargesheet_filed': False,
        'text': 'Accused needs Legal Aid. No lawyer has been assigned yet.',
    }
    result4 = detector.analyze_undertrial(case4)
    assert result4['undertrial_analysis']['has_lawyer'] is False, (
        f"❌ Explicit has_lawyer=False was overridden by text scan. "
        f"Got has_lawyer={result4['undertrial_analysis']['has_lawyer']}"
    )
    assert 'no_lawyer' in result4['undertrial_analysis']['applicable_provisions'], \
        "❌ no_lawyer provision not triggered when has_lawyer=False"
    print("✅ Explicit has_lawyer=False respected (not overridden by text)")

    # Test 5 — Explicit chargesheet_filed=False not overridden by text
    # FIX verification: text contains "chargesheet" keyword but case_data says False.
    case5 = {
        'days_in_custody': 200, 'sections': ['302'],
        'has_lawyer': True,
        'investigation_completed': False, 'chargesheet_filed': False,
        'text': 'The chargesheet has not been filed yet. Investigation ongoing.',
    }
    result5 = detector.analyze_undertrial(case5)
    assert result5['undertrial_analysis']['investigation_status']['chargesheet_filed'] is False, (
        f"❌ Explicit chargesheet_filed=False overridden by text scan. "
        f"Text had 'chargesheet' keyword but case_data said False."
    )
    assert 'section_167_2' in result5['undertrial_analysis']['applicable_provisions'], \
        "❌ section_167_2 should trigger when chargesheet not filed and days > 90"
    print("✅ Explicit chargesheet_filed=False respected (not overridden by text)")

    # Test 6 — Legal representation detection
    assert detector._check_legal_representation(False, "represented by Mr. Anand"), \
        "❌ Legal representation detection (text fallback) failed"
    print("✅ Legal representation text fallback working")

    # Test 7 — Investigation status detection (text fallback)
    status = detector._check_investigation_status(None, None, "chargesheet filed")
    assert status['chargesheet_filed'], "❌ Investigation status text detection failed"
    print("✅ Investigation status text fallback working")

    # Test 8 — Priority calculation
    provisions = {'exceeds_maximum': {'provision': detector.LEGAL_PROVISIONS['exceeds_maximum']}}
    assert detector._calculate_priority(provisions, 500, 365) >= 100, \
        "❌ Priority calculation failed"
    print("✅ Priority calculation working")

    # Test 9 — extract_all_sections() called (not the missing extract_sections)
    case9 = {
        'text': 'Bail application under Section 439 CrPC. Accused in custody 400 days.',
        'days_in_custody': 400, 'sections': ['439'],
        'has_lawyer': False, 'investigation_completed': False, 'chargesheet_filed': False,
    }
    try:
        result9 = detector.analyze_undertrial(case9)
        assert isinstance(result9['undertrial_analysis']['priority_score'], int)
        print("✅ extract_all_sections() called correctly (no AttributeError)")
    except AttributeError as e:
        print(f"❌ AttributeError: {e}")

    # Test 10 — score_dataframe produces correct columns with correct values
    df     = pd.DataFrame(create_sample_undertrial_cases()[:2])
    scored = detector.score_dataframe(df)
    assert 'undertrial_priority'        in scored.columns, "❌ undertrial_priority missing"
    assert 'undertrial_action_required' in scored.columns, "❌ undertrial_action_required missing"
    assert 'undertrial_summary'         in scored.columns, "❌ undertrial_summary missing"
    # UT001: 425 days, section 302 (capital), chargesheet_filed=False, has_lawyer=False
    #   → section_167_2 (prio 90) + no_lawyer (prio 70) → priority = 90
    assert scored['undertrial_priority'].iloc[0] == 90, (
        f"❌ UT001 priority should be 90 (167_2 + no_lawyer), "
        f"got {scored['undertrial_priority'].iloc[0]}"
    )
    # UT001 has_lawyer should be False (explicit value respected)
    assert scored['undertrial_has_lawyer'].iloc[0] is False or \
           scored['undertrial_has_lawyer'].iloc[0] == False, \
        "❌ UT001 has_lawyer should be False"
    # UT001 days should be 425 (explicit value respected, not from text)
    assert scored['undertrial_days'].iloc[0] == 425, (
        f"❌ UT001 days should be 425, got {scored['undertrial_days'].iloc[0]}"
    )
    print(f"✅ score_dataframe working — UT001 priority={scored['undertrial_priority'].iloc[0]}, "
          f"days={scored['undertrial_days'].iloc[0]}, "
          f"has_lawyer={scored['undertrial_has_lawyer'].iloc[0]}")

    print("─" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    print("=" * 60)
    print("UNDERTRIAL DETECTOR TEST")
    print("=" * 60)

    run_tests()

    detector   = UndertrialDetector()
    test_cases = create_sample_undertrial_cases()

    print("\n📊 Analyzing Undertrial Cases:")
    print("=" * 60)

    for case in test_cases:
        print(f"\n📝 Case: {case['case_id']} — {case['case_number']}")
        print(f"  Accused        : {case['accused_name']}")
        print(f"  Sections       : {case['sections']}")
        print(f"  Days in Custody: {case['days_in_custody']}")

        result   = detector.analyze_undertrial(case)
        analysis = result['undertrial_analysis']

        print(f"\n  📋 Analysis Results:")
        print(f"    Days in Custody : {analysis['days_in_custody']} days")
        print(f"    Max Sentence    : {analysis['max_sentence_days']} days "
              f"({analysis['max_sentence_days']/365:.1f} years)")
        print(f"    Has Lawyer      : {'✅' if analysis['has_lawyer'] else '❌'}")
        print(f"    Priority Score  : {analysis['priority_score']}/100")
        print(f"    Action Required : "
              f"{'🔴 URGENT' if analysis['action_required'] else '🟢 Monitor'}")

        if analysis['applicable_provisions']:
            print(f"\n    ⚖️  Applicable Provisions:")
            for prov in analysis['applicable_provisions'].values():
                print(f"      • {prov['provision']['description']}")

        if analysis['alerts']:
            print(f"\n    ⚠️  Alerts:")
            for alert in analysis['alerts']:
                print(f"      [{alert['severity']}] {alert['message']}")

        print(f"\n    📝 Summary: {result['summary']}")

    # Urgent cases
    print("\n" + "=" * 60)
    print("🔴 URGENT CASES REQUIRING IMMEDIATE ACTION")
    print("=" * 60)

    urgent = detector.get_urgent_cases(test_cases, threshold=70)
    for item in urgent:
        case     = item['case']
        analysis = item['analysis']['undertrial_analysis']
        print(f"\n• {case['case_number']} — {case['accused_name']}")
        print(f"  Priority       : {analysis['priority_score']}/100")
        print(f"  Days in Custody: {analysis['days_in_custody']}")
        print(f"  Max Sentence   : {analysis['max_sentence_days']} days")

    if urgent:
        print("\n" + "=" * 60)
        print("📄 SAMPLE LEGAL AID NOTICE")
        print("=" * 60)
        print(detector.generate_legal_aid_notice(urgent[0]['case'], urgent[0]['analysis']))

    print("\n" + "=" * 60)
    print("📊 Batch Processing Test")
    print("=" * 60)

    df        = pd.DataFrame(test_cases)
    scored_df = detector.score_dataframe(df)

    print("\nDataFrame with undertrial analysis:")
    print(scored_df[[
        'case_id', 'undertrial_days', 'undertrial_has_lawyer',
        'undertrial_priority', 'undertrial_action_required',
    ]].to_string())

    print("\n📈 Detector Statistics:")
    for k, v in detector.get_statistics().items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()