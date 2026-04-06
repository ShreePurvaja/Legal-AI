"""
Urgency Scorer Module
Calculates urgency scores based on:
- Undertrial period vs maximum sentence
- Type of case (bail, habeas corpus, etc.)
- Custody status
- Legal representation status
- Age of case
"""

import sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from datetime import datetime, timedelta
import logging
from collections import defaultdict
import pandas as pd
import numpy as np

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from module_a_extraction.entity_extractor import EntityExtractor
from module_a_extraction.case_classifier import CaseClassifier
from preprocessing.section_extractor import SectionExtractor

logger = logging.getLogger(__name__)


class UrgencyScorer:
    """
    Calculate urgency scores for legal cases.
    Higher score = more urgent (0–100).
    """

    # Urgency factors and their maximum weights
    URGENCY_FACTORS = {
        'undertrial_exceeds_sentence': {
            'weight'     : 40,
            'description': 'Undertrial period exceeds maximum possible sentence',
        },
        'bail_pending': {
            'weight'     : 30,
            'description': 'Bail application pending and accused in custody',
        },
        'no_legal_representation': {
            'weight'     : 25,
            'description': 'Accused has no legal representation',
        },
        'custody_duration': {
            'weight'     : 20,
            'description': 'Long custody duration',
        },
        'case_age': {
            'weight'     : 15,
            'description': 'Case pending for long period',
        },
        'vulnerable_accused': {
            'weight'     : 20,
            'description': 'Accused is minor, senior citizen, or has medical condition',
        },
        'statutory_deadline': {
            'weight'     : 25,
            'description': 'Approaching statutory deadline',
        },
        'bail_rejected_multiple': {
            'weight'     : 15,
            'description': 'Bail rejected multiple times',
        },
    }

    def __init__(self):
        self.entity_extractor  = EntityExtractor()
        self.classifier        = CaseClassifier()
        self.section_extractor = SectionExtractor()

        self.stats = defaultdict(int)
        self._load_section_severity()

    def _load_section_severity(self):
        """Load severity scores for IPC sections (1–10 scale)."""
        self.section_severity = {
            '302'  : 10,  # Murder
            '376'  : 10,  # Rape
            '376D' : 10,  # Gang rape
            '396'  : 10,  # Dacoity with murder
            '364A' : 10,  # Kidnapping for ransom
            '304B' : 9,   # Dowry death
            '120B' : 8,   # Criminal conspiracy
            '307'  : 8,   # Attempt to murder
            '304'  : 8,   # Culpable homicide
            '377'  : 8,   # Unnatural offences
            '397'  : 8,   # Robbery with attempt to cause death
            '366'  : 7,   # Kidnapping woman
            '395'  : 7,   # Dacoity
            '306'  : 7,   # Abetment to suicide
            '398'  : 7,   # Attempt to robbery with arms
            '363'  : 6,   # Kidnapping
            '365'  : 6,   # Kidnapping with intent
            '392'  : 6,   # Robbery
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Main scoring method
    # ─────────────────────────────────────────────────────────────────────────

    def calculate_urgency(self, case_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculate urgency score for a single case.

        Args:
            case_data: Dict containing any of:
                text                : Full case text
                filing_date         : Date of filing (YYYY-MM-DD string)
                days_in_custody     : Number of days accused has been in custody
                max_sentence_days   : Maximum possible sentence in days
                bail_status         : 'Pending' | 'Rejected' | 'Granted' | etc.
                has_lawyer          : Whether accused has legal representation
                accused_age         : Age of accused (int)
                accused_health      : Health condition description (str)
                bail_rejection_count: Number of times bail has been rejected
                is_bail_matter      : Whether the case is a bail matter (bool)

        Returns:
            Dict with urgency_score, urgency_level, score_breakdown,
            factors, requires_immediate_action, legal_aid_recommended,
            days_in_custody.
        """
        scores:  Dict[str, int] = {}
        factors: List[Dict]     = []

        # ── Optional: enrich from case text ───────────────────────────────────
        text = case_data.get('text', '')
        if text:
            classification = self.classifier.classify(text)

            # FIX (Issue 1): correct method name — extract_all_sections()
            # Old code called extract_sections() which does not exist on
            # SectionExtractor, causing AttributeError on every text-based case.
            sections = self.section_extractor.extract_all_sections(text)
        else:
            classification = {}
            sections       = {}

        # FIX (Issue 2): is_bail_matter — read from case_data first, then
        # fall back to the classifier result.
        # Old code only used classification.get('is_bail_matter', False), so
        # CASE001 (which has is_bail_matter=True explicitly in case_data) got
        # score 0 from _check_bail_pending() because classification was empty
        # for that call path.
        is_bail = (
            case_data.get('is_bail_matter', False)
            or classification.get('is_bail_matter', False)
        )

        # ── 1. Undertrial exceeds sentence ────────────────────────────────────
        undertrial_score = self._check_undertrial_exceeds_sentence(
            case_data.get('days_in_custody', 0),
            case_data.get('max_sentence_days', 0),
        )
        if undertrial_score > 0:
            scores['undertrial_exceeds_sentence'] = undertrial_score
            factors.append({
                'factor'     : 'undertrial_exceeds_sentence',
                'score'      : undertrial_score,
                'description': 'Undertrial period exceeds/approaches maximum sentence',
            })

        # ── 2. Bail pending ───────────────────────────────────────────────────
        bail_score = self._check_bail_pending(
            case_data.get('bail_status', ''),
            case_data.get('days_in_custody', 0),
            is_bail,   # FIX: use merged is_bail, not just classification value
        )
        if bail_score > 0:
            scores['bail_pending'] = bail_score
            factors.append({
                'factor'     : 'bail_pending',
                'score'      : bail_score,
                'description': 'Bail pending and accused in custody',
            })

        # ── 3. No legal representation ────────────────────────────────────────
        if not case_data.get('has_lawyer', True):
            w = self.URGENCY_FACTORS['no_legal_representation']['weight']
            scores['no_legal_representation'] = w
            factors.append({
                'factor'     : 'no_legal_representation',
                'score'      : w,
                'description': 'No legal representation — legal aid required',
            })

        # ── 4. Custody duration ───────────────────────────────────────────────
        custody_score = self._calculate_custody_score(case_data.get('days_in_custody', 0))
        if custody_score > 0:
            scores['custody_duration'] = custody_score
            factors.append({
                'factor'     : 'custody_duration',
                'score'      : custody_score,
                'description': f"Custody duration: {case_data.get('days_in_custody', 0)} days",
            })

        # ── 5. Case age ───────────────────────────────────────────────────────
        age_score = self._calculate_age_score(case_data.get('filing_date', ''))
        if age_score > 0:
            scores['case_age'] = age_score
            factors.append({
                'factor'     : 'case_age',
                'score'      : age_score,
                'description': 'Case pending for significant period',
            })

        # ── 6. Vulnerable accused ─────────────────────────────────────────────
        vulnerable_score = self._check_vulnerable_accused(
            case_data.get('accused_age', 0),
            case_data.get('accused_health', ''),
        )
        if vulnerable_score > 0:
            scores['vulnerable_accused'] = vulnerable_score
            factors.append({
                'factor'     : 'vulnerable_accused',
                'score'      : vulnerable_score,
                'description': 'Vulnerable accused (minor / senior citizen / medical condition)',
            })

        # ── 7. Multiple bail rejections ───────────────────────────────────────
        if case_data.get('bail_rejection_count', 0) >= 2:
            w = self.URGENCY_FACTORS['bail_rejected_multiple']['weight']
            scores['bail_rejected_multiple'] = w
            factors.append({
                'factor'     : 'bail_rejected_multiple',
                'score'      : w,
                'description': f"Bail rejected {case_data.get('bail_rejection_count')} times",
            })

        # ── Aggregate ─────────────────────────────────────────────────────────
        total_score = int(min(100, sum(scores.values())))

        if total_score >= 80:
            level = 'CRITICAL'
        elif total_score >= 60:
            level = 'HIGH'
        elif total_score >= 40:
            level = 'MEDIUM'
        elif total_score >= 20:
            level = 'LOW'
        else:
            level = 'ROUTINE'

        self.stats['cases_scored']      += 1
        self.stats[f'level_{level}']    += 1

        return {
            'urgency_score'            : total_score,
            'urgency_level'            : level,
            'score_breakdown'          : dict(scores),
            'factors'                  : factors,
            'requires_immediate_action': total_score >= 80,
            'legal_aid_recommended'    : 'no_legal_representation' in scores,
            'days_in_custody'          : case_data.get('days_in_custody', 0),
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Individual scoring helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _check_undertrial_exceeds_sentence(
        self, days_in_custody: int, max_sentence_days: int
    ) -> int:
        """Return a score based on how the custody duration compares to the max sentence."""
        if max_sentence_days <= 0 or days_in_custody <= 0:
            return 0

        ratio = days_in_custody / max_sentence_days

        if ratio >= 2.0:
            return 40  # Double the sentence — most critical
        elif ratio >= 1.5:
            return 35
        elif ratio >= 1.2:
            return 30
        elif ratio > 1.0:
            return 25  # Exceeds sentence
        elif ratio >= 0.7:
            return 15  # Approaching sentence
        elif ratio >= 0.5:
            return 10  # Half the sentence served
        return 0

    def _check_bail_pending(
        self, bail_status: str, days_in_custody: int, is_bail_matter: bool
    ) -> int:
        """Return a score if bail is pending and the accused is in custody."""
        if not is_bail_matter:
            return 0

        bail_status_lower = str(bail_status).lower()
        if 'pending' in bail_status_lower and days_in_custody > 0:
            if days_in_custody > 180:
                return 30
            elif days_in_custody > 90:
                return 25
            elif days_in_custody > 30:
                return 20
            else:
                return 15
        return 0

    def _calculate_custody_score(self, days_in_custody: int) -> int:
        """Return a score based purely on how long the accused has been in custody."""
        if days_in_custody >= 730:
            return 20
        elif days_in_custody >= 365:
            return 15
        elif days_in_custody >= 180:
            return 10
        elif days_in_custody >= 90:
            return 5
        return 0

    def _calculate_age_score(self, filing_date: Any) -> int:
        """Return a score based on how long the case has been pending."""
        if not filing_date:
            return 0
        try:
            if isinstance(filing_date, str):
                filing_date = datetime.strptime(filing_date, '%Y-%m-%d')
            years_pending = (datetime.now() - filing_date).days / 365.25
            if years_pending >= 10:
                return 15
            elif years_pending >= 5:
                return 12
            elif years_pending >= 3:
                return 10
            elif years_pending >= 1:
                return 5
            return 0
        except Exception:
            return 0

    def _check_vulnerable_accused(self, age: int, health: str) -> int:
        """Return a score if the accused is a minor, senior citizen, or has a medical condition."""
        score = 0
        if age > 0:
            if age < 18:
                score += 20
            elif age > 65:
                score += 15

        if health:
            health_lower = health.lower()
            if any(c in health_lower for c in ('critical', 'serious', 'terminal', 'life-threatening')):
                score += 20
            elif 'ill' in health_lower or 'disease' in health_lower:
                score += 10

        return min(20, score)   # cap at the factor's maximum weight

    # ─────────────────────────────────────────────────────────────────────────
    # Batch / DataFrame helpers
    # ─────────────────────────────────────────────────────────────────────────

    def batch_calculate(self, cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Calculate urgency for a list of case dicts."""
        return [self.calculate_urgency(case) for case in cases]

    def score_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add urgency score columns to a DataFrame and return the result.

        FIX (Issue 3):
            Old code used iterrows() and assigned to the row copy:
                for idx, row in df.iterrows():
                    row[f'urgency_{key}'] = value
            pandas iterrows() yields a COPY of each row, so mutations are
            silently discarded — the new columns never appear in the result.

            Fix: score all rows first, then assign each result column in one
            vectorised operation. This is also faster on large DataFrames.
        """
        df = df.copy()

        urgency_results = [
            self.calculate_urgency(row.to_dict())
            for _, row in df.iterrows()
        ]

        # Scalar output keys to promote to DataFrame columns
        scalar_keys = [
            'urgency_score',
            'urgency_level',
            'requires_immediate_action',
            'legal_aid_recommended',
            'days_in_custody',
        ]
        for key in scalar_keys:
            df[f'urgency_{key}'] = [r.get(key) for r in urgency_results]

        return df

    def get_statistics(self) -> Dict[str, Any]:
        """Return running scorer statistics."""
        return dict(self.stats)


# ─────────────────────────────────────────────────────────────────────────────
# Unit tests
# ─────────────────────────────────────────────────────────────────────────────

def run_tests():
    print("─" * 60)
    print("Running unit tests...")
    print("─" * 60)

    scorer = UrgencyScorer()

    # Test 1 — basic scoring runs without crash
    case1 = {
        'days_in_custody': 400,
        'max_sentence_days': 365,
        'bail_status': 'Pending',
        'has_lawyer': False,
        'is_bail_matter': True,
        'filing_date': '2022-01-15',
        'accused_age': 25,
    }
    result1 = scorer.calculate_urgency(case1)
    assert isinstance(result1['urgency_score'], int), "❌ urgency_score is not int"
    assert result1['urgency_level'] in ('CRITICAL', 'HIGH', 'MEDIUM', 'LOW', 'ROUTINE'), \
        "❌ Invalid urgency level"
    print("✅ Basic scoring working")

    # Test 2 — undertrial exceeds sentence → high score
    assert result1['score_breakdown'].get('undertrial_exceeds_sentence', 0) >= 25, \
        f"❌ Undertrial score too low: {result1['score_breakdown']}"
    print("✅ Undertrial-exceeds-sentence scoring working")

    # Test 3 — no lawyer adds score
    assert result1['score_breakdown'].get('no_legal_representation', 0) == 25, \
        "❌ No-lawyer score not added"
    assert result1['legal_aid_recommended'] is True, \
        "❌ legal_aid_recommended should be True"
    print("✅ No-lawyer scoring working")

    # Test 4 — bail pending score fires when is_bail_matter=True in case_data
    # FIX (Issue 2): old code only read is_bail_matter from the classifier
    # result, missing explicit case_data flags
    assert result1['score_breakdown'].get('bail_pending', 0) > 0, (
        "❌ bail_pending score is 0 even though is_bail_matter=True and bail_status=Pending.\n"
        "   Check that _check_bail_pending() receives the merged is_bail flag."
    )
    print("✅ Bail-pending scoring working (case_data flag respected)")

    # Test 5 — routine civil case scores low
    case5 = {
        'days_in_custody': 0,
        'max_sentence_days': 0,
        'bail_status': 'Not Applicable',
        'has_lawyer': True,
        'is_bail_matter': False,
        'filing_date': '2023-11-01',
        'accused_age': 45,
    }
    result5 = scorer.calculate_urgency(case5)
    assert result5['urgency_score'] < 40, \
        f"❌ Routine civil case scored too high: {result5['urgency_score']}"
    print(f"✅ Routine case correctly scored low ({result5['urgency_score']})")

    # Test 6 — text-based case uses extract_all_sections (not the missing method)
    case6 = {
        'text': 'Bail application under Section 439 CrPC. Accused in custody for 400 days.',
        'days_in_custody': 400,
        'max_sentence_days': 365,
        'bail_status': 'Pending',
        'is_bail_matter': True,
        'has_lawyer': True,
        'filing_date': '2022-06-01',
    }
    result6 = scorer.calculate_urgency(case6)
    assert isinstance(result6['urgency_score'], int), \
        "❌ Text-based scoring crashed (likely extract_sections AttributeError)"
    print("✅ Text-based scoring working (extract_all_sections called correctly)")

    # Test 7 — score_dataframe returns correct columns
    import pandas as pd
    df = pd.DataFrame([case1, case5])
    scored = scorer.score_dataframe(df)
    assert 'urgency_urgency_score' in scored.columns, \
        "❌ urgency_urgency_score column missing from scored DataFrame"
    assert 'urgency_urgency_level' in scored.columns, \
        "❌ urgency_urgency_level column missing"
    assert scored['urgency_urgency_score'].iloc[0] > 0, \
        "❌ First row urgency score is 0 — iterrows copy bug may have returned"
    print("✅ score_dataframe working (columns correctly assigned)")

    # Test 8 — vulnerable accused scoring
    case8 = {'accused_age': 16, 'accused_health': '', 'days_in_custody': 0,
             'max_sentence_days': 0, 'has_lawyer': True, 'is_bail_matter': False}
    result8 = scorer.calculate_urgency(case8)
    assert result8['score_breakdown'].get('vulnerable_accused', 0) == 20, \
        "❌ Minor accused not scoring 20"
    print("✅ Vulnerable accused (minor) scoring working")

    # Test 9 — statistics updated
    stats = scorer.get_statistics()
    assert stats['cases_scored'] > 0, "❌ cases_scored not incremented"
    print("✅ Statistics tracking working")

    print("─" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    print("=" * 60)
    print("URGENCY SCORER TEST")
    print("=" * 60)

    run_tests()

    scorer = UrgencyScorer()

    test_cases = [
        {
            'case_id'            : 'CASE001',
            'text'               : 'Bail application under Section 439 CrPC. Accused in custody for 400 days.',
            'days_in_custody'    : 400,
            'max_sentence_days'  : 365,
            'bail_status'        : 'Pending',
            'has_lawyer'         : False,
            'filing_date'        : '2022-01-15',
            'accused_age'        : 25,
            'is_bail_matter'     : True,
        },
        {
            'case_id'             : 'CASE002',
            'text'                : 'Criminal appeal against conviction under Section 302 IPC.',
            'days_in_custody'     : 800,
            'max_sentence_days'   : 730,
            'bail_status'         : 'Rejected',
            'has_lawyer'          : True,
            'filing_date'         : '2015-06-20',
            'accused_age'         : 68,
            'bail_rejection_count': 2,
            'is_bail_matter'      : False,
        },
        {
            'case_id'          : 'CASE003',
            'text'             : 'Civil property dispute. Routine matter.',
            'days_in_custody'  : 0,
            'max_sentence_days': 0,
            'bail_status'      : 'Not Applicable',
            'has_lawyer'       : True,
            'filing_date'      : '2023-11-01',
            'accused_age'      : 45,
            'is_bail_matter'   : False,
        },
    ]

    print("\n📊 Testing Individual Cases:")
    print("-" * 60)

    for case in test_cases:
        print(f"\n📝 Case: {case['case_id']}")
        print(f"  Text: {case['text'][:80]}...")

        result = scorer.calculate_urgency(case)

        print(f"\n  Urgency Score  : {result['urgency_score']} ({result['urgency_level']})")
        print(f"  Immediate Action: {'✅' if result['requires_immediate_action'] else '❌'}")
        print(f"  Legal Aid      : {'✅' if result['legal_aid_recommended'] else '❌'}")
        print(f"  Days in Custody: {result['days_in_custody']}")
        print("\n  Contributing Factors:")
        for factor in result['factors']:
            print(f"    • {factor['description']} (+{factor['score']})")

    # DataFrame test
    print("\n" + "=" * 60)
    print("📊 Batch Processing Test")
    print("=" * 60)

    df = pd.DataFrame(test_cases)
    scored_df = scorer.score_dataframe(df)

    print("\nDataFrame with urgency scores:")
    print(
        scored_df[[
            'case_id',
            'urgency_urgency_score',
            'urgency_urgency_level',
            'urgency_requires_immediate_action',
        ]].to_string()
    )

    print("\n📈 Scorer Statistics:")
    for k, v in scorer.get_statistics().items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()