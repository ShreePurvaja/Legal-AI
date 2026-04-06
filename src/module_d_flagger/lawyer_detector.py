"""
Lawyer Detector Module
Detects missing legal representation and identifies cases needing legal aid.
"""

import sys
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple
import logging
import re
from collections import defaultdict

sys.path.append(str(Path(__file__).resolve().parents[1]))

from module_a_extraction.entity_extractor import EntityExtractor
from module_b_scoring.undertrial_detector import UndertrialDetector

logger = logging.getLogger(__name__)


class LawyerDetector:
    """
    Detect if parties have legal representation.
    Flag unrepresented litigants for legal aid.
    """

    LAWYER_KEYWORDS = [
        'advocate', 'counsel', 'lawyer', 'solicitor', 'attorney',
        'senior advocate', 'sr. adv.', 'counsel for', 'appearing for',
        'pleader', 'vakil', 'wakil', 'legal aid', 'amicus curiae',
        'government pleader', 'public prosecutor', 'standing counsel',
    ]

    PARTY_TYPES = {
        'petitioner': ['petitioner', 'appellant', 'plaintiff', 'applicant'],
        'respondent': ['respondent', 'defendant', 'accused', 'opposite party'],
        'witness'   : ['witness', 'informant', 'complainant'],
    }

    COURT_APPOINTED_INDICATORS = [
        'appointed as amicus', 'court appointed', 'legal aid appointed',
        'provided legal aid', 'assigned counsel', 'amicus curiae',
    ]

    # FIX (Issue 1): Explicit NO-lawyer phrases.
    # When these appear the party is unrepresented even if generic lawyer
    # keywords exist elsewhere in the text.
    NO_LAWYER_PHRASES = [
        'no legal representation', 'no advocate', 'no counsel',
        'no lawyer', 'unrepresented', 'appears in person',
        'cannot afford a lawyer', 'without legal representation',
        'no advocate appeared', 'no pleader', 'pro se',
    ]

    def __init__(self):
        self.entity_extractor    = EntityExtractor()
        self.undertrial_detector = UndertrialDetector()
        self.stats               = defaultdict(int)
        self._compile_patterns()

    # ─────────────────────────────────────────────────────────────────────────
    # Pattern compilation
    # ─────────────────────────────────────────────────────────────────────────

    def _compile_patterns(self):
        self.patterns = {}

        # General lawyer keyword presence
        self.patterns['lawyer'] = re.compile(
            r'\b(?:' + '|'.join(re.escape(k) for k in self.LAWYER_KEYWORDS) + r')\b',
            re.IGNORECASE,
        )

        # No-lawyer phrases
        self.patterns['no_lawyer'] = re.compile(
            r'(?:' + '|'.join(re.escape(p) for p in self.NO_LAWYER_PHRASES) + r')',
            re.IGNORECASE,
        )

        # Build all party keywords for lookahead
        all_party_kw = []
        for kws in self.PARTY_TYPES.values():
            all_party_kw.extend(kws)
        kw_all = '|'.join(re.escape(k) for k in all_party_kw)

        for party_type, keywords in self.PARTY_TYPES.items():
            kw_group = '|'.join(re.escape(k) for k in keywords)

            # Pattern 1: "<party> is/was represented by <counsel>"
            # FIX: old [^.,\n]{3,80} stopped at comma in "Mr. R.K. Anand, Sr. Adv."
            # New: lookahead stops only when next party keyword appears or at end
            self.patterns[f'rep_{party_type}'] = re.compile(
                rf'(?:the\s+)?(?:{kw_group})\s+(?:is|was|has\s+been)\s+'
                rf'represented\s+(?:by|through)\s+'
                rf'(.+?)(?=\s+(?:the\s+)?(?:{kw_all})\s+(?:is|was|has)|[.]\s*$|\Z)',
                re.IGNORECASE | re.DOTALL,
            )

            # Pattern 2: "counsel for the <party>"
            self.patterns[f'for_{party_type}'] = re.compile(
                rf'(?:advocate|counsel|lawyer|sr\.?\s*adv\.?|pleader)\s+'
                rf'(?:for\s+(?:the\s+)?)?(?:{kw_group})',
                re.IGNORECASE,
            )

        # Counsel section header e.g. "Counsel for Appellant: Mr. X"
        self.patterns['counsel_section'] = re.compile(
            r'(?:Counsel|Advocate|Lawyer)s?\s+(?:for|appearing for|on behalf of)?\s*:?\s*(.+?)(?:\n|$)',
            re.IGNORECASE | re.DOTALL,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Core detection
    # ─────────────────────────────────────────────────────────────────────────

    def detect_representation(self, text: str) -> Dict[str, Any]:
        """
        Detect legal representation status from text.

        FIX (Issue 1 — contradictory has_lawyer):
            Old code set has_lawyer=True if ANY lawyer keyword appeared anywhere
            in the text — even in "no advocate appeared" or "no legal
            representation". This caused has_lawyer=True while petitioner/
            respondent both showed ❌.

            Fix: check for explicit NO-lawyer phrases first. If found, they
            override generic keyword matches for the overall has_lawyer flag.
            The petitioner/respondent flags are set independently based on
            specific patterns, not the generic keyword scan.

        FIX (Issue 2 — petitioner/respondent not detected):
            Old code built one pattern per keyword in a loop, so each
            iteration overwrote the previous pattern — only the LAST keyword
            in the list was ever compiled. "petitioner" was never matched
            because "opposite party" (the last keyword) replaced it.

            Fix: each party type now has ONE combined pattern covering all
            keywords in a single alternation group, plus a second "for the
            <party>" pattern.
        """
        result = {
            'has_lawyer'           : False,
            'petitioner_has_lawyer': False,
            'respondent_has_lawyer': False,
            'petitioner_counsel'   : [],
            'respondent_counsel'   : [],
            'court_appointed'      : False,
            'legal_aid_involved'   : False,
            'confidence'           : 0.0,
            'lawyer_mentions'      : [],
            'explicitly_no_lawyer' : False,
        }

        if not text:
            return result

        text_lower = text.lower()

        # ── Step 1: check for explicit NO-lawyer statements ───────────────────
        # These phrases indicate someone is definitely unrepresented.
        no_lawyer_matches = self.patterns['no_lawyer'].findall(text_lower)
        if no_lawyer_matches:
            result['explicitly_no_lawyer'] = True
            # Don't set has_lawyer=True just because the word "advocate" appears
            # after "no advocate". has_lawyer stays False unless other evidence found.

        # ── Step 2: check party-specific representation ───────────────────────
        # Petitioner
        for pat_key in (f'rep_petitioner', f'for_petitioner'):
            for match in self.patterns[pat_key].finditer(text):
                counsel = match.group(1).strip() if match.lastindex else ''
                result['petitioner_has_lawyer'] = True
                if counsel:
                    result['petitioner_counsel'].append(counsel)
                result['confidence'] += 0.2

        # Respondent
        for pat_key in (f'rep_respondent', f'for_respondent'):
            for match in self.patterns[pat_key].finditer(text):
                counsel = match.group(1).strip() if match.lastindex else ''
                result['respondent_has_lawyer'] = True
                if counsel:
                    result['respondent_counsel'].append(counsel)
                result['confidence'] += 0.2

        # ── Step 3: counsel section headers ───────────────────────────────────
        for match in self.patterns['counsel_section'].finditer(text):
            counsel_text = match.group(1).strip()
            if not counsel_text:
                continue
            ct_lower = counsel_text.lower()
            if any(k in ct_lower for k in ('petitioner', 'appellant', 'plaintiff')):
                result['petitioner_has_lawyer'] = True
                result['petitioner_counsel'].append(counsel_text)
            elif any(k in ct_lower for k in ('respondent', 'defendant')):
                result['respondent_has_lawyer'] = True
                result['respondent_counsel'].append(counsel_text)
            else:
                result['lawyer_mentions'].append(counsel_text)
            result['confidence'] += 0.1

        # ── Step 4: court-appointed lawyers ───────────────────────────────────
        for indicator in self.COURT_APPOINTED_INDICATORS:
            if indicator in text_lower:
                result['court_appointed'] = True
                result['confidence']      += 0.2
                break

        # ── Step 5: legal aid involvement ─────────────────────────────────────
        if any(term in text_lower for term in ('legal aid', 'dlsa', 'nalsa')):
            result['legal_aid_involved'] = True
            result['confidence']         += 0.2

        # ── Step 6: general keyword scan (lowest priority) ────────────────────
        lawyer_matches = self.patterns['lawyer'].findall(text_lower)
        if lawyer_matches:
            result['lawyer_mentions'].extend(list(set(lawyer_matches)))
            result['confidence'] += 0.1

        # ── Step 7: derive top-level has_lawyer ───────────────────────────────
        # FIX: has_lawyer is True only when there is POSITIVE evidence of a
        # lawyer, not just because a lawyer keyword appears near a negation.
        result['has_lawyer'] = (
            result['petitioner_has_lawyer']
            or result['respondent_has_lawyer']
            or result['court_appointed']
            or result['legal_aid_involved']
        )

        # If explicit no-lawyer phrases dominate, override with False
        if result['explicitly_no_lawyer'] and not (
            result['petitioner_has_lawyer']
            or result['respondent_has_lawyer']
            or result['court_appointed']
        ):
            result['has_lawyer'] = False

        result['confidence'] = min(1.0, result['confidence'])

        # ── Derived flags ──────────────────────────────────────────────────────
        result['petitioner_missing'] = (
            not result['petitioner_has_lawyer']
            and not result['court_appointed']
        )
        result['respondent_missing'] = (
            not result['respondent_has_lawyer']
            and not result['court_appointed']
        )
        result['needs_legal_aid'] = (
            result['petitioner_missing'] or result['respondent_missing']
        )

        self.stats['cases_analyzed'] += 1
        if result['needs_legal_aid']:
            self.stats['legal_aid_needed'] += 1

        return result

    # ─────────────────────────────────────────────────────────────────────────
    # Full case analysis
    # ─────────────────────────────────────────────────────────────────────────

    def analyze_case(self, case_data: Dict[str, Any]) -> Dict[str, Any]:
        """Comprehensive analysis of legal representation for a case."""
        text = case_data.get('text', '')
        if not text:
            parts = [
                str(case_data[f])
                for f in ('facts', 'judgment_reason', 'summary', 'legal_issues')
                if case_data.get(f)
            ]
            text = ' '.join(parts)

        rep_result = self.detect_representation(text)

        undertrial_info = None
        if case_data.get('is_criminal', True):
            undertrial_result = self.undertrial_detector.analyze_undertrial(case_data)
            undertrial_info   = undertrial_result['undertrial_analysis']

        priority = self._calculate_legal_aid_priority(
            rep_result,
            undertrial_info,
            case_data.get('days_in_custody', 0),
        )

        result = {
            'representation'        : rep_result,
            'undertrial_status'     : undertrial_info,
            'legal_aid_priority'    : priority,
            'needs_immediate_legal_aid': rep_result['needs_legal_aid'] and priority >= 70,
            'action_required'       : rep_result['needs_legal_aid'],
            'summary'               : self._generate_summary(rep_result, priority),
        }

        self.stats['cases_analyzed'] += 1
        return result

    def _calculate_legal_aid_priority(
        self,
        rep_result: Dict,
        undertrial_info: Optional[Dict],
        days_in_custody: int,
    ) -> int:
        priority = 0

        if rep_result['needs_legal_aid']:
            priority += 50
        if rep_result.get('petitioner_missing'):
            priority += 10
        if rep_result.get('respondent_missing'):
            priority += 10

        if undertrial_info:
            if undertrial_info.get('exceeds_maximum'):
                priority += 30
            elif undertrial_info.get('section_436A', {}).get('applicable'):
                priority += 20
            elif days_in_custody > 180:
                priority += 15
            elif days_in_custody > 90:
                priority += 10

        if days_in_custody > 0:
            priority += 10

        return min(100, priority)

    def _generate_summary(self, rep_result: Dict, priority: int) -> str:
        if not rep_result['needs_legal_aid']:
            return "Legal representation detected. No legal aid needed."

        parts = []
        if rep_result.get('petitioner_missing'):
            parts.append("Petitioner unrepresented")
        if rep_result.get('respondent_missing'):
            parts.append("Respondent unrepresented")
        if rep_result['legal_aid_involved']:
            parts.append("Legal aid already involved")
        if rep_result['court_appointed']:
            parts.append("Court-appointed counsel present")

        level = "HIGH" if priority >= 70 else "MEDIUM" if priority >= 40 else "LOW"
        parts.append(f"Priority: {level}")
        return " | ".join(parts)

    # ─────────────────────────────────────────────────────────────────────────
    # Batch helpers
    # ─────────────────────────────────────────────────────────────────────────

    def batch_analyze(self, cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [self.analyze_case(case) for case in cases]

    def get_cases_needing_legal_aid(
        self,
        cases: List[Dict[str, Any]],
        min_priority: int = 0,
    ) -> List[Dict[str, Any]]:
        results = []
        for case in cases:
            analysis = self.analyze_case(case)
            if analysis['needs_immediate_legal_aid'] and analysis['legal_aid_priority'] >= min_priority:
                results.append({'case': case, 'analysis': analysis})
        return results

    def get_statistics(self) -> Dict[str, Any]:
        return dict(self.stats)


# ─────────────────────────────────────────────────────────────────────────────
# Sample data
# ─────────────────────────────────────────────────────────────────────────────

def create_sample_cases() -> List[Dict[str, Any]]:
    return [
        {
            'case_id': 'CASE001', 'case_number': 'CRL.A. 123/2023',
            'text': """
                The appellant is in judicial custody for 400 days.
                He has no legal representation. The court noted that no advocate appeared.
                The appellant submitted that he cannot afford a lawyer.
            """,
            'days_in_custody': 400, 'is_criminal': True,
        },
        {
            'case_id': 'CASE002', 'case_number': 'BAIL. 456/2023',
            'text': """
                The petitioner is represented by Mr. R.K. Anand, Sr. Adv.
                The respondent is represented by the Public Prosecutor.
                Legal aid is not required.
            """,
            'days_in_custody': 0, 'is_criminal': True,
        },
        {
            'case_id': 'CASE003', 'case_number': 'CIVIL. 789/2022',
            'text': """
                The plaintiff appears in person. No advocate engaged.
                The defendant is represented by counsel.
                The court directed the plaintiff to approach DLSA for legal aid.
            """,
            'days_in_custody': 0, 'is_criminal': False,
        },
        {
            'case_id': 'CASE004', 'case_number': 'CRL.REV. 234/2023',
            'text': """
                The accused has been in custody for 2 years.
                The court appointed an amicus curiae to represent him.
                Legal aid was provided by DLSA.
            """,
            'days_in_custody': 730, 'is_criminal': True,
        },
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Unit tests
# ─────────────────────────────────────────────────────────────────────────────

def run_tests():
    print("─" * 60)
    print("Running unit tests...")
    print("─" * 60)

    detector = LawyerDetector()

    # Test 1 — explicit no-lawyer text → has_lawyer must be False
    result1 = detector.detect_representation(
        "The appellant has no legal representation. No advocate appeared."
    )
    assert result1['has_lawyer'] is False, (
        f"❌ has_lawyer should be False when text says 'no legal representation', "
        f"got {result1['has_lawyer']}"
    )
    assert result1['needs_legal_aid'] is True
    print("✅ No-lawyer text correctly detected (has_lawyer=False)")

    # Test 2 — both parties represented → needs_legal_aid must be False
    result2 = detector.detect_representation(
        "The petitioner is represented by Mr. R.K. Anand, Sr. Adv. "
        "The respondent is represented by the Public Prosecutor."
    )
    assert result2['petitioner_has_lawyer'] is True, (
        f"❌ Petitioner should be detected as represented.\n"
        f"   Pattern: rep_petitioner\n"
        f"   Text   : 'petitioner is represented by Mr. R.K. Anand'"
    )
    assert result2['respondent_has_lawyer'] is True, (
        f"❌ Respondent should be detected as represented.\n"
        f"   Pattern: rep_respondent\n"
        f"   Text   : 'respondent is represented by the Public Prosecutor'"
    )
    assert result2['needs_legal_aid'] is False, (
        f"❌ needs_legal_aid should be False when both parties are represented"
    )
    print("✅ Both-parties-represented correctly detected (needs_legal_aid=False)")

    # Test 3 — court appointed → has_lawyer True, no legal aid needed
    result3 = detector.detect_representation(
        "The court appointed an amicus curiae to represent the accused."
    )
    assert result3['court_appointed'] is True
    assert result3['needs_legal_aid'] is False
    print("✅ Court-appointed counsel correctly detected")

    # Test 4 — plaintiff appears in person → petitioner_missing True
    result4 = detector.detect_representation(
        "The plaintiff appears in person. No advocate engaged. "
        "The defendant is represented by counsel."
    )
    assert result4['petitioner_missing'] is True, \
        "❌ Plaintiff appearing in person should set petitioner_missing=True"
    print("✅ Plaintiff appearing in person correctly flagged")

    # Test 5 — DLSA involvement sets legal_aid_involved
    result5 = detector.detect_representation(
        "The court directed the plaintiff to approach DLSA for legal aid."
    )
    assert result5['legal_aid_involved'] is True
    print("✅ DLSA involvement correctly detected")

    print("─" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    print("=" * 60)
    print("LAWYER DETECTOR TEST")
    print("=" * 60)

    run_tests()

    detector   = LawyerDetector()
    test_cases = create_sample_cases()

    print("\n📊 Analyzing Legal Representation:")
    print("=" * 60)

    for case in test_cases:
        print(f"\n📝 Case: {case['case_id']} - {case['case_number']}")
        print(f"   Text: {case['text'].strip()[:150]}...")

        result = detector.analyze_case(case)
        rep    = result['representation']

        print(f"\n   📋 Representation Analysis:")
        print(f"      Has Lawyer          : {'✅' if rep['has_lawyer'] else '❌'}")
        print(f"      Petitioner Has Lawyer: {'✅' if rep['petitioner_has_lawyer'] else '❌'}")
        print(f"      Respondent Has Lawyer: {'✅' if rep['respondent_has_lawyer'] else '❌'}")
        print(f"      Court Appointed     : {'✅' if rep['court_appointed'] else '❌'}")
        print(f"      Legal Aid Involved  : {'✅' if rep['legal_aid_involved'] else '❌'}")
        print(f"      Confidence          : {rep['confidence']:.2%}")

        print(f"\n   ⚖️ Legal Aid Assessment:")
        print(f"      Needs Legal Aid: {'🔴 URGENT' if result['needs_immediate_legal_aid'] else '🟢 NO'}")
        print(f"      Priority Score : {result['legal_aid_priority']}/100")
        print(f"      Summary        : {result['summary']}")

    print("\n" + "=" * 60)
    print("🔴 CASES NEEDING LEGAL AID")
    print("=" * 60)

    legal_aid_cases = detector.get_cases_needing_legal_aid(test_cases, min_priority=50)
    for item in legal_aid_cases:
        case     = item['case']
        analysis = item['analysis']
        print(f"\n• {case['case_number']} - Priority: {analysis['legal_aid_priority']}/100")
        print(f"  Reason: {analysis['summary']}")

    print("\n📊 Detector Statistics:")
    for key, value in detector.get_statistics().items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()