"""
Priority Calculator Module
Combines urgency, importance, and undertrial status to calculate final priority
Generates prioritized cause lists for court hearings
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

from module_b_scoring.urgency_scorer import UrgencyScorer
from module_b_scoring.importance_scorer import ImportanceScorer
from module_b_scoring.undertrial_detector import UndertrialDetector

logger = logging.getLogger(__name__)


class PriorityCalculator:
    """
    Combines urgency, importance, and undertrial status to calculate final priority.
    Generates prioritized cause lists for court hearings.

    Priority Formula:
        Final Priority = (Urgency * 0.4) + (Importance * 0.3) + (Undertrial * 0.3)
                         + Special Bonuses for critical cases
    """

    PRIORITY_LEVELS = {
        'IMMEDIATE': {'min_score': 90, 'color': '🔴', 'timeframe': 'WITHIN 24 HOURS'},
        'CRITICAL' : {'min_score': 80, 'color': '🟠', 'timeframe': 'WITHIN 48 HOURS'},
        'HIGH'     : {'min_score': 60, 'color': '🟡', 'timeframe': 'WITHIN 7 DAYS'},
        'MEDIUM'   : {'min_score': 40, 'color': '🟢', 'timeframe': 'WITHIN 30 DAYS'},
        'LOW'      : {'min_score': 20, 'color': '🔵', 'timeframe': 'WITHIN 90 DAYS'},
        'ROUTINE'  : {'min_score':  0, 'color': '⚪', 'timeframe': 'SCHEDULE AS PER NORMAL LISTING'},
    }

    SPECIAL_CATEGORIES = {
        'constitutional_bench'  : {'boost': 20, 'description': 'Constitutional bench matter'},
        'undertrial_exceeds_max': {'boost': 30, 'description': 'Undertrial exceeds maximum sentence'},
        'no_lawyer'             : {'boost': 15, 'description': 'No legal representation'},
        'section_436A'          : {'boost': 20, 'description': 'Eligible under Section 436A CrPC'},
        'section_167_2'         : {'boost': 25, 'description': 'Default bail eligible'},
        'landmark_potential'    : {'boost': 10, 'description': 'Landmark case potential'},
        'public_interest'       : {'boost': 15, 'description': 'Public Interest Litigation'},
        'media_attention'       : {'boost':  5, 'description': 'Significant media attention'},
        'vulnerable_accused'    : {'boost': 10, 'description': 'Vulnerable accused (minor/senior/ill)'},
    }

    def __init__(self):
        self.urgency_scorer      = UrgencyScorer()
        self.importance_scorer   = ImportanceScorer()
        self.undertrial_detector = UndertrialDetector()
        self.stats               = defaultdict(int)
        self.priority_cache: Dict[str, Any] = {}

    # ─────────────────────────────────────────────────────────────────────────
    # Core calculation
    # ─────────────────────────────────────────────────────────────────────────

    def calculate_priority(self, case_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculate final priority score for a case.

        Uses pre-calculated scores when present in case_data, otherwise
        runs the relevant scorer module fresh.
        """
        case_id = case_data.get('case_id', 'unknown')

        if case_id != 'unknown' and case_id in self.priority_cache:
            return self.priority_cache[case_id]

        # ── Urgency ───────────────────────────────────────────────────────────
        if 'urgency_score' in case_data:
            urgency_score   = case_data['urgency_score']
            urgency_level   = case_data.get('urgency_level', 'UNKNOWN')
            urgency_factors = case_data.get('urgency_factors', [])
        else:
            ur              = self.urgency_scorer.calculate_urgency(case_data)
            urgency_score   = ur['urgency_score']
            urgency_level   = ur['urgency_level']
            urgency_factors = ur.get('factors', [])

        # ── Importance ────────────────────────────────────────────────────────
        if 'importance_score' in case_data:
            importance_score   = case_data['importance_score']
            importance_level   = case_data.get('importance_level', 'UNKNOWN')
            importance_factors = case_data.get('importance_factors', [])
        else:
            ir                 = self.importance_scorer.calculate_importance(case_data)
            importance_score   = ir['importance_score']
            importance_level   = ir['importance_level']
            importance_factors = ir.get('factors', [])

        # ── Undertrial ────────────────────────────────────────────────────────
        if 'undertrial_analysis' in case_data:
            undertrial            = case_data['undertrial_analysis']
            undertrial_priority   = undertrial.get('priority_score', 0)
            undertrial_provisions = undertrial.get('applicable_provisions', {})
            undertrial_alerts     = undertrial.get('alerts', [])
        else:
            utr                   = self.undertrial_detector.analyze_undertrial(case_data)
            undertrial            = utr['undertrial_analysis']
            undertrial_priority   = undertrial['priority_score']
            undertrial_provisions = undertrial['applicable_provisions']
            undertrial_alerts     = undertrial['alerts']

        # ── Base score (weighted average) ─────────────────────────────────────
        base_score = (
            (urgency_score    * 0.4) +
            (importance_score * 0.3) +
            (undertrial_priority * 0.3)
        )

        # ── Special bonuses ───────────────────────────────────────────────────
        bonuses     : List[str] = []
        total_bonus : int       = 0

        if undertrial_provisions:
            if 'exceeds_maximum' in undertrial_provisions:
                total_bonus += self.SPECIAL_CATEGORIES['undertrial_exceeds_max']['boost']
                bonuses.append(self.SPECIAL_CATEGORIES['undertrial_exceeds_max']['description'])
            if 'section_436A' in undertrial_provisions:
                total_bonus += self.SPECIAL_CATEGORIES['section_436A']['boost']
                bonuses.append(self.SPECIAL_CATEGORIES['section_436A']['description'])
            if 'section_167_2' in undertrial_provisions:
                total_bonus += self.SPECIAL_CATEGORIES['section_167_2']['boost']
                bonuses.append(self.SPECIAL_CATEGORIES['section_167_2']['description'])
            if 'no_lawyer' in undertrial_provisions:
                total_bonus += self.SPECIAL_CATEGORIES['no_lawyer']['boost']
                bonuses.append(self.SPECIAL_CATEGORIES['no_lawyer']['description'])

        if importance_level == 'LANDMARK':
            total_bonus += self.SPECIAL_CATEGORIES['landmark_potential']['boost']
            bonuses.append(self.SPECIAL_CATEGORIES['landmark_potential']['description'])

        if 'public_interest' in str(importance_factors).lower():
            total_bonus += self.SPECIAL_CATEGORIES['public_interest']['boost']
            bonuses.append(self.SPECIAL_CATEGORIES['public_interest']['description'])

        if 'media' in str(importance_factors).lower():
            total_bonus += self.SPECIAL_CATEGORIES['media_attention']['boost']
            bonuses.append(self.SPECIAL_CATEGORIES['media_attention']['description'])

        if any('vulnerable' in str(f).lower() for f in urgency_factors):
            total_bonus += self.SPECIAL_CATEGORIES['vulnerable_accused']['boost']
            bonuses.append(self.SPECIAL_CATEGORIES['vulnerable_accused']['description'])

        if importance_score >= 80 and 'constitutional' in str(importance_factors).lower():
            total_bonus += self.SPECIAL_CATEGORIES['constitutional_bench']['boost']
            bonuses.append(self.SPECIAL_CATEGORIES['constitutional_bench']['description'])

        final_score    = min(100.0, base_score + total_bonus)
        priority_level = self._get_priority_level(final_score)

        result = {
            'case_id'                 : case_id,
            'priority_score'          : round(final_score, 2),
            'priority_level'          : priority_level,
            'priority_color'          : self.PRIORITY_LEVELS[priority_level]['color'],
            'timeframe'               : self.PRIORITY_LEVELS[priority_level]['timeframe'],
            'base_score'              : round(base_score, 2),
            'bonus_score'             : total_bonus,
            'bonus_factors'           : bonuses,
            'urgency'                 : {'score': urgency_score,    'level': urgency_level},
            'importance'              : {'score': importance_score, 'level': importance_level},
            'undertrial'              : {'score': undertrial_priority,
                                         'provisions': list(undertrial_provisions.keys())},
            'listing_recommendation'  : self._generate_listing_recommendation(final_score),
            'requires_immediate_action': final_score >= 80,
            'requires_legal_aid'      : 'no_lawyer' in undertrial_provisions,
            'calculated_at'           : datetime.now().isoformat(),
        }

        if case_id != 'unknown':
            self.priority_cache[case_id] = result
        self.stats['cases_prioritized']  += 1
        self.stats[f'level_{priority_level}'] += 1

        return result

    # ─────────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _get_priority_level(self, score: float) -> str:
        """Determine priority level from score (iterates in descending threshold order)."""
        for level, info in self.PRIORITY_LEVELS.items():
            if score >= info['min_score']:
                return level
        return 'ROUTINE'

    def _generate_listing_recommendation(self, score: float) -> str:
        if score >= 90: return "IMMEDIATE: List before regular bench today/tomorrow"
        if score >= 80: return "URGENT: List within 48 hours"
        if score >= 60: return "PRIORITY: List within this week"
        if score >= 40: return "REGULAR: List within this month"
        if score >= 20: return "NORMAL: List within next quarter"
        return "ROUTINE: List as per normal scheduling"

    # ─────────────────────────────────────────────────────────────────────────
    # Batch / cause-list / DataFrame
    # ─────────────────────────────────────────────────────────────────────────

    def batch_calculate(self, cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [self.calculate_priority(case) for case in cases]

    def generate_cause_list(
        self,
        cases: List[Dict[str, Any]],
        date: Optional[str] = None,
        court: Optional[str] = None,
        max_cases: int = 50,
    ) -> Dict[str, Any]:
        """Generate a prioritized cause list for a specific court/date."""
        if date is None:
            date = datetime.now().strftime('%Y-%m-%d')

        prioritized = []
        for case in cases:
            if court and case.get('court') != court:
                continue
            prioritized.append({'case': case, 'priority': self.calculate_priority(case)})

        prioritized.sort(key=lambda x: x['priority']['priority_score'], reverse=True)
        prioritized = prioritized[:max_cases]

        cause_list: Dict[str, Any] = {
            'date'       : date,
            'court'      : court or 'All Courts',
            'total_cases': len(prioritized),
            'by_priority': defaultdict(list),
            'statistics' : defaultdict(int),
        }

        for item in prioritized:
            level = item['priority']['priority_level']
            cause_list['by_priority'][level].append({
                'case_number'          : item['case'].get('case_number', 'Unknown'),
                'case_title'           : item['case'].get('case_title', 'Unknown'),
                'priority_score'       : item['priority']['priority_score'],
                'urgency_level'        : item['priority']['urgency']['level'],
                'importance_level'     : item['priority']['importance']['level'],
                'listing_recommendation': item['priority']['listing_recommendation'],
                'requires_legal_aid'   : item['priority']['requires_legal_aid'],
            })
            cause_list['statistics'][level] += 1

        return dict(cause_list)

    def get_top_priority_cases(
        self,
        cases: List[Dict[str, Any]],
        threshold: int = 80,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Return top-priority cases above threshold, capped at limit."""
        results = []
        for case in cases:
            priority = self.calculate_priority(case)
            if priority['priority_score'] >= threshold:
                results.append({'case': case, 'priority': priority})
            if len(results) >= limit:
                break
        return results

    def score_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add priority score columns to a DataFrame.

        FIX (iterrows copy bug — same as urgency/importance/undertrial scorers):
            Old code assigned to the row copy returned by iterrows() so new
            columns were silently discarded. We compute all priorities first,
            then assign each column in one vectorised step.
        """
        df       = df.copy()
        priorities = [
            self.calculate_priority(row.to_dict())
            for _, row in df.iterrows()
        ]

        df['priority_score']            = [p['priority_score']             for p in priorities]
        df['priority_level']            = [p['priority_level']             for p in priorities]
        df['priority_color']            = [p['priority_color']             for p in priorities]
        df['priority_timeframe']        = [p['timeframe']                  for p in priorities]
        df['priority_listing']          = [p['listing_recommendation']     for p in priorities]
        df['priority_requires_immediate'] = [p['requires_immediate_action'] for p in priorities]
        df['priority_requires_legal_aid'] = [p['requires_legal_aid']        for p in priorities]
        df['priority_bonus_factors']    = ['; '.join(p['bonus_factors'])   for p in priorities]

        return df

    def get_court_statistics(self, cases: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Get priority statistics grouped by court."""
        stats: Dict[str, Any] = defaultdict(lambda: defaultdict(int))
        for case in cases:
            court    = case.get('court', 'Unknown')
            priority = self.calculate_priority(case)
            stats[court]['total'] += 1
            stats[court][f"level_{priority['priority_level']}"] += 1
            prev_avg = stats[court].get('avg_score', 0.0)
            n        = stats[court]['total']
            stats[court]['avg_score'] = (prev_avg * (n - 1) + priority['priority_score']) / n
        return dict(stats)

    def get_statistics(self) -> Dict[str, Any]:
        stats = dict(self.stats)
        stats['cache_size'] = len(self.priority_cache)
        return stats

    def clear_cache(self):
        self.priority_cache.clear()
        logger.info("Priority cache cleared")


# ─────────────────────────────────────────────────────────────────────────────
# Sample data
# ─────────────────────────────────────────────────────────────────────────────

def create_sample_cases() -> List[Dict[str, Any]]:
    return [
        {
            'case_id': 'CASE001', 'case_number': 'CRL.A. 123/2023',
            'court': 'Supreme Court', 'case_title': 'Ram Singh v. State of UP',
            'urgency_score': 95, 'urgency_level': 'CRITICAL',
            'importance_score': 85, 'importance_level': 'HIGH',
            'undertrial_analysis': {
                'priority_score': 90,
                'applicable_provisions': {'exceeds_maximum': {}, 'no_lawyer': {}},
                'alerts': [],
            },
        },
        {
            'case_id': 'CASE002', 'case_number': 'BAIL. 456/2023',
            'court': 'Delhi High Court', 'case_title': 'Shyam Lal v. State',
            'urgency_score': 85, 'urgency_level': 'HIGH',
            'importance_score': 40, 'importance_level': 'MEDIUM',
            'undertrial_analysis': {
                'priority_score': 80,
                'applicable_provisions': {'section_436A': {}, 'no_lawyer': {}},
                'alerts': [],
            },
        },
        {
            'case_id': 'CASE003', 'case_number': 'CIVIL. 789/2022',
            'court': 'Bombay High Court', 'case_title': 'ABC Corp. v. XYZ Ltd.',
            'urgency_score': 30, 'urgency_level': 'LOW',
            'importance_score': 70, 'importance_level': 'HIGH',
            'undertrial_analysis': {
                'priority_score': 0,
                'applicable_provisions': {},
                'alerts': [],
            },
        },
        {
            'case_id': 'CASE004', 'case_number': 'WP. 101/2023',
            'court': 'Supreme Court',
            'case_title': 'Public Interest Foundation v. Union of India',
            'urgency_score': 60, 'urgency_level': 'MEDIUM',
            'importance_score': 95, 'importance_level': 'LANDMARK',
            'undertrial_analysis': {
                'priority_score': 0,
                'applicable_provisions': {},
                'alerts': [],
            },
        },
        {
            'case_id': 'CASE005', 'case_number': 'CRL.REV. 234/2023',
            'court': 'Madras High Court', 'case_title': 'Kumar v. State',
            'urgency_score': 75, 'urgency_level': 'HIGH',
            'importance_score': 50, 'importance_level': 'MEDIUM',
            'undertrial_analysis': {
                'priority_score': 60,
                'applicable_provisions': {'section_167_2': {}},
                'alerts': [],
            },
        },
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Unit tests
# ─────────────────────────────────────────────────────────────────────────────

def run_tests():
    print("─" * 60)
    print("Running unit tests...")
    print("─" * 60)

    calculator = PriorityCalculator()

    # Test 1 — base score calculation
    # FIX: old code had:
    #   expected_base = (80*0.4)+(70*0.3)+(60*0.3) = 32+21+18 = 71
    # which is a SyntaxError (Python cannot assign to a chained = expression).
    # Fix: plain numeric assignment with the formula in a comment.
    test_case = {
        'case_id': 'TEST001',
        'urgency_score': 80,
        'importance_score': 70,
        'undertrial_analysis': {
            'priority_score': 60,
            'applicable_provisions': {},
            'alerts': [],
        },
    }
    expected_base = 71.0   # (80*0.4) + (70*0.3) + (60*0.3) = 32 + 21 + 18
    result = calculator.calculate_priority(test_case)
    assert abs(result['base_score'] - expected_base) < 0.1, (
        f"❌ Base score calculation failed: expected {expected_base}, "
        f"got {result['base_score']}"
    )
    print(f"✅ Base score calculation working (base={result['base_score']})")

    # Test 2 — bonus calculation fires for applicable provisions
    calculator.clear_cache()
    test_case2 = dict(test_case)
    test_case2['undertrial_analysis'] = {
        'priority_score': 60,
        'applicable_provisions': {'exceeds_maximum': {}},
        'alerts': [],
    }
    result2 = calculator.calculate_priority(test_case2)
    assert result2['bonus_score'] > 0, "❌ Bonus calculation failed"
    print(f"✅ Bonus calculation working (bonus={result2['bonus_score']})")

    # Test 3 — priority level is a valid key
    assert result2['priority_level'] in calculator.PRIORITY_LEVELS, \
        "❌ Priority level assignment failed"
    print("✅ Priority level assignment working")

    # Test 4 — cause list generation
    cases      = create_sample_cases()
    cause_list = calculator.generate_cause_list(cases, date='2024-01-15', max_cases=5)
    assert cause_list['total_cases'] <= 5, "❌ Cause list max_cases not respected"
    assert 'by_priority' in cause_list, "❌ Cause list missing by_priority key"
    print("✅ Cause list generation working")

    # Test 5 — top priority filtering
    top = calculator.get_top_priority_cases(cases, threshold=80, limit=2)
    assert len(top) <= 2, "❌ Top priority limit not respected"
    for item in top:
        assert item['priority']['priority_score'] >= 80, \
            "❌ Case below threshold included in top list"
    print("✅ Top priority filtering working")

    # Test 6 — score_dataframe produces correct columns (iterrows fix)
    df       = pd.DataFrame(cases)
    scored   = calculator.score_dataframe(df)
    assert 'priority_score' in scored.columns, "❌ priority_score column missing"
    assert scored['priority_score'].max() > 0, "❌ All priority scores are 0"
    print("✅ DataFrame scoring working")

    # Test 7 — statistics tracked
    stats = calculator.get_statistics()
    assert stats['cases_prioritized'] > 0, "❌ Statistics tracking failed"
    print("✅ Statistics tracking working")

    print("─" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# Pretty printer
# ─────────────────────────────────────────────────────────────────────────────

def print_cause_list(cause_list: Dict[str, Any]):
    print(f"\n📋 CAUSE LIST FOR {cause_list['date']} — {cause_list['court']}")
    print(f"Total Cases: {cause_list['total_cases']}")
    print("=" * 80)

    for level in ['IMMEDIATE', 'CRITICAL', 'HIGH', 'MEDIUM', 'LOW', 'ROUTINE']:
        cases = cause_list['by_priority'].get(level, [])
        if not cases:
            continue
        color     = PriorityCalculator.PRIORITY_LEVELS[level]['color']
        timeframe = PriorityCalculator.PRIORITY_LEVELS[level]['timeframe']
        print(f"\n{color} {level} PRIORITY ({timeframe}) — {len(cases)} cases")
        print("-" * 80)
        for case in cases:
            print(f"  • {case['case_number']}: {case['case_title']}")
            print(f"    Score: {case['priority_score']} | "
                  f"Urgency: {case['urgency_level']} | "
                  f"Importance: {case['importance_level']}")
            if case.get('requires_legal_aid'):
                print(f"    ⚠️  LEGAL AID REQUIRED")
            print(f"    → {case['listing_recommendation']}")
            print()


# ─────────────────────────────────────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    print("=" * 60)
    print("PRIORITY CALCULATOR TEST")
    print("=" * 60)

    run_tests()

    calculator = PriorityCalculator()
    cases      = create_sample_cases()

    print("\n📊 Calculating Priorities for Individual Cases:")
    print("=" * 60)

    for case in cases:
        print(f"\n📝 Case: {case['case_number']} — {case['case_title']}")
        print(f"  Court: {case['court']}")
        priority = calculator.calculate_priority(case)
        print(f"\n  📋 Priority Results:")
        print(f"    Score        : {priority['priority_score']} "
              f"({priority['priority_level']}) {priority['priority_color']}")
        print(f"    Timeframe    : {priority['timeframe']}")
        print(f"    Base Score   : {priority['base_score']}")
        print(f"    Bonus Score  : +{priority['bonus_score']}")
        if priority['bonus_factors']:
            print(f"    Bonus Factors: {', '.join(priority['bonus_factors'])}")
        print(f"    Recommendation     : {priority['listing_recommendation']}")
        print(f"    Immediate Action   : {'🔴 YES' if priority['requires_immediate_action'] else '🟢 NO'}")
        print(f"    Legal Aid Required : {'⚠️  YES' if priority['requires_legal_aid'] else '✅ NO'}")

    # Cause list
    print("\n" + "=" * 60)
    print("📋 GENERATING PRIORITIZED CAUSE LIST")
    print("=" * 60)
    cause_list = calculator.generate_cause_list(
        cases, date=datetime.now().strftime('%d-%m-%Y')
    )
    print_cause_list(cause_list)

    # Top priority cases
    print("\n" + "=" * 60)
    print("🔴 TOP PRIORITY CASES (Score ≥ 80)")
    print("=" * 60)
    for item in calculator.get_top_priority_cases(cases, threshold=80):
        p = item['priority']
        c = item['case']
        print(f"\n• {c['case_number']}: {c['case_title']}")
        print(f"  Score : {p['priority_score']} ({p['priority_level']})")
        print(f"  Reason: {', '.join(p['bonus_factors'][:2]) if p['bonus_factors'] else 'High base scores'}")

    # Court statistics
    print("\n" + "=" * 60)
    print("📊 COURT-WISE STATISTICS")
    print("=" * 60)
    for court, stats in calculator.get_court_statistics(cases).items():
        print(f"\n{court}:")
        print(f"  Total Cases: {stats['total']}")
        print(f"  Avg Score  : {stats['avg_score']:.2f}")
        for k, v in stats.items():
            if k.startswith('level_'):
                print(f"  {k}: {v}")

    # DataFrame
    print("\n" + "=" * 60)
    print("📊 BATCH PROCESSING TEST")
    print("=" * 60)
    df       = pd.DataFrame(cases)
    scored_df = calculator.score_dataframe(df)
    print("\nDataFrame with priority scores:")
    print(scored_df[[
        'case_number', 'priority_score', 'priority_level',
        'priority_requires_immediate', 'priority_requires_legal_aid',
    ]].to_string())

    print("\n📈 Calculator Statistics:")
    for k, v in calculator.get_statistics().items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()