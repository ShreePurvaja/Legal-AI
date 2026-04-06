"""
Importance Scorer Module
Calculates importance scores based on:
- Constitutional matters / Fundamental rights
- Public Interest Litigation (PIL)
- Landmark potential / Novel legal questions
- Number of parties affected
- Financial stakes
- Bench strength
- Media/public attention
- International treaty implications
"""

import sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from datetime import datetime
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


class ImportanceScorer:
    """
    Calculate importance scores for legal cases.
    Higher score = more important / precedent-setting (0–100).
    """

    IMPORTANCE_FACTORS = {
        'constitutional_matter'  : {'weight': 30, 'description': 'Involves interpretation of Constitution/Fundamental Rights'},
        'public_interest'        : {'weight': 25, 'description': 'Public Interest Litigation affecting large population'},
        'legal_novelty'          : {'weight': 20, 'description': 'Novel question of law / First impression'},
        'bench_strength'         : {'weight': 15, 'description': 'Larger bench (Constitutional bench, Full bench)'},
        'financial_stakes'       : {'weight': 15, 'description': 'High financial stakes'},
        'party_impact'           : {'weight': 10, 'description': 'Affects large number of parties/class of persons'},
        'precedent_value'        : {'weight': 20, 'description': 'High precedent value / Overruling existing law'},
        'media_coverage'         : {'weight': 10, 'description': 'Significant media/public attention'},
        'international_treaty'   : {'weight': 15, 'description': 'Involves international treaties/obligations'},
        'statutory_interpretation': {'weight': 15, 'description': 'Interpretation of important statutes'},
        'government_policy'      : {'weight': 20, 'description': 'Challenges government policy/legislation'},
    }

    CONSTITUTION_ARTICLES = {
        '14': 10, '15': 9,  '16': 9,  '17': 8,  '18': 5,
        '19': 10, '20': 9,  '21': 10, '21A': 9, '22': 8,
        '23': 8,  '24': 8,  '25': 7,  '26': 7,  '27': 5,
        '28': 5,  '29': 7,  '30': 7,  '31': 6,  '32': 10,
        '36': 5,  '37': 5,  '38': 6,  '39': 7,  '39A': 8,
        '40': 5,  '41': 6,  '42': 6,  '43': 6,  '43A': 6,
        '44': 7,  '45': 6,  '46': 7,  '47': 6,  '48': 5,
        '48A': 7, '49': 5,  '50': 6,  '51': 7,
        '124': 5, '129': 5, '131': 7, '132': 6, '133': 6,
        '134': 7, '134A': 4,'135': 4, '136': 9, '137': 5,
        '138': 3, '139': 4, '139A': 6,'140': 3, '141': 9,
        '142': 8, '143': 6,
        '214': 2, '215': 4, '216': 2, '217': 3, '218': 2,
        '219': 2, '220': 2, '221': 2, '222': 3, '223': 2,
        '224': 3, '224A': 3,'225': 4, '226': 9, '227': 8,
        '228': 6,
        '245': 5, '246': 7, '247': 3, '248': 5, '249': 6,
        '250': 5, '251': 4, '252': 5, '253': 7, '254': 8,
        '352': 9, '353': 5, '354': 4, '355': 6, '356': 9,
        '357': 5, '358': 6, '359': 7,
        '300A': 7,'309': 4, '310': 4, '311': 8,
        '312': 5, '320': 4, '323A': 6,'323B': 6,
        '324': 7, '325': 4, '326': 7, '329': 6,
        '335': 6, '338': 5, '338A': 5,'339': 5, '340': 6,
        '341': 5, '342': 5, '342A': 5,
    }

    IMPORTANT_STATUTES = {
        'ipc': 8, 'crpc': 7, 'cpc': 6, 'constitution': 10,
        'companies act': 7, 'income tax act': 7, 'gst act': 7,
        'ndps act': 8, 'uapa': 9, 'pmla': 8, 'sc/st act': 8,
        'posco': 8, 'dowry prohibition act': 7,
        'industrial disputes act': 6, 'consumer protection act': 6,
        'hindu marriage act': 5, 'special marriage act': 5,
        'indian evidence act': 7, 'limitation act': 5,
        'registration act': 4, 'transfer of property act': 6,
        'specific relief act': 6, 'arbitration act': 6,
    }

    def __init__(self):
        self.entity_extractor  = EntityExtractor()
        self.classifier        = CaseClassifier()
        self.section_extractor = SectionExtractor()
        self.stats             = defaultdict(int)
        self._compile_patterns()

    def _compile_patterns(self):
        self.patterns = {}
        self.patterns['pil'] = re.compile(
            r'\b(public interest litigation|pil|social action litigation|class action)\b',
            re.IGNORECASE)
        self.patterns['landmark'] = re.compile(
            r'\b(landmark|leading case|important question|question of law|'
            r'first impression|settled|declared|authority|precedent|overruled)\b',
            re.IGNORECASE)
        self.patterns['novel'] = re.compile(
            r'\b(novel|unsettled|emerging|new interpretation|first time|'
            r'no precedent|question arises|substantial question of law)\b',
            re.IGNORECASE)
        self.patterns['bench'] = re.compile(
            r'\b(constitutional bench|full bench|division bench|larger bench|'
            r'five judge|seven judge|nine judge|special bench)\b',
            re.IGNORECASE)
        self.patterns['media'] = re.compile(
            r'\b(media|press|newspaper|public attention|widespread|'
            r'national importance|public debate)\b',
            re.IGNORECASE)
        self.patterns['treaty'] = re.compile(
            r'\b(international treaty|un convention|geneva convention|'
            r'international law|human rights convention|protocol|'
            r'bilateral treaty|multilateral|signatory)\b',
            re.IGNORECASE)
        self.patterns['policy'] = re.compile(
            r'\b(challenge|validity|vires|ultra vires|constitutional validity|'
            r'legislative competence|notification|regulation|policy|scheme|'
            r'executive order|circular)\b',
            re.IGNORECASE)
        self.patterns['high_value'] = re.compile(
            r'(?:rs\.?|inr|₹)\s*(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:crore|lakh|million|billion)?',
            re.IGNORECASE)

    # ─────────────────────────────────────────────────────────────────────────
    # Helper: flatten sections from SectionExtractor
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _flatten_sections(sections_source: Any) -> List[Dict]:
        """
        Always return a flat list of section dicts regardless of source format.

        extract_all_sections() returns a dict keyed by category.
        entity_extractor provides 'sections_flat' as a ready list.
        This helper normalises both.
        """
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
    # Main scoring method
    # ─────────────────────────────────────────────────────────────────────────

    def calculate_importance(self, case_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculate importance score for a single case.

        FIX (Issue 1 — the crash):
            Old code called self.section_extractor.extract_sections(text)
            which does not exist on SectionExtractor. Correct method is
            extract_all_sections() which returns a grouped dict.
            Result is immediately flattened via _flatten_sections().
        """
        scores:  Dict[str, int] = {}
        factors: List[Dict]     = []

        text = case_data.get('text', '')
        if text:
            classification = self.classifier.classify(text)
            entities       = self.entity_extractor.extract_all(text)

            # FIX: use extract_all_sections() and flatten the result
            sections = self._flatten_sections(
                self.section_extractor.extract_all_sections(text)
            )
        else:
            classification = {}
            entities       = {}
            sections       = []

        text_lower = text.lower()

        # 1. Constitutional matter
        s = self._check_constitutional_matter(
            case_data.get('articles', []), text_lower, sections)
        if s > 0:
            scores['constitutional_matter'] = s
            factors.append({'factor': 'constitutional_matter', 'score': s,
                            'description': 'Involves constitutional interpretation'})

        # 2. Public Interest Litigation
        s = self._check_public_interest(case_data.get('is_pil', False), text_lower)
        if s > 0:
            scores['public_interest'] = s
            factors.append({'factor': 'public_interest', 'score': s,
                            'description': 'Public Interest Litigation'})

        # 3. Legal novelty
        s = self._check_legal_novelty(text_lower)
        if s > 0:
            scores['legal_novelty'] = s
            factors.append({'factor': 'legal_novelty', 'score': s,
                            'description': 'Novel question of law'})

        # 4. Bench strength
        s = self._check_bench_strength(case_data.get('bench_strength', 1), text_lower)
        if s > 0:
            scores['bench_strength'] = s
            factors.append({'factor': 'bench_strength', 'score': s,
                            'description': f"Bench strength: {case_data.get('bench_strength', 1)} judges"})

        # 5. Financial stakes
        s = self._check_financial_stakes(case_data.get('financial_value', 0), text_lower)
        if s > 0:
            scores['financial_stakes'] = s
            factors.append({'factor': 'financial_stakes', 'score': s,
                            'description': 'High financial stakes'})

        # 6. Party impact
        s = self._check_party_impact(case_data.get('parties_affected', 1), text_lower)
        if s > 0:
            scores['party_impact'] = s
            factors.append({'factor': 'party_impact', 'score': s,
                            'description': 'Affects large number of parties'})

        # 7. Precedent value
        s = self._check_precedent_value(text_lower, sections)
        if s > 0:
            scores['precedent_value'] = s
            factors.append({'factor': 'precedent_value', 'score': s,
                            'description': 'High precedent value'})

        # 8. Media coverage
        s = self._check_media_coverage(case_data.get('media_mentions', 0), text_lower)
        if s > 0:
            scores['media_coverage'] = s
            factors.append({'factor': 'media_coverage', 'score': s,
                            'description': 'Significant media/public attention'})

        # 9. International treaty
        s = self._check_international_treaty(text_lower)
        if s > 0:
            scores['international_treaty'] = s
            factors.append({'factor': 'international_treaty', 'score': s,
                            'description': 'Involves international treaty obligations'})

        # 10. Statutory interpretation
        s = self._check_statutory_interpretation(text_lower, sections)
        if s > 0:
            scores['statutory_interpretation'] = s
            factors.append({'factor': 'statutory_interpretation', 'score': s,
                            'description': 'Interpretation of important statutes'})

        # 11. Government policy challenge
        s = self._check_government_policy(text_lower)
        if s > 0:
            scores['government_policy'] = s
            factors.append({'factor': 'government_policy', 'score': s,
                            'description': 'Challenges government policy/legislation'})

        total_score = int(min(100, sum(scores.values())))

        if total_score >= 80:
            level = 'LANDMARK'
        elif total_score >= 60:
            level = 'HIGH'
        elif total_score >= 40:
            level = 'MEDIUM'
        elif total_score >= 20:
            level = 'LOW'
        else:
            level = 'ROUTINE'

        self.stats['cases_scored']   += 1
        self.stats[f'level_{level}'] += 1

        return {
            'importance_score'           : total_score,
            'importance_level'           : level,
            'score_breakdown'            : dict(scores),
            'factors'                    : factors,
            'is_landmark_potential'      : total_score >= 70,
            'requires_constitutional_bench': scores.get('constitutional_matter', 0) >= 25,
            'has_media_attention'        : scores.get('media_coverage', 0) > 0,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Individual scoring helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _check_constitutional_matter(
        self, articles: List[str], text: str, sections: List[Dict]
    ) -> int:
        score = 0
        for article in articles:
            score += self.CONSTITUTION_ARTICLES.get(str(article), 5)
        for article in re.findall(r'(?:article|art\.?)\s+(\d+[A-Z]?)', text, re.IGNORECASE):
            score += self.CONSTITUTION_ARTICLES.get(article, 5)
        for kw in ['fundamental rights', 'constitutional validity', 'ultra vires',
                   'legislative competence', 'constitution', 'directive principles',
                   'basic structure', 'separation of powers', 'judicial review']:
            if kw in text:
                score += 5
        for sec in sections:
            if isinstance(sec, dict):
                if 'constitution' in str(sec.get('full_match', '') or sec.get('full', '')).lower():
                    score += 10
        return min(30, score)

    def _check_public_interest(self, is_pil: bool, text: str) -> int:
        score = 25 if is_pil else 0
        if self.patterns['pil'].search(text):
            score += 20
        for kw in ['class action', 'representative suit', 'on behalf of',
                   'public at large', 'general public', 'society at large']:
            if kw in text:
                score += 15
        for kw in ['environment', 'pollution', 'education', 'healthcare',
                   'public health', 'infrastructure', 'public welfare',
                   'marginalized', 'weaker sections', 'underprivileged']:
            if kw in text:
                score += 10
        return min(25, score)

    def _check_legal_novelty(self, text: str) -> int:
        score = 0
        if self.patterns['novel'].search(text):
            score += 15
        if self.patterns['landmark'].search(text):
            score += 10
        for area in ['artificial intelligence', 'cyber law', 'data protection',
                     'privacy', 'surrogacy', 'euthanasia', 'same sex marriage',
                     'live-in relationship', 'transgender rights', 'climate change']:
            if area in text:
                score += 20
        if 'conflict' in text and ('view' in text or 'opinion' in text):
            score += 15
        return min(20, score)

    def _check_bench_strength(self, bench_strength: int, text: str) -> int:
        score = 0
        if bench_strength >= 5:
            score += 15
        elif bench_strength >= 3:
            score += 10
        elif bench_strength >= 2:
            score += 5
        if self.patterns['bench'].search(text):
            if 'constitutional bench' in text:
                score += 15
            elif 'full bench' in text:
                score += 12
            elif 'division bench' in text:
                score += 8
            else:
                score += 5
        return min(15, score)

    def _check_financial_stakes(self, financial_value: float, text: str) -> int:
        score = 0
        if financial_value >= 100_000_000:
            score += 15
        elif financial_value >= 10_000_000:
            score += 12
        elif financial_value >= 1_000_000:
            score += 8
        elif financial_value >= 100_000:
            score += 5
        for match in self.patterns['high_value'].finditer(text):
            try:
                value = float(match.group(1).replace(',', ''))
                m = match.group(0).lower()
                if 'crore'   in m: value *= 10_000_000
                elif 'lakh'  in m: value *= 100_000
                elif 'million' in m: value *= 1_000_000
                elif 'billion' in m: value *= 1_000_000_000
                if value >= 100_000_000: score += 15
                elif value >= 10_000_000: score += 12
                elif value >= 1_000_000: score += 8
            except Exception:
                continue
        return min(15, score)

    def _check_party_impact(self, parties_affected: int, text: str) -> int:
        score = 0
        if parties_affected >= 1000: score += 10
        elif parties_affected >= 100: score += 8
        elif parties_affected >= 10: score += 5
        for kw in ['all employees', 'all workers', 'entire community',
                   'general public', 'citizens', 'residents', 'taxpayers',
                   'consumers', 'students', 'farmers', 'traders']:
            if kw in text:
                score += 5
        return min(10, score)

    def _check_precedent_value(self, text: str, sections: List[Dict]) -> int:
        score = 0
        for kw in ['overruled', 'set aside', 'departed from', 'not good law',
                   'impliedly overruled', 'per incuriam', 'distinguished']:
            if kw in text: score += 15
        for kw in ['affirmed', 'followed', 'applied', 'relied on',
                   'reiterated', 'restated', 'clarified', 'elaborated']:
            if kw in text: score += 8
        citations = re.findall(r'\(\d{4}\) \d+ [A-Z]+ \d+', text)
        if len(citations) > 10: score += 10
        elif len(citations) > 5: score += 5
        for sec in sections:
            if isinstance(sec, dict):
                if str(sec.get('number', '') or sec.get('article_number', '')) in ('141', '142'):
                    score += 10
        return min(20, score)

    def _check_media_coverage(self, media_mentions: int, text: str) -> int:
        score = 0
        if media_mentions >= 10: score += 10
        elif media_mentions >= 5: score += 7
        elif media_mentions >= 1: score += 4
        if self.patterns['media'].search(text):
            score += 5
        return min(10, score)

    def _check_international_treaty(self, text: str) -> int:
        score = 0
        if self.patterns['treaty'].search(text):
            score += 10
        for treaty in ['united nations', 'human rights', 'geneva convention',
                       'paris agreement', 'kyoto protocol', 'montreal protocol',
                       'wto', 'gatt', 'trips', 'berne convention']:
            if treaty in text:
                score += 8
        return min(15, score)

    def _check_statutory_interpretation(self, text: str, sections: List[Dict]) -> int:
        score = 0
        for statute, weight in self.IMPORTANT_STATUTES.items():
            if statute in text:
                score += weight
        for sec in sections:
            if isinstance(sec, dict):
                full = str(sec.get('full_match', '') or sec.get('full', '')).lower()
                for statute, weight in self.IMPORTANT_STATUTES.items():
                    if statute in full:
                        score += weight
        return min(15, score)

    def _check_government_policy(self, text: str) -> int:
        score = 0
        if self.patterns['policy'].search(text):
            score += 15
        for kw in ['challenge to', 'validity of', 'constitutional validity',
                   'legislative competence', 'ultra vires', 'void ab initio',
                   'strike down', 'declared void', 'unconstitutional']:
            if kw in text:
                score += 10
        return min(20, score)

    # ─────────────────────────────────────────────────────────────────────────
    # Batch / DataFrame helpers
    # ─────────────────────────────────────────────────────────────────────────

    def batch_calculate(self, cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Calculate importance for a list of case dicts."""
        return [self.calculate_importance(case) for case in cases]

    def score_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add importance score columns to a DataFrame and return the result.

        FIX (Issue 2 — same iterrows copy bug as urgency_scorer):
            Old code assigned to the row copy returned by iterrows(), so new
            columns were silently discarded. Now we compute all results first,
            then assign each column in one vectorised step.
        """
        df = df.copy()
        results = [self.calculate_importance(row.to_dict()) for _, row in df.iterrows()]

        scalar_keys = [
            'importance_score',
            'importance_level',
            'is_landmark_potential',
            'requires_constitutional_bench',
            'has_media_attention',
        ]
        for key in scalar_keys:
            df[f'importance_{key}'] = [r.get(key) for r in results]

        return df

    def get_statistics(self) -> Dict[str, Any]:
        return dict(self.stats)


# ─────────────────────────────────────────────────────────────────────────────
# Unit tests
# ─────────────────────────────────────────────────────────────────────────────

def run_tests():
    print("─" * 60)
    print("Running unit tests...")
    print("─" * 60)

    scorer = ImportanceScorer()

    # Test 1 — PIL / constitutional case scores high
    case1 = {
        'text': (
            "Writ Petition under Article 32 of the Constitution challenging "
            "constitutional validity of Section 123 as violative of Article 14 "
            "and 19. Public Interest Litigation on behalf of marginalized farmers. "
            "Constitutional bench of 5 judges. Widespread media attention."
        ),
        'articles'         : ['32', '14', '19'],
        'bench_strength'   : 5,
        'parties_affected' : 10000,
        'financial_value'  : 0,
        'is_pil'           : True,
        'media_mentions'   : 15,
    }
    result1 = scorer.calculate_importance(case1)
    assert result1['importance_score'] >= 60, \
        f"❌ PIL/constitutional case scored too low: {result1['importance_score']}"
    assert result1['is_landmark_potential'] is True, \
        "❌ is_landmark_potential should be True for high-importance PIL"
    print(f"✅ PIL/constitutional scoring working (score={result1['importance_score']})")

    # Test 2 — routine civil case scores low
    case2 = {
        'text': 'Civil property dispute between two families. Routine matter.',
        'articles': [], 'bench_strength': 1, 'parties_affected': 2,
        'financial_value': 500000, 'is_pil': False, 'media_mentions': 0,
    }
    result2 = scorer.calculate_importance(case2)
    assert result2['importance_score'] < 50, \
        f"❌ Routine civil case scored too high: {result2['importance_score']}"
    print(f"✅ Routine case correctly scored low (score={result2['importance_score']})")

    # Test 3 — extract_all_sections() called (not the missing extract_sections)
    case3 = {
        'text': 'Section 302 IPC and Article 21 are cited in this matter.',
        'articles': [], 'bench_strength': 1, 'parties_affected': 1,
        'financial_value': 0, 'is_pil': False, 'media_mentions': 0,
    }
    try:
        result3 = scorer.calculate_importance(case3)
        assert isinstance(result3['importance_score'], int)
        print("✅ extract_all_sections() called correctly (no AttributeError)")
    except AttributeError as e:
        print(f"❌ AttributeError — {e}")

    # Test 4 — score_dataframe produces correct columns (iterrows fix)
    import pandas as pd
    df = pd.DataFrame([case1, case2])
    scored = scorer.score_dataframe(df)
    assert 'importance_importance_score' in scored.columns, \
        "❌ importance_importance_score column missing"
    assert scored['importance_importance_score'].iloc[0] > 0, \
        "❌ First row score is 0 — iterrows copy bug may have returned"
    print("✅ score_dataframe working (columns correctly assigned)")

    # Test 5 — constitutional bench flag
    assert result1['requires_constitutional_bench'] is True, \
        "❌ requires_constitutional_bench should be True for high const. score"
    print("✅ requires_constitutional_bench flag working")

    # Test 6 — statistics tracked
    stats = scorer.get_statistics()
    assert stats['cases_scored'] > 0
    print("✅ Statistics tracking working")

    print("─" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    print("=" * 60)
    print("IMPORTANCE SCORER TEST")
    print("=" * 60)

    run_tests()

    scorer = ImportanceScorer()

    test_cases = [
        {
            'case_id'          : 'CASE001',
            'text'             : """
                Writ Petition under Article 32 of the Constitution challenging the
                constitutional validity of Section 123 of the Income Tax Act as
                violative of Article 14 and 19. This is a Public Interest Litigation
                filed on behalf of marginalized farmers. A constitutional bench of
                5 judges has been constituted. The matter has received widespread
                media attention and involves interpretation of fundamental rights.
            """,
            'articles'         : ['32', '14', '19'],
            'bench_strength'   : 5,
            'parties_affected' : 10000,
            'financial_value'  : 0,
            'is_pil'           : True,
            'media_mentions'   : 15,
        },
        {
            'case_id'          : 'CASE002',
            'text'             : """
                Civil appeal regarding property dispute between two families.
                The matter involves interpretation of the Transfer of Property Act.
                Single judge bench. Routine matter with no public importance.
            """,
            'articles'         : [],
            'bench_strength'   : 1,
            'parties_affected' : 2,
            'financial_value'  : 500000,
            'is_pil'           : False,
            'media_mentions'   : 0,
        },
        {
            'case_id'          : 'CASE003',
            'text'             : """
                Special Leave Petition against High Court judgment. The case raises
                a novel question about the applicability of international treaties
                in domestic law. Involves interpretation of the United Nations Convention
                on the Rights of the Child. Three judge bench. Potential to set landmark
                precedent.
            """,
            'articles'         : [],
            'bench_strength'   : 3,
            'parties_affected' : 1000,
            'financial_value'  : 0,
            'is_pil'           : False,
            'media_mentions'   : 5,
        },
    ]

    print("\n📊 Testing Individual Cases:")
    print("-" * 60)

    for case in test_cases:
        print(f"\n📝 Case: {case['case_id']}")
        print(f"  Text: {case['text'].strip()[:120]}...")

        result = scorer.calculate_importance(case)

        print(f"\n  Importance Score          : {result['importance_score']} ({result['importance_level']})")
        print(f"  Landmark Potential        : {'✅' if result['is_landmark_potential'] else '❌'}")
        print(f"  Constitutional Bench Reqd : {'✅' if result['requires_constitutional_bench'] else '❌'}")
        print(f"  Media Attention           : {'✅' if result['has_media_attention'] else '❌'}")
        print("\n  Contributing Factors:")
        for factor in result['factors'][:5]:
            print(f"    • {factor['description']} (+{factor['score']})")

    print("\n" + "=" * 60)
    print("📊 Batch Processing Test")
    print("=" * 60)

    df = pd.DataFrame(test_cases)
    scored_df = scorer.score_dataframe(df)

    print("\nDataFrame with importance scores:")
    print(scored_df[[
        'case_id',
        'importance_importance_score',
        'importance_importance_level',
        'importance_is_landmark_potential',
    ]].to_string())

    print("\n📈 Scorer Statistics:")
    for k, v in scorer.get_statistics().items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()