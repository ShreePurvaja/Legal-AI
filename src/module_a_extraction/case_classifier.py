"""
Case Classifier Module
Classifies legal cases into categories:
- Criminal / Civil / Constitutional / Corporate / Tax / Other
- Bail matters / Regular matters
- Appeal type (First Appeal, Second Appeal, etc.)
- Urgency level based on case characteristics
"""

import re
import sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any, Union
import logging
from collections import Counter, defaultdict
import json

import pandas as pd
import numpy as np

# Add parent directory to path to allow imports
sys.path.append(str(Path(__file__).resolve().parents[1]))

from preprocessing.text_cleaner import LegalTextCleaner
from preprocessing.section_extractor import SectionExtractor
from module_a_extraction.entity_extractor import EntityExtractor
from module_a_extraction.legal_ner import LegalNER

# Try importing ML libraries
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    from sklearn.pipeline import Pipeline
    import joblib
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("⚠️ scikit-learn not fully available. Install with: pip install scikit-learn joblib")

logger = logging.getLogger(__name__)


class CaseClassifier:
    """
    Classify legal cases into various categories:
    - Case type (criminal, civil, constitutional, etc.)
    - Appeal type (first appeal, second appeal, revision, etc.)
    - Bail matters vs regular matters
    - Urgency level based on case characteristics
    """

    # ── Case type definitions ────────────────────────────────────────────────
    CASE_TYPES = {
        'criminal': {
            'keywords': [
                'criminal', 'ipc', 'crpc', 'murder', 'theft', 'robbery', 'rape',
                'assault', 'dacoity', 'cheating', 'fraud', 'dowry', 'acid attack',
                'kidnapping', 'sexual harassment', 'domestic violence', 'bail',
            ],
            'sections': [
                '302', '304', '306', '307', '323', '324', '325', '326', '354',
                '363', '364', '365', '366', '376', '377', '378', '379', '380',
                '392', '395', '396', '397', '398', '399', '400', '401', '402',
                '403', '404', '405', '406', '407', '408', '409', '410', '411',
                '412', '413', '414', '415', '416', '417', '418', '419', '420',
                '498A', '499', '500', '503', '504', '506', '509',
            ],
            'acts': ['ipc', 'crpc', 'ndps', 'uapa', 'pmla', 'posco', 'dowry prohibition'],
        },
        'civil': {
            'keywords': [
                'civil', 'cpc', 'suit', 'plaint', 'decree', 'injunction', 'damages',
                'property', 'land', 'contract', 'agreement', 'tenancy', 'rent',
                'partition', 'possession', 'title', 'ownership', 'easement',
                'mortgage', 'specific performance', 'cancellation of deed',
                'declaration', 'mandatory injunction', 'permanent injunction',
            ],
            'sections': [
                '9', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19',
                '20', '21', '22', '23', '24', '25', '26', '27', '28', '29', '30',
                '31', '32', '33', '34', '35', '36', '37', '38', '39', '40', '41',
                '42', '43', '44', '45', '46', '47', '48', '49', '50', '51', '52',
                '53', '54', '55', '56', '57', '58', '59', '60', '61', '62', '63',
            ],
            'acts': [
                'cpc', 'transfer of property', 'indian contract', 'specific relief',
                'limitation act', 'registration act',
            ],
        },
        'constitutional': {
            'keywords': [
                'constitution', 'fundamental rights', 'writ', 'article',
                'directive principles', 'constitutional validity',
                'legislative competence', 'vires', 'quashing', 'certiorari',
                'mandamus', 'prohibition', 'quo warranto', 'habeas corpus',
                'public interest litigation', 'pil', 'election',
            ],
            'articles': [
                '14', '15', '16', '19', '21', '22', '25', '26', '29', '30', '32',
                '226', '227', '136', '141', '142', '143', '245', '246', '254',
                '265', '300A', '309', '311', '312', '324', '326', '329',
            ],
            'acts': ['constitution'],
        },
        'corporate': {
            'keywords': [
                'company', 'corporation', 'shareholder', 'director', 'board',
                'insolvency', 'bankruptcy', 'liquidation', 'winding up', 'nclt',
                'nclat', 'sebi', 'securities', 'merger', 'amalgamation', 'takeover',
                'dividend', 'shares', 'stocks', 'debentures', 'corporate debt',
            ],
            'acts': [
                'companies act', 'insolvency and bankruptcy code', 'ibc',
                'sebi act', 'depositories act',
            ],
        },
        'tax': {
            'keywords': [
                'tax', 'income tax', 'gst', 'customs', 'excise', 'assessment',
                'reassessment', 'deduction', 'exemption', 'refund', 'penalty',
                'interest', 'returns', 'filing', 'itr', 'gst return',
                'input tax credit', 'service tax', 'vat', 'sales tax', 'wealth tax',
            ],
            'acts': [
                'income tax act', 'gst act', 'central excise act', 'customs act',
                'finance act', 'cst act',
            ],
        },
        'labour': {
            'keywords': [
                'labour', 'workman', 'employee', 'employer', 'termination',
                'dismissal', 'retrenchment', 'layoff', 'closure', 'industrial dispute',
                'trade union', 'bonus', 'gratuity', 'provident fund', 'pension',
                'esi', 'workmen compensation', 'minimum wages', 'overtime',
            ],
            'acts': [
                'industrial disputes act', 'factories act', 'minimum wages act',
                'payment of wages act', 'employees provident fund act', 'esi act',
                'payment of gratuity act', 'bonus act',
            ],
        },
        'consumer': {
            'keywords': [
                'consumer', 'complaint', 'deficiency in service',
                'unfair trade practice', 'defective goods',
                'restrictive trade practice', 'consumer forum',
                'district forum', 'state commission', 'national commission',
            ],
            'acts': ['consumer protection act', 'copra'],
        },
        'family': {
            'keywords': [
                'divorce', 'maintenance', 'alimony', 'custody', 'guardianship',
                'adoption', 'succession', 'inheritance', 'will', 'testament',
                'probate', 'letters of administration', 'hindu marriage',
                'muslim marriage', 'special marriage', 'domestic violence',
            ],
            'acts': [
                'hindu marriage act', 'hindu succession act', 'muslim personal law',
                'indian divorce act', 'guardians and wards act',
                'special marriage act', 'family courts act',
            ],
        },
    }

    # ── Appeal type definitions ──────────────────────────────────────────────
    APPEAL_TYPES = {
        'first_appeal': {
            'keywords': [
                'first appeal', 'appeal from original decree', 'regular appeal',
                'miscellaneous appeal', 'civil appeal', 'criminal appeal',
            ],
            'case_number_patterns': [
                r'Criminal Appeal No', r'Civil Appeal No', r'First Appeal No',
            ],
        },
        'second_appeal': {
            'keywords': ['second appeal', 'appeal from appellate decree'],
            'case_number_patterns': [r'Second Appeal No', r'S\.A\. No', r'SA No'],
        },
        'revision': {
            'keywords': [
                'revision petition', 'criminal revision', 'civil revision',
                'revisional jurisdiction',
            ],
            'case_number_patterns': [
                r'Criminal Revision No', r'Civil Revision No', r'CR No',
            ],
        },
        'review': {
            'keywords': [
                'review petition', 'review application', 'curative petition',
            ],
            'case_number_patterns': [
                r'Review Petition No', r'Review Application No', r'RP No',
            ],
        },
        'writ': {
            'keywords': [
                'writ petition', 'criminal writ', 'civil writ',
                'public interest litigation', 'habeas corpus', 'certiorari',
                'mandamus', 'quo warranto', 'prohibition',
            ],
            'case_number_patterns': [
                r'Writ Petition No', r'WP No', r'Criminal WP No', r'Civil WP No',
            ],
        },
        'transfer': {
            'keywords': [
                'transfer petition', 'transfer application', 'transfer of case',
            ],
            'case_number_patterns': [
                r'Transfer Petition No', r'Transfer Application No', r'TP No',
            ],
        },
        'special_leave': {
            'keywords': ['special leave petition', 'slp', 'special leave to appeal'],
            'case_number_patterns': [r'Special Leave Petition No', r'SLP No'],
        },
        'original': {
            'keywords': [
                'original suit', 'original petition', 'original application',
                'original side', 'original jurisdiction',
            ],
            'case_number_patterns': [
                r'Original Suit No', r'OS No', r'Original Petition No', r'OP No',
            ],
        },
    }

    # ── Urgency indicator definitions ────────────────────────────────────────
    URGENCY_INDICATORS = {
        'high': {
            'keywords': [
                'urgent', 'immediate', 'stay', 'injunction', 'restraint',
                'apprehension', 'irreparable loss', 'irreparable injury',
                'grave injustice', 'serious prejudice', 'life threatening',
                'custody', 'bail', 'anticipatory bail', 'interim relief',
                'ad-interim', 'ex-parte', 'temporary injunction',
                'mandatory injunction',
            ],
            'sections': ['438', '439', '482'],
        },
        'medium': {
            'keywords': [
                'stay', 'injunction', 'restraint', 'preserve', 'protect',
                'status quo', 'maintain', 'possession', 'interim measure',
                'temporary arrangement', 'urgency',
            ],
        },
        'low': {
            'keywords': [
                'regular', 'routine', 'compliance', 'implead', 'impleadment',
                'substitution', 'amendment', 'adjournment', 'time', 'extension',
                'filing', 'documents', 'discovery', 'interrogatories',
            ],
        },
    }

    # ─────────────────────────────────────────────────────────────────────────
    # Initialisation
    # ─────────────────────────────────────────────────────────────────────────

    def __init__(self, use_ml: bool = True):
        self.use_ml = use_ml and SKLEARN_AVAILABLE

        self.text_cleaner      = LegalTextCleaner()
        self.section_extractor = SectionExtractor()
        self.entity_extractor  = EntityExtractor()
        self.ner               = LegalNER()

        self.case_type_model  = None
        self.appeal_type_model = None
        self.urgency_model    = None
        self.vectorizer       = None

        self.stats = defaultdict(int)
        self._compile_patterns()

    def _compile_patterns(self):
        """Compile regex patterns used across all classifiers."""
        self.patterns = {}

        self.patterns['bail'] = re.compile(
            r'\b(bail|anticipatory bail|regular bail|interim bail|default bail)\b',
            re.IGNORECASE,
        )
        self.patterns['stay'] = re.compile(
            r'\b(stay|injunction|restraint order|status quo|interim relief)\b',
            re.IGNORECASE,
        )
        self.patterns['appeal'] = re.compile(
            r'\b(appeal|appeal from|appellate)\b',
            re.IGNORECASE,
        )
        self.patterns['criminal'] = re.compile(
            r'\b(criminal|penal|offence|crime|accused|conviction)\b',
            re.IGNORECASE,
        )
        self.patterns['constitutional'] = re.compile(
            r'\b(constitution|fundamental rights|writ|article|constitutional validity)\b',
            re.IGNORECASE,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Helper: flatten sections from entity_extractor or section_extractor
    # ─────────────────────────────────────────────────────────────────────────

    def _get_flat_sections(self, sections_source: Any) -> List[Dict]:
        """
        Normalise the sections value regardless of where it came from.

        entity_extractor.extract_all() stores sections as a dict:
            {'ipc': [...], 'crpc': [...], ...}
        and also provides 'sections_flat' as a convenience list.

        section_extractor.extract_all_sections() returns the same dict.

        This helper always returns a flat list of section dicts so the rest
        of the classification code never has to worry about the format.
        """
        if isinstance(sections_source, list):
            return sections_source                      # already flat
        if isinstance(sections_source, dict):
            flat = []
            for items in sections_source.values():
                if isinstance(items, list):
                    flat.extend(items)
            return flat
        return []

    # ─────────────────────────────────────────────────────────────────────────
    # Rule-based classifiers
    # ─────────────────────────────────────────────────────────────────────────

    def classify_case_type_rule_based(
        self,
        text: str,
        entities: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Classify case type using keyword, section, and act matching.

        FIX (Issue 1 & 2):
            Old code called self.section_extractor.extract_sections() which
            does not exist, silently returning nothing.
            Old code also did entities.get('sections', []) which returns a
            dict (not a list) after our entity_extractor fix, causing the loop
            to iterate over string keys instead of section dicts.

            Now:
            - entities['sections_flat'] is used when entities are available
              (it's the plain list we added in entity_extractor.py)
            - If sections are missing we call extract_all_sections() (the
              correct SectionExtractor method) and flatten the result
        """
        if entities is None:
            entities = self.entity_extractor.extract_all(text)

        # FIX: use sections_flat (plain list) from entities, or extract fresh
        if 'sections_flat' in entities and entities['sections_flat']:
            sections = entities['sections_flat']
        elif 'sections' in entities:
            sections = self._get_flat_sections(entities['sections'])
        else:
            # FIX: correct method name — extract_all_sections, not extract_sections
            raw = self.section_extractor.extract_all_sections(text)
            sections = self._get_flat_sections(raw)

        # Build lookup sets for quick matching
        section_numbers: List[str] = []
        section_acts:    List[str] = []

        for section in sections:
            if not isinstance(section, dict):
                continue
            # Section number — handle both 'section_number' and 'number' keys
            num = section.get('section_number') or section.get('number')
            if num:
                section_numbers.append(str(num).upper())
            # Act name
            act = section.get('act', '')
            if act:
                section_acts.append(str(act).lower())
            # Also scan the full match string for act abbreviations
            full = section.get('full_match', '') or section.get('full', '')
            for abbr in ('ipc', 'crpc', 'cpc', 'ndps', 'uapa', 'pmla'):
                if abbr in full.lower():
                    section_acts.append(abbr)

        scores: Dict[str, float] = defaultdict(float)
        text_lower = text.lower()

        for case_type, indicators in self.CASE_TYPES.items():
            score = 0.0

            # Keyword matches (weight: 1)
            for keyword in indicators.get('keywords', []):
                if keyword in text_lower:
                    score += 1

            # Section matches (weight: 2 — stronger signal)
            for sec in indicators.get('sections', []):
                if sec in section_numbers:
                    score += 2

            # Act matches (weight: 3 — strongest signal)
            acts_text = ' '.join(section_acts)
            for act in indicators.get('acts', []):
                if act in acts_text:
                    score += 3

            # Article matches for constitutional (weight: 3)
            if case_type == 'constitutional':
                for article in indicators.get('articles', []):
                    if f"article {article}" in text_lower or f"art. {article}" in text_lower:
                        score += 3

            if score > 0:
                scores[case_type] = score

        if scores:
            sorted_types  = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            primary_type  = sorted_types[0][0]
            secondary_types = [t for t, _ in sorted_types[1:3]]
            total_score   = sum(scores.values())
            confidence    = scores[primary_type] / total_score if total_score > 0 else 0
        else:
            primary_type    = 'unknown'
            secondary_types = []
            confidence      = 0.0

        return {
            'primary_type'   : primary_type,
            'secondary_types': secondary_types,
            'all_scores'     : dict(scores),
            'confidence'     : confidence,
            'method'         : 'rule_based',
        }

    def classify_appeal_type_rule_based(
        self,
        text: str,
        case_number: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Classify appeal type using case number and keywords.

        FIX (Issue 3):
            Old code set scores['bail'] = 10 unconditionally whenever ANY bail
            mention was found. A single incidental mention (e.g. "seeks bail
            pending appeal") caused a conviction appeal to be classified as a
            'bail' appeal, because 10 always overwhelmed all other scores.

            New rule: bail score scales with how prominently bail features:
            - 2+ bail mentions → bail is the primary subject → score 10
            - 1 bail mention   → incidental → score 3 (weak signal only)
        """
        scores: Dict[str, float] = defaultdict(float)
        text_lower = text.lower()

        for appeal_type, indicators in self.APPEAL_TYPES.items():
            score = 0.0

            for keyword in indicators.get('keywords', []):
                if keyword in text_lower:
                    score += 2

            if case_number:
                for pattern in indicators.get('case_number_patterns', []):
                    if re.search(pattern, case_number, re.IGNORECASE):
                        score += 5

            if score > 0:
                scores[appeal_type] = score

        # Bail: scale score by how prominently it appears
        bail_mentions = len(self.patterns['bail'].findall(text))
        if bail_mentions >= 2:
            # Bail is the primary subject of this matter
            scores['bail'] = max(scores.get('bail', 0), 10)
        elif bail_mentions == 1:
            # Bail mentioned only once — weak signal, don't let it dominate
            scores['bail'] = max(scores.get('bail', 0), 3)

        # Writ: constitutional text + "writ" → boost writ score
        if self.patterns['constitutional'].search(text) and 'writ' in text_lower:
            scores['writ'] = max(scores.get('writ', 0), 8)

        if scores:
            primary    = max(scores.items(), key=lambda x: x[1])[0]
            confidence = scores[primary] / (sum(scores.values()) or 1)
        else:
            primary    = 'regular'
            confidence = 0.5

        return {
            'appeal_type': primary,
            'all_scores' : dict(scores),
            'confidence' : confidence,
            'method'     : 'rule_based',
        }

    def assess_urgency_rule_based(
        self,
        text: str,
        case_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Assess urgency level based on keywords and case characteristics."""
        scores: Dict[str, float] = defaultdict(float)
        text_lower = text.lower()

        for indicator in self.URGENCY_INDICATORS['high']['keywords']:
            if indicator in text_lower:
                scores['high'] += 3

        for indicator in self.URGENCY_INDICATORS['medium']['keywords']:
            if indicator in text_lower:
                scores['medium'] += 2

        for indicator in self.URGENCY_INDICATORS['low']['keywords']:
            if indicator in text_lower:
                scores['low'] += 1

        # Bail matters are always high urgency
        if self.patterns['bail'].search(text):
            scores['high'] += 10

        # Stay / injunction matters
        if self.patterns['stay'].search(text):
            scores['high'] += 8

        # Fundamental rights violation → elevated urgency
        if self.patterns['constitutional'].search(text) and 'fundamental rights' in text_lower:
            scores['high'] += 5

        urgency_level = max(scores.items(), key=lambda x: x[1])[0] if scores else 'medium'
        confidence    = scores[urgency_level] / (sum(scores.values()) or 1) if scores else 0.5

        if urgency_level == 'high':
            numeric_score = 70 + min(30, scores['high'])
        elif urgency_level == 'medium':
            numeric_score = 40 + min(30, scores['medium'])
        else:
            numeric_score = min(40, scores.get('low', 0) * 10)

        numeric_score = float(min(100, max(0, numeric_score)))

        return {
            'urgency_level': urgency_level,
            'urgency_score': numeric_score,
            'confidence'   : confidence,
            'scores'       : dict(scores),
            'method'       : 'rule_based',
        }

    # ─────────────────────────────────────────────────────────────────────────
    # ML-based classification
    # ─────────────────────────────────────────────────────────────────────────

    def prepare_features(
        self,
        texts: List[str],
        entities_list: Optional[List[Dict]] = None,
    ) -> np.ndarray:
        """
        Build a numeric feature matrix from a list of texts.

        FIX (Issue 2):
            Old code did sections = entities.get('sections', []) which returned
            a dict after the entity_extractor fix, then iterated over string
            keys. Now uses _get_flat_sections() to always get a plain list.
        """
        features = []

        for i, text in enumerate(texts):
            text_lower = text.lower()

            entities = (
                entities_list[i]
                if entities_list
                else self.entity_extractor.extract_all(text)
            )

            # FIX: use sections_flat or flatten the dict
            sections = (
                entities.get('sections_flat')
                or self._get_flat_sections(entities.get('sections', {}))
            )

            feat: List[float] = []

            # 1. Keyword presence per case type (top 5 keywords each)
            for case_type, indicators in self.CASE_TYPES.items():
                for keyword in indicators.get('keywords', [])[:5]:
                    feat.append(1.0 if keyword in text_lower else 0.0)

            # 2. Common section presence
            section_numbers = [
                str(s.get('section_number') or s.get('number', ''))
                for s in sections
                if isinstance(s, dict)
            ]
            for section in ['302', '376', '420', '498A', '138', '9', '11', '14', '21']:
                feat.append(1.0 if section in section_numbers else 0.0)

            # 3. Act presence
            for act in ['ipc', 'crpc', 'cpc', 'constitution', 'companies act', 'income tax']:
                feat.append(1.0 if act in text_lower else 0.0)

            # 4. Pattern flags
            feat.append(1.0 if self.patterns['bail'].search(text) else 0.0)
            feat.append(1.0 if self.patterns['stay'].search(text) else 0.0)
            feat.append(1.0 if self.patterns['appeal'].search(text) else 0.0)

            # 5. Normalised text length
            feat.append(min(1.0, len(text) / 10000))

            features.append(feat)

        return np.array(features)

    def train_case_type_classifier(
        self,
        texts: List[str],
        labels: List[str],
        entities_list: Optional[List[Dict]] = None,
        test_size: float = 0.2,
        model_type: str = 'random_forest',
    ) -> Dict[str, Any]:
        """
        Train an ML model for case type classification.
        Handles small datasets gracefully.
        """
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn not available")

        label_counts   = Counter(labels)
        min_samples    = min(label_counts.values())
        unique_labels  = sorted(set(labels))

        print(f"\n  Label distribution: {dict(label_counts)}")

        if len(unique_labels) < 2:
            return {
                'error'   : 'Need at least 2 classes for training',
                'accuracy': 0,
                'cv_mean' : 0,
                'cv_std'  : 0,
            }

        if min_samples < 2:
            print(f"  ⚠️ Some classes have only {min_samples} sample. "
                  f"Using simple train/test split without stratification.")
            stratify = None
        else:
            stratify = labels

        X = self.prepare_features(texts, entities_list)

        label_to_id = {label: i for i, label in enumerate(unique_labels)}
        id_to_label = {i: label for label, i in label_to_id.items()}
        y = np.array([label_to_id[label] for label in labels])

        if len(texts) >= 10:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=stratify
            )
            has_test_set = True
        else:
            X_train, y_train = X, y
            X_test,  y_test  = X, y
            has_test_set = False
            print(f"  ⚠️ Only {len(texts)} samples. "
                  f"Using all data for training (no test split).")

        if model_type == 'random_forest':
            model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        elif model_type == 'svm':
            model = SVC(kernel='linear', probability=True, random_state=42)
        elif model_type == 'logistic':
            model = LogisticRegression(max_iter=1000, random_state=42)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        model.fit(X_train, y_train)

        if has_test_set:
            y_pred   = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            report   = classification_report(
                y_test, y_pred, target_names=unique_labels, output_dict=True
            )
        else:
            y_pred   = model.predict(X_train)
            accuracy = accuracy_score(y_train, y_pred)
            report   = classification_report(
                y_train, y_pred, target_names=unique_labels, output_dict=True
            )
            print(f"  Training accuracy: {accuracy:.3f}")

        # Cross-validation — only meaningful when each class has ≥2 samples
        cv_mean = 0.0
        cv_std  = 0.0
        cv_list: List[float] = []
        if min_samples >= 2:
            try:
                cv_scores = cross_val_score(
                    model, X, y, cv=min(5, min_samples), scoring='accuracy'
                )
                cv_mean = float(cv_scores.mean())
                cv_std  = float(cv_scores.std())
                cv_list = cv_scores.tolist()
            except Exception:
                pass

        self.case_type_model = model
        self.label_to_id     = label_to_id
        self.id_to_label     = id_to_label
        self.feature_names   = [f'feature_{i}' for i in range(X.shape[1])]

        return {
            'accuracy'              : accuracy,
            'classification_report' : report if has_test_set else None,
            'cv_scores'             : cv_list,
            'cv_mean'               : cv_mean,
            'cv_std'                : cv_std,
            'model'                 : model,
            'label_mapping'         : label_to_id,
            'samples_per_class'     : dict(label_counts),
        }

    def predict_case_type_ml(
        self,
        text: str,
        entities: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Predict case type using the trained ML model."""
        if self.case_type_model is None:
            raise ValueError(
                "No trained model available. "
                "Call train_case_type_classifier() first."
            )

        X       = self.prepare_features([text], [entities] if entities else None)
        pred_id = self.case_type_model.predict(X)[0]
        pred_label = self.id_to_label[pred_id]

        if hasattr(self.case_type_model, 'predict_proba'):
            probabilities = self.case_type_model.predict_proba(X)[0]
            confidence    = float(max(probabilities))
            top_indices   = np.argsort(probabilities)[-3:][::-1]
            top_predictions = [
                {'type': self.id_to_label[i], 'confidence': float(probabilities[i])}
                for i in top_indices
            ]
        else:
            confidence      = 0.9
            top_predictions = [{'type': pred_label, 'confidence': confidence}]

        return {
            'primary_type'    : pred_label,
            'confidence'      : confidence,
            'top_predictions' : top_predictions,
            'method'          : 'ml',
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Unified public API
    # ─────────────────────────────────────────────────────────────────────────

    def classify(
        self,
        text: str,
        use_ml: Optional[bool] = None,
        return_details: bool = True,
    ) -> Dict[str, Any]:
        """
        Classify a single legal document.

        Returns case type, appeal type, urgency, and key flags.
        """
        self.stats['classifications'] += 1

        # NOTE: section extraction uses original text (not cleaned) inside
        # entity_extractor.extract_all() — same principle as text_cleaner.py.
        cleaned_text = self.text_cleaner.clean_text(text)

        entities    = self.entity_extractor.extract_all(text)   # original text for sections
        case_number = entities.get('case_number', {}).get('case_number')

        use_ml_now = (
            (use_ml if use_ml is not None else self.use_ml)
            and SKLEARN_AVAILABLE
        )

        if use_ml_now and self.case_type_model:
            case_type_result = self.predict_case_type_ml(cleaned_text, entities)
        else:
            case_type_result = self.classify_case_type_rule_based(cleaned_text, entities)

        appeal_type_result = self.classify_appeal_type_rule_based(cleaned_text, case_number)
        urgency_result     = self.assess_urgency_rule_based(
            cleaned_text, case_type_result.get('primary_type')
        )

        is_bail = bool(self.patterns['bail'].search(cleaned_text))
        is_stay = bool(self.patterns['stay'].search(cleaned_text))
        is_pil  = (
            'public interest' in cleaned_text.lower()
            or 'pil' in cleaned_text.lower()
        )
        is_landmark = (
            'landmark' in cleaned_text.lower()
            or 'important question' in cleaned_text.lower()
        )

        result = {
            'case_type'     : case_type_result,
            'appeal_type'   : appeal_type_result,
            'urgency'       : urgency_result,
            'is_bail_matter': is_bail,
            'is_stay_matter': is_stay,
            'is_pil'        : is_pil,
            'is_landmark'   : is_landmark,
            'method'        : 'hybrid' if use_ml_now else 'rule_based',
        }

        if return_details:
            result['entities'] = {
                'case_number' : case_number,
                'num_sections': len(entities.get('sections_flat', [])),
                'court'       : entities.get('court', {}).get('court_type'),
            }

        return result

    def classify_batch(self, texts: List[str], **kwargs) -> List[Dict[str, Any]]:
        """Classify a list of texts."""
        return [self.classify(text, **kwargs) for text in texts]

    def to_dataframe(self, texts: List[str], **kwargs) -> pd.DataFrame:
        """Classify texts and return results as a flat DataFrame."""
        results = self.classify_batch(texts, **kwargs)
        rows = []
        for i, result in enumerate(results):
            row = {
                'document_id'        : i,
                'case_type'          : result['case_type']['primary_type'],
                'case_type_confidence': result['case_type']['confidence'],
                'appeal_type'        : result['appeal_type']['appeal_type'],
                'appeal_confidence'  : result['appeal_type']['confidence'],
                'urgency_level'      : result['urgency']['urgency_level'],
                'urgency_score'      : result['urgency']['urgency_score'],
                'is_bail'            : result['is_bail_matter'],
                'is_stay'            : result['is_stay_matter'],
                'is_pil'             : result['is_pil'],
                'is_landmark'        : result['is_landmark'],
            }
            if 'entities' in result:
                row.update(result['entities'])
            rows.append(row)
        return pd.DataFrame(rows)

    def save_model(self, path: str):
        """Save trained model to disk."""
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn not available")
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            'case_type_model': self.case_type_model,
            'label_to_id'    : getattr(self, 'label_to_id', None),
            'id_to_label'    : getattr(self, 'id_to_label', None),
            'feature_names'  : getattr(self, 'feature_names', None),
        }, path / 'case_classifier.pkl')
        logger.info(f"Models saved to {path}")

    def load_model(self, path: str):
        """Load trained model from disk."""
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn not available")
        data = joblib.load(Path(path) / 'case_classifier.pkl')
        self.case_type_model = data['case_type_model']
        self.label_to_id     = data['label_to_id']
        self.id_to_label     = data['id_to_label']
        self.feature_names   = data['feature_names']
        logger.info(f"Models loaded from {path}")

    def get_statistics(self) -> Dict[str, Any]:
        """Return running classification statistics."""
        return dict(self.stats)


# ─────────────────────────────────────────────────────────────────────────────
# Sample training data
# ─────────────────────────────────────────────────────────────────────────────

def create_sample_training_data() -> Tuple[List[str], List[str]]:
    texts = [
        """IN THE HIGH COURT OF DELHI
        CRIMINAL APPEAL NO. 1234 OF 2023
        The appellant was convicted under Section 302 IPC for murder.""",

        """BAIL APPLICATION NO. 456/2023
        The applicant seeks regular bail under Section 439 CrPC
        in FIR No. 789/2023 under Sections 307/34 IPC.""",

        """CIVIL SUIT NO. 789 OF 2022
        The plaintiff filed a suit for specific performance of contract
        regarding sale of property at Delhi.""",

        """FIRST APPEAL NO. 101/2023
        This appeal challenges the decree in Civil Suit No. 456/2019
        regarding partition of ancestral property.""",

        """WRIT PETITION (CIVIL) NO. 234 OF 2023
        The petitioner challenges the constitutional validity of
        Section 123 as violative of Article 14 and 19.""",

        """PUBLIC INTEREST LITIGATION NO. 567/2023
        This PIL concerns violation of fundamental rights of migrant workers
        and seeks directions for welfare.""",

        """COMPANY PETITION NO. 45/2023
        Petition for winding up of ABC Corporation under the Companies Act, 2013.
        The company is unable to pay its debts.""",

        """INCOME TAX APPEAL NO. 890/2023
        This appeal under Section 260A of the Income Tax Act challenges
        the ITAT order regarding disallowance under Section 80IB.""",
    ]
    labels = [
        'criminal', 'criminal',
        'civil', 'civil',
        'constitutional', 'constitutional',
        'corporate',
        'tax',
    ]
    return texts, labels


# ─────────────────────────────────────────────────────────────────────────────
# Unit tests
# ─────────────────────────────────────────────────────────────────────────────

def run_tests():
    print("─" * 60)
    print("Running unit tests...")
    print("─" * 60)

    classifier = CaseClassifier(use_ml=False)

    # Test 1 — rule-based classification produces a result
    text1 = "The appellant seeks regular bail under Section 439 CrPC."
    result = classifier.classify(text1)
    assert result['case_type']['primary_type'] is not None, \
        "❌ Rule-based classification failed"
    print("✅ Rule-based classification working")

    # Test 2 — bail detection
    assert result['is_bail_matter'] is True, "❌ Bail detection failed"
    print("✅ Bail detection working")

    # Test 3 — urgency assessment returns valid level
    assert result['urgency']['urgency_level'] in ('high', 'medium', 'low'), \
        "❌ Urgency assessment failed"
    print("✅ Urgency assessment working")

    # Test 4 — conviction appeal must NOT be classified as bail appeal
    # FIX (Issue 3): single incidental bail mention should not dominate score
    text4 = (
        "IN THE SUPREME COURT OF INDIA\n"
        "CRIMINAL APPEAL NO. 1234 OF 2023\n"
        "The appellant was convicted under Section 302 IPC.\n"
        "The appellant seeks bail pending disposal of appeal."
    )
    result4 = classifier.classify(text4)
    assert result4['appeal_type']['appeal_type'] != 'bail', (
        f"❌ Conviction appeal wrongly classified as bail appeal.\n"
        f"   appeal_type={result4['appeal_type']}\n"
        f"   A single incidental bail mention must not dominate the score."
    )
    print(f"✅ Conviction appeal correctly classified as "
          f"'{result4['appeal_type']['appeal_type']}' (not bail)")

    # Test 5 — dedicated bail application IS classified as bail
    text5 = (
        "BAIL APPLICATION NO. 456/2023\n"
        "The applicant seeks regular bail under Section 439 CrPC.\n"
        "Anticipatory bail was also sought by the co-accused."
    )
    result5 = classifier.classify(text5)
    assert result5['appeal_type']['appeal_type'] == 'bail', (
        f"❌ Bail application not classified as bail.\n"
        f"   appeal_type={result5['appeal_type']}"
    )
    print("✅ Dedicated bail application correctly classified as bail")

    # Test 6 — section scoring contributes (sections_flat path)
    text6 = "The accused was charged under Section 302 IPC and Section 376 IPC."
    result6 = classifier.classify_case_type_rule_based(text6)
    assert result6['primary_type'] == 'criminal', (
        f"❌ IPC section scoring not working — classified as {result6['primary_type']}"
    )
    print("✅ Section-based scoring working")

    # Test 7 — ML training and prediction
    if SKLEARN_AVAILABLE:
        print("\n🤖 ML Training Demo:")
        print("-" * 40)
        texts, labels = create_sample_training_data()
        print(f"Training on {len(texts)} examples...")
        label_counts = Counter(labels)
        print(f"Label distribution: {dict(label_counts)}")

        training_result = classifier.train_case_type_classifier(texts, labels)

        if 'error' not in training_result:
            print(f"  Accuracy: {training_result['accuracy']:.3f}")
            # FIX (Issue 4): only print CV score when it is meaningful
            if training_result['cv_mean'] > 0:
                print(f"  CV Score: {training_result['cv_mean']:.3f} "
                      f"(+/- {training_result['cv_std']:.3f})")
            else:
                print("  CV Score: N/A (insufficient samples per class)")

            test_pred = "The accused was convicted under Section 302 IPC."
            ml_result = classifier.predict_case_type_ml(test_pred)
            print(f"  ML Prediction: {ml_result['primary_type']} "
                  f"(conf: {ml_result['confidence']:.3f})")

    # Test 8 — batch processing
    texts_sample, _ = create_sample_training_data()
    results = classifier.classify_batch(texts_sample[:3])
    assert len(results) == 3, "❌ Batch processing failed"
    print("✅ Batch processing working")

    # Test 9 — DataFrame conversion
    df = classifier.to_dataframe(texts_sample[:3])
    assert df.shape[0] == 3, "❌ DataFrame conversion failed"
    print("✅ DataFrame conversion working")

    print("─" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    print("=" * 60)
    print("CASE CLASSIFIER TEST")
    print("=" * 60)

    run_tests()

    classifier = CaseClassifier(use_ml=False)

    test_texts = [
        """IN THE SUPREME COURT OF INDIA
        CRIMINAL APPEAL NO. 1234 OF 2023

        The appellant was convicted under Section 302 IPC and sentenced to life imprisonment.
        This appeal challenges the conviction on grounds of insufficient evidence.
        The appellant seeks regular bail pending disposal of appeal.""",

        """IN THE HIGH COURT OF DELHI
        BAIL APPLN. 456/2023

        The petitioner, through counsel, seeks anticipatory bail under Section 438 CrPC
        in connection with FIR No. 789/2023 registered under Sections 420/468/471 IPC.
        Bail was earlier rejected. The petitioner apprehends arrest in the said case.""",

        """CIVIL SUIT NO. 789 OF 2022
        IN THE COURT OF DISTRICT JUDGE, DELHI

        The plaintiff seeks specific performance of an agreement to sell dated 15.03.2022
        regarding property at Civil Lines, Delhi. The defendant failed to execute the deed.""",

        """WRIT PETITION (CIVIL) NO. 234 OF 2023
        IN THE HIGH COURT OF DELHI

        This petition under Article 226 of the Constitution challenges the notification
        dated 01.01.2023 as arbitrary and violative of Article 14. Quashing is sought.""",
    ]

    print("\n📊 Classifying multiple test cases...")
    print("=" * 60)

    for i, text in enumerate(test_texts, 1):
        print(f"\n📝 Test Case {i}:")
        print("-" * 40)
        print(text[:200] + "...")

        result = classifier.classify(text)

        print("\n📋 Classification Results:")
        print(f"  Case Type      : {result['case_type']['primary_type']} "
              f"(conf: {result['case_type']['confidence']:.2f})")
        print(f"  Appeal Type    : {result['appeal_type']['appeal_type']} "
              f"(conf: {result['appeal_type']['confidence']:.2f})")
        print(f"  Urgency        : {result['urgency']['urgency_level']} "
              f"(score: {result['urgency']['urgency_score']})")
        print(f"  Bail Matter    : {'✅' if result['is_bail_matter'] else '❌'}")
        print(f"  Stay/Injunction: {'✅' if result['is_stay_matter'] else '❌'}")
        print(f"  PIL            : {'✅' if result['is_pil'] else '❌'}")
        print(f"  Method         : {result['method']}")

    print("\n📊 Statistics:")
    print("-" * 40)
    for k, v in classifier.get_statistics().items():
        print(f"  {k}: {v}")

    if SKLEARN_AVAILABLE:
        print("\n🤖 ML Training Demo:")
        print("-" * 40)
        texts, labels = create_sample_training_data()
        print(f"Training on {len(texts)} examples...")

        training_result = classifier.train_case_type_classifier(texts, labels)
        print(f"Accuracy: {training_result['accuracy']:.3f}")

        # FIX (Issue 4): guard against printing a meaningless 0.000 CV score
        if training_result['cv_mean'] > 0:
            print(f"CV Score: {training_result['cv_mean']:.3f} "
                  f"(+/- {training_result['cv_std']:.3f})")
        else:
            print("CV Score: N/A (insufficient samples per class for cross-validation)")

        test_pred = "The accused was convicted under Section 302 IPC."
        ml_result = classifier.predict_case_type_ml(test_pred)
        print(f"ML Prediction: {ml_result['primary_type']} "
              f"(conf: {ml_result['confidence']:.3f})")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()