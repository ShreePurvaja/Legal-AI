"""
Key Points Extractor Module
Extracts key points and important sentences from legal documents
Uses extractive summarization and sentence scoring techniques
"""

import sys
import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='torch.distributed')

from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple
import logging
import re
from legal_summarizer import TORCH_AVAILABLE
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from module_c_summarization.legal_summarizer import LegalSummarizer

logger = logging.getLogger(__name__)


class KeyPointsExtractor:
    """
    Extract key points and important sentences from legal documents
    Combines extractive and abstractive techniques
    """

    def __init__(self, summarizer: Optional[LegalSummarizer] = None):
        self.summarizer = summarizer

        self.importance_keywords = {
            'high': [
                'held that', 'observed that', 'decided that', 'ruled that',
                'judgment', 'decree', 'order', 'conviction', 'acquittal',
                'sentence', 'punishment', 'life imprisonment', 'death penalty'
            ],
            'medium': [
                'submitted that', 'contended that', 'argued that', 'pleaded that',
                'appeal', 'petition', 'writ', 'bail', 'stay', 'injunction'
            ],
            'low': [
                'facts', 'evidence', 'witness', 'document', 'exhibit',
                'filed', 'registered', 'dated', 'referred'
            ]
        }

        self.stats = defaultdict(int)

    def extract_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences — handles legal abbreviations like I.P.C., S.C.C., etc.
        Avoids splitting on 'Section 302 I.P.C. The court...' correctly.
        """
        text = text.replace('\n', ' ')

        # Protect common legal abbreviations from being treated as sentence ends
        abbreviations = [
            r'I\.P\.C', r'C\.P\.C', r'I\.E\.A', r'S\.C\.C', r'A\.I\.R',
            r'Cr\.L\.J', r'S\.C', r'H\.C', r'No', r'Sec', r'Art', r'Vol',
            r'vs', r'v', r'etc', r'viz', r'i\.e', r'e\.g'
        ]
        # Temporarily replace abbreviation dots with a placeholder
        protected = text
        for abbr in abbreviations:
            protected = re.sub(abbr + r'\.', lambda m: m.group().replace('.', '<<DOT>>'), protected)

        # Split on sentence boundaries: period/!/? followed by whitespace and a capital letter
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', protected)

        # Restore dots
        sentences = [s.replace('<<DOT>>', '.').strip() for s in sentences]

        # Filter out very short fragments
        sentences = [s for s in sentences if len(s.strip()) > 30]

        return sentences

    def score_sentence(self, sentence: str) -> Dict[str, Any]:
        """Score a sentence based on legal importance keywords."""
        sentence_lower = sentence.lower()

        high_score = 0
        medium_score = 0
        low_score = 0
        matched_keywords = []

        for keyword in self.importance_keywords['high']:
            if keyword in sentence_lower:
                high_score += 3
                matched_keywords.append(keyword)

        for keyword in self.importance_keywords['medium']:
            if keyword in sentence_lower:
                medium_score += 2
                matched_keywords.append(keyword)

        for keyword in self.importance_keywords['low']:
            if keyword in sentence_lower:
                low_score += 1
                matched_keywords.append(keyword)

        total_score = high_score + medium_score + low_score

        if any(sec in sentence_lower for sec in ['section', 'article', 'rule', 'order']):
            total_score += 2

        if any(citation in sentence_lower for citation in ['scc', 'air', 'crlj']):
            total_score += 2

        return {
            'sentence': sentence,
            'score': total_score,
            'high_score': high_score,
            'medium_score': medium_score,
            'low_score': low_score,
            'matched_keywords': matched_keywords,
            'length': len(sentence.split())
        }

    def extract_key_points_extractive(self,
                                      text: str,
                                      num_points: int = 5,
                                      use_tfidf: bool = True) -> List[Dict[str, Any]]:
        """Extract key points using extractive sentence scoring."""
        sentences = self.extract_sentences(text)

        if not sentences:
            return []

        scored_sentences = [self.score_sentence(s) for s in sentences]

        if use_tfidf and len(sentences) > 1:
            try:
                vectorizer = TfidfVectorizer(max_features=500, stop_words='english')
                tfidf_matrix = vectorizer.fit_transform(sentences)
                full_text_tfidf = vectorizer.transform([' '.join(sentences)])
                similarities = cosine_similarity(tfidf_matrix, full_text_tfidf).flatten()

                for i, sim in enumerate(similarities):
                    scored_sentences[i]['tfidf_score'] = float(sim)
                    scored_sentences[i]['combined_score'] = (
                        scored_sentences[i]['score'] * 0.6 + sim * 0.4
                    )
            except Exception as e:
                logger.debug(f"TF-IDF scoring failed: {e}")
                for s in scored_sentences:
                    s['combined_score'] = s['score']
        else:
            for s in scored_sentences:
                s['combined_score'] = s['score']

        scored_sentences.sort(key=lambda x: x['combined_score'], reverse=True)
        key_points = scored_sentences[:num_points]
        self.stats['extractive_points'] += len(key_points)
        return key_points

    def extract_key_points_abstractive(self,
                                       text: str,
                                       num_points: int = 3,
                                       max_length: int = 150) -> List[str]:
        """Extract key points using abstractive summarization."""
        if not self.summarizer:
            raise ValueError("Summarizer required for abstractive extraction")

        summary_result = self.summarizer.summarize(
            text,
            max_length=min(max_length * num_points, 500),
            min_length=50
        )

        if not summary_result['success']:
            return []

        key_points = self.extract_sentences(summary_result['summary'])
        key_points = key_points[:num_points]
        self.stats['abstractive_points'] += len(key_points)
        return key_points

    def extract_key_points_hybrid(self,
                                  text: str,
                                  num_points: int = 5,
                                  abstractive_ratio: float = 0.4) -> List[Dict[str, Any]]:
        """Extract key points using hybrid approach (extractive + abstractive)."""
        num_abstractive = int(num_points * abstractive_ratio)
        num_extractive = num_points - num_abstractive

        key_points = []

        if num_extractive > 0:
            extractive_points = self.extract_key_points_extractive(text, num_extractive)
            for ep in extractive_points:
                key_points.append({
                    'text': ep['sentence'],
                    'type': 'extractive',
                    'score': ep['combined_score'],
                    'matched_keywords': ep['matched_keywords']
                })

        if num_abstractive > 0 and self.summarizer:
            abstractive_points = self.extract_key_points_abstractive(
                text, num_abstractive, max_length=150
            )
            for ap in abstractive_points:
                key_points.append({
                    'text': ap,
                    'type': 'abstractive',
                    'score': None,
                    'matched_keywords': []
                })

        self.stats['hybrid_extractions'] += 1
        return key_points

    def extract_legal_holdings(self, text: str) -> List[str]:
        """
        Extract specific legal holdings (what the court decided).
        Returns the full sentence containing the holding, not just the matched fragment.
        """
        sentences = self.extract_sentences(text)
        holdings = []

        holding_patterns = [
            r'court\s+(?:held|observed|decided|ruled)',
            r'(?:^|\.\s)(?:held|observed|decided|ruled)\s+that',
            r'the\s+(?:appeal|petition|suit)\s+is\s+(?:allowed|dismissed|disposed\s+of)',
            r'conviction\s+(?:is\s+)?(?:confirmed|set\s+aside|upheld|quashed)',
            r'sentence\s+is\s+(?:reduced|enhanced|modified)',
            r'bail\s+(?:granted|rejected|allowed)',
            r'order\s+(?:is\s+)?(?:confirmed|set\s+aside|modified)'
        ]

        for sentence in sentences:
            for pattern in holding_patterns:
                if re.search(pattern, sentence, re.IGNORECASE):
                    holdings.append(sentence.strip())
                    break  # one match per sentence is enough

        # Remove duplicates while preserving order
        seen = set()
        unique_holdings = []
        for h in holdings:
            key = h[:80]
            if key not in seen:
                seen.add(key)
                unique_holdings.append(h)

        self.stats['legal_holdings'] += len(unique_holdings)
        return unique_holdings[:5]

    def extract_legal_principles(self, text: str) -> List[Dict[str, str]]:
        """Extract legal principles/rules established in the judgment."""
        principles = []

        principle_patterns = [
            r'(?:principle|rule)\s+(?:of|that)\s+([^.!?]+)',
            r'(?:laid down|established)\s+(?:that|the principle)\s+([^.!?]+)',
            r'it\s+is\s+well\s+settled\s+that\s+([^.!?]+)',
            r'the\s+court\s+(?:held|observed)\s+that\s+([^.!?]+)',
        ]

        sentences = self.extract_sentences(text)

        for sentence in sentences:
            sentence_lower = sentence.lower()

            if any(skip in sentence_lower for skip in ['facts', 'evidence', 'witness']):
                continue

            for pattern in principle_patterns:
                matches = re.findall(pattern, sentence, re.IGNORECASE)
                for match in matches:
                    if isinstance(match, tuple):
                        match = ' '.join(match)
                    if len(match) > 30:
                        principles.append({
                            'principle': match.strip(),
                            'source_sentence': sentence[:100] + '...' if len(sentence) > 100 else sentence
                        })

        seen = set()
        unique_principles = []
        for p in principles:
            key = p['principle'][:100]
            if key not in seen:
                seen.add(key)
                unique_principles.append(p)

        self.stats['legal_principles'] += len(unique_principles)
        return unique_principles[:5]

    def extract_all(self, text: str, num_points: int = 5) -> Dict[str, Any]:
        """Extract all key information from legal text."""
        result = {
            'key_points': [],
            'legal_holdings': [],
            'legal_principles': [],
            'statistics': {}
        }

        if self.summarizer:
            result['key_points'] = self.extract_key_points_hybrid(text, num_points)
        else:
            extractive_points = self.extract_key_points_extractive(text, num_points)
            result['key_points'] = [
                {'text': p['sentence'], 'type': 'extractive', 'score': p['score']}
                for p in extractive_points
            ]

        result['legal_holdings'] = self.extract_legal_holdings(text)
        result['legal_principles'] = self.extract_legal_principles(text)

        result['statistics'] = {
            'num_key_points': len(result['key_points']),
            'num_holdings': len(result['legal_holdings']),
            'num_principles': len(result['legal_principles']),
            'text_length': len(text),
            'num_sentences': len(self.extract_sentences(text))
        }

        self.stats['total_extractions'] += 1
        return result

    def extract_dataframe(self, texts: List[str], num_points: int = 5) -> pd.DataFrame:
        """Extract key points from multiple texts and return DataFrame."""
        results = []

        for i, text in enumerate(texts):
            extraction = self.extract_all(text, num_points)
            results.append({
                'document_id': i,
                'key_points': ' | '.join([p['text'] for p in extraction['key_points'][:3]]),
                'legal_holdings': ' | '.join(extraction['legal_holdings'][:2]),
                'legal_principles': ' | '.join([p['principle'] for p in extraction['legal_principles'][:2]]),
                'num_key_points': extraction['statistics']['num_key_points'],
                'num_holdings': extraction['statistics']['num_holdings'],
                'num_principles': extraction['statistics']['num_principles']
            })

        return pd.DataFrame(results)

    def get_statistics(self) -> Dict[str, Any]:
        return dict(self.stats)


def main():
    """Test the key points extractor"""
    print("=" * 60)
    print("KEY POINTS EXTRACTOR TEST")
    print("=" * 60)

    

    model_path = Path("./models/summarization/final_model")
    if model_path.exists() and TORCH_AVAILABLE:
        summarizer = LegalSummarizer(model_path=str(model_path), use_gpu=False)
    elif not TORCH_AVAILABLE:
        summarizer = None
        print("⚠️ PyTorch not available. Using extractive-only mode.")
    else:
        summarizer = None
        print("⚠️ No trained summarizer found. Using extractive-only mode.")

    extractor = KeyPointsExtractor(summarizer)

    test_text = """
    IN THE SUPREME COURT OF INDIA
    CRIMINAL APPEAL NO. 1234 OF 2023

    The court held that the prosecution must prove its case beyond reasonable doubt.
    The evidence of the eyewitness was found to be credible and corroborated by medical evidence.

    The court observed that the benefit of doubt cannot be given merely because there are minor contradictions.
    It was further held that the conviction under Section 302 IPC was justified.

    The court ruled that the sentence of life imprisonment was appropriate given the gravity of the offence.
    The appeal was dismissed with the observation that the High Court correctly appreciated the evidence.
    """

    print("\n📝 Test Text:")
    print("-" * 40)
    print(test_text)

    print("\n🔍 Extracting Key Points (Extractive)...")
    key_points = extractor.extract_key_points_extractive(test_text, num_points=3)

    for i, kp in enumerate(key_points, 1):
        print(f"\n  {i}. {kp['sentence']}")
        print(f"     Score: {kp['score']} | Keywords: {kp['matched_keywords'][:3]}")

    print("\n⚖️ Legal Holdings:")
    holdings = extractor.extract_legal_holdings(test_text)
    for i, holding in enumerate(holdings, 1):
        print(f"  {i}. {holding}")

    print("\n📚 Legal Principles:")
    principles = extractor.extract_legal_principles(test_text)
    for i, principle in enumerate(principles, 1):
        print(f"  {i}. {principle['principle']}")

    if summarizer:
        print("\n🔍 Hybrid Extraction (Extractive + Abstractive):")
        result = extractor.extract_all(test_text, num_points=4)

        print("\n  Key Points:")
        for i, kp in enumerate(result['key_points'], 1):
            print(f"    {i}. [{kp['type']}] {kp['text'][:150]}")

        print("\n  Statistics:")
        for key, value in result['statistics'].items():
            print(f"    {key}: {value}")

    print("\n📊 Extractor Statistics:")
    for key, value in extractor.get_statistics().items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()