"""
Legal Tokenizer Module
Specialized tokenization for legal text
Handles legal-specific tokens, citations, and sections
Integrates with text_cleaner and section_extractor
"""

import re
from typing import List, Dict, Optional, Union, Tuple, Set
import logging
from collections import Counter, defaultdict
from pathlib import Path
import json

logger = logging.getLogger(__name__)

# ── Optional heavy imports ────────────────────────────────────────────────────
try:
    from transformers import AutoTokenizer
    _TRANSFORMERS_AVAILABLE = True
except ImportError:
    _TRANSFORMERS_AVAILABLE = False
    logger.warning("transformers not installed — transformer tokenizer unavailable")

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

try:
    import nltk
    from nltk.tokenize import sent_tokenize, word_tokenize
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt_tab', quiet=True)
    _NLTK_AVAILABLE = True
except ImportError:
    _NLTK_AVAILABLE = False
    logger.warning("nltk not installed — falling back to regex sentence splitting")


class LegalTokenizer:
    """
    Specialized tokenizer for Indian legal documents.

    Architecture:
        tokenize_legal()
            → _identify_and_mark_spans()   # always runs first (shared logic)
            → _tokenize_transformer() OR _tokenize_rule_based()
              (both receive the already-marked text)

    WHY _identify_and_mark_spans() runs first:
        Both the transformer and rule-based paths need legal span markers.
        Centralising span detection here means there is one place to fix or
        extend detection logic, regardless of which tokeniser is active.

    WHY we call add_special_tokens() on the transformer tokenizer:
        WordPiece splits unknown bracket sequences like [SEC] into
        ['[', 'sec', ']'].  Registering our markers as special tokens tells
        HuggingFace to treat each one as a single indivisible vocabulary entry,
        so [SEC] stays as one token.  This is the standard HuggingFace pattern
        for domain-specific marker tokens.
    """

    # All marker tokens used to wrap legal constructs
    LEGAL_MARKERS = [
        '[LEGAL]', '[/LEGAL]',
        '[CIT]',   '[/CIT]',
        '[SEC]',   '[/SEC]',
        '[CASE]',  '[/CASE]',
    ]

    def __init__(
        self,
        model_name: str = "nlpaueb/legal-bert-base-uncased",
        use_cache: bool = True,
    ):
        self.model_name = model_name
        self.use_cache  = use_cache
        self.cache: Dict = {} if use_cache else {}

        # Define legal tokens FIRST — other init steps depend on this
        self.legal_tokens   = self._define_legal_tokens()
        self.legal_vocab    = self._load_legal_vocabulary()
        self.legal_patterns = self._compile_legal_patterns()

        # Marker tokens used to wrap spans in text
        self.special_tokens = {
            'legal_start'   : '[LEGAL]',
            'legal_end'     : '[/LEGAL]',
            'citation_start': '[CIT]',
            'citation_end'  : '[/CIT]',
            'section_start' : '[SEC]',
            'section_end'   : '[/SEC]',
            'case_start'    : '[CASE]',
            'case_end'      : '[/CASE]',
        }

        # Map span detection type → opening marker tag
        self._span_marker_map = {
            'citation'    : '[CIT]',
            'air_citation': '[CIT]',
            'section'     : '[SEC]',
            'section_act' : '[SEC]',
            'article'     : '[SEC]',
            'order_rule'  : '[SEC]',
            'court'       : '[LEGAL]',
            'party'       : '[LEGAL]',
            'designation' : '[LEGAL]',
            'latin'       : '[LEGAL]',
        }

        # Try loading the transformer tokenizer
        self.use_transformer       = False
        self.transformer_tokenizer = None
        self._try_load_transformer()

        self.stats: Dict = defaultdict(int)

    # ─────────────────────────────────────────────────────────────────────────
    # Init helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _try_load_transformer(self):
        """
        Load the HuggingFace tokenizer and register our legal marker tokens
        as special tokens so WordPiece never splits them.

        WHY add_special_tokens():
            Without this, WordPiece splits '[SEC]' into ['[', 'sec', ']'],
            so any('[SEC]' in token for token in tokens) is always False.
            add_special_tokens({'additional_special_tokens': [...]}) adds each
            marker to the tokenizer vocabulary as a single atomic unit.
        """
        if not _TRANSFORMERS_AVAILABLE:
            logger.info("transformers not installed — using rule-based tokenizer")
            return
        try:
            self.transformer_tokenizer = AutoTokenizer.from_pretrained(self.model_name)

            # Register every marker as a special token so it is never split
            existing = set(self.transformer_tokenizer.additional_special_tokens)
            new_markers = [m for m in self.LEGAL_MARKERS if m not in existing]
            if new_markers:
                self.transformer_tokenizer.add_special_tokens(
                    {'additional_special_tokens': new_markers}
                )
                logger.info(
                    f"  Registered {len(new_markers)} legal marker tokens "
                    f"as special tokens: {new_markers}"
                )

            self.use_transformer = True
            logger.info(f"✅ Loaded transformer tokenizer: {self.model_name}")

        except Exception as exc:
            logger.warning(f"⚠️  Could not load transformer tokenizer: {exc}")
            logger.info("Falling back to rule-based tokenizer")

    def _define_legal_tokens(self) -> Dict[str, List[str]]:
        """Define legal-specific token categories."""
        return {
            'section_markers': ['Section', 'S.', 'Sec.', '§', 'sections', 'sec'],
            'article_markers': ['Article', 'Art.', 'articles', 'art'],
            'rule_markers'   : ['Rule', 'R.', 'rules'],
            'order_markers'  : ['Order', 'O.', 'orders'],
            'citation_markers': ['SCC', 'AIR', 'CrLJ', 'MLJ', 'BLJR', 'PLJR', 'GLR'],
            'courts': [
                'Supreme Court', 'High Court', 'District Court', 'Sessions Court',
                'Magistrate Court', 'Family Court', 'Consumer Court', 'Tribunal',
                'NCLT', 'NCLAT', 'CAT', 'ITAT', 'CESTAT', 'DRAT',
            ],
            'designations': [
                "Hon'ble", 'Justice', 'Chief Justice', 'Judge', 'Magistrate',
                'Advocate', 'Counsel', 'Senior Advocate', 'Sr. Adv.',
                'Public Prosecutor', 'Government Pleader',
                'Solicitor General', 'Attorney General',
            ],
            'parties': [
                'petitioner', 'respondent', 'appellant', 'defendant', 'plaintiff',
                'accused', 'complainant', 'applicant', 'opponent', 'claimant',
                'decree holder', 'judgment debtor', 'witness', 'informant',
            ],
            'actions': [
                'convicted', 'acquitted', 'sentenced', 'discharged', 'released',
                'arrested', 'detained', 'remanded', 'summoned', 'noticed',
                'appealed', 'challenged', 'prayed', 'submitted', 'argued',
            ],
            'concepts': [
                'bail', 'writ', 'petition', 'appeal', 'suit', 'complaint',
                'judgment', 'decree', 'order', 'finding', 'verdict',
                'evidence', 'witness', 'exhibit', 'document', 'affidavit',
                'pleading', 'plaint', 'written statement', 'rejoinder',
                'interim relief', 'stay', 'injunction', 'damages', 'compensation',
            ],
            'latin_terms': [
                'res judicata', 'stare decisis', 'obiter dicta', 'ratio decidendi',
                'prima facie', 'ex parte', 'inter alia', 'ad hoc', 'suo motu',
                'de novo', 'in limine', 'ex debito justitiae', 'caveat',
                'bona fide', 'mala fide', 'ex gratia', 'sub judice',
            ],
            'phrases': [
                'in the interest of justice',
                'beyond reasonable doubt',
                'preponderance of probability',
                'due process of law',
                'natural justice',
                'principles of equity',
                'just and equitable',
                'public interest',
                'fundamental rights',
                'constitutional validity',
                'legislative competence',
            ],
        }

    def _load_legal_vocabulary(self) -> Set[str]:
        """Build legal vocabulary set from defined tokens."""
        vocab: Set[str] = set()
        for terms in self.legal_tokens.values():
            for term in terms:
                vocab.add(term.lower())
                for word in term.split():
                    vocab.add(word.lower())
        legal_abbr = [
            'ipc', 'crpc', 'cpc', 'ndps', 'uapa', 'pmla', 'sc', 'hc',
            'cji', 'sc/st', 'nic', 'pil', 'slp', 'wp', 'crl', 'civ',
            'app', 'pet', 'resp', 'appellant', 'respondent', 'petitioner',
        ]
        vocab.update(legal_abbr)
        vocab.update(f"section {s}" for s in [str(i) for i in range(1, 101)])
        return vocab

    def _compile_legal_patterns(self) -> Dict[str, re.Pattern]:
        """Pre-compile all regex patterns for legal span detection."""
        return {
            'section': re.compile(
                r'\b(?:Section|S\.|Sec\.?|§)\s*(\d+[A-Za-z]?)'
                r'(?:\s+(?:of\s+)?(?:IPC|CrPC|CPC))?',
                re.IGNORECASE,
            ),
            'section_act': re.compile(
                r'\b(\d+[A-Za-z]?)\s+(IPC|CrPC|CPC)\b',
                re.IGNORECASE,
            ),
            'article': re.compile(
                r'\b(?:Article|Art\.?)\s*(\d+[A-Za-z]?)',
                re.IGNORECASE,
            ),
            'citation': re.compile(
                r'\(\d{4}\)\s+\d+\s+[A-Z]+\s+\d+',
            ),
            'air_citation': re.compile(
                r'AIR\s+\d{4}\s+[A-Z]+\s+\d+',
            ),
            'order_rule': re.compile(
                r'(?:Order|O)\.?\s*(\d+)\s+(?:Rule|R)\.?\s*(\d+)',
                re.IGNORECASE,
            ),
            'court': re.compile(
                r'\b(?:Supreme Court|High Court|District Court|Sessions Court|'
                r'Magistrate Court|Family Court|Consumer Court|Tribunal)\b',
                re.IGNORECASE,
            ),
            'party': re.compile(
                r'\b(?:Petitioner|Respondent|Appellant|Defendant|Plaintiff|'
                r'Accused|Complainant|Applicant|Opponent|Claimant|Witness)\b',
                re.IGNORECASE,
            ),
            'designation': re.compile(
                r"\b(?:Hon'ble|Justice|Chief Justice|Judge|Magistrate|Advocate|"
                r'Counsel|Senior Advocate|Sr\.?\s*Adv\.?|Public Prosecutor)\b',
                re.IGNORECASE,
            ),
            'latin': re.compile(
                r'\b(?:res judicata|stare decisis|obiter dicta|ratio decidendi|'
                r'prima facie|ex parte|inter alia|ad hoc|suo motu|de novo|'
                r'in limine|caveat|bona fide|mala fide|sub judice)\b',
                re.IGNORECASE,
            ),
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def tokenize(
        self,
        text: str,
        method: str = 'legal',
        return_metadata: bool = False,
    ) -> Union[List[str], Dict]:
        """
        Tokenize text using the specified method.

        Args:
            text           : Input text.
            method         : 'legal' | 'word' | 'sentence'
            return_metadata: If True, return dict with tokens + metadata.
        """
        if not text or not text.strip():
            return (
                {'tokens': [], 'legal_spans': [], 'citations': [], 'sections': []}
                if return_metadata else []
            )

        cache_key = f"{method}_{return_metadata}_{hash(text)}"
        if self.use_cache and cache_key in self.cache:
            return self.cache[cache_key]

        if method == 'sentence':
            result = self.tokenize_sentences(text)
        elif method == 'word':
            result = self.tokenize_words(text)
        elif method == 'legal':
            result = self.tokenize_legal(text, return_metadata)
        else:
            raise ValueError(
                f"Unknown tokenization method: '{method}'. "
                "Choose from: 'legal', 'word', 'sentence'"
            )

        if self.use_cache:
            self.cache[cache_key] = result

        return result

    def tokenize_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        if not text:
            return []
        if _NLTK_AVAILABLE:
            return sent_tokenize(text)
        parts = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        return [p.strip() for p in parts if p.strip()]

    def tokenize_words(self, text: str) -> List[str]:
        """Simple lowercase word tokenization."""
        if not text:
            return []
        cleaned = re.sub(r'[^\w\s]', ' ', text).lower()
        if _NLTK_AVAILABLE:
            tokens = word_tokenize(cleaned)
        else:
            tokens = cleaned.split()
        return [t for t in tokens if t.strip()]

    def tokenize_legal(
        self,
        text: str,
        return_metadata: bool = False,
    ) -> Union[List[str], Dict]:
        """
        Legal-specific tokenization.

        Step 1 — _identify_and_mark_spans() always runs first:
            Finds all legal constructs (citations, sections, parties, …) and
            injects [SEC]/[CIT]/[LEGAL] markers around them.

        Step 2 — tokenizer backend receives the MARKED text:
            Transformer path: HuggingFace .tokenize() on marked text.
                Because we called add_special_tokens() at init time,
                [SEC], [CIT] etc. are single atoms in the vocabulary —
                they will never be split into ['[', 'sec', ']'].
            Rule-based path: whitespace split that preserves marker blocks.
        """
        # Step 1 — shared span detection (always runs)
        marked_text, metadata = self._identify_and_mark_spans(text)

        # Step 2 — tokenize the marked text
        if self.use_transformer:
            tokens = self._tokenize_transformer(marked_text)
        else:
            tokens = self._tokenize_rule_based(marked_text)

        self.stats['total_tokens'] += len(tokens)
        self.stats['legal_tokens'] += len(metadata['legal_spans'])
        self.stats['citations']    += len(metadata['citations'])
        self.stats['sections']     += len(metadata['sections'])

        if return_metadata:
            return {'tokens': tokens, **metadata}
        return tokens

    # ─────────────────────────────────────────────────────────────────────────
    # Core span identification (shared by both tokenizer paths)
    # ─────────────────────────────────────────────────────────────────────────

    def _identify_and_mark_spans(self, text: str) -> Tuple[str, Dict]:
        """
        Find all legal constructs, build metadata, and return a marked-up
        version of the text with [SEC]/[CIT]/[LEGAL] tags injected.

        This is intentionally separate from both tokenizer backends so that
        the exact same span detection logic runs regardless of which backend
        is active.
        """
        metadata: Dict = {
            'legal_spans'      : [],
            'citations'        : [],
            'sections'         : [],
            'legal_terms_count': defaultdict(int),
        }

        # Collect spans in specificity order (most specific first)
        raw_spans: List[Tuple[int, int, str, str]] = []
        pattern_order = [
            'citation', 'air_citation',
            'section_act',          # "302 IPC" before bare "Section X"
            'section', 'article',
            'order_rule',
            'designation',          # longer match — check before court/party
            'court', 'party', 'latin',
        ]

        for pname in pattern_order:
            for m in self.legal_patterns[pname].finditer(text):
                raw_spans.append((m.start(), m.end(), m.group(0), pname))

                if pname in ('citation', 'air_citation'):
                    metadata['citations'].append({
                        'text' : m.group(0),
                        'type' : pname,
                        'start': m.start(),
                        'end'  : m.end(),
                    })
                elif pname in ('section', 'section_act', 'article', 'order_rule'):
                    entry: Dict = {
                        'text' : m.group(0),
                        'type' : pname,
                        'start': m.start(),
                        'end'  : m.end(),
                    }
                    if m.lastindex:
                        entry['number'] = m.group(1)
                    if pname == 'section_act' and m.lastindex and m.lastindex >= 2:
                        entry['act'] = m.group(2)
                    metadata['sections'].append(entry)

        # Sort by position, resolve overlaps (keep longer span)
        raw_spans.sort(key=lambda x: x[0])
        merged: List[Tuple[int, int, str, str]] = []
        for span in raw_spans:
            if not merged:
                merged.append(span)
                continue
            last = merged[-1]
            if span[0] < last[1]:       # overlap → keep the longer match
                if (span[1] - span[0]) > (last[1] - last[0]):
                    merged[-1] = span
            else:
                merged.append(span)

        # Build marked text
        parts: List[str] = []
        cursor = 0
        for start, end, span_text, stype in merged:
            if start > cursor:
                parts.append(text[cursor:start])

            open_tag  = self._span_marker_map.get(stype, '[LEGAL]')
            close_tag = open_tag.replace('[', '[/')      # [SEC] → [/SEC]
            parts.append(f"{open_tag}{span_text}{close_tag}")

            metadata['legal_spans'].append({
                'text' : span_text,
                'type' : stype,
                'token': f"{open_tag}{span_text}{close_tag}",
            })
            metadata['legal_terms_count'][span_text.lower()] += 1
            cursor = end

        if cursor < len(text):
            parts.append(text[cursor:])

        return ''.join(parts), metadata

    # ─────────────────────────────────────────────────────────────────────────
    # Tokenizer backends
    # ─────────────────────────────────────────────────────────────────────────

    def _tokenize_transformer(self, marked_text: str) -> List[str]:
        """
        Tokenize already-marked text with HuggingFace WordPiece.

        Because add_special_tokens() was called at init with all LEGAL_MARKERS,
        tokens like [SEC], [/SEC], [CIT], [/CIT], [LEGAL], [/LEGAL] are single
        atoms in the vocabulary — WordPiece will NOT split them.

        Verification: check that '[SEC]' appears as a whole token, not as
        three separate tokens '[', 'sec', ']'.
        """
        return self.transformer_tokenizer.tokenize(marked_text)

    def _tokenize_rule_based(self, marked_text: str) -> List[str]:
        """
        Whitespace tokenizer that preserves marker blocks as single tokens.

        Any chunk containing a '[' and ']' pair that matches one of our
        LEGAL_MARKERS is kept whole. Everything else is lowercased and
        stripped of punctuation.
        """
        marker_set = set(self.LEGAL_MARKERS)
        tokens: List[str] = []

        for chunk in marked_text.split():
            # Keep any chunk that IS one of our markers or CONTAINS a marker
            if any(m in chunk for m in marker_set):
                tokens.append(chunk)
            else:
                cleaned = re.sub(r'[^\w]', '', chunk).lower()
                if cleaned:
                    tokens.append(cleaned)

        return [t for t in tokens if t.strip()]

    # ─────────────────────────────────────────────────────────────────────────
    # Transformer encode / decode
    # ─────────────────────────────────────────────────────────────────────────

    def encode(
        self,
        text: str,
        max_length: int = 512,
        add_special_tokens: bool = True,
        return_tensors: str = 'pt',
    ) -> Dict:
        """Encode text into input_ids / attention_mask for a transformer model."""
        if not self.use_transformer:
            raise ValueError(
                "Transformer tokenizer not available. "
                "Install transformers and check model_name."
            )
        return self.transformer_tokenizer(
            text,
            max_length=max_length,
            padding='max_length',
            truncation=True,
            return_tensors=return_tensors,
            add_special_tokens=add_special_tokens,
        )

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        """Decode token IDs back to a string."""
        if not self.use_transformer:
            raise ValueError("Transformer tokenizer not available.")
        return self.transformer_tokenizer.decode(
            token_ids, skip_special_tokens=skip_special_tokens
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Utility methods
    # ─────────────────────────────────────────────────────────────────────────

    def get_legal_tokens(self, tokens: List[str]) -> List[str]:
        """Filter token list to only legal-marked or legal-vocabulary tokens."""
        marker_values = list(self.special_tokens.values())
        legal: List[str] = []
        for token in tokens:
            if any(m in token for m in marker_values):
                legal.append(token)
            elif token.lower() in self.legal_vocab:
                legal.append(token)
        return legal

    def count_legal_terms(self, text: str) -> Dict[str, int]:
        """Count occurrences of each legal term category in the text."""
        counts: Dict[str, int] = defaultdict(int)
        text_lower = text.lower()
        for category, terms in self.legal_tokens.items():
            cat_total = 0
            for term in terms:
                pattern = r'\b' + re.escape(term.lower()) + r'\b'
                n = len(re.findall(pattern, text_lower))
                if n > 0:
                    counts[f"{category}_{term}"] = n
                    cat_total += n
            if cat_total > 0:
                counts[f"total_{category}"] = cat_total
        return dict(counts)

    def get_statistics(self) -> Dict:
        """Return running statistics for this tokenizer instance."""
        stats = dict(self.stats)
        stats['vocab_size']        = len(self.legal_vocab)
        stats['cache_size']        = len(self.cache)
        stats['using_transformer'] = self.use_transformer
        return stats

    def reset_statistics(self):
        """Clear running statistics and the token cache."""
        self.stats = defaultdict(int)
        self.cache.clear()


# ─────────────────────────────────────────────────────────────────────────────
# Unit tests
# ─────────────────────────────────────────────────────────────────────────────

def run_tests():
    print("─" * 60)
    print("Running unit tests...")
    print("─" * 60)

    tokenizer = LegalTokenizer(use_cache=False)

    # Test 1 — basic tokenization produces tokens
    text1 = "The appellant was convicted under Section 302 IPC."
    tokens = tokenizer.tokenize(text1, method='legal')
    assert len(tokens) > 0, "❌ Basic tokenization produced 0 tokens"
    print("✅ Basic tokenization working")

    # Test 2 — [SEC] marker is present as a WHOLE token (not split)
    # WHY this was failing: WordPiece was splitting '[SEC]' into ['[','sec',']']
    # FIX: add_special_tokens() registers all LEGAL_MARKERS as indivisible atoms
    has_sec = any('[SEC]' in t for t in tokens)
    assert has_sec, (
        f"❌ [SEC] marker not found as a whole token.\n"
        f"   Tokens: {tokens[:25]}\n"
        f"   If using transformer: check that add_special_tokens() ran at init."
    )
    print("✅ Legal terms preserved — [SEC] present as single token")

    # Test 3 — citation detection
    text3 = "As held in (2020) 5 SCC 123 and AIR 2019 SC 4567."
    result3 = tokenizer.tokenize(text3, method='legal', return_metadata=True)
    assert len(result3['citations']) >= 2, (
        f"❌ Expected ≥2 citations, got {len(result3['citations'])}"
    )
    print("✅ Citation detection working")

    # Test 4 — section detection
    text4 = "Under Section 302 IPC read with Section 34 IPC."
    result4 = tokenizer.tokenize(text4, method='legal', return_metadata=True)
    assert len(result4['sections']) >= 2, (
        f"❌ Expected ≥2 sections, got {len(result4['sections'])}"
    )
    print("✅ Section detection working")

    # Test 5 — party term detection
    text5 = "The petitioner submitted that the respondent was liable."
    result5 = tokenizer.tokenize(text5, method='legal', return_metadata=True)
    assert len(result5['legal_spans']) >= 2, (
        f"❌ Expected ≥2 legal spans, got {len(result5['legal_spans'])}"
    )
    print("✅ Party term detection working")

    # Test 6 — sentence tokenization
    text6 = "The appellant appealed. The court dismissed the appeal."
    sentences = tokenizer.tokenize(text6, method='sentence')
    assert len(sentences) >= 2, (
        f"❌ Expected ≥2 sentences, got {len(sentences)}: {sentences}"
    )
    print("✅ Sentence tokenization working")

    # Test 7 — legal term counting
    counts = tokenizer.count_legal_terms(text1)
    assert counts.get('total_section_markers', 0) > 0, (
        f"❌ Legal term counting failed — total_section_markers=0\n"
        f"   Counts: {counts}"
    )
    print("✅ Legal term counting working")

    # Test 8 — marker open/close symmetry
    # Every [SEC] must have a matching [/SEC], etc.
    text8 = "Article 21 and Section 302 IPC are both cited."
    tokens8 = tokenizer.tokenize(text8, method='legal')
    full = ' '.join(tokens8)
    for open_tag, close_tag in [('[SEC]', '[/SEC]'), ('[CIT]', '[/CIT]'), ('[LEGAL]', '[/LEGAL]')]:
        n_open  = full.count(open_tag)
        n_close = full.count(close_tag)
        assert n_open == n_close, (
            f"❌ Marker mismatch: {n_open}×{open_tag} vs {n_close}×{close_tag}\n"
            f"   Tokens: {tokens8}"
        )
    print("✅ Marker open/close symmetry correct")

    # Test 9 — cache hit returns identical result
    tokenizer_cached = LegalTokenizer(use_cache=True)
    r1 = tokenizer_cached.tokenize(text1, method='legal')
    r2 = tokenizer_cached.tokenize(text1, method='legal')
    assert r1 == r2, "❌ Cache returned different result on second call"
    assert tokenizer_cached.get_statistics()['cache_size'] > 0, "❌ Cache not populated"
    print("✅ Cache working correctly")

    # Test 10 — [SEC] marker registered as special token in transformer
    if tokenizer.use_transformer:
        vocab = tokenizer.transformer_tokenizer.get_vocab()
        assert '[SEC]' in vocab, (
            "❌ [SEC] not in transformer vocabulary — add_special_tokens() may have failed"
        )
        assert '[CIT]' in vocab, "❌ [CIT] not in transformer vocabulary"
        print("✅ Legal markers registered in transformer vocabulary")

    print("─" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    print("=" * 60)
    print("LEGAL TOKENIZER TEST")
    print("=" * 60)

    run_tests()

    tokenizer = LegalTokenizer()

    test_texts = [
        """
        The appellant was convicted under Section 302 IPC and sentenced to life
        imprisonment. The Supreme Court in (2020) 5 SCC 123 held that the
        prosecution must prove its case beyond reasonable doubt. The learned
        counsel for the respondent cited Article 21 of the Constitution.
        """,
        """
        IN THE HIGH COURT OF DELHI — BAIL APPLN. 1234 OF 2023

        The petitioner, Mr. R.K. Anand, Sr. Adv., seeks anticipatory bail under
        Section 438 CrPC in connection with FIR No. 456/2023 registered under
        Sections 420/468/471 IPC. The respondent, State of NCT of Delhi, opposes
        the bail application. The doctrine of res judicata was also invoked.
        """,
    ]

    for i, text in enumerate(test_texts, 1):
        print(f"\n📝 Test Text {i}:")
        print("-" * 40)
        print(text.strip()[:220], "...")

        print("\n🔤 Sentence Tokenization:")
        for j, s in enumerate(tokenizer.tokenize(text, method='sentence')[:3], 1):
            print(f"  {j}. {s[:100]}")

        result = tokenizer.tokenize(text, method='legal', return_metadata=True)
        tokens   = result['tokens']
        metadata = {k: v for k, v in result.items() if k != 'tokens'}

        print(f"\n🔤 Legal Tokenization:")
        print(f"  Total tokens   : {len(tokens)}")
        print(f"  Legal spans    : {len(metadata['legal_spans'])}")
        print(f"  Citations found: {len(metadata['citations'])}")
        print(f"  Sections found : {len(metadata['sections'])}")

        print("\n  First 25 tokens:")
        for j, tok in enumerate(tokens[:25], 1):
            print(f"    {j:2d}. {tok}")

        print("\n⚖️  Legal Terms Detected:")
        for term in tokenizer.get_legal_tokens(tokens)[:10]:
            print(f"  • {term}")

        print("\n📊 Legal Term Counts (totals only):")
        counts = tokenizer.count_legal_terms(text)
        for k, v in [(k, v) for k, v in counts.items() if k.startswith('total_')][:8]:
            print(f"  {k}: {v}")

    if tokenizer.use_transformer and _TORCH_AVAILABLE:
        print("\n🤖 Transformer Encoding Demo:")
        print("-" * 40)
        encoded = tokenizer.encode(test_texts[0], max_length=128)
        print(f"  input_ids shape    : {encoded['input_ids'].shape}")
        print(f"  attention_mask shape: {encoded['attention_mask'].shape}")
        decoded = tokenizer.decode(encoded['input_ids'][0])
        print(f"  Decoded preview    : {decoded[:150]}...")

    print("\n📈 Tokenizer Statistics:")
    print("-" * 40)
    for k, v in tokenizer.get_statistics().items():
        print(f"  {k}: {v}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()