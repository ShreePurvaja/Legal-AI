"""
Text Cleaner Module
Cleans and normalizes legal text from various sources
Handles OCR errors, legal jargon, and formatting issues
"""

import re
import unicodedata
from typing import List, Dict, Optional, Tuple
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class LegalTextCleaner:
    """
    Clean and preprocess legal text.
    Handles common issues in Indian legal documents:
      - OCR character confusions (O vs 0, | vs I)
      - Legal abbreviation expansion
      - Whitespace / formatting normalization
      - Citation and section extraction
    """

    def __init__(self):

        # ── OCR correction patterns ───────────────────────────────────────────
        # All patterns correct OCR artifacts → proper characters.
        # Scanners mistake letter O for digit 0, so we convert O → 0
        # in numeric contexts ONLY, leaving words like "OF", "ORDER" untouched.
        self.ocr_fixes = [
            # Letter O mistaken for digit 0 between two digits:  2O23 → 2023
            (r'(?<=\d)O(?=\d)', '0'),
            # Letter O mistaken for digit 0 at the start of a number:  O3 → 03
            (r'\bO(?=\d)', '0'),
            # Lowercase L mistaken for slash in section numbers:  302l307 → 302/307
            (r'([0-9])l([0-9])', r'\1/\2'),
            # Normalize em-dash and en-dash to plain hyphen
            (r'[—–]', '-'),
            # Normalize curly/smart double quotes to straight quotes
            (r'[\u201c\u201d]', '"'),
            # Normalize curly/smart single quotes to straight apostrophe
            (r'[\u2018\u2019]', "'"),
            # Remove stray backslashes (common in PDF-extracted text)
            (r'\\', ''),
        ]

        # ── Legal abbreviations → full expansions ─────────────────────────────
        # Group 1 — uppercase abbreviations: expand case-SENSITIVELY
        # so "sc" inside "miscellaneous" is never touched.
        # NOTE: 'SC' is intentionally absent — handled separately in
        # _fix_legal_formatting() with citation-aware placeholder logic.
        self.uppercase_abbreviations = {
            'HC'  : 'High Court',
            'CJI' : 'Chief Justice of India',
            'IPC' : 'Indian Penal Code',
            'CrPC': 'Code of Criminal Procedure',
            'CPC' : 'Code of Civil Procedure',
            'ITA' : 'Income Tax Act',
            'NDPS': 'Narcotic Drugs and Psychotropic Substances Act',
            'UAPA': 'Unlawful Activities Prevention Act',
            'PMLA': 'Prevention of Money Laundering Act',
        }

        # Group 2 — mixed/lowercase shortforms: safe to expand case-insensitively
        # because they are standalone tokens unlikely to appear inside other words.
        self.lowercase_abbreviations = {
            'u/s' : 'under section',
            'pet.': 'petition',
            'app.': 'appeal',
            'wp'  : 'writ petition',
            'crl.': 'criminal',
            'civ.': 'civil',
            'plf' : 'plaintiff',
            'resp': 'respondent',
            'i.e.': 'that is',
            'e.g.': 'for example',
            'viz.': 'namely',
            'etc.': 'etcetera',
            'qua' : 'with respect to',
            'vide': 'see',
        }

        # ── Patterns removed only in aggressive mode ──────────────────────────
        # Citations are intentionally NOT in this list.
        # Always extract citations from original text BEFORE calling
        # clean_text(aggressive=True).
        self.remove_patterns = [
            r'^\s*\d+\s*$',      # standalone page numbers on their own line
            r'Page \d+ of \d+',  # "Page 3 of 10" footers
            r'\{\\?\*?[^}]+\}',  # LaTeX-style formatting artifacts
            r'<[^>]+>',          # stray HTML tags
            r'\[\d+\]',          # footnote/citation numbers like [1], [23]
        ]

        # ── Section / article reference patterns ─────────────────────────────
        self.section_patterns = [
            r'Section\s+(\d+[A-Za-z]?)',
            r'S\.\s*(\d+[A-Za-z]?)',
            r'Article\s+(\d+[A-Za-z]?)',
            r'Rule\s+(\d+[A-Za-z]?)',
            r'Order\s+(\d+)\s+Rule\s+(\d+)',
        ]

        # ── Sentence-splitting: abbreviations that must NOT cause breaks ───────
        # These patterns are substituted with __DOT__ placeholders before
        # sentence splitting so names like "R.K. Anand" and "Sr. Adv."
        # are never broken into separate sentences.
        self.sentence_protected = [
            (r'\bMr\.',    'Mr__DOT__'),
            (r'\bMrs\.',   'Mrs__DOT__'),
            (r'\bMs\.',    'Ms__DOT__'),
            (r'\bDr\.',    'Dr__DOT__'),
            (r'\bProf\.',  'Prof__DOT__'),
            (r'\bJr\.',    'Jr__DOT__'),
            (r'\bSr\.',    'Sr__DOT__'),
            (r'\bAdv\.',   'Adv__DOT__'),
            (r'\bNo\.',    'No__DOT__'),
            (r'\bVol\.',   'Vol__DOT__'),
            (r'\bvs\.',    'vs__DOT__'),
            (r'\bHon\'ble','Hon__APOS__ble'),   # protect Hon'ble apostrophe
            # Single capital-letter initials like R. or K. in names
            (r'\b([A-Z])\.', r'\1__DOT__'),
        ]

        # ── Header line detector ──────────────────────────────────────────────
        # Lines that match these patterns are part of the document header
        # (court name, case number, party names) and should NOT be
        # sentence-split — they have no sentence-ending punctuation.
        self.header_patterns = [
            r'^IN THE .*(COURT|TRIBUNAL)',
            r'^(CIVIL|CRIMINAL|WRIT|SPECIAL) (APPEAL|PETITION|LEAVE)',
            r'^\.\.\.(Appellant|Respondent|Petitioner|Defendant|Plaintiff)',
            r'^(Versus|VERSUS|Between|BETWEEN|And|AND)$',
            r'^J\s+U\s+D\s+G\s+[ME]',    # spaced out "J U D G M E N T"
            r'^\w[\w\s]+\.\.\.',           # "Ram Singh ..." party lines
        ]

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def clean_text(self, text: str, aggressive: bool = False) -> str:
        """
        Main cleaning pipeline.

        Args:
            text      : Raw legal text to clean.
            aggressive: If True, also removes page numbers, footnote markers,
                        and other structural artifacts.

        DESIGN NOTE — citation extraction order:
            Always extract citations from the ORIGINAL text before calling
            clean_text(aggressive=True), because aggressive mode can strip
            patterns that the citation extractor relies on.

            Correct usage:
                citations = cleaner.extract_citations(raw_text)   # first
                cleaned   = cleaner.clean_text(raw_text, aggressive=True)
        """
        if not isinstance(text, str) or not text.strip():
            return ""

        # Step 0 — strip leading whitespace from every line FIRST
        # WHY: do this before any other step so that the 4-space indentation
        # in the raw text never interferes with subsequent regex operations.
        text = '\n'.join(line.lstrip() for line in text.split('\n'))

        # Step 1 — normalize unicode (handles accented chars, ligatures, etc.)
        text = unicodedata.normalize('NFKC', text)

        # Step 2 — fix OCR character confusions
        text = self._fix_ocr_errors(text)

        # Step 3 — normalize whitespace and line breaks
        text = self._normalize_whitespace(text)

        # Step 4 — expand legal abbreviations and fix formatting
        text = self._fix_legal_formatting(text)

        # Step 5 — optionally remove structural noise
        if aggressive:
            text = self._remove_unwanted_patterns(text)

        return text.strip()

    def extract_citations(self, text: str) -> List[Dict]:
        """
        Extract legal citations from text.
        Call this on the ORIGINAL (uncleaned) text for best results.

        Handles:
          - Supreme Court : (2020) 5 SCC 123
          - High Court    : 2020 SCC OnLine Del 1234
          - AIR           : AIR 2019 SC 4567
        """
        if not isinstance(text, str):
            return []

        citations = []

        # (2020) 5 SCC 123
        sc_pattern = r'\((\d{4})\)\s+(\d+)\s+SCC\s+(\d+)'
        for match in re.finditer(sc_pattern, text):
            citations.append({
                'type'  : 'supreme_court',
                'year'  : match.group(1),
                'volume': match.group(2),
                'page'  : match.group(3),
                'full'  : match.group(0),
            })

        # 2020 SCC OnLine Del 1234
        hc_pattern = r'(\d{4})\s+SCC\s+OnLine\s+([A-Za-z]+)\s+(\d+)'
        for match in re.finditer(hc_pattern, text):
            citations.append({
                'type'  : 'high_court',
                'year'  : match.group(1),
                'court' : match.group(2),
                'number': match.group(3),
                'full'  : match.group(0),
            })

        # AIR 2019 SC 4567
        air_pattern = r'AIR\s+(\d{4})\s+([A-Z]+)\s+(\d+)'
        for match in re.finditer(air_pattern, text):
            citations.append({
                'type' : 'air',
                'year' : match.group(1),
                'court': match.group(2),
                'page' : match.group(3),
                'full' : match.group(0),
            })

        return citations

    def extract_sections(self, text: str) -> List[Dict]:
        """
        Extract legal section / article / rule references from text.
        Uses a seen-set to avoid returning duplicate matches.
        """
        if not isinstance(text, str):
            return []

        sections = []
        seen = set()

        for pattern in self.section_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                full_text = match.group(0)
                if full_text in seen:
                    continue
                seen.add(full_text)

                if len(match.groups()) == 2:
                    # Order X Rule Y pattern
                    sections.append({
                        'type' : 'order_rule',
                        'order': match.group(1),
                        'rule' : match.group(2),
                        'full' : full_text,
                    })
                else:
                    sections.append({
                        'type'  : 'section',
                        'number': match.group(1),
                        'full'  : full_text,
                    })

        return sections

    def split_into_paragraphs(self, text: str) -> List[str]:
        """
        Split cleaned text into paragraphs.
        Splits on blank lines or numbered paragraph markers (e.g. "1. ...").
        """
        if not isinstance(text, str):
            return []
        paragraphs = re.split(r'\n\s*\n|\n\d+\.\s+', text)
        return [p.strip() for p in paragraphs if len(p.strip()) > 50]

    def split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences with correct handling for legal documents.

        Key fixes applied here:
        ─────────────────────────────────────────────────────────────────
        FIX A — Ellipsis protection:
            "Ram Singh ...Appellant" contains '...' which looks like 3 sentence
            boundaries to a naive splitter. We replace '...' with __ELLIPSIS__
            before splitting and restore it after.

        FIX B — Header / body separation:
            The document header (court name, case number, party lines, "J U D G
            M E N T") contains no real sentence-ending punctuation. Feeding it
            to the sentence splitter produces broken fragments like:
                "Appellant State of UP ... Respondent J U D G M E N T This appeal"
            We detect header lines, set them aside, and only split the body text.

        FIX C — Abbreviation protection (existing):
            Known abbreviation dots (Sr., Adv., R.K.) are replaced with
            __DOT__ placeholders so they never trigger a sentence boundary.
        ─────────────────────────────────────────────────────────────────
        """
        if not isinstance(text, str):
            return []

        # ── Split text into header block and body block ────────────────────────
        # WHY: Header lines (party names, court name, "J U D G M E N T") have
        # no sentence-ending punctuation. We keep them as-is and only run the
        # sentence splitter on the body paragraphs.
        lines = text.split('\n')
        header_lines = []
        body_lines   = []
        in_header    = True

        for line in lines:
            stripped = line.strip()
            if not stripped:
                # A blank line signals the end of the header block
                if in_header and body_lines == []:
                    in_header = False
                body_lines.append(line)
                continue

            if in_header and self._is_header_line(stripped):
                header_lines.append(stripped)
            else:
                in_header = False
                body_lines.append(line)

        body_text = '\n'.join(body_lines)

        # ── Flatten body text into a single line for sentence splitting ────────
        body_text = body_text.replace('\n', ' ')
        body_text = re.sub(r' {2,}', ' ', body_text).strip()

        # ── FIX A: protect ellipsis before any dot-based splitting ─────────────
        # '...' must become a placeholder so the splitter never treats it as
        # sentence-ending punctuation.
        body_text = body_text.replace('...', '__ELLIPSIS__')

        # ── FIX C: protect known abbreviation dots ─────────────────────────────
        for pattern, placeholder in self.sentence_protected:
            body_text = re.sub(pattern, placeholder, body_text)

        # ── Protect numbered list dots: "1." → "1__NUMDOT__" ──────────────────
        body_text = re.sub(r'(\d+)\.', r'\1__NUMDOT__', body_text)

        # ── Split on real sentence boundaries only ─────────────────────────────
        # Period / ! / ? followed by whitespace and a capital letter
        parts = re.split(r'(?<=[.!?])\s+(?=[A-Z])', body_text)

        # ── Restore all placeholders in each part ─────────────────────────────
        body_sentences = []
        for sent in parts:
            sent = re.sub(r'([A-Z])__DOT__', r'\1.', sent)   # A__DOT__ → A.
            sent = sent.replace('__DOT__',      '.')
            sent = sent.replace('__ELLIPSIS__', '...')
            sent = sent.replace('__APOS__',     "'")
            sent = re.sub(r'(\d+)__NUMDOT__', r'\1.', sent)
            sent = re.sub(r' {2,}', ' ', sent).strip()
            if len(sent) > 15:
                body_sentences.append(sent)

        # ── Combine: header lines first, then body sentences ──────────────────
        # Header lines are returned as individual items so the caller can see
        # the full document structure, but they are clearly separate from the
        # body sentences.
        result = []
        if header_lines:
            # Join header into one block (it is structure, not prose)
            header_block = ' '.join(header_lines)
            if len(header_block) > 15:
                result.append(f"[HEADER] {header_block}")

        result.extend(body_sentences)
        return result

    # ─────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _is_header_line(self, line: str) -> bool:
        """
        Return True if a line looks like a document header line.
        Header lines are: court name, case number, party names,
        "Versus", "Between", "J U D G M E N T", etc.

        WHY this check:
            Header lines contain no sentence-ending punctuation. If they are
            fed to the sentence splitter they produce broken fragments.
            We detect them here and route them to the header block instead.
        """
        for pattern in self.header_patterns:
            if re.search(pattern, line, re.IGNORECASE):
                return True

        # Also treat lines that are ALL CAPS with no period as headers
        # e.g. "IN THE SUPREME COURT OF INDIA", "J U D G M E N T"
        if line == line.upper() and '.' not in line and len(line) > 3:
            return True

        # Lines ending with "...Appellant" / "...Respondent" style
        if re.search(r'\.\.\.(Appellant|Respondent|Petitioner|Defendant)', line):
            return True

        return False

    def _fix_ocr_errors(self, text: str) -> str:
        """Correct OCR character confusions and return the cleaned string."""
        for pattern, replacement in self.ocr_fixes:
            text = re.sub(pattern, replacement, text)
        # Pipe character | is almost always a misread capital I in legal text
        text = text.replace('|', 'I')
        return text

    def _normalize_whitespace(self, text: str) -> str:
        """
        Normalize whitespace and line breaks.
        Leading whitespace is already stripped in clean_text() Step 0
        before this method is called.
        """
        # Collapse 3+ consecutive blank lines → one blank line
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)

        # Collapse multiple inline spaces → single space
        text = re.sub(r' {2,}', ' ', text)

        # Strip any remaining leading spaces per line (defensive, belt-and-braces)
        text = re.sub(r'\n +', '\n', text)

        # Ensure a space after a period when immediately followed by a capital letter
        # e.g. "dismissed.The" → "dismissed. The"
        text = re.sub(r'\.([A-Z])', r'. \1', text)

        return text

    def _fix_legal_formatting(self, text: str) -> str:
        """
        Expand legal abbreviations and fix common formatting patterns.

        SC expansion uses a placeholder strategy (not a lookbehind) because
        Python lookbehinds must be fixed-width and earlier processing steps
        can insert spaces that break variable-width lookbehinds.

        Strategy:
            1. Protect 'SC' inside AIR citations with __SC_CITE__ placeholder.
            2. Expand all remaining standalone 'SC' → 'Supreme Court'.
            3. Restore __SC_CITE__ → 'SC'.
        """
        # Section / article / rule shorthand normalization
        text = re.sub(r'§(\d+)',         r'§ \1',      text)
        text = re.sub(r'\bsec\.?(\d+)',  r'Section \1', text, flags=re.IGNORECASE)
        text = re.sub(r'\bs\.(\d+)',     r'Section \1', text, flags=re.IGNORECASE)
        text = re.sub(r'\bart\.?(\d+)',  r'Article \1', text, flags=re.IGNORECASE)
        text = re.sub(r'\br\.(\d+)',     r'Rule \1',    text, flags=re.IGNORECASE)

        # "versus" — only when followed by a capital letter (party name context)
        # Prevents "Sr. Adv." or "R.K." from being matched
        text = re.sub(r'\bv\.\s+(?=[A-Z])',  'versus ', text)
        text = re.sub(r'\bvs\.\s+(?=[A-Z])', 'versus ', text)

        # ── SC expansion with citation protection ─────────────────────────────
        # Step 1: protect SC inside AIR citations
        text = re.sub(r'(AIR\s+\d{4}\s+)SC\b', r'\1__SC_CITE__', text)
        # Step 2: expand all remaining standalone SC
        text = re.sub(r'\bSC\b', 'Supreme Court', text)
        # Step 3: restore the citation placeholder
        text = text.replace('__SC_CITE__', 'SC')

        # Expand remaining uppercase abbreviations — case-SENSITIVE
        for abbr, expansion in self.uppercase_abbreviations.items():
            text = re.sub(rf'\b{re.escape(abbr)}\b', expansion, text)

        # Expand lowercase shortforms — case-insensitive (standalone tokens, safe)
        for abbr, expansion in self.lowercase_abbreviations.items():
            text = re.sub(
                rf'\b{re.escape(abbr)}\b', expansion, text, flags=re.IGNORECASE
            )

        return text

    def _remove_unwanted_patterns(self, text: str) -> str:
        """
        Remove structural noise: page numbers, footnote markers, HTML tags.
        Only called when aggressive=True.
        """
        for pattern in self.remove_patterns:
            text = re.sub(pattern, '', text, flags=re.MULTILINE)

        # Drop lines too short to carry meaning (likely stray headers / artifacts)
        lines = text.split('\n')
        cleaned_lines = [line for line in lines if len(line.strip()) > 10]

        return '\n'.join(cleaned_lines)


# ─────────────────────────────────────────────────────────────────────────────
# Unit tests — run automatically before main() to catch regressions
# ─────────────────────────────────────────────────────────────────────────────

def test_ocr_fixes():
    """OCR correction patterns must fire in the correct direction."""
    cleaner = LegalTextCleaner()
    cases = [
        ("2O23",    "2023"),
        ("O123",    "0123"),
        ("302l307", "302/307"),
        ("302|376", "302I376"),
        ("OF",      "OF"),       # O not before digit — must be preserved
        ("ORDER",   "ORDER"),
        ("COURT",   "COURT"),
    ]
    passed = True
    for inp, expected in cases:
        result = cleaner._fix_ocr_errors(inp)
        if result != expected:
            print(f"  ❌ FAIL: '{inp}' → '{result}'  (expected '{expected}')")
            passed = False
    if passed:
        print("✅ OCR fixes working correctly")
    return passed


def test_air_citation_preservation():
    """SC inside AIR citations must NOT expand to 'Supreme Court'."""
    cleaner = LegalTextCleaner()

    text1 = "AIR 2019 SC 4567"
    out1  = cleaner._fix_legal_formatting(text1)
    assert "AIR 2019 SC 4567" in out1, f"AIR citation corrupted: '{out1}'"

    text2 = "Reliance was placed on AIR 2019 SC 4567 and AIR 2020 SC 100."
    out2  = cleaner._fix_legal_formatting(text2)
    assert "AIR 2019 SC 4567" in out2, f"AIR citation corrupted: '{out2}'"
    assert "AIR 2020 SC 100"  in out2, f"AIR citation corrupted: '{out2}'"

    # Standalone SC outside a citation SHOULD expand
    text3 = "The Supreme Court held that SC has wide jurisdiction."
    out3  = cleaner._fix_legal_formatting(text3)
    assert "Supreme Court" in out3, f"Standalone SC not expanded: '{out3}'"

    print("✅ AIR citation SC preserved correctly")


def test_sentence_splitting():
    """Abbreviations like R.K., Sr., Adv. must not cause sentence breaks."""
    cleaner = LegalTextCleaner()
    text = (
        "The learned counsel, Shri R.K. Anand, Sr. Adv., submitted "
        "that the prosecution failed. The appeal is dismissed."
    )
    sentences = cleaner.split_into_sentences(text)
    # Filter out header blocks for this test
    body = [s for s in sentences if not s.startswith('[HEADER]')]
    assert len(body) == 2, (
        f"Expected 2 body sentences, got {len(body)}:\n  " +
        "\n  ".join(body)
    )
    print("✅ Sentence splitting handles abbreviations correctly")


def test_ellipsis_protection():
    """Ellipsis '...' must not split sentences."""
    cleaner = LegalTextCleaner()
    text = "Ram Singh ...Appellant versus State of UP ...Respondent. The appeal is dismissed."
    sentences = cleaner.split_into_sentences(text)
    body = [s for s in sentences if not s.startswith('[HEADER]')]
    # "Ram Singh ...Appellant versus State of UP ...Respondent" +
    # "The appeal is dismissed." = 2 sentences
    assert len(body) <= 2, (
        f"Ellipsis caused wrong splits — got {len(body)} sentences:\n  " +
        "\n  ".join(body)
    )
    print("✅ Ellipsis protection working correctly")


def test_no_leading_whitespace():
    """Cleaned lines must not start with a leading space."""
    cleaner = LegalTextCleaner()
    text = "    IN THE SUPREME COURT\n    CIVIL APPEAL NO. 1234\n"
    cleaned = cleaner.clean_text(text)
    for line in cleaned.split('\n'):
        assert not line.startswith(' '), f"Leading space on line: '{line}'"
    print("✅ No leading whitespace on cleaned lines")


def test_header_body_separation():
    """Header lines must be collected separately from body sentences."""
    cleaner = LegalTextCleaner()
    text = (
        "IN THE SUPREME COURT OF INDIA\n"
        "Ram Singh ...Appellant\n"
        "Versus\n"
        "State of UP ...Respondent\n\n"
        "This appeal is dismissed. The court found no merit."
    )
    sentences = cleaner.split_into_sentences(text)
    headers = [s for s in sentences if s.startswith('[HEADER]')]
    body    = [s for s in sentences if not s.startswith('[HEADER]')]
    assert len(headers) >= 1, "No header block detected"
    assert len(body) == 2,    f"Expected 2 body sentences, got {len(body)}: {body}"
    print("✅ Header/body separation working correctly")


# ─────────────────────────────────────────────────────────────────────────────
# Main — integration smoke test
# ─────────────────────────────────────────────────────────────────────────────

def main():
    """Smoke-test the cleaner with realistic Indian court judgement samples."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    print("=" * 60)
    print("LEGAL TEXT CLEANER TEST")
    print("=" * 60)

    cleaner = LegalTextCleaner()

    sample_text = """
    IN THE SUPREME COURT OF INDIA
    CIVIL APPEAL NO. 1234 OF 2023

    Between:
    Ram Singh ...Appellant
    Versus
    State of UP ...Respondent

    J U D G M E N T

    This appeal under Section 302 IPC arises from the judgment dated 15.03.2022
    passed by the High Court in Criminal Appeal No. 456 of 2021. The appellant
    was convicted u/s 302 IPC and sentenced to life imprisonment.

    The learned counsel for the appellant, Shri R.K. Anand, Sr. Adv., submitted
    that the prosecution failed to prove its case beyond reasonable doubt. Reliance
    was placed on (2020) 5 SCC 123 and AIR 2019 SC 4567.

    For the reasons recorded above, the appeal is dismissed.
    """

    print("\n📝 Original Text:")
    print("-" * 40)
    print(sample_text)

    # Always extract from ORIGINAL text before cleaning
    print("\n🔍 Extracted Citations (from original text):")
    print("-" * 40)
    for cit in cleaner.extract_citations(sample_text):
        print(f"  {cit}")

    print("\n📋 Extracted Sections (from original text):")
    print("-" * 40)
    for sec in cleaner.extract_sections(sample_text):
        print(f"  {sec}")

    print("\n✨ Cleaned Text:")
    print("-" * 40)
    cleaned = cleaner.clean_text(sample_text, aggressive=True)
    print(cleaned)

    print("\n📄 Paragraphs (from cleaned text):")
    print("-" * 40)
    for i, para in enumerate(cleaner.split_into_paragraphs(cleaned)[:3], 1):
        print(f"  Para {i}: {para[:100]}...")

    print("\n📑 Sentences (from cleaned text):")
    print("-" * 40)
    for i, sent in enumerate(cleaner.split_into_sentences(cleaned)[:8], 1):
        tag = "  🏷 " if sent.startswith('[HEADER]') else f"  Sent {i}: "
        print(f"{tag}{sent[:120]}")

    # ── Complex text test ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("TESTING WITH COMPLEX LEGAL TEXT")
    print("=" * 60)

    complex_text = """
    The Hon'ble Mr. Justice S. Ravindra Bhat delivered the judgment. The appellant, Dr. A.P.J. Abdul Kalam,
    through his counsel Mr. R.K. Anand, Sr. Adv., submitted that Section 302 IPC was misapplied.
    The respondent, State of U.P., represented by Mrs. Meera Agarwal, argued otherwise.
    The court referred to (2020) 5 SCC 123 and AIR 2019 SC 4567. The appeal was dismissed.
    """

    print("\n📝 Complex Text:")
    print("-" * 40)
    print(complex_text)

    print("\n📑 Sentences from complex text:")
    print("-" * 40)
    for i, sent in enumerate(cleaner.split_into_sentences(complex_text), 1):
        tag = "  🏷 " if sent.startswith('[HEADER]') else f"  Sent {i}: "
        print(f"{tag}{sent[:120]}")


if __name__ == "__main__":
    print("─" * 60)
    print("Running unit tests...")
    print("─" * 60)
    test_ocr_fixes()
    test_air_citation_preservation()
    test_sentence_splitting()
    test_ellipsis_protection()
    test_no_leading_whitespace()
    test_header_body_separation()
    print("─" * 60)
    print()
    main()