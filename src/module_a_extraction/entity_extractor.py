"""
Entity Extractor Module
Extracts case numbers, parties, judges, dates, and other key entities from legal texts
"""

import re
import sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
import logging
from datetime import datetime
import pandas as pd
import json

# Add parent directory to path to allow imports
sys.path.append(str(Path(__file__).resolve().parents[1]))

from preprocessing.text_cleaner import LegalTextCleaner
from preprocessing.section_extractor import SectionExtractor

logger = logging.getLogger(__name__)


class EntityExtractor:
    """
    Extract structured entities from legal texts:
    - Case numbers and citations
    - Party names (petitioner, respondent, appellant, etc.)
    - Judge names and benches
    - Dates (filing, judgment, etc.)
    - Court names
    - Act and section references
    """

    def __init__(self):
        self.text_cleaner      = LegalTextCleaner()
        self.section_extractor = SectionExtractor()

        self.patterns    = self._compile_patterns()
        self.court_names = self._load_court_names()

        self.party_indicators = {
            'petitioner': ['petitioner', 'appellant', 'plaintiff', 'applicant'],
            'respondent': ['respondent', 'defendant', 'opposite party', 'state'],
            'counsel'   : ['advocate', 'counsel', 'lawyer', 'pleader',
                           'senior advocate', 'sr. adv.'],
        }

        self.judge_titles = [
            'justice', 'mr. justice', 'ms. justice', 'dr. justice',
            "hon'ble", 'honble', 'chief justice', 'cji',
        ]

        self.stats = {
            'cases_processed'   : 0,
            'entities_extracted': 0,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Initialisation helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _compile_patterns(self) -> Dict[str, re.Pattern]:
        """Compile all regex patterns used for entity extraction."""
        patterns = {}

        # Full case number: "Criminal Appeal No. 1234 of 2023"
        patterns['case_number'] = re.compile(
            r'\b(?:Criminal|Civil|Writ|Appeal|Petition|Original|Transfer|'
            r'Reference|Review|Curative)\s+'
            r'(?:Appeal|Petition|Application|Case|Suit|Complaint)?\s*'
            r'(?:No\.?|Number)?\s*'
            r'([A-Z]?[\d/]+[-]?[\d/]*)\s+(?:of|OF)\s+(\d{4})\b',
            re.IGNORECASE,
        )

        # Short form: "CRL.A. 123/2023"
        patterns['case_number_short'] = re.compile(
            r'\b([A-Z]+\.?[A-Z]*\.?\s*(?:Appeal|Petition)?\s*No\.?\s*[\d/]+/\d{4})\b',
            re.IGNORECASE,
        )

        # FIR number: "FIR No. 123/2023"
        patterns['fir_number'] = re.compile(
            r'\bFIR\s+(?:No\.?)?\s*(\d+/\d{4})\b',
            re.IGNORECASE,
        )

        # Numeric dates: 15.03.2022 / 15/03/2022 / 15-03-2022
        patterns['date'] = re.compile(
            r'\b(\d{1,2}[/.|-]\d{1,2}[/.|-]\d{2,4})\b'
        )

        # Text dates: "15th March 2022"
        patterns['date_text'] = re.compile(
            r'\b(\d{1,2}(?:st|nd|rd|th)?\s+'
            r'(?:January|February|March|April|May|June|July|'
            r'August|September|October|November|December)\s+\d{4})\b',
            re.IGNORECASE,
        )

        # Coram line
        patterns['coram'] = re.compile(
            r'Coram\s*:\s*(.+?)(?:\n|$)',
            re.IGNORECASE,
        )

        # "Between: X Versus Y"
        patterns['between'] = re.compile(
            r'Between\s*:?\s*(.+?)(?:Versus|V\.|Vs\.|v\.)(.+?)(?:\n|$)',
            re.IGNORECASE | re.DOTALL,
        )

        # Generic "X versus Y"
        patterns['versus'] = re.compile(
            r'(.+?)\s+(?:Versus|V\.|Vs\.|v\.)\s+(.+?)(?:\n|$)',
            re.IGNORECASE,
        )

        # "judgment dated …"
        patterns['judgment_date'] = re.compile(
            r'(?:judgment|order|decree)\s+(?:dated|of|on)?\s*'
            r'(\d{1,2}[/.|-]\d{1,2}[/.|-]\d{2,4})',
            re.IGNORECASE,
        )

        # Court name in document header
        patterns['court_name'] = re.compile(
            r'\b(?:IN THE\s+)?(?:HIGH COURT|SUPREME COURT|DISTRICT COURT|'
            r'SESSIONS COURT|MAGISTRATE COURT|FAMILY COURT|CONSUMER COURT|'
            r'TRIBUNAL)\s+(?:OF\s+)?([A-Z\s]+)\b',
            re.IGNORECASE,
        )

        return patterns

    def _load_court_names(self) -> Dict[str, List[str]]:
        """Load Indian court names by tier."""
        return {
            'supreme_court': ['supreme court of india', 'supreme court'],
            'high_courts': [
                'allahabad high court', 'bombay high court', 'calcutta high court',
                'chhattisgarh high court', 'delhi high court', 'gauhati high court',
                'gujarat high court', 'himachal pradesh high court',
                'jammu and kashmir high court', 'jharkhand high court',
                'karnataka high court', 'kerala high court',
                'madhya pradesh high court', 'madras high court',
                'manipur high court', 'meghalaya high court', 'orissa high court',
                'patna high court', 'punjab and haryana high court',
                'rajasthan high court', 'sikkim high court',
                'telangana high court', 'tripura high court',
                'uttarakhand high court',
            ],
            'district_courts': [
                'district court', 'sessions court', 'chief judicial magistrate',
            ],
            'tribunals': ['cat', 'itat', 'cestat', 'nclt', 'nclat', 'drt', 'drat'],
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Individual extractors
    # ─────────────────────────────────────────────────────────────────────────

    def extract_case_number(self, text: str) -> Dict[str, Any]:
        """Extract case number, type, and filing year."""
        result: Dict[str, Any] = {
            'case_number': None,
            'case_type'  : None,
            'filing_year': None,
            'raw_match'  : None,
        }

        match = self.patterns['case_number'].search(text)
        if match:
            result['case_number'] = match.group(0).strip()
            result['raw_match']   = match.group(0)
            if len(match.groups()) >= 2:
                result['filing_year'] = match.group(2)
            lower = match.group(0).lower()
            if 'criminal' in lower:
                result['case_type'] = 'criminal'
            elif 'civil' in lower:
                result['case_type'] = 'civil'
            elif 'writ' in lower:
                result['case_type'] = 'writ'
            return result

        # Short format fallback
        match = self.patterns['case_number_short'].search(text)
        if match:
            result['case_number'] = match.group(1).strip()
            result['raw_match']   = match.group(1)
            year_m = re.search(r'/(\d{4})', match.group(1))
            if year_m:
                result['filing_year'] = year_m.group(1)

        return result

    def extract_parties(self, text: str) -> Dict[str, Any]:
        """Extract petitioner / respondent names and counsel information."""
        result: Dict[str, Any] = {
            'petitioners': [],
            'respondents': [],
            'counsels'   : [],
            'raw_text'   : None,
        }

        match = self.patterns['between'].search(text)
        if match:
            result['raw_text']    = match.group(0)
            result['petitioners'] = self._split_parties(match.group(1).strip())
            result['respondents'] = self._split_parties(match.group(2).strip())
            result['counsels']    = self._extract_counsels(text)
            return result

        match = self.patterns['versus'].search(text)
        if match:
            result['raw_text']    = match.group(0)
            result['petitioners'] = self._split_parties(match.group(1).strip())
            result['respondents'] = self._split_parties(match.group(2).strip())

        result['counsels'] = self._extract_counsels(text)
        return result

    def _split_parties(self, parties_text: str) -> List[str]:
        """Split a raw party string into individual names."""
        parties_text = re.sub(r'^.*?\.\.\.', '', parties_text)
        parties_text = re.sub(r'^and\s+', '', parties_text, flags=re.IGNORECASE)
        parties = re.split(r'\s+[&,]\s+|\s+and\s+', parties_text)
        cleaned = []
        for party in parties:
            party = party.strip()
            if len(party) > 2:
                party = re.sub(r'\s*\.\.\.[A-Za-z]+\s*$', '', party)
                party = re.sub(r'\s+and$', '', party, flags=re.IGNORECASE)
                cleaned.append(party.strip())
        return cleaned if cleaned else [parties_text.strip()]

    def _extract_counsels(self, text: str) -> List[Dict]:
        """Extract counsel / lawyer information."""
        counsels = []
        counsel_patterns = [
            r'(?:Counsel|Advocate|Lawyer)s?\s+(?:for|appearing for|on behalf of)?\s*:?\s*(.+?)(?:\n|$)',
            r'(?:For|On behalf of)\s+(?:Petitioner|Respondent|Appellant)\s*:?\s*(.+?)(?:\n|$)',
            r'(?:Mr\.|Ms\.|Mrs\.|Dr\.|Shri|Smt\.)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s*(?:Advocate|Counsel)',
        ]
        for pattern in counsel_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                lower  = match.group(0).lower()
                party  = 'unknown'
                if 'petitioner' in lower or 'appellant' in lower:
                    party = 'petitioner'
                elif 'respondent' in lower or 'defendant' in lower:
                    party = 'respondent'
                counsels.append({
                    'name'    : match.group(0).strip(),
                    'party'   : party,
                    'raw_text': match.group(0).strip(),
                })
        return counsels

    def extract_judges(self, text: str) -> Dict[str, Any]:
        """Extract judge names, bench size, and authoring judge."""
        result: Dict[str, Any] = {
            'judges'        : [],
            'bench_strength': 0,
            'coram'         : None,
            'author'        : None,
        }

        coram_match = self.patterns['coram'].search(text)
        if coram_match:
            coram_text      = coram_match.group(1).strip()
            result['coram'] = coram_text
            for judge in re.split(r'[,&]|\s+and\s+', coram_text):
                judge = judge.strip()
                if len(judge) > 5:
                    clean = self._clean_judge_name(judge)
                    if clean:
                        result['judges'].append({
                            'full_name' : judge,
                            'clean_name': clean,
                            'title'     : self._extract_judge_title(judge),
                        })

        if not result['judges']:
            for pattern in [
                r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s*J\.?\s*$',
                r'JUDGE\s*\(?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\)?',
            ]:
                match = re.search(pattern, text, re.MULTILINE)
                if match:
                    name = match.group(1).strip()
                    result['judges'].append({
                        'full_name' : name,
                        'clean_name': name,
                        'title'     : 'Justice',
                    })
                    result['author'] = name
                    break

        result['bench_strength'] = len(result['judges'])
        return result

    def _clean_judge_name(self, judge_text: str) -> Optional[str]:
        """Strip titles from a judge name string."""
        for title in self.judge_titles:
            judge_text = re.sub(re.escape(title), '', judge_text, flags=re.IGNORECASE)
        judge_text = re.sub(r"(?:Hon'?ble|Honourable)\s+", '', judge_text, flags=re.IGNORECASE)
        judge_text = re.sub(r'\s+', ' ', judge_text).strip()
        return judge_text if judge_text else None

    def _extract_judge_title(self, judge_text: str) -> str:
        """Return the first matching title found in the text."""
        for title in self.judge_titles:
            if title.lower() in judge_text.lower():
                return title
        return 'Justice'

    def extract_dates(self, text: str) -> Dict[str, Any]:
        """Extract all dates; identify judgment date where possible."""
        result: Dict[str, Any] = {
            'filing_date'  : None,
            'judgment_date': None,
            'order_date'   : None,
            'all_dates'    : [],
        }

        all_dates = []
        for m in self.patterns['date'].finditer(text):
            all_dates.append({'date': m.group(1), 'format': 'numeric', 'position': m.start()})
        for m in self.patterns['date_text'].finditer(text):
            all_dates.append({'date': m.group(1), 'format': 'text', 'position': m.start()})

        all_dates.sort(key=lambda x: x['position'])

        if all_dates:
            result['all_dates']     = [d['date'] for d in all_dates]
            result['judgment_date'] = all_dates[-1]['date']

        jm = self.patterns['judgment_date'].search(text)
        if jm:
            result['judgment_date'] = jm.group(1)

        return result

    def extract_court(self, text: str) -> Dict[str, Any]:
        """Extract court name, type, and location from document header."""
        result: Dict[str, Any] = {
            'court_name': None,
            'court_type': None,
            'bench'     : None,
            'location'  : None,
        }

        first_lines = '\n'.join(text.split('\n')[:20])
        match = self.patterns['court_name'].search(first_lines)
        if match:
            court_text          = match.group(0).strip()
            result['court_name'] = court_text
            lower = court_text.lower()
            if 'supreme court' in lower:
                result['court_type'] = 'supreme_court'
            elif 'high court' in lower:
                result['court_type'] = 'high_court'
            elif 'district court' in lower or 'sessions court' in lower:
                result['court_type'] = 'district_court'
            elif 'tribunal' in lower:
                result['court_type'] = 'tribunal'
            else:
                result['court_type'] = 'other'

            loc_m = re.search(
                r'(?:COURT OF|AT)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)', court_text
            )
            if loc_m:
                result['location'] = loc_m.group(1).strip()

        return result

    def extract_fir(self, text: str) -> Dict[str, Any]:
        """Extract FIR number, year, and police station."""
        result: Dict[str, Any] = {
            'fir_number'    : None,
            'police_station': None,
            'year'          : None,
        }

        match = self.patterns['fir_number'].search(text)
        if match:
            result['fir_number'] = match.group(1)
            year_m = re.search(r'/(\d{4})', match.group(1))
            if year_m:
                result['year'] = year_m.group(1)

            ctx_start = max(0, match.start() - 100)
            ctx_end   = min(len(text), match.end() + 100)
            ps_m = re.search(
                r'(?:Police Station|P\.?S\.?)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
                text[ctx_start:ctx_end],
                re.IGNORECASE,
            )
            if ps_m:
                result['police_station'] = ps_m.group(1).strip()

        return result

    # ─────────────────────────────────────────────────────────────────────────
    # Master extractor
    # ─────────────────────────────────────────────────────────────────────────

    def extract_all(self, text: str) -> Dict[str, Any]:
        """
        Run all individual extractors and return a unified result dict.

        DESIGN RULE — what to extract from original vs cleaned text:

        ┌─────────────────────────┬───────────────────────────────────────────┐
        │ Extractor               │ Text source                               │
        ├─────────────────────────┼───────────────────────────────────────────┤
        │ sections (IPC/CrPC/CPC) │ ORIGINAL — clean_text() expands "IPC" to  │
        │                         │ "Indian Penal Code", breaking all patterns │
        │                         │ that look for the abbreviation "IPC".      │
        │ All other extractors    │ CLEANED — normalised whitespace / OCR      │
        │                         │ fixes make dates, names, case numbers      │
        │                         │ easier to match reliably.                  │
        └─────────────────────────┴───────────────────────────────────────────┘

        WHY the original text is used for sections:
            LegalTextCleaner expands abbreviations such as:
                "IPC"  → "Indian Penal Code"
                "CrPC" → "Code of Criminal Procedure"
                "CPC"  → "Code of Civil Procedure"
            SectionExtractor's patterns all look for the short-form abbreviations
            (e.g. r'...\\s+IPC\\b').  Running them on expanded text means zero
            matches — every IPC/CrPC/CPC section silently disappears.

            The same principle is already established in text_cleaner.py:
                citations = cleaner.extract_citations(raw_text)   # before cleaning
                cleaned   = cleaner.clean_text(raw_text, ...)

        FIX (Bug from previous version):
            Old code passed cleaned_text to extract_all_sections() → 0 IPC results.
            New code passes the original text to extract_all_sections().
        """
        self.stats['cases_processed'] += 1

        # Clean text for structural extractors (whitespace, OCR, formatting)
        cleaned_text = self.text_cleaner.clean_text(text)

        # ── Section extraction: MUST use original text ─────────────────────────
        # Reason: clean_text() expands "IPC" → "Indian Penal Code", which breaks
        # every pattern in SectionExtractor that matches the abbreviation "IPC".
        sections_by_category = self.section_extractor.extract_all_sections(text)

        # Flat list of all section dicts across all categories (for easy counting)
        sections_flat: List[Dict] = []
        for category, items in sections_by_category.items():
            for item in items:
                item_copy = dict(item)
                item_copy['category'] = category
                sections_flat.append(item_copy)

        result: Dict[str, Any] = {
            'case_number'  : self.extract_case_number(cleaned_text),
            'parties'      : self.extract_parties(cleaned_text),
            'judges'       : self.extract_judges(cleaned_text),
            'dates'        : self.extract_dates(cleaned_text),
            'court'        : self.extract_court(cleaned_text),
            'fir'          : self.extract_fir(cleaned_text),
            'sections'     : sections_by_category,   # grouped dict by category
            'sections_flat': sections_flat,           # flat list for counting
        }

        entity_count = (
            len(result['parties']['petitioners'])
            + len(result['parties']['respondents'])
            + len(result['judges']['judges'])
            + len(result['dates']['all_dates'])
            + len(sections_flat)
        )
        self.stats['entities_extracted'] += entity_count

        return result

    def extract_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Extract entities from a list of texts."""
        return [self.extract_all(t) for t in texts]

    def to_dataframe(self, texts: List[str]) -> pd.DataFrame:
        """
        Extract entities from all texts and return a flat DataFrame.

        NOTE: num_sections uses len(result['sections_flat']) — a plain list —
        not len(result['sections']) which is a dict of 6 category keys and
        would always return 6.
        """
        results     = self.extract_batch(texts)
        flat_records = []

        for i, result in enumerate(results):
            record = {
                'document_id'   : i,
                'case_number'   : result['case_number']['case_number'],
                'case_type'     : result['case_number']['case_type'],
                'filing_year'   : result['case_number']['filing_year'],
                'petitioners'   : '; '.join(result['parties']['petitioners']),
                'respondents'   : '; '.join(result['parties']['respondents']),
                'counsels'      : '; '.join(c['name'] for c in result['parties']['counsels']),
                'judges'        : '; '.join(j['clean_name'] for j in result['judges']['judges']),
                'bench_strength': result['judges']['bench_strength'],
                'judgment_date' : result['dates']['judgment_date'],
                'court_name'    : result['court']['court_name'],
                'court_type'    : result['court']['court_type'],
                'fir_number'    : result['fir']['fir_number'],
                'num_sections'  : len(result['sections_flat']),
            }
            flat_records.append(record)

        return pd.DataFrame(flat_records)

    def get_statistics(self) -> Dict[str, Any]:
        """Return running extraction statistics."""
        return dict(self.stats)


# ─────────────────────────────────────────────────────────────────────────────
# Unit tests
# ─────────────────────────────────────────────────────────────────────────────

def run_tests():
    print("─" * 60)
    print("Running unit tests...")
    print("─" * 60)

    extractor = EntityExtractor()

    sample = """
    IN THE SUPREME COURT OF INDIA
    CRIMINAL APPEAL NO. 1234 OF 2023

    Between:
    Ram Singh ...Appellant
    Versus
    State of Uttar Pradesh ...Respondent

    Coram: HON'BLE MR. JUSTICE SANJAY KISHAN KAUL, HON'BLE MR. JUSTICE M.M. SUNDRESH

    This appeal under Section 302 IPC arises from the judgment dated 15.03.2022.
    The accused was also charged under Section 498A IPC and u/s 307 IPC.
    FIR No. 123/2023 was registered at Police Station Civil Lines.
    """

    result = extractor.extract_all(sample)

    # Test 1 — case number
    assert result['case_number']['case_number'] is not None, \
        "❌ Case number not extracted"
    print("✅ Case number extraction working")

    # Test 2 — parties
    assert len(result['parties']['petitioners']) > 0, "❌ No petitioners extracted"
    assert len(result['parties']['respondents']) > 0, "❌ No respondents extracted"
    print("✅ Party extraction working")

    # Test 3 — judges
    assert result['judges']['bench_strength'] >= 2, \
        f"❌ Expected ≥2 judges, got {result['judges']['bench_strength']}"
    print("✅ Judge extraction working")

    # Test 4 — dates
    assert result['dates']['judgment_date'] is not None, \
        "❌ Judgment date not extracted"
    print("✅ Date extraction working")

    # Test 5 — sections dict structure
    assert isinstance(result['sections'], dict), \
        f"❌ result['sections'] should be dict, got {type(result['sections'])}"
    assert 'ipc' in result['sections'], \
        "❌ 'ipc' key missing from sections dict"
    print("✅ Sections dict structure correct")

    # Test 6 — IPC sections extracted from ORIGINAL text (the core fix)
    # WHY: clean_text() expands "IPC" → "Indian Penal Code", breaking all
    # SectionExtractor patterns. We now pass original text to extract_all_sections().
    ipc_nums = {s['section_number'] for s in result['sections']['ipc']}
    assert '302' in ipc_nums, (
        f"❌ Section 302 IPC not found.\n"
        f"   IPC sections found: {ipc_nums}\n"
        f"   This means section extraction received cleaned text (with 'Indian Penal Code')\n"
        f"   instead of original text (with 'IPC'). Check extract_all() in entity_extractor."
    )
    assert '498A' in ipc_nums, f"❌ Section 498A not found. Found: {ipc_nums}"
    assert '307'  in ipc_nums, f"❌ Section 307 not found.  Found: {ipc_nums}"
    print(f"✅ IPC section extraction working — found: {sorted(ipc_nums)}")

    # Test 7 — sections_flat is a non-empty list
    assert isinstance(result['sections_flat'], list), \
        f"❌ sections_flat should be list, got {type(result['sections_flat'])}"
    assert len(result['sections_flat']) > 0, "❌ sections_flat is empty"
    print(f"✅ sections_flat list working — {len(result['sections_flat'])} total sections")

    # Test 8 — FIR extraction
    assert result['fir']['fir_number'] is not None, "❌ FIR number not extracted"
    print("✅ FIR extraction working")

    # Test 9 — to_dataframe
    df = extractor.to_dataframe([sample, sample])
    assert df.shape[0] == 2, f"❌ DataFrame should have 2 rows, got {df.shape[0]}"
    assert 'num_sections' in df.columns, "❌ 'num_sections' column missing"
    assert df['num_sections'].iloc[0] > 0, \
        f"❌ num_sections is 0 — sections_flat may be empty"
    print(f"✅ to_dataframe working — num_sections={df['num_sections'].iloc[0]}")

    # Test 10 — statistics
    stats = extractor.get_statistics()
    assert stats['cases_processed'] > 0, "❌ cases_processed not incremented"
    print("✅ Statistics tracking working")

    print("─" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    print("=" * 60)
    print("ENTITY EXTRACTOR TEST")
    print("=" * 60)

    run_tests()

    extractor = EntityExtractor()

    test_text = """
    IN THE SUPREME COURT OF INDIA
    CRIMINAL APPEAL NO. 1234 OF 2023

    Between:
    Ram Singh S/o Shyam Singh, Resident of Delhi ...Appellant
    Versus
    State of Uttar Pradesh through SHO Police Station Civil Lines ...Respondent

    Coram: HON'BLE MR. JUSTICE SANJAY KISHAN KAUL, HON'BLE MR. JUSTICE M.M. SUNDRESH

    JUDGMENT

    This appeal under Section 302 IPC arises from the judgment dated 15.03.2022
    passed by the High Court of Judicature at Allahabad in Criminal Appeal No. 456 of 2021.

    The appellant was convicted u/s 302 IPC and sentenced to life imprisonment.

    For the appellant: Mr. R.K. Anand, Sr. Adv.
    For the respondent: Mrs. Meera Agarwal, Adv.

    FIR No. 123/2023 was registered at Police Station Civil Lines, Lucknow.

    For the reasons recorded above, the appeal is dismissed.

    (SANJAY KISHAN KAUL)
    JUDGE

    (M.M. SUNDRESH)
    JUDGE
    """

    print("\n📝 Test Text:")
    print("-" * 40)
    print(test_text[:500], "...")

    print("\n🔍 Extracting all entities...")
    result = extractor.extract_all(test_text)

    print("\n📋 Extracted Entities:")
    print("-" * 40)

    print("\n⚖️  Case Number:")
    for k, v in result['case_number'].items():
        if v:
            print(f"  {k}: {v}")

    print("\n👥 Parties:")
    print(f"  Petitioners : {result['parties']['petitioners']}")
    print(f"  Respondents : {result['parties']['respondents']}")
    print(f"  Counsels    : {[c['name'][:60] for c in result['parties']['counsels']]}")

    print("\n👨‍⚖️  Judges:")
    for j in result['judges']['judges']:
        print(f"  • {j['full_name']}  →  {j['clean_name']}")
    print(f"  Bench strength: {result['judges']['bench_strength']}")

    print("\n📅 Dates:")
    print(f"  Judgment date : {result['dates']['judgment_date']}")
    print(f"  All dates     : {result['dates']['all_dates']}")

    print("\n🏛️  Court:")
    for k, v in result['court'].items():
        if v:
            print(f"  {k}: {v}")

    print("\n📄 FIR:")
    if result['fir']['fir_number']:
        print(f"  FIR Number    : {result['fir']['fir_number']}")
        print(f"  Police Station: {result['fir']['police_station']}")

    print("\n📚 Sections Found (by category):")
    for category, items in result['sections'].items():
        if items:
            print(f"  [{category.upper()}]")
            for item in items:
                display = item.get('full_match') or item.get('act', '')
                print(f"    • {display}")
    print(f"\n  Total sections: {len(result['sections_flat'])}")

    print(f"\n📊 Statistics: {extractor.get_statistics()}")

    # Batch / DataFrame demo
    print("\n" + "=" * 60)
    print("BATCH PROCESSING TEST")
    print("=" * 60)

    df = extractor.to_dataframe([test_text, test_text])
    print(f"\nDataFrame shape: {df.shape}")
    print("\nKey columns:")
    print(df[['case_number', 'petitioners', 'respondents',
              'judges', 'num_sections']].to_string())


if __name__ == "__main__":
    main()