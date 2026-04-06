"""
Section Extractor Module
Extracts and categorizes legal sections (IPC, CrPC, CPC, etc.) from text
"""

import re
from typing import List, Dict, Optional, Tuple, Set
import pandas as pd
from pathlib import Path
import json
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)


class SectionExtractor:
    """
    Extract and categorize legal sections from Indian legal documents.
    Handles IPC, CrPC, CPC, Constitution articles, and special acts.
    """

    def __init__(self):
        # Load all reference dictionaries
        self.ipc_sections         = self._load_ipc_sections()
        self.crpc_sections        = self._load_crpc_sections()
        self.cpc_sections         = self._load_cpc_sections()
        self.constitution_articles = self._load_constitution_articles()

        # Special acts — name → regex pattern
        self.special_acts = {
            'NDPS'                  : r'NDPS Act|Narcotic Drugs and Psychotropic Substances Act',
            'UAPA'                  : r'UAPA|Unlawful Activities \(Prevention\) Act',
            'PMLA'                  : r'PMLA|Prevention of Money Laundering Act',
            'SC/ST Act'             : r'SC/ST Act|Scheduled Castes and Scheduled Tribes \(Prevention of Atrocities\) Act',
            'Dowry Act'             : r'Dowry Prohibition Act',
            'Protection of Children': r'POCSO|Protection of Children from Sexual Offences Act',
            'I-T Act'               : r'Income Tax Act|I\.T\. Act',
            'GST Act'               : r'GST Act|Central Goods and Services Tax Act',
            'Companies Act'         : r'Companies Act',
            'NI Act'                : r'N\.I\. Act|Negotiable Instruments Act',
        }

        # Compile act patterns for fast matching
        self.patterns = self._compile_patterns()

        # Section reference patterns — (regex, pattern_type)
        # Order matters: more specific patterns come first
        self.section_ref_patterns = [
            # "Section 302 IPC"  /  "Sec 302 CrPC"
            (r'(?:Section|Sec|S)\.?\s*(\d+[A-Za-z]?)\s+(IPC|CrPC|CPC)', 'specific'),
            # "IPC Section 302"  /  "CrPC Sec 438"
            (r'(IPC|CrPC|CPC)\s+(?:Section|Sec|S)\.?\s*(\d+[A-Za-z]?)', 'specific_rev'),
            # "u/s 302 IPC"
            (r'u/s\s*(\d+[A-Za-z]?)\s+(IPC|CrPC|CPC)', 'us'),
            # "Article 21"  /  "Art 14"
            (r'(?:Article|Art)\.?\s*(\d+[A-Za-z]?)', 'article'),
            # "Order 7 Rule 11"  /  "O.7 R.11"
            (r'(?:Order|O)\.?\s*(\d+)\s+(?:Rule|R)\.?\s*(\d+)', 'order_rule'),
            # Generic: "Section 302"  (catch-all, must be last)
            (r'(?:Section|Sec|S)\.?\s*(\d+[A-Za-z]?)', 'generic'),
        ]

    # ─────────────────────────────────────────────────────────────────────────
    # Reference data loaders
    # ─────────────────────────────────────────────────────────────────────────

    def _load_ipc_sections(self) -> Dict[str, str]:
        """IPC sections with short descriptions."""
        return {
            '302' : 'Punishment for murder',
            '304' : 'Punishment for culpable homicide not amounting to murder',
            '304A': 'Causing death by negligence',
            '304B': 'Dowry death',
            '306' : 'Abetment of suicide',
            '307' : 'Attempt to murder',
            '308' : 'Attempt to commit culpable homicide',
            '309' : 'Attempt to commit suicide',
            '320' : 'Grievous hurt',
            '323' : 'Punishment for voluntarily causing hurt',
            '324' : 'Voluntarily causing hurt by dangerous weapons',
            '325' : 'Punishment for voluntarily causing grievous hurt',
            '326' : 'Voluntarily causing grievous hurt by dangerous weapons',
            '354' : 'Assault or criminal force to woman with intent to outrage her modesty',
            '354A': 'Sexual harassment',
            '354B': 'Assault or use of criminal force to woman with intent to disrobe',
            '354C': 'Voyeurism',
            '354D': 'Stalking',
            '363' : 'Punishment for kidnapping',
            '364' : 'Kidnapping for murder',
            '365' : 'Kidnapping with intent to confine person',
            '366' : 'Kidnapping/abducting woman to compel marriage',
            '376' : 'Punishment for rape',
            '376A': 'Causing death or persistent vegetative state of rape victim',
            '376B': 'Sexual intercourse by husband during separation',
            '376C': 'Sexual intercourse by person in authority',
            '376D': 'Gang rape',
            '377' : 'Unnatural offences',
            '378' : 'Theft',
            '379' : 'Punishment for theft',
            '380' : 'Theft in dwelling house',
            '381' : 'Theft by clerk or servant',
            '382' : 'Theft after preparation to cause death',
            '383' : 'Extortion',
            '384' : 'Punishment for extortion',
            '385' : 'Putting person in fear of injury to commit extortion',
            '392' : 'Punishment for robbery',
            '393' : 'Attempt to commit robbery',
            '394' : 'Voluntarily causing hurt in committing robbery',
            '395' : 'Punishment for dacoity',
            '396' : 'Dacoity with murder',
            '397' : 'Robbery or dacoity with attempt to cause death',
            '398' : 'Attempt to commit robbery/dacoity when armed',
            '399' : 'Making preparation to commit dacoity',
            '400' : 'Punishment for belonging to gang of dacoits',
            '403' : 'Dishonest misappropriation of property',
            '405' : 'Criminal breach of trust',
            '406' : 'Punishment for criminal breach of trust',
            '409' : 'Criminal breach of trust by public servant',
            '415' : 'Cheating',
            '420' : 'Cheating and dishonestly inducing delivery of property',
            '498A': 'Husband or relative subjecting wife to cruelty',
            '499' : 'Defamation',
            '500' : 'Punishment for defamation',
            '503' : 'Criminal intimidation',
            '506' : 'Punishment for criminal intimidation',
            '509' : 'Word/gesture intended to insult modesty of woman',
        }

    def _load_crpc_sections(self) -> Dict[str, str]:
        """CrPC sections with short descriptions."""
        return {
            '41'  : 'When police may arrest without warrant',
            '46'  : 'Arrest how made',
            '50'  : 'Person arrested to be informed of grounds',
            '57'  : 'Person arrested not to be detained more than 24 hours',
            '91'  : 'Summons to produce document',
            '93'  : 'When search warrant may be issued',
            '154' : 'Information in cognizable cases (FIR)',
            '155' : 'Information in non-cognizable cases',
            '156' : 'Police officer power to investigate cognizable case',
            '161' : 'Examination of witnesses by police',
            '164' : 'Recording of confessions and statements',
            '167' : 'Procedure when investigation cannot be completed in 24 hours',
            '173' : 'Report of police officer on completion of investigation',
            '190' : 'Cognizance of offences by Magistrates',
            '200' : 'Examination of complainant',
            '204' : 'Issue of process',
            '207' : 'Supply to accused of copy of police report',
            '209' : 'Commitment of case to Court of Session',
            '227' : 'Discharge',
            '228' : 'Framing of charge',
            '235' : 'Judgment of acquittal or conviction',
            '239' : 'When accused shall be discharged',
            '240' : 'Framing of charge',
            '300' : 'Person once convicted or acquitted not to be tried for same offence',
            '311' : 'Power to summon material witness',
            '313' : 'Power to examine the accused',
            '319' : 'Power to proceed against other persons appearing guilty',
            '320' : 'Compounding of offences',
            '321' : 'Withdrawal from prosecution',
            '357' : 'Order to pay compensation',
            '357A': 'Victim compensation scheme',
            '374' : 'Appeals from convictions',
            '378' : 'Appeal in case of acquittal',
            '386' : 'Powers of appellate court',
            '389' : 'Suspension of sentence pending appeal',
            '397' : 'Calling for records to exercise powers of revision',
            '401' : "High Court's powers of revision",
            '407' : 'Power of High Court to transfer cases and appeals',
            '428' : 'Period of detention undergone to be set off against sentence',
            '432' : 'Power to suspend or remit sentences',
            '433' : 'Power to commute sentence',
            '433A': 'Restriction on powers of remission or commutation',
            '436' : 'In what cases bail to be taken',
            '436A': 'Maximum period for which undertrial prisoner can be detained',
            '437' : 'When bail may be taken in non-bailable offence',
            '438' : 'Direction for grant of anticipatory bail',
            '439' : 'Special powers of High Court or Sessions Court regarding bail',
            '440' : 'Amount of bond and reduction thereof',
            '441' : 'Bond of accused and sureties',
            '446' : 'Procedure when bond has been forfeited',
        }

    def _load_cpc_sections(self) -> Dict[str, str]:
        """CPC key sections and Orders with descriptions."""
        return {
            # Sections
            '9'  : 'Courts to try all civil suits unless barred',
            '10' : 'Stay of suit',
            '11' : 'Res judicata',
            '15' : 'Court in which suits to be instituted',
            '20' : 'Other suits — where defendants reside or cause of action arises',
            '24' : 'General power of transfer and withdrawal',
            '26' : 'Institution of suits',
            '33' : 'Judgment and decree',
            '34' : 'Interest',
            '35' : 'Costs',
            '47' : 'Questions to be determined by court executing decree',
            '51' : 'Power of court to enforce execution',
            '60' : 'Property liable to attachment and sale',
            # Key Orders
            'Order 1 Rule 10' : 'Addition of parties',
            'Order 6 Rule 17' : 'Amendment of pleadings',
            'Order 7 Rule 11' : 'Rejection of plaint',
            'Order 8 Rule 1'  : 'Written statement',
            'Order 8 Rule 6A' : 'Counter-claim',
            'Order 9 Rule 13' : 'Setting aside decree ex parte',
            'Order 14 Rule 1' : 'Framing of issues',
            'Order 17 Rule 1' : 'Court may grant time and adjourn hearing',
            'Order 20 Rule 6' : 'Contents of decree',
            'Order 21 Rule 90': 'Application to set aside sale on ground of irregularity',
            'Order 22 Rule 4' : 'Procedure in case of death of one of several defendants',
            'Order 23 Rule 1' : 'Withdrawal of suit',
            'Order 23 Rule 3' : 'Compromise of suit',
            'Order 39 Rule 1' : 'Cases in which temporary injunction may be granted',
            'Order 39 Rule 2' : 'Injunction to restrain repetition or continuance of breach',
            'Order 41 Rule 1' : 'Form of appeal',
            'Order 41 Rule 23': 'Remand of case by appellate court',
            'Order 47 Rule 1' : 'Application for review of judgment',
        }

    def _load_constitution_articles(self) -> Dict[str, str]:
        """Constitution of India articles with descriptions."""
        return {
            '12'  : 'Definition of State',
            '13'  : 'Laws inconsistent with fundamental rights',
            '14'  : 'Equality before law',
            '15'  : 'Prohibition of discrimination',
            '16'  : 'Equality of opportunity in public employment',
            '17'  : 'Abolition of Untouchability',
            '19'  : 'Protection of freedom of speech etc.',
            '20'  : 'Protection in respect of conviction for offences',
            '21'  : 'Protection of life and personal liberty',
            '21A' : 'Right to education',
            '22'  : 'Protection against arrest and detention',
            '23'  : 'Prohibition of traffic in human beings',
            '24'  : 'Prohibition of employment of children in factories',
            '25'  : 'Freedom of conscience and religion',
            '26'  : 'Freedom to manage religious affairs',
            '29'  : 'Protection of interests of minorities',
            '30'  : 'Right of minorities to establish educational institutions',
            '32'  : 'Remedies for enforcement of fundamental rights',
            '38'  : 'State to secure social order for welfare',
            '39'  : 'Certain principles of policy to be followed by State',
            '39A' : 'Equal justice and free legal aid',
            '44'  : 'Uniform civil code',
            '51A' : 'Fundamental duties',
            '72'  : 'Power of President to grant pardons',
            '73'  : 'Extent of executive power of Union',
            '74'  : 'Council of Ministers to aid and advise President',
            '105' : 'Powers and privileges of Parliament members',
            '112' : 'Annual financial statement',
            '123' : 'Power of President to promulgate Ordinances',
            '124' : 'Establishment of Supreme Court',
            '129' : 'Supreme Court to be a court of record',
            '131' : 'Original jurisdiction of Supreme Court',
            '132' : 'Appellate jurisdiction of Supreme Court (constitutional)',
            '133' : 'Appellate jurisdiction of Supreme Court (civil)',
            '134' : 'Appellate jurisdiction of Supreme Court (criminal)',
            '136' : 'Special leave to appeal by the Supreme Court',
            '137' : 'Review of judgments by the Supreme Court',
            '141' : 'Law declared by Supreme Court binding on all courts',
            '142' : 'Enforcement of decrees and orders of Supreme Court',
            '143' : 'Power of President to consult Supreme Court',
            '144' : 'Civil and judicial authorities to act in aid of Supreme Court',
            '145' : 'Rules of Court',
            '148' : 'Comptroller and Auditor-General of India',
            '161' : 'Power of Governor to grant pardons',
            '163' : 'Council of Ministers to aid and advise Governor',
            '214' : 'High Courts for States',
            '215' : 'High Courts to be courts of record',
            '216' : 'Constitution of High Courts',
            '217' : 'Appointment of Judges of High Court',
            '219' : 'Oath by Judges of High Courts',
            '222' : 'Transfer of a Judge from one High Court to another',
            '224' : 'Appointment of additional and acting Judges',
            '225' : 'Jurisdiction of existing High Courts',
            '226' : 'Power of High Courts to issue writs',
            '227' : 'Power of superintendence over all courts by High Court',
            '228' : 'Transfer of certain cases to High Court',
            '233' : 'Appointment of district judges',
            '235' : 'Control over subordinate courts',
            '239' : 'Administration of Union territories',
            '239AA': 'Special provisions with respect to Delhi',
            '245' : 'Extent of laws made by Parliament and State Legislatures',
            '246' : 'Subject-matter of laws made by Parliament and States',
            '248' : 'Residuary powers of legislation',
            '254' : 'Inconsistency between laws made by Parliament and States',
            '256' : 'Obligation of States and the Union',
            '262' : 'Adjudication of inter-State river disputes',
            '265' : 'Taxes not to be imposed save by authority of law',
            '280' : 'Finance Commission',
            '300' : 'Suits and proceedings',
            '300A': 'Persons not to be deprived of property without authority of law',
            '301' : 'Freedom of trade, commerce and intercourse',
            '309' : 'Recruitment and conditions of service',
            '311' : 'Dismissal or removal from civil service',
            '315' : 'Public Service Commissions',
            '320' : 'Functions of Public Service Commissions',
            '323A': 'Administrative tribunals',
            '324' : 'Superintendence and control of elections',
            '326' : 'Elections on basis of adult suffrage',
            '330' : 'Reservation of seats for SC/ST in Lok Sabha',
            '332' : 'Reservation of seats for SC/ST in State Assemblies',
            '338' : 'National Commission for Scheduled Castes',
            '338A': 'National Commission for Scheduled Tribes',
            '341' : 'Scheduled Castes',
            '342' : 'Scheduled Tribes',
            '343' : 'Official language of the Union',
            '352' : 'Proclamation of Emergency',
            '356' : 'Failure of constitutional machinery in States (President Rule)',
            '360' : 'Financial Emergency',
            '365' : 'Effect of failure to comply with Union directions',
            '368' : 'Power of Parliament to amend the Constitution',
            '370' : 'Temporary provisions with respect to Jammu and Kashmir',
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Pattern compilation
    # ─────────────────────────────────────────────────────────────────────────

    def _compile_patterns(self) -> Dict[str, re.Pattern]:
        """
        Pre-compile regex patterns for all special acts.
        WHY: Compiling once at init is much faster than recompiling on every
        call to extract_special_acts() — especially on large document batches.
        """
        compiled = {}
        for act_name, pattern_str in self.special_acts.items():
            compiled[act_name] = re.compile(pattern_str, re.IGNORECASE)
        return compiled

    # ─────────────────────────────────────────────────────────────────────────
    # Public extraction API
    # ─────────────────────────────────────────────────────────────────────────

    def extract_all_sections(self, text: str) -> Dict[str, List[Dict]]:
        """
        Master extractor: runs all individual extractors and returns results
        grouped by category.

        Returns a dict with keys:
            'ipc'          → list of IPC section dicts
            'crpc'         → list of CrPC section dicts
            'cpc'          → list of CPC section / order dicts
            'constitution' → list of Constitution article dicts
            'special_acts' → list of special act dicts
            'generic'      → list of any remaining section refs not categorized
        """
        if not isinstance(text, str) or not text.strip():
            return {k: [] for k in ['ipc', 'crpc', 'cpc', 'constitution', 'special_acts', 'generic']}

        return {
            'ipc'          : self.extract_ipc_sections(text),
            'crpc'         : self.extract_crpc_sections(text),
            'cpc'          : self.extract_cpc_sections(text),
            'constitution' : self.extract_constitution_articles(text),
            'special_acts' : self.extract_special_acts(text),
            'generic'      : self.extract_generic_sections(text),
        }

    def extract_ipc_sections(self, text: str) -> List[Dict]:
        """
        Extract IPC section references from text.

        Matches patterns like:
            "Section 302 IPC", "IPC Section 376", "u/s 302 IPC",
            "302 IPC", "Sec. 498A IPC"

        Each result dict has:
            section_number, description, full_match, context
        """
        if not isinstance(text, str):
            return []

        results = []
        seen: Set[str] = set()

        # Pattern 1: "Section X IPC" and variants
        for pattern in [
            r'(?:Section|Sec|S)\.?\s*(\d+[A-Za-z]?)\s+IPC',
            r'IPC\s+(?:Section|Sec|S)\.?\s*(\d+[A-Za-z]?)',
            r'u/s\s*(\d+[A-Za-z]?)\s+IPC',
            r'(\d+[A-Za-z]?)\s+IPC',          # bare "302 IPC"
        ]:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                # Last group is always the section number
                section_num = match.group(match.lastindex).strip().upper()
                key = f"IPC_{section_num}"
                if key in seen:
                    continue
                seen.add(key)

                results.append({
                    'act'           : 'IPC',
                    'section_number': section_num,
                    'description'   : self.ipc_sections.get(section_num, 'Description not available'),
                    'full_match'    : match.group(0),
                    'context'       : self._get_context(text, match.start()),
                    'is_known'      : section_num in self.ipc_sections,
                })

        return results

    def extract_crpc_sections(self, text: str) -> List[Dict]:
        """
        Extract CrPC section references.

        Matches: "Section 437 CrPC", "CrPC Section 167", "u/s 438 CrPC", etc.
        """
        if not isinstance(text, str):
            return []

        results = []
        seen: Set[str] = set()

        for pattern in [
            r'(?:Section|Sec|S)\.?\s*(\d+[A-Za-z]?)\s+CrPC',
            r'CrPC\s+(?:Section|Sec|S)\.?\s*(\d+[A-Za-z]?)',
            r'u/s\s*(\d+[A-Za-z]?)\s+CrPC',
            r'(\d+[A-Za-z]?)\s+CrPC',
            r'(?:Section|Sec|S)\.?\s*(\d+[A-Za-z]?)\s+Cr\.P\.C',
            r'Cr\.P\.C\s+(?:Section|Sec|S)\.?\s*(\d+[A-Za-z]?)',
        ]:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                section_num = match.group(match.lastindex).strip().upper()
                key = f"CrPC_{section_num}"
                if key in seen:
                    continue
                seen.add(key)

                results.append({
                    'act'           : 'CrPC',
                    'section_number': section_num,
                    'description'   : self.crpc_sections.get(section_num, 'Description not available'),
                    'full_match'    : match.group(0),
                    'context'       : self._get_context(text, match.start()),
                    'is_known'      : section_num in self.crpc_sections,
                })

        return results

    def extract_cpc_sections(self, text: str) -> List[Dict]:
        """
        Extract CPC section and Order/Rule references.

        Matches:
            "Section 11 CPC", "Order 7 Rule 11", "Order VII Rule 11",
            "O.7 R.11 CPC"
        """
        if not isinstance(text, str):
            return []

        results = []
        seen: Set[str] = set()

        # Order X Rule Y patterns (most specific — check first)
        order_rule_patterns = [
            r'(?:Order|O)\.?\s*(\d+)\s+(?:Rule|R)\.?\s*(\d+[A-Za-z]?)',
            r'(?:Order|O)\.?\s*([IVXLCDM]+)\s+(?:Rule|R)\.?\s*(\d+[A-Za-z]?)',  # Roman numerals
        ]
        for pattern in order_rule_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                order_num = match.group(1)
                rule_num  = match.group(2)
                # Normalize Roman numerals to Arabic if needed
                order_num = self._roman_to_arabic(order_num) or order_num
                key = f"CPC_Order{order_num}_Rule{rule_num}"
                if key in seen:
                    continue
                seen.add(key)

                lookup_key = f"Order {order_num} Rule {rule_num}"
                results.append({
                    'act'        : 'CPC',
                    'type'       : 'order_rule',
                    'order'      : order_num,
                    'rule'       : rule_num,
                    'description': self.cpc_sections.get(lookup_key, 'Description not available'),
                    'full_match' : match.group(0),
                    'context'    : self._get_context(text, match.start()),
                    'is_known'   : lookup_key in self.cpc_sections,
                })

        # Section X CPC patterns
        for pattern in [
            r'(?:Section|Sec|S)\.?\s*(\d+[A-Za-z]?)\s+CPC',
            r'CPC\s+(?:Section|Sec|S)\.?\s*(\d+[A-Za-z]?)',
            r'(?:Section|Sec|S)\.?\s*(\d+[A-Za-z]?)\s+C\.P\.C',
        ]:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                section_num = match.group(1).strip()
                key = f"CPC_{section_num}"
                if key in seen:
                    continue
                seen.add(key)

                results.append({
                    'act'           : 'CPC',
                    'type'          : 'section',
                    'section_number': section_num,
                    'description'   : self.cpc_sections.get(section_num, 'Description not available'),
                    'full_match'    : match.group(0),
                    'context'       : self._get_context(text, match.start()),
                    'is_known'      : section_num in self.cpc_sections,
                })

        return results

    def extract_constitution_articles(self, text: str) -> List[Dict]:
        """
        Extract Constitution of India article references.

        Matches: "Article 21", "Art. 226", "Article 21A", "Art 136", etc.
        """
        if not isinstance(text, str):
            return []

        results = []
        seen: Set[str] = set()

        for pattern in [
            r'(?:Article|Art)\.?\s*(\d+[A-Za-z]?)',
        ]:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                article_num = match.group(1).strip().upper()
                key = f"Art_{article_num}"
                if key in seen:
                    continue
                seen.add(key)

                results.append({
                    'act'           : 'Constitution of India',
                    'article_number': article_num,
                    'description'   : self.constitution_articles.get(
                                          article_num, 'Description not available'),
                    'full_match'    : match.group(0),
                    'context'       : self._get_context(text, match.start()),
                    'is_known'      : article_num in self.constitution_articles,
                })

        return results

    def extract_special_acts(self, text: str) -> List[Dict]:
        """
        Detect which special acts are mentioned in the text.

        Returns one entry per act found (not per mention).
        """
        if not isinstance(text, str):
            return []

        results = []
        for act_name, compiled_pattern in self.patterns.items():
            match = compiled_pattern.search(text)
            if match:
                results.append({
                    'act'       : act_name,
                    'full_match': match.group(0),
                    'context'   : self._get_context(text, match.start()),
                })

        return results

    def extract_generic_sections(self, text: str) -> List[Dict]:
        """
        Extract any remaining section references not tied to a specific act.
        Uses the generic "Section X" pattern.

        WHY: Some documents mention sections without naming the act
        (e.g., "as per Section 27, the accused..."). These are still
        useful for downstream analysis even without act attribution.
        """
        if not isinstance(text, str):
            return []

        results = []
        seen: Set[str] = set()

        for match in re.finditer(
            r'(?:Section|Sec|S)\.?\s*(\d+[A-Za-z]?)', text, re.IGNORECASE
        ):
            section_num = match.group(1).strip().upper()
            # Skip if already captured by a specific extractor
            # (detectable when the full match contains IPC/CrPC/CPC)
            full = match.group(0)
            if re.search(r'\b(IPC|CrPC|CPC|Cr\.P\.C|C\.P\.C)\b', full, re.IGNORECASE):
                continue
            key = f"GEN_{section_num}"
            if key in seen:
                continue
            seen.add(key)

            results.append({
                'act'           : 'Unknown',
                'section_number': section_num,
                'full_match'    : full,
                'context'       : self._get_context(text, match.start()),
            })

        return results

    # ─────────────────────────────────────────────────────────────────────────
    # Analysis helpers
    # ─────────────────────────────────────────────────────────────────────────

    def categorize_case(self, text: str) -> Dict[str, any]:
        """
        Infer the case type and key characteristics from the sections found.

        Returns:
            case_type       : 'criminal' | 'civil' | 'constitutional' | 'mixed'
            primary_act     : the most-referenced act
            is_bail_matter  : True if bail sections are found
            is_capital      : True if Section 302 IPC or similar is found
            sections_found  : flat list of all (act, section) tuples
        """
        all_sections = self.extract_all_sections(text)

        ipc   = all_sections['ipc']
        crpc  = all_sections['crpc']
        cpc   = all_sections['cpc']
        const = all_sections['constitution']

        # Count references per act
        counts = {
            'IPC'           : len(ipc),
            'CrPC'          : len(crpc),
            'CPC'           : len(cpc),
            'Constitution'  : len(const),
            'Special Acts'  : len(all_sections['special_acts']),
        }

        # Determine primary act
        primary_act = max(counts, key=counts.get) if any(counts.values()) else 'Unknown'

        # Determine case type
        if counts['IPC'] > 0 or counts['CrPC'] > 0:
            case_type = 'criminal'
        elif counts['CPC'] > 0:
            case_type = 'civil'
        elif counts['Constitution'] > 0:
            case_type = 'constitutional'
        else:
            case_type = 'mixed'

        # Check for multiple major types → mixed
        major = sum(1 for k in ['IPC', 'CPC', 'Constitution'] if counts[k] > 0)
        if major >= 2:
            case_type = 'mixed'

        # Bail matter detection
        bail_sections = {'436', '436A', '437', '438', '439', '439A', '440', '441'}
        is_bail = any(
            s['section_number'] in bail_sections
            for s in crpc
        )

        # Capital offence detection
        capital_sections = {'302', '376', '376A', '376D', '396'}
        is_capital = any(
            s['section_number'] in capital_sections
            for s in ipc
        )

        # Flat list of all sections found
        sections_found = (
            [(s['act'], s['section_number']) for s in ipc]  +
            [(s['act'], s['section_number']) for s in crpc] +
            [(s['act'], s.get('section_number', f"O{s.get('order')}R{s.get('rule')}")) for s in cpc] +
            [(s['act'], s['article_number'])  for s in const]
        )

        return {
            'case_type'    : case_type,
            'primary_act'  : primary_act,
            'is_bail_matter': is_bail,
            'is_capital'   : is_capital,
            'act_counts'   : counts,
            'sections_found': sections_found,
        }

    def get_section_description(self, act: str, number: str) -> str:
        """
        Look up the description for a specific act + section number.

        Args:
            act   : 'IPC', 'CrPC', 'CPC', or 'Constitution'
            number: section/article number as string (e.g. '302', '21A')

        Returns:
            Human-readable description or a 'not found' message.
        """
        act = act.upper().strip()
        number = number.strip().upper()

        lookup = {
            'IPC'         : self.ipc_sections,
            'CRPC'        : self.crpc_sections,
            'CPC'         : self.cpc_sections,
            'CONSTITUTION': self.constitution_articles,
        }

        table = lookup.get(act)
        if table is None:
            return f"Unknown act: {act}"

        return table.get(number, f"Section/Article {number} not in reference data")

    def analyze_document(self, text: str) -> Dict:
        """
        Full document analysis: extract all sections + categorize case.

        Returns a comprehensive dict suitable for downstream ML features.
        """
        all_sections = self.extract_all_sections(text)
        categorization = self.categorize_case(text)

        return {
            'sections'      : all_sections,
            'categorization': categorization,
            'summary': {
                'total_ipc_sections'  : len(all_sections['ipc']),
                'total_crpc_sections' : len(all_sections['crpc']),
                'total_cpc_sections'  : len(all_sections['cpc']),
                'total_constitution'  : len(all_sections['constitution']),
                'total_special_acts'  : len(all_sections['special_acts']),
                'case_type'           : categorization['case_type'],
                'is_bail_matter'      : categorization['is_bail_matter'],
                'is_capital_offence'  : categorization['is_capital'],
            }
        }

    def extract_sections_from_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str = 'document',
        add_columns: bool = True,
    ) -> pd.DataFrame:
        """
        Apply section extraction to an entire DataFrame.

        Args:
            df         : DataFrame with a text column.
            text_column: Name of the column containing legal text.
            add_columns: If True, adds structured columns for each section type.

        Returns:
            DataFrame with added columns:
                ipc_sections, crpc_sections, constitution_articles,
                special_acts, case_type, is_bail_matter, is_capital
        """
        if text_column not in df.columns:
            logger.error(f"Column '{text_column}' not found in DataFrame")
            return df

        df = df.copy()

        logger.info(f"Extracting sections from {len(df)} documents...")

        ipc_list   = []
        crpc_list  = []
        const_list = []
        acts_list  = []
        type_list  = []
        bail_list  = []
        cap_list   = []

        for text in df[text_column]:
            analysis = self.analyze_document(str(text))
            secs  = analysis['sections']
            cat   = analysis['categorization']

            ipc_list.append( [s['section_number'] for s in secs['ipc']])
            crpc_list.append([s['section_number'] for s in secs['crpc']])
            const_list.append([s['article_number'] for s in secs['constitution']])
            acts_list.append( [s['act']            for s in secs['special_acts']])
            type_list.append(cat['case_type'])
            bail_list.append(cat['is_bail_matter'])
            cap_list.append( cat['is_capital'])

        if add_columns:
            df['ipc_sections']           = ipc_list
            df['crpc_sections']          = crpc_list
            df['constitution_articles']  = const_list
            df['special_acts']           = acts_list
            df['extracted_case_type']    = type_list
            df['is_bail_matter']         = bail_list
            df['is_capital_offence']     = cap_list

        logger.info("Section extraction complete.")
        return df

    # ─────────────────────────────────────────────────────────────────────────
    # Private utilities
    # ─────────────────────────────────────────────────────────────────────────

    def _get_context(self, text: str, position: int, window: int = 80) -> str:
        """
        Return a short excerpt of text around a match position.

        WHY: Context helps human reviewers and downstream models understand
        HOW a section is being cited (conviction, acquittal, bail, etc.)
        without reading the full document.
        """
        start = max(0, position - window)
        end   = min(len(text), position + window)
        snippet = text[start:end].replace('\n', ' ').strip()
        return f"...{snippet}..."

    def _roman_to_arabic(self, s: str) -> Optional[str]:
        """
        Convert a Roman numeral string to an Arabic numeral string.
        Returns None if the input is not a valid Roman numeral.

        WHY: CPC Orders are sometimes written as "Order VII Rule 11"
        in older judgements. We normalize to "Order 7 Rule 11" for
        consistent lookup against the reference dictionary.
        """
        roman_map = {
            'I': 1, 'V': 5, 'X': 10, 'L': 50,
            'C': 100, 'D': 500, 'M': 1000,
        }
        s = s.strip().upper()
        if not all(c in roman_map for c in s):
            return None  # Not a Roman numeral
        result = 0
        prev = 0
        for char in reversed(s):
            val = roman_map[char]
            if val < prev:
                result -= val
            else:
                result += val
            prev = val
        return str(result)


# ─────────────────────────────────────────────────────────────────────────────
# Unit tests
# ─────────────────────────────────────────────────────────────────────────────

def test_ipc_extraction():
    """IPC sections must be extracted in all common reference formats."""
    extractor = SectionExtractor()
    text = (
        "The accused was charged under Section 302 IPC and Section 376 IPC. "
        "The court also considered IPC Section 498A and u/s 307 IPC."
    )
    results = extractor.extract_ipc_sections(text)
    found = {r['section_number'] for r in results}
    assert '302'  in found, f"302 not found: {found}"
    assert '376'  in found, f"376 not found: {found}"
    assert '498A' in found, f"498A not found: {found}"
    assert '307'  in found, f"307 not found: {found}"
    print("✅ IPC extraction working correctly")


def test_crpc_extraction():
    """CrPC bail sections must be detected."""
    extractor = SectionExtractor()
    text = (
        "The application under Section 437 CrPC was dismissed. "
        "Anticipatory bail under Section 438 CrPC was also refused."
    )
    results = extractor.extract_crpc_sections(text)
    found = {r['section_number'] for r in results}
    assert '437' in found, f"437 not found: {found}"
    assert '438' in found, f"438 not found: {found}"
    print("✅ CrPC extraction working correctly")


def test_constitution_extraction():
    """Constitution articles must be detected."""
    extractor = SectionExtractor()
    text = (
        "The petitioner invoked Article 226 of the Constitution. "
        "The right under Article 21 was alleged to be violated. "
        "Special leave was sought under Art. 136."
    )
    results = extractor.extract_constitution_articles(text)
    found = {r['article_number'] for r in results}
    assert '226' in found, f"226 not found: {found}"
    assert '21'  in found, f"21 not found:  {found}"
    assert '136' in found, f"136 not found: {found}"
    print("✅ Constitution article extraction working correctly")


def test_cpc_order_rule():
    """CPC Order/Rule references must be detected."""
    extractor = SectionExtractor()
    text = (
        "The plaint was rejected under Order 7 Rule 11 CPC. "
        "Amendment was sought under Order 6 Rule 17."
    )
    results = extractor.extract_cpc_sections(text)
    found = {(r.get('order'), r.get('rule')) for r in results if r['type'] == 'order_rule'}
    assert ('7', '11') in found, f"O7R11 not found: {found}"
    assert ('6', '17') in found, f"O6R17 not found: {found}"
    print("✅ CPC Order/Rule extraction working correctly")


def test_special_acts():
    """Special act mentions must be detected."""
    extractor = SectionExtractor()
    text = (
        "The accused was charged under the NDPS Act. "
        "The POCSO Act was also invoked against him."
    )
    results = extractor.extract_special_acts(text)
    found = {r['act'] for r in results}
    assert 'NDPS'                   in found, f"NDPS not found: {found}"
    assert 'Protection of Children' in found, f"POCSO not found: {found}"
    print("✅ Special act extraction working correctly")


def test_case_categorization():
    """Case type must be correctly inferred from sections."""
    extractor = SectionExtractor()

    criminal_text = "Convicted under Section 302 IPC. Bail refused under Section 437 CrPC."
    assert extractor.categorize_case(criminal_text)['case_type'] == 'criminal'

    civil_text = "Plaint rejected under Order 7 Rule 11 CPC."
    assert extractor.categorize_case(civil_text)['case_type'] == 'civil'

    const_text = "Petition under Article 226 challenging the order."
    assert extractor.categorize_case(const_text)['case_type'] == 'constitutional'

    bail_text = "Application under Section 438 CrPC for anticipatory bail."
    assert extractor.categorize_case(bail_text)['is_bail_matter'] is True

    capital_text = "Accused convicted under Section 302 IPC for murder."
    assert extractor.categorize_case(capital_text)['is_capital'] is True

    print("✅ Case categorization working correctly")


def test_roman_numerals():
    """Roman numeral Order references must normalize correctly."""
    extractor = SectionExtractor()
    text = "The court relied on Order VII Rule 11 of the CPC."
    results = extractor.extract_cpc_sections(text)
    found = {(r.get('order'), r.get('rule')) for r in results if r.get('type') == 'order_rule'}
    assert ('7', '11') in found, f"Roman numeral normalization failed: {found}"
    print("✅ Roman numeral normalization working correctly")


# ─────────────────────────────────────────────────────────────────────────────
# Main demo
# ─────────────────────────────────────────────────────────────────────────────

def main():
    """Demonstrate section extractor on a realistic legal text sample."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    print("=" * 60)
    print("LEGAL SECTION EXTRACTOR DEMO")
    print("=" * 60)

    extractor = SectionExtractor()

    sample_text = """
    IN THE SUPREME COURT OF INDIA
    CRIMINAL APPEAL NO. 1234 OF 2023

    The appellant was convicted under Section 302 IPC read with Section 34 IPC
    and sentenced to life imprisonment by the Sessions Court. The High Court
    dismissed the appeal under Section 374 CrPC.

    The appellant now seeks special leave under Article 136 of the Constitution.
    It is submitted that the right to life under Article 21 has been violated
    through an unfair trial.

    The bail application under Section 437 CrPC was rejected. An application
    under Section 438 CrPC for anticipatory bail was also dismissed.

    The prosecution relied on Section 498A IPC and the NDPS Act for the
    ancillary charges. The plaint in the civil matter was rejected under
    Order 7 Rule 11 CPC. Amendment was sought under Order 6 Rule 17 CPC.

    For the foregoing reasons, the appeal is allowed.
    """

    print("\n📄 Sample Legal Text:")
    print("-" * 40)
    print(sample_text[:400], "...\n")

    # ── Full analysis ──────────────────────────────────────────────────────────
    analysis = extractor.analyze_document(sample_text)
    secs = analysis['sections']
    cat  = analysis['categorization']

    print("\n⚖️  IPC Sections Found:")
    print("-" * 40)
    for s in secs['ipc']:
        print(f"  Section {s['section_number']:6s} — {s['description']}")
        print(f"    Match  : {s['full_match']}")
        print(f"    Context: {s['context'][:80]}...")

    print("\n🔒 CrPC Sections Found:")
    print("-" * 40)
    for s in secs['crpc']:
        print(f"  Section {s['section_number']:6s} — {s['description']}")

    print("\n🏛️  Constitution Articles Found:")
    print("-" * 40)
    for s in secs['constitution']:
        print(f"  Article {s['article_number']:6s} — {s['description']}")

    print("\n📋 CPC Order/Rule References Found:")
    print("-" * 40)
    for s in secs['cpc']:
        if s['type'] == 'order_rule':
            print(f"  Order {s['order']} Rule {s['rule']:5s} — {s['description']}")

    print("\n📜 Special Acts Mentioned:")
    print("-" * 40)
    for s in secs['special_acts']:
        print(f"  {s['act']}")

    print("\n🔍 Case Categorization:")
    print("-" * 40)
    print(f"  Case Type        : {cat['case_type']}")
    print(f"  Primary Act      : {cat['primary_act']}")
    print(f"  Is Bail Matter   : {cat['is_bail_matter']}")
    print(f"  Is Capital Offence: {cat['is_capital']}")
    print(f"  Act Counts       : {cat['act_counts']}")

    print("\n📊 Summary:")
    print("-" * 40)
    for k, v in analysis['summary'].items():
        print(f"  {k:<28}: {v}")

    # ── Section lookup demo ────────────────────────────────────────────────────
    print("\n🔎 Section Lookup Demo:")
    print("-" * 40)
    lookups = [('IPC', '302'), ('CrPC', '438'), ('Constitution', '21'), ('CPC', '11')]
    for act, num in lookups:
        desc = extractor.get_section_description(act, num)
        print(f"  {act} {num}: {desc}")


if __name__ == "__main__":
    print("─" * 60)
    print("Running unit tests...")
    print("─" * 60)
    test_ipc_extraction()
    test_crpc_extraction()
    test_constitution_extraction()
    test_cpc_order_rule()
    test_special_acts()
    test_case_categorization()
    test_roman_numerals()
    print("─" * 60)
    print()
    main()