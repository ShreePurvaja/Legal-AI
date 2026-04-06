"""
Legal Aid Generator Module
Generates formal legal aid referral notices for DLSA (District Legal Services Authority)
"""

import sys
from pathlib import Path
from typing import List, Dict, Optional, Any
import logging
from datetime import datetime
import json
import re

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from module_d_flagger.lawyer_detector import LawyerDetector

logger = logging.getLogger(__name__)


class LegalAidGenerator:
    """
    Generate formal legal aid referral notices for DLSA
    """
    
    # DLSA contact templates
    DLSA_TEMPLATES = {
        'default': {
            'authority': 'District Legal Services Authority',
            'address': '{court}',
            'subject': 'Urgent legal aid referral for undertrial prisoner - {case_number}'
        },
        'supreme_court': {
            'authority': 'Supreme Court Legal Services Committee',
            'address': 'Supreme Court of India, Tilak Marg, New Delhi - 110001',
            'subject': 'Legal aid referral - {case_number}'
        },
        'high_court': {
            'authority': 'High Court Legal Services Committee',
            'address': 'High Court of {location}, {city}',
            'subject': 'Legal aid referral for undertrial prisoner - {case_number}'
        }
    }
    
    def __init__(self):
        self.lawyer_detector = LawyerDetector()
        self.stats = {
            'notices_generated': 0,
            'notices_sent': 0
        }
    
    def generate_notice(self, 
                       case_data: Dict[str, Any],
                       analysis: Optional[Dict[str, Any]] = None,
                       format: str = 'text') -> str:
        """
        Generate legal aid referral notice
        
        Args:
            case_data: Case information
            analysis: Pre-computed analysis (optional)
            format: Output format ('text', 'html', 'json')
        
        Returns:
            Formatted legal aid notice
        """
        if analysis is None:
            analysis = self.lawyer_detector.analyze_case(case_data)
        
        rep = analysis['representation']
        
        # Extract case details
        case_number = case_data.get('case_number', case_data.get('case_id', 'Unknown'))
        court = case_data.get('court', 'Unknown')
        accused_name = case_data.get('accused_name', case_data.get('petitioner', 'Unknown'))
        days_in_custody = case_data.get('days_in_custody', 0)
        
        # Determine notice type
        notice_type = self._determine_notice_type(court, days_in_custody, rep)
        
        # Get appropriate template
        template = self._get_template(notice_type, court, case_data)
        
        # Build notice content
        notice = self._build_notice_content(
            case_data, analysis, template, notice_type,
            case_number, court, accused_name, days_in_custody
        )
        
        # Format output
        if format == 'html':
            notice = self._format_html(notice, case_data)
        elif format == 'json':
            notice = self._format_json(notice, case_data, analysis)
        
        self.stats['notices_generated'] += 1
        
        return notice
    
    def _determine_notice_type(self, court: str, days_in_custody: int, rep: Dict) -> str:
        """Determine the type of notice to generate"""
        court_lower = court.lower()
        
        if 'supreme' in court_lower:
            return 'supreme_court'
        elif 'high court' in court_lower:
            return 'high_court'
        elif days_in_custody > 0 and rep.get('needs_legal_aid', False):
            return 'undertrial_urgent'
        else:
            return 'default'
    
    def _get_template(self, notice_type: str, court: str, case_data: Dict) -> Dict:
        """Get template for the notice type.

        FIX: Old code called .format(location=location) and .format(city=city)
        as separate calls. When the high_court template address contains BOTH
        {location} and {city}, the first .format(location=...) call tries to
        resolve ALL placeholders including {city} — raising KeyError: 'city'.

        Fix: collect all substitution values upfront and call .format() once
        so every placeholder is resolved in a single pass.
        """
        template = self.DLSA_TEMPLATES.get(notice_type, self.DLSA_TEMPLATES['default']).copy()

        # Collect all possible substitution values
        fmt_values = {
            'court'   : court,
            'location': case_data.get('location', court),   # fallback to court name
            'city'    : case_data.get('city', court),        # fallback to court name
        }

        # Single .format() call resolves all placeholders safely
        address = template.get('address', '{court}')
        try:
            template['address'] = address.format(**fmt_values)
        except KeyError:
            # If any placeholder is still missing, substitute with court name
            template['address'] = re.sub(r'\{[^}]+\}', court, address)

        # Also format the subject line if it has placeholders
        subject = template.get('subject', '')
        if '{case_number}' not in subject:
            # subject will be formatted later in _build_notice_content
            pass

        return template
    
    def _build_notice_content(self, 
                             case_data: Dict, 
                             analysis: Dict, 
                             template: Dict,
                             notice_type: str,
                             case_number: str,
                             court: str,
                             accused_name: str,
                             days_in_custody: int) -> Dict:
        """Build the content of the notice"""
        rep = analysis['representation']
        undertrial = analysis.get('undertrial_status', {})
        
        content = {
            'date': datetime.now().strftime('%d-%m-%Y'),
            'authority': template.get('authority', 'District Legal Services Authority'),
            'address': template.get('address', court),
            'subject': template.get('subject', f'Legal aid referral - {case_number}').format(
                case_number=case_number
            ),
            'sections': []
        }
        
        # Main body
        body_lines = [
            f"Respected Sir/Madam,",
            "",
            f"This is to bring to your notice the following case requiring urgent legal aid intervention:",
            "",
            "═══════════════════════════════════════════════════════════════════",
            "CASE DETAILS:",
            "═══════════════════════════════════════════════════════════════════",
            f"• Case Number      : {case_number}",
            f"• Court            : {court}",
            f"• Accused Name     : {accused_name}",
        ]
        
        if days_in_custody > 0:
            body_lines.append(f"• Days in Custody  : {days_in_custody} days")
        
        # Add party representation status
        body_lines.extend([
            "",
            "═══════════════════════════════════════════════════════════════════",
            "LEGAL REPRESENTATION STATUS:",
            "═══════════════════════════════════════════════════════════════════",
        ])
        
        if rep.get('petitioner_missing'):
            body_lines.append(f"• Petitioner: UNREPRESENTED")
        else:
            counsel = rep.get('petitioner_counsel', [])
            if counsel:
                body_lines.append(f"• Petitioner: Represented by {', '.join(counsel)}")
            else:
                body_lines.append(f"• Petitioner: Represented")
        
        if rep.get('respondent_missing'):
            body_lines.append(f"• Respondent: UNREPRESENTED")
        else:
            counsel = rep.get('respondent_counsel', [])
            if counsel:
                body_lines.append(f"• Respondent: Represented by {', '.join(counsel)}")
            else:
                body_lines.append(f"• Respondent: Represented")
        
        # Add legal provisions
        if undertrial:
            body_lines.extend([
                "",
                "═══════════════════════════════════════════════════════════════════",
                "APPLICABLE LEGAL PROVISIONS:",
                "═══════════════════════════════════════════════════════════════════",
            ])
            
            if undertrial.get('exceeds_maximum'):
                body_lines.append("• Article 21 of the Constitution: Undertrial period exceeds maximum sentence")
                content['sections'].append('Article 21')
            
            if undertrial.get('section_436A', {}).get('applicable'):
                body_lines.append("• Section 436A CrPC: Entitled to bail as more than half of sentence completed")
                content['sections'].append('Section 436A CrPC')
            
            if undertrial.get('section_167_2', {}).get('applicable'):
                body_lines.append("• Section 167(2) CrPC: Default bail eligible")
                content['sections'].append('Section 167(2) CrPC')
        
        if rep.get('court_appointed'):
            body_lines.append("• Court-appointed counsel present")
        
        # Add priority
        priority = analysis.get('legal_aid_priority', 50)
        priority_level = "IMMEDIATE" if priority >= 80 else "HIGH" if priority >= 60 else "MEDIUM" if priority >= 40 else "NORMAL"
        
        body_lines.extend([
            "",
            "═══════════════════════════════════════════════════════════════════",
            f"PRIORITY: {priority_level} (Score: {priority}/100)",
            "═══════════════════════════════════════════════════════════════════",
        ])
        
        # Add recommendation
        body_lines.extend([
            "",
            "═══════════════════════════════════════════════════════════════════",
            "RECOMMENDATION:",
            "═══════════════════════════════════════════════════════════════════",
            "",
            "Please assign a legal aid counsel to:",
            "1. Verify the custody period and representation status",
            "2. File appropriate applications (bail/legal aid)",
            "3. Ensure compliance with relevant legal provisions",
            "4. Protect the fundamental rights of the unrepresented party",
            "",
            "This is an automatically generated notice from the LegalAI Case Triage System.",
            "Please take necessary action at the earliest.",
            "",
            "Thanking you,",
            "",
            "Registrar",
            f"{court}",
            f"Case: {case_number}"
        ])
        
        content['body'] = '\n'.join(body_lines)
        
        return content
    
    def _format_html(self, notice: Dict, case_data: Dict) -> str:
        """Format notice as HTML"""
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Legal Aid Notice - {case_data.get('case_number', 'Unknown')}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; line-height: 1.6; }}
                .header {{ background-color: #2c3e50; color: white; padding: 20px; text-align: center; }}
                .content {{ padding: 20px; }}
                .section {{ margin: 20px 0; padding: 15px; background-color: #f8f9fa; }}
                .urgent {{ border-left: 4px solid #dc3545; }}
                .high {{ border-left: 4px solid #fd7e14; }}
                .footer {{ margin-top: 40px; text-align: center; font-size: 12px; color: #6c757d; }}
                pre {{ white-space: pre-wrap; font-family: monospace; background: #f8f9fa; padding: 15px; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h2>{notice['authority']}</h2>
                <p>{notice['address']}</p>
            </div>
            <div class="content">
                <p><strong>Date:</strong> {notice['date']}</p>
                <h3>{notice['subject']}</h3>
                <pre>{notice['body']}</pre>
            </div>
            <div class="footer">
                <p>This is a computer-generated notice. For verification, please refer to case records.</p>
            </div>
        </body>
        </html>
        """
        return html
    
    def _format_json(self, notice: Dict, case_data: Dict, analysis: Dict) -> str:
        """Format notice as JSON"""
        output = {
            'notice_type': 'legal_aid_referral',
            'generated_at': datetime.now().isoformat(),
            'case': case_data,
            'analysis': analysis,
            'notice': notice
        }
        return json.dumps(output, indent=2, default=str)
    
    def generate_batch_notices(self, cases: List[Dict[str, Any]], format: str = 'text') -> List[str]:
        """Generate notices for multiple cases"""
        notices = []
        for case in cases:
            notice = self.generate_notice(case, format=format)
            notices.append(notice)
        return notices
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get generator statistics"""
        return dict(self.stats)


def main():
    """Test the legal aid generator"""
    print("=" * 60)
    print("LEGAL AID GENERATOR TEST")
    print("=" * 60)
    
    generator = LegalAidGenerator()
    detector = LawyerDetector()
    
    # Sample case
    sample_case = {
        'case_id': 'CRL001',
        'case_number': 'CRL.A. 1234/2023',
        'court': 'Delhi High Court',
        'accused_name': 'Ram Singh',
        'petitioner': 'Ram Singh',
        'text': """
            The appellant is in judicial custody for 2 years and 3 months.
            He has no legal representation. He cannot afford a lawyer.
            The case is under Section 302 IPC.
        """,
        'days_in_custody': 820,
        'is_criminal': True
    }
    
    # Analyze case
    analysis = detector.analyze_case(sample_case)
    
    print("\n📋 Case Details:")
    print(f"  Case Number: {sample_case['case_number']}")
    print(f"  Court: {sample_case['court']}")
    print(f"  Accused: {sample_case['accused_name']}")
    print(f"  Days in Custody: {sample_case['days_in_custody']}")
    
    # Generate notice in text format
    print("\n📄 TEXT NOTICE:")
    print("=" * 60)
    notice_text = generator.generate_notice(sample_case, analysis, format='text')
    print(notice_text['body'])
    
    # Generate HTML notice
    print("\n📄 HTML NOTICE (first 500 chars):")
    print("=" * 60)
    notice_html = generator.generate_notice(sample_case, analysis, format='html')
    print(notice_html[:500] + "...")
    
    # Statistics
    print("\n📊 Generator Statistics:")
    stats = generator.get_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()