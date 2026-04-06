"""
Deadline Tracker Module
Tracks statutory deadlines and important dates in legal cases
"""

import sys
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple
import logging
import re
from datetime import datetime, timedelta
from collections import defaultdict

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

logger = logging.getLogger(__name__)


class DeadlineTracker:
    """
    Track statutory deadlines and important dates in legal cases
    """
    
    # Common statutory deadlines (in days)
    STATUTORY_DEADLINES = {
        'appeal_period': {
            'days': 90,
            'description': 'Appeal period (Section 12, Limitation Act)',
            'type': 'appeal'
        },
        'revision_period': {
            'days': 90,
            'description': 'Revision period',
            'type': 'revision'
        },
        'review_period': {
            'days': 30,
            'description': 'Review petition period (Order 47 Rule 1 CPC)',
            'type': 'review'
        },
        'curative_period': {
            'days': 30,
            'description': 'Curative petition period',
            'type': 'curative'
        },
        'investigation_period': {
            'days': 90,
            'description': 'Investigation completion (Section 167 CrPC)',
            'type': 'investigation'
        },
        'chargesheet_period': {
            'days': 90,
            'description': 'Chargesheet filing (Section 173 CrPC)',
            'type': 'chargesheet'
        },
        'trial_completion': {
            'days': 365,
            'description': 'Trial completion (criminal)',
            'type': 'trial'
        }
    }
    
    # Date patterns for extraction
    DATE_PATTERNS = {
        'dd_mm_yyyy': re.compile(r'\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b'),
        'yyyy_mm_dd': re.compile(r'\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b'),
        'month_day_year': re.compile(
            r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})(?:st|nd|rd|th)?,\s+(\d{4})\b',
            re.IGNORECASE
        ),
        'day_month_year': re.compile(
            r'\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})\b',
            re.IGNORECASE
        )
    }
    
    def __init__(self):
        self.stats = defaultdict(int)
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Compile additional patterns"""
        self.date_keywords = {
            'filing': ['filed on', 'date of filing', 'filing date', 'instituted on'],
            'judgment': ['judgment dated', 'decided on', 'pronounced on', 'delivered on'],
            'order': ['order dated', 'passed on', 'made on'],
            'arrest': ['arrested on', 'taken into custody on', 'detained since'],
            'bail': ['bail granted on', 'released on bail on', 'bail order dated'],
            'notice': ['notice issued on', 'summons issued on'],
            'hearing': ['listed on', 'next hearing on', 'adjourned to']
        }
    
    def extract_dates(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract all dates from text with context
        
        Returns:
            List of dictionaries with date, type, context
        """
        dates = []
        
        # Try each date pattern
        for pattern_type, pattern in self.DATE_PATTERNS.items():
            for match in pattern.finditer(text):
                date_str = match.group(0)
                parsed_date = self._parse_date(match.groups(), pattern_type)
                
                if parsed_date:
                    # Get context around the date
                    start = max(0, match.start() - 50)
                    end = min(len(text), match.end() + 50)
                    context = text[start:end].strip()
                    
                    # Determine date type
                    date_type = self._determine_date_type(context)
                    
                    dates.append({
                        'date': parsed_date,
                        'date_str': date_str,
                        'type': date_type,
                        'context': context,
                        'position': match.start()
                    })
        
        # Remove duplicates (by date and context)
        seen = set()
        unique_dates = []
        for d in dates:
            key = (d['date'].isoformat() if d['date'] else d['date_str'], d['type'])
            if key not in seen:
                seen.add(key)
                unique_dates.append(d)
        
        # Sort by position
        unique_dates.sort(key=lambda x: x['position'])
        
        self.stats['dates_extracted'] += len(unique_dates)
        return unique_dates
    
    def _parse_date(self, groups: Tuple, pattern_type: str) -> Optional[datetime]:
        """Parse date from regex groups"""
        try:
            if pattern_type == 'dd_mm_yyyy':
                day, month, year = groups
                return datetime(int(year), int(month), int(day))
            elif pattern_type == 'yyyy_mm_dd':
                year, month, day = groups
                return datetime(int(year), int(month), int(day))
            elif pattern_type == 'month_day_year':
                month_str, day, year = groups
                month = self._month_name_to_number(month_str)
                return datetime(int(year), month, int(day))
            elif pattern_type == 'day_month_year':
                day, month_str, year = groups
                month = self._month_name_to_number(month_str)
                return datetime(int(year), month, int(day))
        except:
            return None
        return None
    
    def _month_name_to_number(self, month_name: str) -> int:
        """Convert month name to number"""
        months = {
            'january': 1, 'february': 2, 'march': 3, 'april': 4,
            'may': 5, 'june': 6, 'july': 7, 'august': 8,
            'september': 9, 'october': 10, 'november': 11, 'december': 12
        }
        return months.get(month_name.lower(), 1)
    
    def _determine_date_type(self, context: str) -> str:
        """Determine the type of date based on context"""
        context_lower = context.lower()
        
        for date_type, keywords in self.date_keywords.items():
            for keyword in keywords:
                if keyword in context_lower:
                    return date_type
        
        return 'unknown'
    
    def calculate_deadlines(self, dates: List[Dict], case_type: str = 'criminal') -> List[Dict[str, Any]]:
        """
        Calculate deadlines based on extracted dates
        
        Args:
            dates: List of extracted dates
            case_type: Type of case ('criminal', 'civil', etc.)
        
        Returns:
            List of deadlines with status
        """
        deadlines = []
        today = datetime.now().date()
        
        for date_info in dates:
            if not date_info['date']:
                continue
            
            event_date = date_info['date'].date()
            
            # Calculate deadlines based on event type
            if date_info['type'] == 'judgment':
                # Appeal deadline
                deadline = event_date + timedelta(days=self.STATUTORY_DEADLINES['appeal_period']['days'])
                days_remaining = (deadline - today).days
                
                deadlines.append({
                    'event': 'judgment',
                    'original_date': event_date,
                    'deadline_type': 'appeal',
                    'deadline_date': deadline,
                    'days_remaining': days_remaining,
                    'status': self._get_status(days_remaining),
                    'description': f"Appeal must be filed by {deadline.strftime('%d-%m-%Y')}"
                })
            
            elif date_info['type'] == 'order':
                # Review deadline
                deadline = event_date + timedelta(days=self.STATUTORY_DEADLINES['review_period']['days'])
                days_remaining = (deadline - today).days
                
                deadlines.append({
                    'event': 'order',
                    'original_date': event_date,
                    'deadline_type': 'review',
                    'deadline_date': deadline,
                    'days_remaining': days_remaining,
                    'status': self._get_status(days_remaining),
                    'description': f"Review petition must be filed by {deadline.strftime('%d-%m-%Y')}"
                })
            
            elif date_info['type'] == 'arrest' and case_type == 'criminal':
                # Investigation deadline
                deadline = event_date + timedelta(days=self.STATUTORY_DEADLINES['investigation_period']['days'])
                days_remaining = (deadline - today).days
                
                deadlines.append({
                    'event': 'arrest',
                    'original_date': event_date,
                    'deadline_type': 'investigation',
                    'deadline_date': deadline,
                    'days_remaining': days_remaining,
                    'status': self._get_status(days_remaining),
                    'description': f"Investigation must be completed by {deadline.strftime('%d-%m-%Y')}"
                })
        
        # Sort by days remaining (most urgent first)
        deadlines.sort(key=lambda x: x['days_remaining'])
        
        self.stats['deadlines_calculated'] += len(deadlines)
        return deadlines
    
    def _get_status(self, days_remaining: int) -> Dict[str, Any]:
        """Get status of deadline"""
        if days_remaining < 0:
            return {
                'level': 'expired',
                'color': '🔴',
                'message': f'Deadline expired {abs(days_remaining)} days ago',
                'urgency': 'critical'
            }
        elif days_remaining <= 7:
            return {
                'level': 'immediate',
                'color': '🟠',
                'message': f'Due in {days_remaining} days - IMMEDIATE ACTION',
                'urgency': 'high'
            }
        elif days_remaining <= 30:
            return {
                'level': 'approaching',
                'color': '🟡',
                'message': f'Due in {days_remaining} days',
                'urgency': 'medium'
            }
        else:
            return {
                'level': 'normal',
                'color': '🟢',
                'message': f'Due in {days_remaining} days',
                'urgency': 'low'
            }
    
    def get_upcoming_deadlines(self, deadlines: List[Dict], days_threshold: int = 30) -> List[Dict]:
        """Get deadlines that are within threshold"""
        today = datetime.now().date()
        upcoming = []
        
        for deadline in deadlines:
            if deadline['deadline_date']:
                days = (deadline['deadline_date'] - today).days
                if 0 <= days <= days_threshold:
                    upcoming.append(deadline)
        
        return upcoming
    
    def analyze_case(self, text: str, case_type: str = 'criminal') -> Dict[str, Any]:
        """
        Comprehensive deadline analysis for a case
        
        Args:
            text: Case text
            case_type: Type of case
        
        Returns:
            Dictionary with extracted dates, deadlines, and alerts
        """
        # Extract dates
        dates = self.extract_dates(text)
        
        # Calculate deadlines
        deadlines = self.calculate_deadlines(dates, case_type)
        
        # Get urgent deadlines
        urgent_deadlines = self.get_upcoming_deadlines(deadlines, days_threshold=14)
        
        result = {
            'dates': dates,
            'deadlines': deadlines,
            'urgent_deadlines': urgent_deadlines,
            'has_urgent_deadline': len(urgent_deadlines) > 0,
            'summary': self._generate_summary(dates, deadlines, urgent_deadlines)
        }
        
        self.stats['cases_analyzed'] += 1
        if result['has_urgent_deadline']:
            self.stats['cases_with_urgent_deadlines'] += 1
        
        return result
    
    def _generate_summary(self, dates: List[Dict], deadlines: List[Dict], urgent: List[Dict]) -> str:
        """Generate summary of deadlines"""
        parts = []
        
        if dates:
            parts.append(f"Found {len(dates)} dates")
        
        if deadlines:
            parts.append(f"{len(deadlines)} deadlines calculated")
        
        if urgent:
            parts.append(f"{len(urgent)} urgent deadlines")
        else:
            parts.append("No urgent deadlines")
        
        return " | ".join(parts)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get tracker statistics"""
        return dict(self.stats)


def create_sample_text() -> str:
    """Create sample text for testing"""
    return """
    IN THE HIGH COURT OF DELHI
    CRIMINAL APPEAL NO. 1234 OF 2023
    
    The judgment was delivered on 15th January 2024.
    The appellant was arrested on 10th March 2022.
    The next hearing is listed on 25th March 2024.
    The order was passed on 20th February 2024.
    """


def main():
    """Test the deadline tracker"""
    print("=" * 60)
    print("DEADLINE TRACKER TEST")
    print("=" * 60)
    
    tracker = DeadlineTracker()
    
    # Test text
    test_text = create_sample_text()
    
    print("\n📝 Test Text:")
    print("-" * 40)
    print(test_text)
    
    # Extract dates
    print("\n📅 Extracted Dates:")
    print("-" * 40)
    dates = tracker.extract_dates(test_text)
    for date in dates:
        if date['date']:
            print(f"  • {date['date'].strftime('%d-%m-%Y')} - {date['type']}")
            print(f"    Context: {date['context'][:80]}...")
    
    # Calculate deadlines
    print("\n⏰ Calculated Deadlines:")
    print("-" * 40)
    deadlines = tracker.calculate_deadlines(dates, case_type='criminal')
    for deadline in deadlines:
        status = deadline['status']
        print(f"  {status['color']} {deadline['description']}")
        print(f"    Status: {status['message']}")
    
    # Full analysis
    print("\n📊 Full Analysis:")
    print("-" * 40)
    analysis = tracker.analyze_case(test_text)
    print(f"  {analysis['summary']}")
    if analysis['has_urgent_deadline']:
        print(f"  ⚠️ URGENT: {len(analysis['urgent_deadlines'])} deadlines approaching!")
    
    # Statistics
    print("\n📈 Tracker Statistics:")
    stats = tracker.get_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()