"""
Flagger Module
Detects missing legal representation, generates legal aid notices, and tracks deadlines
"""

from .lawyer_detector import LawyerDetector
from .legal_aid_generator import LegalAidGenerator
from .deadline_tracker import DeadlineTracker

__all__ = ['LawyerDetector', 'LegalAidGenerator', 'DeadlineTracker']