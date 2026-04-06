"""
Extraction Module
Extracts structured information from legal texts including entities, case details, and classifications
"""

from .entity_extractor import EntityExtractor
from .legal_ner import LegalNER
# Comment out until case_classifier is created
# from .case_classifier import CaseClassifier

__all__ = ['EntityExtractor', 'LegalNER']