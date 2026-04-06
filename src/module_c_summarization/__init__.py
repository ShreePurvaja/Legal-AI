"""
Summarization Module
Handles legal text summarization using transformer models
Trains on IN-Abs, IN-Ext, and UK-Abs datasets

FIX: All imports are guarded with try/except so that modules which are not
yet implemented (LegalSummarizer, KeyPointsExtractor) or have missing
dependencies do not crash the entire package on import.
"""

try:
    from .summarization_trainer import SummarizationTrainer
except Exception as _e:
    SummarizationTrainer = None  # type: ignore
    import warnings; warnings.warn(f"SummarizationTrainer not available: {_e}")

# LegalSummarizer — not yet implemented, will be added later
try:
    from .legal_summarizer import LegalSummarizer
except Exception:
    LegalSummarizer = None  # type: ignore

# KeyPointsExtractor — not yet implemented, will be added later
try:
    from .key_points_extractor import KeyPointsExtractor
except Exception:
    KeyPointsExtractor = None  # type: ignore

__all__ = ['SummarizationTrainer', 'LegalSummarizer', 'KeyPointsExtractor']