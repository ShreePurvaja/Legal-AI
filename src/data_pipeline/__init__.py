"""
Data Pipeline Module
Handles loading and preprocessing of all datasets
"""


from .pdf_processor import PDFProcessor
from .bail_data_pipeline import BailDatasetLoader
from .summarization_loader import SummarizationLoader
from .data_sampler import DataSampler

try:
    from .s3_downloader import HighCourtS3Downloader
except Exception:
    HighCourtS3Downloader = None
    
__all__ = [
    'HighCourtS3Downloader',
    'PDFProcessor',
    'BailDatasetLoader',
    'SummarizationLoader',
    'DataSampler'
]