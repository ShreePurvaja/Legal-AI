"""
Extract text from High Court PDF judgments
Handles text PDFs and detects bail cases
"""

import PyPDF2
import pdfplumber
from pathlib import Path
from typing import Optional, Dict
import logging
from tqdm import tqdm
import pandas as pd
import json
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PDFProcessor:

    def __init__(self, output_dir: str = "./data/processed/highcourt_sample"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.stats = {
            "total": 0,
            "successful": 0,
            "failed": 0,
            "ocr_needed": 0
        }

    # -------------------------------
    # Extract text
    # -------------------------------
    def extract_text(self, pdf_path: Path) -> Optional[str]:

        text = None

        try:
            with pdfplumber.open(pdf_path) as pdf:
                pages = []

                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        pages.append(page_text)

                if pages:
                    text = "\n".join(pages)

        except Exception:
            pass

        if not text:
            try:
                with open(pdf_path, "rb") as file:
                    reader = PyPDF2.PdfReader(file)

                    pages = []
                    for page in reader.pages:
                        page_text = page.extract_text()
                        if page_text:
                            pages.append(page_text)

                    if pages:
                        text = "\n".join(pages)

            except Exception:
                pass

        if not text:
            self.stats["ocr_needed"] += 1
            return None

        return text

    # -------------------------------
    # Clean text
    # -------------------------------
    def clean_text(self, text: str) -> str:

        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"-\n", "", text)
        text = re.sub(r"\n+", "\n", text)

        return text.strip()

    # -------------------------------
    # Metadata extraction
    # -------------------------------
    def extract_metadata(self, filename: str) -> Dict:

        metadata = {
            "original_filename": filename,
            "court_code": filename[:4],
            "year": None
        }

        match = re.search(r"(19|20)\d{2}", filename)

        if match:
            metadata["year"] = match.group()

        return metadata

    # -------------------------------
    # Detect bail cases
    # -------------------------------
    def detect_case_type(self, text: str) -> str:

        text = text.lower()

        bail_keywords = [
            "bail",
            "anticipatory bail",
            "regular bail",
            "bail application"
        ]

        for word in bail_keywords:
            if word in text:
                return "bail_case"

        return "other"

    # -------------------------------
    # Main processing
    # -------------------------------
    def process_directory(self, input_dir: Path, max_files=None):

        pdf_files = list(input_dir.rglob("*.pdf"))

        if max_files:
            pdf_files = pdf_files[:max_files]

        self.stats["total"] = len(pdf_files)

        results = []

        for pdf_path in tqdm(pdf_files, desc="Processing PDFs"):

            try:

                text = self.extract_text(pdf_path)

                if text:

                    cleaned = self.clean_text(text)

                    metadata = self.extract_metadata(pdf_path.name)

                    case_type = self.detect_case_type(cleaned)

                    word_count = len(cleaned.split())

                    result = {
                        "file_path": str(pdf_path),
                        "file_name": pdf_path.name,
                        "court": metadata["court_code"],
                        "year": metadata["year"],
                        "case_type": case_type,
                        "word_count": word_count,
                        "text_length": len(cleaned),
                        "text_preview": cleaned[:5000]
                    }

                    results.append(result)

                    # Save full text
                    text_output = self.output_dir / f"{pdf_path.stem}.txt"

                    with open(text_output, "w", encoding="utf-8") as f:
                        f.write(cleaned)

                    self.stats["successful"] += 1

                else:
                    self.stats["failed"] += 1

            except Exception as e:
                logger.error(f"Error processing {pdf_path.name}: {e}")
                self.stats["failed"] += 1

        df = pd.DataFrame(results)

        df.to_csv(self.output_dir / "processed_metadata.csv", index=False)

        with open(self.output_dir / "processing_stats.json", "w") as f:
            json.dump(self.stats, f, indent=2)

        logger.info(f"Processing complete: {self.stats}")

        return df


# -------------------------------
# Run the processor
# -------------------------------
if __name__ == "__main__":

    processor = PDFProcessor()

    # Jaipur bench dataset
    jaipur_dir = Path("../../data/raw/court_dataset_sample/2024/jaipur")

    if jaipur_dir.exists():

        df = processor.process_directory(jaipur_dir, max_files=100)

        print(f"\nProcessed {len(df)} files\n")

        print(df.head())

    else:
        print("Jaipur dataset folder not found")