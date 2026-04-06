"""
Legal Summarizer Module
Generates abstractive summaries of legal documents using trained models.
"""

import sys
from pathlib import Path
from typing import List, Dict, Optional, Any
import logging
import time
from collections import defaultdict
import json
import warnings

warnings.filterwarnings('ignore', category=UserWarning, module='torch.distributed')

import pandas as pd
import numpy as np

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

# ── Optional torch / transformers imports ─────────────────────────────────────
# FIX: torch is imported lazily so that modules which only need
# KeyPointsExtractor (extractive, no GPU required) can still be imported
# on machines where PyTorch's DLLs are broken or not installed.
# LegalSummarizer.__init__() will raise a clear ImportError if torch is
# needed but unavailable, instead of crashing at module import time.
try:
    import torch
    TORCH_AVAILABLE = True
except (ImportError, OSError):
    TORCH_AVAILABLE = False

try:
    from module_c_summarization.summarization_trainer import SummarizationTrainer
    TRAINER_AVAILABLE = True
except (ImportError, OSError):
    TRAINER_AVAILABLE = False

logger = logging.getLogger(__name__)


class LegalSummarizer:
    """
    Generate abstractive summaries of legal documents.
    Uses trained transformer models with confidence scoring.

    Requires PyTorch and the transformers library.
    On machines where PyTorch is unavailable, use KeyPointsExtractor
    in extractive-only mode instead.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        model_name: str = 't5-small',
        device: Optional[str] = None,
        use_gpu: bool = True,
    ):
        # FIX: fail clearly instead of crashing at import time
        if not TORCH_AVAILABLE:
            raise ImportError(
                "PyTorch is not available on this machine.\n"
                "Install with: pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
                "Or run on Colab for GPU support."
            )
        if not TRAINER_AVAILABLE:
            raise ImportError(
                "SummarizationTrainer could not be imported. "
                "Check that transformers is installed."
            )

        self.model_path = model_path
        self.model_name = model_name

        if device:
            self.device = device
        else:
            self.device = 'cuda' if (use_gpu and torch.cuda.is_available()) else 'cpu'

        logger.info(f"Using device: {self.device}")

        self.trainer = SummarizationTrainer(model_name=model_name)

        if model_path and Path(model_path).exists():
            logger.info(f"Loading trained model from {model_path}")
            self.trainer.load_trained_model(model_path)
        else:
            logger.info(f"Loading pretrained model: {model_name}")
            self.trainer.load_model()

        self.model     = self.trainer.model
        self.tokenizer = self.trainer.tokenizer

        self.model.eval()

        if self.device == 'cuda' and not next(self.model.parameters()).is_cuda:
            self.model = self.model.cuda()

        self.stats      = defaultdict(int)
        self.total_time = 0.0

        logger.info("LegalSummarizer initialized successfully")

    # ─────────────────────────────────────────────────────────────────────────
    # Single document
    # ─────────────────────────────────────────────────────────────────────────

    def summarize(
        self,
        text: str,
        max_length: int = 256,
        min_length: int = 50,
        num_beams: int = 4,
        length_penalty: float = 2.0,
        early_stopping: bool = True,
        no_repeat_ngram_size: int = 3,
        temperature: float = 1.0,
        return_scores: bool = True,
    ) -> Dict[str, Any]:
        """Generate summary for a single document."""
        start_time = time.time()

        if not text or not text.strip():
            return {'summary': '', 'error': 'Empty input text', 'success': False}

        inputs = self.tokenizer(
            text,
            max_length=512,
            truncation=True,
            return_tensors='pt',
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            generated_ids = self.model.generate(
                inputs['input_ids'],
                max_length=max_length,
                min_length=min_length,
                num_beams=num_beams,
                length_penalty=length_penalty,
                early_stopping=early_stopping,
                no_repeat_ngram_size=no_repeat_ngram_size,
                temperature=temperature,
                num_return_sequences=1,
                output_scores=return_scores,
                return_dict_in_generate=return_scores,
            )

        if return_scores:
            summary_ids = generated_ids.sequences
            scores      = generated_ids.scores
        else:
            summary_ids = generated_ids
            scores      = None

        summary = self.tokenizer.decode(
            summary_ids[0],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )

        confidence = None
        if scores:
            log_probs = []
            for score in scores:
                probs      = torch.softmax(score[0], dim=-1)
                token_prob = probs.max().item()
                log_probs.append(np.log(max(token_prob, 1e-10)))
            confidence = float(np.exp(np.mean(log_probs)))

        elapsed          = time.time() - start_time
        self.total_time += elapsed
        self.stats['summaries_generated'] += 1

        return {
            'summary'      : summary,
            'length'       : len(summary.split()),
            'confidence'   : confidence,
            'success'      : True,
            'time_taken'   : elapsed,
            'input_tokens' : len(inputs['input_ids'][0]),
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Batch
    # ─────────────────────────────────────────────────────────────────────────

    def summarize_batch(
        self,
        texts: List[str],
        batch_size: int = 8,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """Generate summaries for multiple documents."""
        results = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]

            inputs = self.tokenizer(
                batch,
                max_length=512,
                truncation=True,
                padding=True,
                return_tensors='pt',
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                generated_ids = self.model.generate(
                    inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    max_length=kwargs.get('max_length', 256),
                    min_length=kwargs.get('min_length', 50),
                    num_beams=kwargs.get('num_beams', 4),
                    early_stopping=True,
                )

            summaries = self.tokenizer.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )

            for s in summaries:
                results.append({'summary': s, 'length': len(s.split()), 'success': True})

        self.stats['batch_summaries'] += len(texts)
        return results

    def summarize_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str = 'document',
        id_column: Optional[str] = None,
        batch_size: int = 8,
        **kwargs,
    ) -> pd.DataFrame:
        """Add summaries to a DataFrame."""
        texts      = df[text_column].tolist()
        summaries  = self.summarize_batch(texts, batch_size=batch_size, **kwargs)
        result_df  = df.copy()
        result_df['summary']         = [s['summary']          for s in summaries]
        result_df['summary_length']  = [s.get('length', 0)    for s in summaries]
        result_df['summary_success'] = [s['success']          for s in summaries]
        return result_df

    def get_statistics(self) -> Dict[str, Any]:
        stats = dict(self.stats)
        stats['total_time_seconds'] = self.total_time
        if self.stats['summaries_generated'] > 0:
            stats['avg_time_per_summary'] = (
                self.total_time / self.stats['summaries_generated']
            )
        return stats


# ─────────────────────────────────────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

    print("=" * 60)
    print("LEGAL SUMMARIZER TEST")
    print("=" * 60)

    if not TORCH_AVAILABLE:
        print("\n❌ PyTorch not available on this machine.")
        print("   Run this module on Colab or fix PyTorch installation.")
        print("   KeyPointsExtractor (extractive mode) still works without PyTorch.")
        return

    trained_model_path = Path("./models/summarization/final_model")

    if trained_model_path.exists():
        print(f"\n✅ Found trained model at {trained_model_path}")
        summarizer = LegalSummarizer(model_path=str(trained_model_path))
    else:
        print(f"\n⚠️ No trained model found. Using pretrained t5-small...")
        summarizer = LegalSummarizer(model_name='t5-small')

    test_text = """
    IN THE SUPREME COURT OF INDIA
    CRIMINAL APPEAL NO. 1234 OF 2023

    The appellant was convicted under Section 302 IPC for murder and sentenced to life imprisonment.
    The prosecution case was that the appellant caused the death of the deceased by stabbing him
    with a knife during a sudden quarrel. The trial court found the evidence of eyewitnesses credible
    and convicted the appellant. The High Court confirmed the conviction.

    The appellant argues that the prosecution failed to prove the case beyond reasonable doubt.
    There were contradictions in the eyewitness accounts and the medical evidence did not support
    the time of death. The appellant also seeks bail pending appeal.

    The respondent state opposes the appeal, submitting that the concurrent findings of fact
    by the courts below should not be disturbed. The eyewitness accounts are consistent and
    the medical evidence corroborates the prosecution case.

    For the reasons recorded above, the appeal is dismissed. The conviction and sentence
    are confirmed. The appellant is directed to surrender within four weeks.
    """

    print("\n📝 Original Text (first 300 chars):")
    print("-" * 40)
    print(test_text[:300] + "...")

    print("\n🔍 Generating summary...")
    result = summarizer.summarize(test_text, max_length=150, min_length=50, num_beams=4)

    print(f"\n📋 Generated Summary:")
    print("-" * 40)
    print(result['summary'])
    print(f"\n  Confidence: {result['confidence']:.3f}" if result['confidence'] else "")
    print(f"  Length    : {result['length']} words")
    print(f"  Time      : {result['time_taken']:.2f}s")

    print("\n" + "=" * 60)
    print("📊 Batch Processing Test")
    print("=" * 60)

    batch_results = summarizer.summarize_batch([test_text, test_text[:500]], batch_size=2)
    print(f"\nProcessed {len(batch_results)} texts")
    for i, res in enumerate(batch_results):
        print(f"\nText {i+1}: {res['summary'][:150]}...")

    print("\n📊 Summarizer Statistics:")
    for key, value in summarizer.get_statistics().items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()