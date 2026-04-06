"""
Summarization Trainer Module
Trains legal summarization models on IN-Abs, IN-Ext, and UK-Abs datasets
Supports multiple model architectures and training strategies
"""

import sys
import traceback
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any, Union
import logging
from collections import defaultdict
import json
import os

import pandas as pd
import numpy as np

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from data_pipeline.summarization_loader import SummarizationLoader

import warnings
warnings.filterwarnings('ignore', category=FutureWarning, module='huggingface_hub')

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import (
        AutoTokenizer,
        AutoModelForSeq2SeqLM,
        BartForConditionalGeneration,
        BartTokenizer,
        T5ForConditionalGeneration,
        T5Tokenizer,
        PegasusForConditionalGeneration,
        PegasusTokenizer,
        Trainer,
        TrainingArguments,
        DataCollatorForSeq2Seq,
        EarlyStoppingCallback,
    )
    import evaluate as evaluate_lib
    TRANSFORMERS_AVAILABLE = True
except ImportError as e:
    TRANSFORMERS_AVAILABLE = False
    print(f"⚠️ Transformers library not available: {e}")
    print("   Install with: pip install transformers torch evaluate sacrebleu rouge-score")

# Check if 8-bit quantization is available
try:
    import bitsandbytes
    from accelerate import init_empty_weights
    QUANTIZATION_AVAILABLE = True
except ImportError:
    QUANTIZATION_AVAILABLE = False

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class LegalSummarizationDataset(Dataset):
    """PyTorch dataset for legal summarization."""

    def __init__(
        self,
        documents: List[str],
        summaries: List[str],
        tokenizer,
        max_input_length:  int = 1024,
        max_target_length: int = 256,
    ):
        self.documents         = documents
        self.summaries         = summaries
        self.tokenizer         = tokenizer
        self.max_input_length  = max_input_length
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.documents)

    def __getitem__(self, idx):
        document = str(self.documents[idx])
        summary  = str(self.summaries[idx])

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model_inputs = self.tokenizer(
                document,
                text_target=summary,
                max_length=self.max_input_length,
                max_target_length=self.max_target_length,
                truncation=True,
                padding=False,
                return_tensors=None,
            )
        return model_inputs


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────

class SummarizationTrainer:
    """
    Trains legal summarization models on IN-Abs, IN-Ext, and UK-Abs datasets.
    Supports BART, T5, and PEGASUS architectures.

    Memory optimisation:
        When bitsandbytes + accelerate are installed, models are loaded in
        8-bit quantization which cuts RAM from ~900MB to ~250MB for T5-small.
        This allows training on machines with limited free RAM.
    """

    def __init__(
        self,
        model_name: str = 'legal-pegasus',
        output_dir: str = './models/summarization',
        cache_dir:  str = './cache',
        use_8bit:   bool = True,   # use 8-bit quantization when available
    ):
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "Transformers library not available. "
                "Install with: pip install transformers torch evaluate sacrebleu rouge-score"
            )

        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.cache_dir  = Path(cache_dir)
        # Only use 8-bit if bitsandbytes is installed AND no GPU
        # (on GPU, fp16 is better; on CPU, 8-bit saves RAM)
        self.use_8bit   = use_8bit and QUANTIZATION_AVAILABLE and not torch.cuda.is_available()

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.AVAILABLE_MODELS = {
            'bart-base'    : {'class': BartForConditionalGeneration,    'tokenizer': BartTokenizer,    'pretrained': 'facebook/bart-base',   'description': 'BART base model'},
            'bart-large'   : {'class': BartForConditionalGeneration,    'tokenizer': BartTokenizer,    'pretrained': 'facebook/bart-large',  'description': 'BART large model (better but slower)'},
            't5-small'     : {'class': T5ForConditionalGeneration,      'tokenizer': T5Tokenizer,      'pretrained': 't5-small',             'description': 'T5 small (fast, less accurate)'},
            't5-base'      : {'class': T5ForConditionalGeneration,      'tokenizer': T5Tokenizer,      'pretrained': 't5-base',              'description': 'T5 base (balanced)'},
            'pegasus'      : {'class': PegasusForConditionalGeneration, 'tokenizer': PegasusTokenizer, 'pretrained': 'google/pegasus-large', 'description': 'PEGASUS large (good for abstractive)'},
            'legal-pegasus': {'class': PegasusForConditionalGeneration, 'tokenizer': PegasusTokenizer, 'pretrained': 'nsi319/legal-pegasus', 'description': 'Legal domain adapted PEGASUS'},
        }

        self.model     = None
        self.tokenizer = None
        self.trainer   = None
        self.history   = defaultdict(list)
        self.stats     = defaultdict(int)

        logger.info(f"Initialized SummarizationTrainer with model: {model_name}")
        if self.use_8bit:
            logger.info("8-bit quantization enabled — RAM usage reduced by ~75%")

    # ─────────────────────────────────────────────────────────────────────────
    # Model loading
    # ─────────────────────────────────────────────────────────────────────────

    def load_model(self, model_path: Optional[str] = None):
        """
        Load pretrained or fine-tuned model.

        FIX: When bitsandbytes is installed and no GPU is present, the model
        is loaded with load_in_8bit=True + device_map='auto'.
        This reduces T5-small RAM from ~900MB to ~250MB, allowing training
        on machines where other processes consume most of the available RAM.
        """
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')

            # Build kwargs for memory-efficient loading
            load_kwargs = {}
            if self.use_8bit:
                load_kwargs['load_in_8bit'] = True
                load_kwargs['device_map']   = 'auto'
                logger.info("Loading model in 8-bit mode (saves ~650MB RAM)")

            if model_path:
                logger.info(f"Loading model from {model_path}")
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.model     = AutoModelForSeq2SeqLM.from_pretrained(
                    model_path, **load_kwargs
                )
            else:
                model_info = self.AVAILABLE_MODELS.get(self.model_name)
                if not model_info:
                    raise ValueError(
                        f"Unknown model: {self.model_name}. "
                        f"Available: {list(self.AVAILABLE_MODELS.keys())}"
                    )
                logger.info(
                    f"Loading {model_info['description']} "
                    f"from {model_info['pretrained']}"
                )
                self.tokenizer = model_info['tokenizer'].from_pretrained(
                    model_info['pretrained']
                )
                self.model = model_info['class'].from_pretrained(
                    model_info['pretrained'], **load_kwargs
                )

        # Move to GPU only if NOT using 8-bit (device_map='auto' handles placement)
        if not self.use_8bit:
            if torch.cuda.is_available():
                self.model = self.model.cuda()
                logger.info(f"Model moved to GPU: {torch.cuda.get_device_name(0)}")
            else:
                logger.info("Running on CPU (no GPU detected)")

        self.stats['model_loaded'] += 1

    # ─────────────────────────────────────────────────────────────────────────
    # Data preparation
    # ─────────────────────────────────────────────────────────────────────────

    def prepare_data(
        self,
        train_documents: List[str],
        train_summaries: List[str],
        val_documents:   Optional[List[str]] = None,
        val_summaries:   Optional[List[str]] = None,
        max_input_length:  int = 1024,
        max_target_length: int = 256,
        batch_size: int = 4,
    ) -> Tuple[Dataset, Optional[Dataset]]:
        """Create train and optional validation datasets."""
        if self.tokenizer is None:
            self.load_model()

        train_dataset = LegalSummarizationDataset(
            train_documents, train_summaries,
            self.tokenizer, max_input_length, max_target_length,
        )

        val_dataset = None
        if val_documents and val_summaries:
            val_dataset = LegalSummarizationDataset(
                val_documents, val_summaries,
                self.tokenizer, max_input_length, max_target_length,
            )

        logger.info(f"Train dataset size: {len(train_dataset)}")
        if val_dataset:
            logger.info(f"Validation dataset size: {len(val_dataset)}")

        return train_dataset, val_dataset

    # ─────────────────────────────────────────────────────────────────────────
    # Training
    # ─────────────────────────────────────────────────────────────────────────

    def train(
        self,
        train_dataset: Dataset,
        val_dataset:   Optional[Dataset] = None,
        learning_rate: float = 3e-5,
        batch_size:    int   = 4,
        epochs:        int   = 5,
        gradient_accumulation_steps: int   = 2,
        warmup_steps:  int   = 500,
        max_grad_norm: float = 1.0,
        save_steps:    int   = 1000,
        eval_steps:    int   = 500,
        logging_steps: int   = 100,
        early_stopping_patience: int = 3,
        fp16: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Fine-tune the summarization model."""
        if self.model is None:
            self.load_model()

        # fp16 only on GPU; 8-bit models use int8 internally
        if fp16 is None:
            fp16 = torch.cuda.is_available() and not self.use_8bit

        eval_strategy = 'steps' if val_dataset else 'no'

        try:
            training_args = TrainingArguments(
                output_dir=str(self.output_dir),
                num_train_epochs=epochs,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=batch_size,
                gradient_accumulation_steps=gradient_accumulation_steps,
                warmup_steps=warmup_steps,
                learning_rate=learning_rate,
                max_grad_norm=max_grad_norm,
                fp16=fp16,
                logging_dir=str(self.output_dir / 'logs'),
                logging_steps=logging_steps,
                save_steps=save_steps,
                eval_steps=eval_steps if val_dataset else None,
                eval_strategy=eval_strategy,
                save_total_limit=3,
                load_best_model_at_end=bool(val_dataset),
                metric_for_best_model='eval_loss',
                greater_is_better=False,
                predict_with_generate=True,
                generation_max_length=256,
                generation_num_beams=4,
                report_to=[],
                remove_unused_columns=False,
            )
        except TypeError:
            training_args = TrainingArguments(
                output_dir=str(self.output_dir),
                num_train_epochs=epochs,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=batch_size,
                gradient_accumulation_steps=gradient_accumulation_steps,
                warmup_steps=warmup_steps,
                learning_rate=learning_rate,
                max_grad_norm=max_grad_norm,
                fp16=fp16,
                logging_dir=str(self.output_dir / 'logs'),
                logging_steps=logging_steps,
                save_steps=save_steps,
                eval_steps=eval_steps if val_dataset else None,
                evaluation_strategy=eval_strategy,
                save_total_limit=3,
                load_best_model_at_end=bool(val_dataset),
                metric_for_best_model='eval_loss',
                greater_is_better=False,
                predict_with_generate=True,
                generation_max_length=256,
                generation_num_beams=4,
                report_to=[],
                remove_unused_columns=False,
            )

        data_collator = DataCollatorForSeq2Seq(
            self.tokenizer, model=self.model, padding=True
        )

        callbacks = []
        if early_stopping_patience > 0 and val_dataset:
            callbacks.append(
                EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)
            )

        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator,
            tokenizer=self.tokenizer,
            callbacks=callbacks,
        )

        logger.info("Starting training...")
        train_result = self.trainer.train()
        self.history['train_loss'].append(train_result.training_loss)

        eval_results = {}
        if val_dataset:
            eval_results = self.trainer.evaluate()
            self.history['eval_loss'].append(eval_results['eval_loss'])
            logger.info(f"Validation loss: {eval_results['eval_loss']:.4f}")

        self.save_model()
        self.stats['training_completed'] += 1
        self.stats['total_epochs']       += epochs

        return {
            'train_loss' : train_result.training_loss,
            'eval_loss'  : eval_results.get('eval_loss'),
            'epochs'     : epochs,
            'global_step': train_result.global_step,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Evaluation
    # ─────────────────────────────────────────────────────────────────────────

    def evaluate(
        self,
        test_documents: List[str],
        test_summaries: List[str],
        batch_size: int = 4,
        max_length: int = 256,
        num_beams:  int = 4,
        metrics: List[str] = ['rouge', 'bleu'],
    ) -> Dict[str, Any]:
        """Generate summaries on test set and compute evaluation metrics."""
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        test_dataset = LegalSummarizationDataset(
            test_documents, test_summaries,
            self.tokenizer, max_target_length=max_length,
        )
        test_dataloader = DataLoader(
            test_dataset, batch_size=batch_size,
            shuffle=False, collate_fn=self._collate_fn,
        )

        generated_summaries: List[str] = []

        self.model.eval()
        with torch.no_grad():
            for batch in test_dataloader:
                batch = {
                    k: v.to(next(self.model.parameters()).device)
                    for k, v in batch.items() if k != 'labels'
                }
                generated_ids = self.model.generate(
                    batch['input_ids'],
                    max_length=max_length,
                    num_beams=num_beams,
                    early_stopping=True,
                )
                generated = self.tokenizer.batch_decode(
                    generated_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True,
                )
                generated_summaries.extend(generated)

        results: Dict[str, Any] = {}

        if 'rouge' in metrics:
            try:
                rouge_metric  = evaluate_lib.load('rouge')
                rouge_results = rouge_metric.compute(
                    predictions=generated_summaries,
                    references=test_summaries,
                    use_stemmer=True,
                )
                results['rouge'] = {
                    'rouge1': rouge_results['rouge1'],
                    'rouge2': rouge_results['rouge2'],
                    'rougeL': rouge_results['rougeL'],
                }
            except Exception as exc:
                logger.error(f"Error computing ROUGE: {exc}")

        if 'bleu' in metrics:
            try:
                bleu_metric  = evaluate_lib.load('bleu')
                bleu_results = bleu_metric.compute(
                    predictions=generated_summaries,
                    references=[[s] for s in test_summaries],
                )
                results['bleu'] = bleu_results['bleu']
            except Exception as exc:
                logger.error(f"Error computing BLEU: {exc}")

        self.stats['evaluations'] += 1

        return {
            'metrics': results,
            'samples': list(zip(generated_summaries[:5], test_summaries[:5])),
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _collate_fn(self, batch):
        """Pad a batch of samples for DataLoader."""
        pad = self.tokenizer.pad_token_id or 0

        input_ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(item['input_ids'])      for item in batch],
            batch_first=True, padding_value=pad,
        )
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(item['attention_mask']) for item in batch],
            batch_first=True, padding_value=0,
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(item['labels'])         for item in batch],
            batch_first=True, padding_value=-100,
        )
        return {
            'input_ids'     : input_ids,
            'attention_mask': attention_mask,
            'labels'        : labels,
        }

    def train_on_dataset(
        self,
        dataset_type: str = 'in_abs',
        sample_size:  Optional[int] = None,
        test_split:   float = 0.1,
        **train_kwargs,
    ) -> Dict[str, Any]:
        """Load a built-in dataset and train in one call."""
        loader = SummarizationLoader()

        if dataset_type == 'in_abs':
            df = loader.load_in_abs(sample_size)
        elif dataset_type == 'in_ext':
            df = loader.load_in_ext()
        elif dataset_type == 'uk_abs':
            df = loader.load_uk_abs(sample_size)
        else:
            raise ValueError(f"Unknown dataset: {dataset_type}")

        from sklearn.model_selection import train_test_split

        documents = df['document'].tolist()
        summaries = df['summary'].tolist()

        train_docs, val_docs, train_sums, val_sums = train_test_split(
            documents, summaries, test_size=test_split, random_state=42,
        )

        data_kwargs = {k: v for k, v in train_kwargs.items()
                       if k in ('max_input_length', 'max_target_length', 'batch_size')}
        train_dataset, val_dataset = self.prepare_data(
            train_docs, train_sums, val_docs, val_sums, **data_kwargs,
        )

        results = self.train(train_dataset, val_dataset, **train_kwargs)
        results.update({
            'dataset'    : dataset_type,
            'train_size' : len(train_docs),
            'val_size'   : len(val_docs),
        })
        return results

    def save_model(self, path: Optional[str] = None):
        """Save tokenizer, model weights and training history."""
        save_path = Path(path) if path else self.output_dir / 'final_model'
        save_path.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save_pretrained(save_path)
        self.model.save_pretrained(save_path)
        with open(save_path / 'history.json', 'w') as f:
            json.dump(dict(self.history), f)
        logger.info(f"Model saved to {save_path}")
        self.stats['models_saved'] += 1

    def load_trained_model(self, path: str):
        """Load a previously fine-tuned model from disk."""
        p = Path(path)
        self.tokenizer = AutoTokenizer.from_pretrained(p)
        self.model     = AutoModelForSeq2SeqLM.from_pretrained(p)
        history_path   = p / 'history.json'
        if history_path.exists():
            with open(history_path) as f:
                self.history = defaultdict(list, json.load(f))
        logger.info(f"Model loaded from {p}")
        self.stats['models_loaded'] += 1

    def get_statistics(self) -> Dict[str, Any]:
        return dict(self.stats)


# ─────────────────────────────────────────────────────────────────────────────
# Demo / smoke test
# ─────────────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    warnings.filterwarnings('ignore')

    print("=" * 60)
    print("SUMMARIZATION TRAINER TEST")
    print("=" * 60)

    if not TRANSFORMERS_AVAILABLE:
        print("\n❌ Transformers library not available. Please install:")
        print("   pip install transformers torch evaluate sacrebleu rouge-score")
        return

    # Show memory config
    if QUANTIZATION_AVAILABLE:
        print("✅ 8-bit quantization available — model will use ~250MB RAM")
    else:
        print("⚠️  8-bit quantization not available — model will use ~900MB RAM")
        print("   Install with: pip install bitsandbytes accelerate")

    try:
        trainer = SummarizationTrainer(model_name='t5-small', use_8bit=True)

        print("\n📥 Loading sample data from IN-Abs...")
        loader = SummarizationLoader()
        df     = loader.load_in_abs(sample_size=20)
        print(f"✅ Loaded {len(df)} documents")

        from sklearn.model_selection import train_test_split

        documents = df['document'].tolist()
        summaries = df['summary'].tolist()

        train_docs, val_docs, train_sums, val_sums = train_test_split(
            documents, summaries, test_size=0.1, random_state=42,
        )

        print(f"\n📊 Data split:")
        print(f"  Train     : {len(train_docs)} documents")
        print(f"  Validation: {len(val_docs)} documents")

        print("\n🔧 Preparing datasets...")
        train_dataset, val_dataset = trainer.prepare_data(
            train_docs, train_sums,
            val_docs,   val_sums,
            max_input_length=512,
            max_target_length=128,
            batch_size=1,
        )
        print(f"  Train dataset : {len(train_dataset)} samples")
        print(f"  Val dataset   : {len(val_dataset)} samples")

        print("\n🤖 Training model (1 epoch)...")
        results = trainer.train(
            train_dataset,
            val_dataset,
            learning_rate=3e-5,
            batch_size=1,
            epochs=1,
            gradient_accumulation_steps=1,
            warmup_steps=10,
            logging_steps=5,
            save_steps=50,
            eval_steps=50,
            early_stopping_patience=0,
        )

        print(f"\n✅ Training complete!")
        print(f"  Train loss     : {results['train_loss']:.4f}")
        if results.get('eval_loss'):
            print(f"  Validation loss: {results['eval_loss']:.4f}")

        # Test generation
        print("\n📝 Testing generation...")
        device = next(trainer.model.parameters()).device
        inputs = trainer.tokenizer(
            train_docs[0],
            max_length=512,
            truncation=True,
            return_tensors='pt',
        ).to(device)

        with torch.no_grad():
            generated_ids = trainer.model.generate(
                inputs['input_ids'],
                max_length=128,
                num_beams=4,
                early_stopping=True,
            )

        generated = trainer.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        print(f"  Generated : {generated[:200]}")
        print(f"  Reference : {train_sums[0][:200]}")

        print("\n💾 Saving model...")
        trainer.save_model('./models/test_model')
        print("  Saved to ./models/test_model")

        print("\n📊 Trainer Statistics:")
        for key, value in trainer.get_statistics().items():
            print(f"  {key}: {value}")

    except Exception:
        print("\n❌ Error during training:")
        traceback.print_exc()


if __name__ == "__main__":
    main()