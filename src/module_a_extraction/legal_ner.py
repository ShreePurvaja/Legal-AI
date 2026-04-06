"""
Legal NER (Named Entity Recognition) Module
Trains and uses NER models on legal text to identify:
- Case numbers, parties, judges, courts
- Legal citations and sections
- Dates and monetary values
"""

import re
import sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any, Union
import logging
import json
import random
from collections import defaultdict, Counter

import pandas as pd
import numpy as np

# Add parent directory to path to allow imports
sys.path.append(str(Path(__file__).parent.parent))

from preprocessing.text_cleaner import LegalTextCleaner
from preprocessing.section_extractor import SectionExtractor
from module_a_extraction.entity_extractor import EntityExtractor

# Try importing ML libraries - they might not be installed
try:
    import torch
    from transformers import (
        AutoTokenizer, 
        AutoModelForTokenClassification,
        TrainingArguments,
        Trainer,
        DataCollatorForTokenClassification
    )
    from datasets import Dataset, DatasetDict, ClassLabel, Features, Sequence, Value
    TRANSFORMERS_AVAILABLE = True
except ImportError as e:
    TRANSFORMERS_AVAILABLE = False
    print(f"⚠️ Transformers library not available: {e}")
    print("   Install with: pip install transformers datasets torch")

try:
    import spacy
    from spacy.tokens import DocBin
    from spacy.training import Example
    SPACY_AVAILABLE = True
except ImportError as e:
    SPACY_AVAILABLE = False
    print(f"⚠️ spaCy not available: {e}")
    print("   Install with: pip install spacy")

try:
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report
    SKLEARN_AVAILABLE = True
except ImportError as e:
    SKLEARN_AVAILABLE = False
    print(f"⚠️ scikit-learn not available: {e}")

logger = logging.getLogger(__name__)

class LegalNER:
    """
    Named Entity Recognition for legal documents
    Supports multiple backends:
    - Transformers (BERT-based models)
    - spaCy (for production)
    - Rule-based fallback
    """
    
    # Entity types for legal NER
    ENTITY_TYPES = [
        "CASE_NUMBER",      # Case numbers like CRL.A. 123/2023
        "COURT",            # Court names
        "JUDGE",            # Judge names
        "PETITIONER",       # Petitioner/appellant/plaintiff
        "RESPONDENT",       # Respondent/defendant
        "LAWYER",           # Advocate/counsel names
        "STATUTE",          # Act names (IPC, CrPC, etc.)
        "SECTION",          # Section numbers
        "DATE",             # Dates
        "CITATION",         # Case citations
        "FIR_NUMBER",       # FIR numbers
        "LOCATION",         # Locations (cities, states)
        "MONETARY",         # Monetary values
        "ORGANIZATION",     # Organizations, departments
    ]
    
    # BIO tagging scheme labels
    LABELS = ["O"] + [f"B-{ent}" for ent in ENTITY_TYPES] + [f"I-{ent}" for ent in ENTITY_TYPES]
    LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
    ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}
    
    def __init__(self, model_type: str = "rule_based", model_path: Optional[str] = None):
        """
        Initialize NER system
        
        Args:
            model_type: One of "rule_based", "spacy", "transformers"
            model_path: Path to pre-trained model (for spacy/transformers)
        """
        self.model_type = model_type
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        
        # Initialize helper modules
        self.text_cleaner = LegalTextCleaner()
        self.entity_extractor = EntityExtractor()
        self.section_extractor = SectionExtractor()
        
        # Rule-based patterns for fallback
        self.patterns = self._compile_patterns()
        
        # Statistics
        self.stats = defaultdict(int)
        
        # Load model if path provided
        if model_path and model_type != "rule_based":
            self.load_model(model_path)
    
    def _compile_patterns(self) -> Dict[str, re.Pattern]:
        """Compile regex patterns for rule-based NER"""
        patterns = {}
        
        # Case numbers
        patterns['CASE_NUMBER'] = re.compile(
            r'\b(?:Criminal|Civil|Writ|Appeal|Petition|Original|Transfer|Reference|Review|Curative)\s+'
            r'(?:Appeal|Petition|Application|Case|Suit|Complaint)?\s*(?:No\.?|Number)?\s*'
            r'[A-Z]?[\d/]+[-]?[\d/]*\s+(?:of|OF)\s+\d{4}\b',
            re.IGNORECASE
        )
        
        # Short case numbers
        patterns['CASE_NUMBER_SHORT'] = re.compile(
            r'\b[A-Z]+\.?[A-Z]*\.?\s*(?:Appeal|Petition)?\s*No\.?\s*[\d/]+/\d{4}\b',
            re.IGNORECASE
        )
        
        # Courts
        patterns['COURT'] = re.compile(
            r'\b(?:Supreme Court|High Court|District Court|Sessions Court|'
            r'Magistrate Court|Family Court|Consumer Court|Tribunal)\s+(?:of\s+)?[A-Z][a-z]+',
            re.IGNORECASE
        )
        
        # Judges
        patterns['JUDGE'] = re.compile(
            r'(?:Hon\'ble\s+)?(?:Mr\.|Ms\.|Mrs\.|Dr\.)?\s*(?:Justice|Judge)\s+'
            r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*(?:\s+J\.)?',
            re.IGNORECASE
        )
        
        # Parties
        patterns['PETITIONER'] = re.compile(
            r'\b(?:Petitioner|Appellant|Plaintiff|Applicant)\s*:?\s*([^,\n]+)',
            re.IGNORECASE
        )
        
        patterns['RESPONDENT'] = re.compile(
            r'\b(?:Respondent|Defendant|Opposite Party)\s*:?\s*([^,\n]+)',
            re.IGNORECASE
        )
        
        # Lawyers
        patterns['LAWYER'] = re.compile(
            r'(?:Advocate|Counsel|Lawyer|Sr\. Adv\.)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
            re.IGNORECASE
        )
        
        # Statutes
        patterns['STATUTE'] = re.compile(
            r'\b(?:IPC|CrPC|CPC|NDPS|UAPA|PMLA|I\.T\. Act|Companies Act)\b',
            re.IGNORECASE
        )
        
        # Sections
        patterns['SECTION'] = re.compile(
            r'(?:Section|S\.|Sec\.|Article|Art\.|Rule|Order)\s+(\d+[A-Za-z]?)',
            re.IGNORECASE
        )
        
        # Citations
        patterns['CITATION'] = re.compile(
            r'\(\d{4}\)\s+\d+\s+[A-Z]+\s+\d+'
        )
        
        # FIR numbers
        patterns['FIR_NUMBER'] = re.compile(
            r'FIR\s+(?:No\.?)?\s*\d+/\d{4}\b',
            re.IGNORECASE
        )
        
        # Dates
        patterns['DATE'] = re.compile(
            r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b'
        )
        
        # Monetary values
        patterns['MONETARY'] = re.compile(
            r'(?:Rs\.?|INR|₹)\s*\d+(?:,\d+)*(?:\.\d+)?(?:\s*(?:crore|lakh|thousand|million|billion))?',
            re.IGNORECASE
        )
        
        return patterns
    
    # ==================== Rule-based NER ====================
    
    # ==================== spaCy NER ====================
    def predict_rule_based(self, text: str) -> List[Dict[str, Any]]:
        """
        Rule-based NER using regex patterns
        Returns list of entities with positions and types
        """
        entities = []
        
        # Clean text but keep positions
        cleaned_text = self.text_cleaner.clean_text(text)
        
        # Apply each pattern
        for entity_type, pattern in self.patterns.items():
            for match in pattern.finditer(cleaned_text):
                entities.append({
                    'text': match.group(0),
                    'type': entity_type,
                    'start': match.start(),
                    'end': match.end(),
                    'confidence': 1.0  # Rule-based has high confidence
                })
        
        # Use entity_extractor for additional entities
        extracted = self.entity_extractor.extract_all(cleaned_text)
        
        # Add sections - FIXED: sections is a list of dictionaries
        if 'sections' in extracted and isinstance(extracted['sections'], list):
            for section in extracted['sections']:
                if isinstance(section, dict) and 'full' in section:
                    entities.append({
                        'text': section['full'],
                        'type': 'SECTION',
                        'start': -1,  # Position unknown
                        'end': -1,
                        'confidence': 0.9,
                        'metadata': section
                    })
        
        # Add case number
        if extracted.get('case_number', {}).get('case_number'):
            entities.append({
                'text': extracted['case_number']['case_number'],
                'type': 'CASE_NUMBER',
                'start': -1,
                'end': -1,
                'confidence': 0.9,
                'metadata': extracted['case_number']
            })
        
        # Add judges
        if 'judges' in extracted and isinstance(extracted['judges'], dict):
            for judge in extracted['judges'].get('judges', []):
                if isinstance(judge, dict) and 'full_name' in judge:
                    entities.append({
                        'text': judge['full_name'],
                        'type': 'JUDGE',
                        'start': -1,
                        'end': -1,
                        'confidence': 0.9,
                        'metadata': judge
                    })
        
        # Remove duplicates (based on text and type)
        unique_entities = []
        seen = set()
        for ent in entities:
            key = (ent['text'], ent['type'])
            if key not in seen:
                seen.add(key)
                unique_entities.append(ent)
        
        self.stats['predictions'] += len(unique_entities)
        return unique_entities

    def prepare_spacy_training_data(self, texts: List[str], annotations: List[List[Dict]]) -> List[Dict]:
        """
        Prepare data for spaCy training
        Args:
            texts: List of raw text documents
            annotations: List of entity annotations for each document
                        Each annotation: [{'start': 0, 'end': 10, 'label': 'PERSON'}, ...]
        """
        training_data = []
        for text, ents in zip(texts, annotations):
            training_data.append((text, {"entities": [(e['start'], e['end'], e['label']) for e in ents]}))
        return training_data
    
    def train_spacy(self, 
                   train_data: List[Dict],
                   val_data: Optional[List[Dict]] = None,
                   output_dir: str = "./models/spacy_ner",
                   iterations: int = 30):
        """
        Train a spaCy NER model
        """
        if not SPACY_AVAILABLE:
            raise ImportError("spaCy not installed")
        
        # Create blank model
        nlp = spacy.blank("en")
        
        # Create NER pipeline
        if "ner" not in nlp.pipe_names:
            ner = nlp.add_pipe("ner", last=True)
        else:
            ner = nlp.get_pipe("ner")
        
        # Add labels
        for label in self.ENTITY_TYPES:
            ner.add_label(label)
        
        # Prepare training data
        train_examples = []
        for text, annotations in train_data:
            doc = nlp.make_doc(text)
            example = Example.from_dict(doc, annotations)
            train_examples.append(example)
        
        # Train the model
        optimizer = nlp.begin_training()
        
        for itn in range(iterations):
            random.shuffle(train_examples)
            losses = {}
            
            for example in train_examples:
                nlp.update([example], sgd=optimizer, losses=losses)
            
            logger.info(f"Iteration {itn}: Losses {losses}")
            
            # Validation
            if val_data:
                val_score = self._evaluate_spacy(nlp, val_data)
                logger.info(f"Validation score: {val_score}")
        
        # Save model
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        nlp.to_disk(output_path)
        logger.info(f"Model saved to {output_path}")
        
        self.model = nlp
        self.model_type = "spacy"
        self.model_path = str(output_path)
        
        return nlp
    
    def _evaluate_spacy(self, nlp, val_data: List[Dict]) -> float:
        """Evaluate spaCy model on validation data"""
        correct = 0
        total = 0
        
        for text, annotations in val_data:
            doc = nlp(text)
            pred_entities = [(ent.start_char, ent.end_char, ent.label_) for ent in doc.ents]
            true_entities = annotations['entities']
            
            # Simple exact match evaluation
            pred_set = set(pred_entities)
            true_set = set(true_entities)
            correct += len(pred_set & true_set)
            total += len(true_set)
        
        return correct / total if total > 0 else 0
    
    def predict_spacy(self, text: str) -> List[Dict[str, Any]]:
        """Predict entities using spaCy model"""
        if not self.model:
            raise ValueError("No spaCy model loaded")
        
        doc = self.model(text)
        
        entities = []
        for ent in doc.ents:
            entities.append({
                'text': ent.text,
                'type': ent.label_,
                'start': ent.start_char,
                'end': ent.end_char,
                'confidence': 1.0  # spaCy doesn't provide confidence scores easily
            })
        
        self.stats['predictions'] += len(entities)
        return entities
    
    # ==================== Transformers NER ====================
    
    def prepare_transformers_data(self, 
                                 texts: List[str], 
                                 annotations: List[List[Dict]],
                                 tokenizer,
                                 max_length: int = 512) -> Dataset:
        """
        Prepare data for transformers model training
        Converts character-level annotations to token-level labels
        """
        all_tokenized = []
        all_labels = []
        
        for text, entities in zip(texts, annotations):
            # Tokenize
            tokenized = tokenizer(
                text,
                max_length=max_length,
                truncation=True,
                padding=False,
                return_offsets_mapping=True
            )
            
            # Create label array (all O initially)
            labels = [self.LABEL2ID["O"]] * len(tokenized['input_ids'])
            
            # Map entities to tokens
            offsets = tokenized['offset_mapping']
            
            for entity in entities:
                ent_start = entity['start']
                ent_end = entity['end']
                ent_label = entity['label']
                
                # Find tokens that overlap with entity
                for i, (tok_start, tok_end) in enumerate(offsets):
                    if tok_start == 0 and tok_end == 0:
                        continue  # Special tokens
                    
                    # Check if token is inside entity
                    if tok_start >= ent_start and tok_end <= ent_end:
                        if labels[i] == self.LABEL2ID["O"]:
                            # First token of entity gets B- label
                            labels[i] = self.LABEL2ID[f"B-{ent_label}"]
                        else:
                            # Subsequent tokens get I- label
                            labels[i] = self.LABEL2ID[f"I-{ent_label}"]
            
            tokenized['labels'] = labels
            tokenized.pop('offset_mapping')  # Remove offset mapping
            
            all_tokenized.append(tokenized)
        
        # Convert to Dataset
        return Dataset.from_list(all_tokenized)
    
    def train_transformers(self,
                          train_texts: List[str],
                          train_entities: List[List[Dict]],
                          val_texts: Optional[List[str]] = None,
                          val_entities: Optional[List[List[Dict]]] = None,
                          model_name: str = "nlpaueb/legal-bert-base-uncased",
                          output_dir: str = "./models/transformers_ner",
                          num_epochs: int = 3,
                          batch_size: int = 8,
                          learning_rate: float = 2e-5):
        """
        Train a transformers-based NER model
        """
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers library not installed")
        
        # Load tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForTokenClassification.from_pretrained(
            model_name,
            num_labels=len(self.LABELS),
            id2label=self.ID2LABEL,
            label2id=self.LABEL2ID
        )
        
        # Prepare datasets
        train_dataset = self.prepare_transformers_data(train_texts, train_entities, tokenizer)
        
        eval_dataset = None
        if val_texts and val_entities:
            eval_dataset = self.prepare_transformers_data(val_texts, val_entities, tokenizer)
        
        # Data collator
        data_collator = DataCollatorForTokenClassification(tokenizer)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            warmup_steps=500,
            weight_decay=0.01,
            logging_dir=f"{output_dir}/logs",
            logging_steps=10,
            evaluation_strategy="epoch" if eval_dataset else "no",
            save_strategy="epoch",
            load_best_model_at_end=True if eval_dataset else False,
            metric_for_best_model="eval_loss",
            learning_rate=learning_rate,
            fp16=torch.cuda.is_available(),
        )
        
        # Trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            tokenizer=tokenizer,
        )
        
        # Train
        trainer.train()
        
        # Save model
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        logger.info(f"Model saved to {output_dir}")
        
        self.model = model
        self.tokenizer = tokenizer
        self.model_type = "transformers"
        self.model_path = output_dir
        
        return model, tokenizer
    
    def predict_transformers(self, text: str) -> List[Dict[str, Any]]:
        """Predict entities using transformers model"""
        if not self.model or not self.tokenizer:
            raise ValueError("No transformers model loaded")
        
        # Tokenize
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Get predictions
        predictions = torch.argmax(outputs.logits, dim=2)[0].numpy()
        
        # Convert tokens back to text
        tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        
        # Group into entities
        entities = []
        current_entity = None
        
        for i, (token, pred) in enumerate(zip(tokens, predictions)):
            label = self.ID2LABEL[pred]
            
            if label.startswith("B-"):
                # Start new entity
                if current_entity:
                    entities.append(current_entity)
                entity_type = label[2:]
                current_entity = {
                    'text': token.replace('##', ''),
                    'type': entity_type,
                    'tokens': [token],
                    'confidence': float(torch.softmax(outputs.logits[0, i], dim=0)[pred])
                }
            elif label.startswith("I-") and current_entity and current_entity['type'] == label[2:]:
                # Continue current entity
                if token.startswith('##'):
                    current_entity['text'] += token[2:]
                else:
                    current_entity['text'] += ' ' + token
                current_entity['tokens'].append(token)
            else:
                # End current entity
                if current_entity:
                    entities.append(current_entity)
                    current_entity = None
        
        # Add last entity
        if current_entity:
            entities.append(current_entity)
        
        # Convert to standard format
        result = []
        for ent in entities:
            result.append({
                'text': ent['text'],
                'type': ent['type'],
                'confidence': ent['confidence'],
                'metadata': {'tokens': ent['tokens']}
            })
        
        self.stats['predictions'] += len(result)
        return result
    
    # ==================== Unified API ====================
    
    def predict(self, text: str, model_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Unified prediction API
        Uses specified model type or falls back to rule-based
        """
        use_model = model_type or self.model_type
        
        if use_model == "transformers" and self.model and TRANSFORMERS_AVAILABLE:
            return self.predict_transformers(text)
        elif use_model == "spacy" and self.model and SPACY_AVAILABLE:
            return self.predict_spacy(text)
        else:
            return self.predict_rule_based(text)
    
    def load_model(self, path: str, model_type: Optional[str] = None):
        """Load a trained model"""
        path = Path(path)
        
        if model_type:
            self.model_type = model_type
        else:
            # Auto-detect model type
            if (path / "pytorch_model.bin").exists():
                self.model_type = "transformers"
            elif (path / "meta.json").exists() or path.suffix == '.pkl':
                self.model_type = "spacy"
            else:
                self.model_type = "rule_based"
        
        if self.model_type == "transformers" and TRANSFORMERS_AVAILABLE:
            self.tokenizer = AutoTokenizer.from_pretrained(str(path))
            self.model = AutoModelForTokenClassification.from_pretrained(str(path))
            logger.info(f"Loaded transformers model from {path}")
        
        elif self.model_type == "spacy" and SPACY_AVAILABLE:
            self.model = spacy.load(str(path))
            logger.info(f"Loaded spaCy model from {path}")
        
        else:
            logger.info(f"Using rule-based model (no trained model loaded)")
    
    def create_training_data_from_entity_extractor(self, texts: List[str]) -> Tuple[List[str], List[List[Dict]]]:
        """
        Create training data using entity_extractor as weak supervision
        Useful for creating initial training sets
        """
        train_texts = []
        train_entities = []
        
        for text in texts:
            # Get entities from rule-based extractor
            entities = self.predict_rule_based(text)
            
            # Convert to annotation format
            annotations = []
            for ent in entities:
                if ent['start'] >= 0:  # Only include entities with position info
                    annotations.append({
                        'start': ent['start'],
                        'end': ent['end'],
                        'label': ent['type']
                    })
            
            if annotations:
                train_texts.append(text)
                train_entities.append(annotations)
        
        logger.info(f"Created {len(train_texts)} training examples with {sum(len(e) for e in train_entities)} entities")
        return train_texts, train_entities
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get NER statistics"""
        return dict(self.stats)


def create_sample_annotations() -> Tuple[List[str], List[List[Dict]]]:
    """Create sample annotated data for testing"""
    
    texts = [
        """IN THE SUPREME COURT OF INDIA
        CRIMINAL APPEAL NO. 1234 OF 2023
        Between:
        Ram Singh ...Appellant
        Versus
        State of UP ...Respondent
        Coram: HON'BLE MR. JUSTICE SANJAY KISHAN KAUL
        The appellant was convicted under Section 302 IPC.""",
        
        """IN THE HIGH COURT OF DELHI
        BAIL APPLN. 456/2023
        Petitioner: Mohan Lal through Mr. R.K. Anand, Adv.
        Respondent: State (NCT of Delhi)
        FIR No. 789/2023 PS Civil Lines""",
        
        """CIVIL APPEAL NO. 789 OF 2022
        Between:
        ABC Corporation ...Appellant
        Versus
        XYZ Limited ...Respondent
        The court awarded damages of Rs. 50,00,000."""
    ]
    
    # For simplicity, we're not providing exact positions in this test
    # In real usage, you'd need character-level annotations
    annotations = [[] for _ in texts]
    
    return texts, annotations


def run_tests():
    """Run comprehensive tests for the NER module"""
    print("─" * 60)
    print("Running unit tests...")
    print("─" * 60)
    
    ner = LegalNER()
    
    # Test 1: Rule-based prediction
    test_text = "The appellant was convicted under Section 302 IPC by Justice Sharma."
    entities = ner.predict_rule_based(test_text)
    assert len(entities) > 0, "❌ Rule-based NER failed"
    print("✅ Rule-based NER working")
    
    # Test 2: Entity types detection
    types_found = {e['type'] for e in entities}
    if 'SECTION' in types_found or 'JUDGE' in types_found:
        print("✅ Entity type detection working")
    else:
        print("⚠️ Limited entity types found")
    
    # Test 3: Training data creation
    texts, annotations = create_sample_annotations()
    assert len(texts) == len(annotations), "❌ Sample data creation failed"
    print("✅ Sample data creation working")
    
    # Test 4: Statistics tracking
    ner.predict_rule_based(test_text)
    stats = ner.get_statistics()
    assert stats.get('predictions', 0) > 0, "❌ Statistics tracking failed"
    print("✅ Statistics tracking working")
    
    # Test 5: Weak supervision data creation
    train_texts, train_entities = ner.create_training_data_from_entity_extractor(texts)
    print(f"✅ Weak supervision created {len(train_texts)} examples")
    
    print("─" * 60)


def main():
    """Main test function"""
    print("=" * 60)
    print("LEGAL NER MODULE TEST")
    print("=" * 60)
    
    # Run tests
    run_tests()
    
    # Initialize NER
    ner = LegalNER()
    
    # Test text
    test_text = """
    IN THE SUPREME COURT OF INDIA
    CRIMINAL APPEAL NO. 1234 OF 2023
    
    Between:
    Ram Singh S/o Shyam Singh, Resident of Delhi ...Appellant
    Versus
    State of Uttar Pradesh through SHO Police Station Civil Lines ...Respondent
    
    Coram: HON'BLE MR. JUSTICE SANJAY KISHAN KAUL, HON'BLE MR. JUSTICE M.M. SUNDRESH
    
    The appellant was convicted under Section 302 IPC and sentenced to life imprisonment.
    The appellant was represented by Mr. R.K. Anand, Sr. Adv.
    FIR No. 123/2023 was registered at Police Station Civil Lines.
    The court referred to (2020) 5 SCC 123 and awarded costs of Rs. 50,000.
    """
    
    print("\n📝 Test Text:")
    print("-" * 40)
    print(test_text.strip())
    
    # Rule-based prediction
    print("\n🔍 Rule-based NER Predictions:")
    print("-" * 40)
    entities = ner.predict_rule_based(test_text)
    
    # Group by type
    by_type = defaultdict(list)
    for ent in entities:
        by_type[ent['type']].append(ent['text'])
    
    for ent_type, texts in by_type.items():
        print(f"\n  {ent_type}:")
        for text in texts[:3]:
            print(f"    • {text}")
    
    print(f"\n  Total entities found: {len(entities)}")
    
    # Show statistics
    print("\n📊 Statistics:")
    print("-" * 40)
    stats = ner.get_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Show available backends
    print("\n🤖 Available Backends:")
    print("-" * 40)
    print(f"  Transformers: {'✅' if TRANSFORMERS_AVAILABLE else '❌'}")
    print(f"  spaCy: {'✅' if SPACY_AVAILABLE else '❌'}")
    print(f"  scikit-learn: {'✅' if SKLEARN_AVAILABLE else '❌'}")
    
    # Training data creation demo
    print("\n📚 Creating Training Data from Entity Extractor:")
    print("-" * 40)
    texts, annotations = create_sample_annotations()
    train_texts, train_entities = ner.create_training_data_from_entity_extractor(texts)
    print(f"  Created {len(train_texts)} training examples with {sum(len(e) for e in train_entities)} entities")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()