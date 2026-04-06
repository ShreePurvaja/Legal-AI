"""
Load and process summarization datasets (IN-Abs, IN-Ext, UK-Abs)
For training legal summarization models
Handles the summarization folder structure you have
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import logging
from typing import Dict, List, Optional, Tuple, Any
import zipfile
import shutil
from datasets import Dataset
import glob
import re
import os
from tqdm import tqdm

logger = logging.getLogger(__name__)

class SummarizationLoader:
    """
    Load and process legal summarization datasets
    Handles IN-Abs, IN-Ext, and UK-Abs from your folder structure
    """
    
    def __init__(self, data_dir: str = None):

        # Automatically detect project root
        if data_dir is None:
            project_root = Path(__file__).resolve().parents[2]
            data_dir = project_root / "data" / "raw" / "Summarization"

        self.data_dir = Path(data_dir)
        self.processed_dir = Path(__file__).resolve().parents[2] / "data" / "processed" / "Summarization_processed"
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        # Dataset paths based on your folder structure
        self.datasets = {
            'in_abs': self.data_dir / 'IN-Abs',
            'in_ext': self.data_dir / 'IN-Ext',
            'uk_abs': self.data_dir / 'UK-Abs'
        }
        
        # Check what's available
        self.available_datasets = self._check_available_datasets()
    
    def _check_available_datasets(self) -> Dict[str, bool]:
        """Check which datasets are available in your folder structure"""
        available = {}
        for name, path in self.datasets.items():
            if path.exists():
                files = list(path.rglob("*"))
                available[name] = len(files) > 0
                if available[name]:
                    logger.info(f"✅ Dataset {name} available at {path} with {len(files)} files")
                    
                    # List subdirectories to help debugging
                    subdirs = [d for d in path.iterdir() if d.is_dir()]
                    if subdirs:
                        logger.info(f"   Subdirectories: {[d.name for d in subdirs]}")
                else:
                    logger.info(f"⚠️ Dataset {name} folder exists but is empty: {path}")
            else:
                logger.info(f"❌ Dataset {name} not found at {path}")
                available[name] = False
        
        return available
    
    def load_in_abs(self, sample_size: Optional[int] = None) -> pd.DataFrame:
        """
        Load IN-Abs dataset (abstractive summaries)
        Structure: IN-Abs/train-data/ and IN-Abs/test-data/
                   each with judgement/ and summary/ subfolders
        """
        if not self.available_datasets.get('in_abs', False):
            logger.warning("IN-Abs not available, creating synthetic data")
            return self._create_synthetic_summarization_data('in_abs', n=1000)
        
        dataset_path = self.datasets['in_abs']
        logger.info(f"Loading IN-Abs from {dataset_path}")
        
        df = self._load_in_abs_structure(dataset_path)
        
        if df is not None and len(df) > 0:
            logger.info(f"✅ Loaded IN-Abs: {len(df)} documents")
            
            if sample_size and len(df) > sample_size:
                df = df.sample(n=sample_size, random_state=42)
                logger.info(f"   Sampled to {sample_size} documents")
            
            return df
        
        logger.warning("No IN-Abs data found, creating synthetic")
        return self._create_synthetic_summarization_data('in_abs', n=1000)
    
    def load_in_ext(self) -> pd.DataFrame:
        """
        Load IN-Ext dataset (extractive summaries)
        Structure: IN-Ext/judgement/ and IN-Ext/summary/ (flat, no train/test split)
        """
        if not self.available_datasets.get('in_ext', False):
            logger.warning("IN-Ext not available, creating synthetic data")
            return self._create_synthetic_summarization_data('in_ext', n=50)
        
        dataset_path = self.datasets['in_ext']
        logger.info(f"Loading IN-Ext from {dataset_path}")
        
        df = self._load_in_ext_structure(dataset_path)
        
        if df is not None and len(df) > 0:
            logger.info(f"✅ Loaded IN-Ext: {len(df)} documents")
            return df
        
        logger.warning("No IN-Ext data found, creating synthetic")
        return self._create_synthetic_summarization_data('in_ext', n=50)
    
    def load_uk_abs(self, sample_size: Optional[int] = None) -> pd.DataFrame:
        """
        Load UK-Abs dataset (UK legal summaries)
        Structure: UK-Abs/train-data/ and UK-Abs/test-data/
                   each with judgement/ and summary/ subfolders
                   (mirrors IN-Abs structure, NOT flat structure)
        """
        if not self.available_datasets.get('uk_abs', False):
            logger.warning("UK-Abs not available, creating synthetic data")
            return self._create_synthetic_summarization_data('uk_abs', n=1000)
        
        dataset_path = self.datasets['uk_abs']
        logger.info(f"Loading UK-Abs from {dataset_path}")
        
        # FIX: UK-Abs has the same train-data/test-data structure as IN-Abs.
        # The old code looked for judgement/ and summary/ directly under UK-Abs/,
        # which doesn't exist — so it always silently fell back to synthetic data.
        # We now reuse _load_in_abs_structure() which correctly handles train/test splits.
        df = self._load_in_abs_structure(dataset_path)
        
        if df is not None and len(df) > 0:
            logger.info(f"✅ Loaded UK-Abs: {len(df)} documents")
            if sample_size and len(df) > sample_size:
                df = df.sample(n=sample_size, random_state=42)
                logger.info(f"   Sampled to {sample_size} documents")
            return df
        
        logger.warning("No UK-Abs data found, creating synthetic")
        return self._create_synthetic_summarization_data('uk_abs', n=1000)
    
    def _load_in_abs_structure(self, base_path: Path) -> Optional[pd.DataFrame]:
        """
        Load dataset with train-data/test-data structure.
        Works for both IN-Abs and UK-Abs since they share the same layout:

        IN-Abs/ (or UK-Abs/)
            train-data/
                judgement/   <- full court judgements
                summary/     <- human-written summaries
            test-data/
                judgement/
                summary/
        """
        all_data = []
        
        train_dir = base_path / "train-data"
        test_dir = base_path / "test-data"
        
        # Load training data
        if train_dir.exists():
            logger.info(f"  Loading training data from {train_dir}")
            train_data = self._load_judgement_summary_pairs(train_dir)
            if train_data:
                for item in train_data:
                    item['split'] = 'train'
                all_data.extend(train_data)
                logger.info(f"    Loaded {len(train_data)} training pairs")
        
        # Load test data
        if test_dir.exists():
            logger.info(f"  Loading test data from {test_dir}")
            test_data = self._load_judgement_summary_pairs(test_dir)
            if test_data:
                for item in test_data:
                    item['split'] = 'test'
                all_data.extend(test_data)
                logger.info(f"    Loaded {len(test_data)} test pairs")
        
        if all_data:
            return pd.DataFrame(all_data)
        
        return None
    
    def _load_in_ext_structure(self, base_path: Path) -> Optional[pd.DataFrame]:
        """
        Load IN-Ext which has a FLAT structure (no train/test split):

        IN-Ext/
            judgement/    <- full judgements as .txt files
            summary/      <- extractive summaries as .txt files
            IN-EXT-length.txt

        Files are matched by filename stem:
            e.g. judgement/1.txt  <-> summary/1.txt
        """
        all_data = []
        
        judgement_dir = base_path / "judgement"
        summary_dir = base_path / "summary"
        
        # FIX: Added explicit diagnostic logs so you can see EXACTLY why loading
        # fails if paths don't exist, instead of silently going to synthetic data.
        if not judgement_dir.exists():
            logger.warning(f"  ⚠️ IN-Ext judgement folder not found at: {judgement_dir}")
            logger.warning(f"     Contents of {base_path}: {[x.name for x in base_path.iterdir()]}")
            return None

        if not summary_dir.exists():
            logger.warning(f"  ⚠️ IN-Ext summary folder not found at: {summary_dir}")
            logger.warning(f"     Contents of {base_path}: {[x.name for x in base_path.iterdir()]}")
            return None

        logger.info(f"  Loading IN-Ext data from {judgement_dir} and {summary_dir}")
        data = self._load_judgement_summary_pairs_from_dirs(judgement_dir, summary_dir)
        
        if data:
            for item in data:
                item['split'] = 'gold'  # Gold standard extractive summaries
            all_data.extend(data)
            logger.info(f"    Loaded {len(data)} extractive pairs")
        
        if all_data:
            return pd.DataFrame(all_data)
        
        return None
    
    def _load_judgement_summary_pairs(self, base_dir: Path) -> List[Dict]:
        """
        Load judgement-summary pairs from a directory that contains
        judgement/ and summary/ subdirectories.

        Used for: IN-Abs/train-data/, IN-Abs/test-data/,
                  UK-Abs/train-data/, UK-Abs/test-data/
        """
        judgement_dir = base_dir / "judgement"
        summary_dir = base_dir / "summary"
        
        return self._load_judgement_summary_pairs_from_dirs(judgement_dir, summary_dir)
    
    def _load_judgement_summary_pairs_from_dirs(
        self, judgement_dir: Path, summary_dir: Path
    ) -> List[Dict]:
        """
        Core loading logic: matches files by stem across two folders.

        WHY rglob instead of glob:
            glob("*.txt") only finds files directly inside the folder.
            rglob("*.txt") also searches all subdirectories recursively.
            We use rglob to be safe in case files are nested inside subfolders.

        WHY sorting common_stems:
            set intersection returns an UNORDERED set. Iterating a set gives
            non-deterministic order across Python runs. Sorting makes the
            loading order consistent and reproducible — important for debugging
            and reproducibility of train/test splits.
        """
        if not judgement_dir.exists() or not summary_dir.exists():
            logger.debug(
                f"  Missing directories — "
                f"judgement exists: {judgement_dir.exists()}, "
                f"summary exists: {summary_dir.exists()}"
            )
            return []
        
        # FIX: Changed glob → rglob so files inside subdirectories are also found.
        # glob only searches the immediate folder; rglob searches recursively.
        judgement_files = {}
        for ext in ['*.txt', '*.TXT', '*.text', '*.TEXT']:
            for file_path in judgement_dir.rglob(ext):   # <-- rglob here
                judgement_files[file_path.stem] = file_path
        
        summary_files = {}
        for ext in ['*.txt', '*.TXT', '*.text', '*.TEXT']:
            for file_path in summary_dir.rglob(ext):     # <-- rglob here
                summary_files[file_path.stem] = file_path
        
        logger.debug(
            f"  Found {len(judgement_files)} judgement files "
            f"and {len(summary_files)} summary files"
        )

        # Diagnostic: if either side is empty, tell the user immediately
        if len(judgement_files) == 0:
            logger.warning(
                f"  ⚠️ No .txt files found in judgement dir: {judgement_dir}\n"
                f"     Files present: {[x.name for x in judgement_dir.iterdir()][:10]}"
            )
        if len(summary_files) == 0:
            logger.warning(
                f"  ⚠️ No .txt files found in summary dir: {summary_dir}\n"
                f"     Files present: {[x.name for x in summary_dir.iterdir()][:10]}"
            )

        # Match by stem (filename without extension)
        common_stems = set(judgement_files.keys()) & set(summary_files.keys())
        
        # FIX: Sort the stems so loading order is deterministic across runs.
        # An unsorted set gives random order — bad for reproducibility.
        common_stems = sorted(common_stems)

        # Diagnostic: warn if match count is surprisingly low
        if len(common_stems) == 0:
            logger.warning(
                f"  ⚠️ 0 matching file pairs found!\n"
                f"     Judgement stems (first 5): {list(judgement_files.keys())[:5]}\n"
                f"     Summary stems (first 5):   {list(summary_files.keys())[:5]}\n"
                f"     → Filenames in both folders must match exactly (same stem)."
            )
        
        data = []
        for stem in tqdm(common_stems, desc=f"Loading from {judgement_dir.parent.name}"):
            judgement_file = judgement_files[stem]
            summary_file = summary_files[stem]
            
            try:
                # Try utf-8 first; fall back to latin-1 for files with special chars
                # WHY latin-1 fallback: Indian legal text sometimes has encoding issues
                try:
                    with open(judgement_file, 'r', encoding='utf-8') as f:
                        judgement = f.read().strip()
                except UnicodeDecodeError:
                    with open(judgement_file, 'r', encoding='latin-1') as f:
                        judgement = f.read().strip()

                try:
                    with open(summary_file, 'r', encoding='utf-8') as f:
                        summary = f.read().strip()
                except UnicodeDecodeError:
                    with open(summary_file, 'r', encoding='latin-1') as f:
                        summary = f.read().strip()
                
                if len(judgement) > 100 and len(summary) > 10:
                    data.append({
                        'doc_id': stem,
                        'document': judgement[:10000],
                        'summary': summary[:2000],
                        'source': (
                            f"{judgement_dir.parent.parent.name}"
                            f"_{judgement_dir.parent.name}"
                        ),
                        'judgement_path': str(judgement_file),
                        'summary_path': str(summary_file)
                    })
            except Exception as e:
                logger.debug(f"Error reading {stem}: {e}")
        
        logger.info(f"    Loaded {len(data)} valid pairs from {judgement_dir.parent}")
        return data
    
    def _load_from_directory(self, directory: Path) -> Optional[pd.DataFrame]:
        """
        Fallback loader for JSON / CSV / TXT / .story file formats.
        Kept for backward compatibility.
        """
        all_data = []
        
        # JSON files
        json_files = list(directory.rglob("*.json"))
        if json_files:
            logger.info(f"  Found {len(json_files)} JSON files")
            for json_file in tqdm(json_files[:50], desc="Loading JSON"):
                try:
                    with open(json_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        
                        if isinstance(data, list):
                            for item in data:
                                if isinstance(item, dict):
                                    doc = self._extract_document_from_dict(item)
                                    if doc:
                                        all_data.append(doc)
                        elif isinstance(data, dict):
                            doc = self._extract_document_from_dict(data)
                            if doc:
                                all_data.append(doc)
                                
                except Exception as e:
                    logger.debug(f"Error loading {json_file.name}: {e}")
        
        # CSV files
        csv_files = list(directory.rglob("*.csv"))
        if csv_files and not all_data:
            logger.info(f"  Found {len(csv_files)} CSV files")
            try:
                df = pd.read_csv(csv_files[0])
                if 'document' in df.columns and 'summary' in df.columns:
                    return df
                elif 'source' in df.columns and 'target' in df.columns:
                    df = df.rename(columns={'source': 'document', 'target': 'summary'})
                    return df
                elif 'text' in df.columns and 'summary' in df.columns:
                    df = df.rename(columns={'text': 'document'})
                    return df
            except Exception as e:
                logger.debug(f"Error loading CSV: {e}")
        
        # Text file pairs
        txt_files = list(directory.rglob("*.txt"))
        if len(txt_files) >= 2 and not all_data:
            logger.info(f"  Found {len(txt_files)} TXT files")
            
            file_groups = {}
            for txt_file in txt_files:
                name = txt_file.stem
                base = re.sub(r'_(document|summary|source|target|doc|abs)$', '', name, flags=re.IGNORECASE)
                if base not in file_groups:
                    file_groups[base] = []
                file_groups[base].append(txt_file)
            
            for base_name, files in file_groups.items():
                doc_file = None
                summary_file = None
                
                for f in files:
                    f_lower = f.stem.lower()
                    if any(x in f_lower for x in ['document', 'source', 'doc', 'src']):
                        doc_file = f
                    elif any(x in f_lower for x in ['summary', 'target', 'abs', 'tgt']):
                        summary_file = f
                
                if doc_file and summary_file:
                    try:
                        with open(doc_file, 'r', encoding='utf-8') as f:
                            document = f.read()
                        with open(summary_file, 'r', encoding='utf-8') as f:
                            summary = f.read()
                        
                        if document and summary:
                            all_data.append({
                                'document': document[:10000],
                                'summary': summary[:2000],
                                'doc_id': base_name,
                                'source': 'txt_pairs'
                            })
                    except Exception as e:
                        logger.debug(f"Error reading {base_name}: {e}")
        
        # .story files
        story_files = list(directory.rglob("*.story"))
        if story_files:
            logger.info(f"  Found {len(story_files)} story files")
            for story_file in tqdm(story_files[:2000], desc="Loading stories"):
                try:
                    with open(story_file, "r", encoding="utf-8") as f:
                        text = f.read()
                        if "@highlight" in text:
                            parts = text.split("@highlight")
                            document = parts[0].strip()
                            summary = " ".join(p.strip() for p in parts[1:])
                        else:
                            continue

                    if len(document) > 100 and len(summary) > 20:
                        all_data.append({
                            "document": document[:10000],
                            "summary": summary[:2000],
                            "doc_id": story_file.stem,
                            "source": "story"
                        })
                except Exception as e:
                    logger.debug(f"Error reading {story_file}: {e}")
        
        if all_data:
            return pd.DataFrame(all_data)
        
        return None
    
    def _extract_document_from_dict(self, data: dict) -> Optional[dict]:
        """
        Extract document and summary from a dictionary with common field names.
        """
        result = {}
        
        doc_fields = ['document', 'text', 'source', 'content', 'article', 'judgment', 'judgement', 'doc', 'src']
        for field in doc_fields:
            if field in data and isinstance(data[field], str) and len(data[field]) > 100:
                result['document'] = data[field][:10000]
                break
        
        summary_fields = ['summary', 'abstract', 'target', 'headline', 'conclusion', 'abs', 'tgt']
        for field in summary_fields:
            if field in data and isinstance(data[field], str) and len(data[field]) > 10:
                result['summary'] = data[field][:2000]
                break
        
        if 'id' in data:
            result['doc_id'] = data['id']
        elif 'case_id' in data:
            result['doc_id'] = data['case_id']
        
        if 'case_type' in data:
            result['case_type'] = data['case_type']
        
        if 'court' in data:
            result['court'] = data['court']
        
        return result if 'document' in result and 'summary' in result else None
    
    def _create_synthetic_summarization_data(self, dataset_type: str, n: int = 1000) -> pd.DataFrame:
        """
        Create synthetic summarization data for testing when actual data isn't available.
        """
        logger.info(f"Creating synthetic {dataset_type} data ({n} documents)...")
        np.random.seed(42)
        
        data = []
        
        case_templates = {
            'criminal': [
                "The appellant was convicted under Section {} IPC and sentenced to {} years imprisonment.",
                "This criminal appeal challenges the conviction for {}.",
                "The prosecution case is that the accused committed {} on the date of incident.",
                "The court below found the accused guilty of {} based on evidence.",
                "The appellant argues that the conviction is unsustainable.",
                "The learned counsel for the appellant submitted that the prosecution failed to prove its case beyond reasonable doubt.",
                "The state opposed the appeal contending that the evidence clearly establishes guilt."
            ],
            'civil': [
                "This civil appeal arises out of a dispute regarding {}.",
                "The plaintiff filed a suit for {} against the defendant.",
                "The matter pertains to {} under the Code of Civil Procedure.",
                "The trial court decreed the suit in favor of the plaintiff.",
                "The defendant appeals against the said decree.",
                "The dispute involves title to property situated at {}.",
                "Both parties led extensive evidence before the trial court."
            ],
            'constitutional': [
                "This writ petition under Article {} challenges the constitutional validity of {}.",
                "The petitioner contends that fundamental rights under Article {} have been violated.",
                "This matter involves interpretation of constitutional provisions.",
                "The respondent justifies the action under statutory authority.",
                "The court is called upon to decide the constitutional question.",
                "The petition raises important questions of public importance.",
                "Several intervenors appeared to assist the court."
            ]
        }
        
        summary_templates = {
            'criminal': [
                "Criminal appeal {}: Conviction under Section {} IPC {}.",
                "Court {} the criminal appeal, {} the conviction.",
                "Sentence modified to period already undergone.",
                "Appeal dismissed, conviction upheld.",
                "Benefit of doubt given, accused acquitted."
            ],
            'civil': [
                "Civil dispute regarding {} {}.",
                "Appeal {}: matter remanded for fresh consideration.",
                "Decree of trial court {}.",
                "Parties directed to file fresh pleadings.",
                "Suit decreed in favor of plaintiff."
            ],
            'constitutional': [
                "Constitutional challenge to {} {}.",
                "Writ petition {}: Article {} interpreted to include {}.",
                "Statutory provision {} upheld/struck down.",
                "Matter referred to larger bench.",
                "Fundamental rights held to be violated."
            ]
        }
        
        case_topics = {
            'criminal': ['murder', 'theft', 'robbery', 'assault', 'fraud', 'dacoity', 'rape', 'kidnapping'],
            'civil': ['land dispute', 'contract breach', 'property partition', 'tenancy', 'matrimonial', 'specific performance', 'easement rights'],
            'constitutional': ['service matter', 'taxation', 'election petition', 'education', 'reservation', 'fundamental rights', 'federalism']
        }
        
        ipc_sections = ['302', '376', '307', '324', '379', '420', '304', '326', '395', '498A']
        constitution_articles = ['14', '19', '21', '32', '226', '136', '141', '142']
        courts = ['Supreme Court', 'Delhi High Court', 'Bombay High Court', 'Madras High Court', 
                  'Calcutta High Court', 'Allahabad High Court', 'Karnataka High Court']
        
        for i in range(n):
            case_type = np.random.choice(['criminal', 'civil', 'constitutional'], p=[0.5, 0.3, 0.2])
            
            if case_type == 'criminal':
                topic = np.random.choice(case_topics['criminal'])
                section = np.random.choice(ipc_sections)
                years = np.random.randint(1, 15)
                
                doc_parts = []
                selected_templates = np.random.choice(case_templates['criminal'], 5, replace=False)
                for template in selected_templates:
                    if '{}' in template:
                        if 'Section' in template:
                            doc_parts.append(template.format(section, years))
                        else:
                            doc_parts.append(template.format(topic))
                    else:
                        doc_parts.append(template)
                
                document = ' '.join(doc_parts)
                outcome = np.random.choice(['allowed', 'dismissed', 'partly allowed'])
                summary = f"Criminal appeal {outcome}. Conviction under Section {section} IPC {outcome}. " + \
                         np.random.choice(summary_templates['criminal'])
                
            elif case_type == 'civil':
                topic = np.random.choice(case_topics['civil'])
                
                doc_parts = []
                selected_templates = np.random.choice(case_templates['civil'], 5, replace=False)
                for template in selected_templates:
                    if '{}' in template:
                        doc_parts.append(template.format(topic))
                    else:
                        doc_parts.append(template)
                
                document = ' '.join(doc_parts)
                outcome = np.random.choice(['allowed', 'dismissed', 'remanded'])
                summary = f"Civil appeal {outcome}. " + np.random.choice(summary_templates['civil'])
                
            else:  # constitutional
                topic = np.random.choice(case_topics['constitutional'])
                article = np.random.choice(constitution_articles)
                
                doc_parts = []
                selected_templates = np.random.choice(case_templates['constitutional'], 5, replace=False)
                for template in selected_templates:
                    if '{}' in template:
                        if 'Article' in template:
                            doc_parts.append(template.format(article, topic))
                        else:
                            doc_parts.append(template.format(topic))
                    else:
                        doc_parts.append(template)
                
                document = ' '.join(doc_parts)
                outcome = np.random.choice(['allowed', 'dismissed', 'partly allowed'])
                summary = f"Writ petition {outcome}. " + np.random.choice(summary_templates['constitutional'])
            
            data.append({
                'case_id': f'{dataset_type.upper()}_{i:05d}',
                'case_type': case_type,
                'court': np.random.choice(courts),
                'document': document,
                'summary': summary,
                'doc_length': len(document),
                'summary_length': len(summary),
                'year': np.random.randint(2015, 2025),
                'source': f'synthetic_{dataset_type}'
            })
        
        df = pd.DataFrame(data)
        
        output_path = self.processed_dir / f'{dataset_type}_synthetic.csv'
        df.to_csv(output_path, index=False)
        logger.info(f"   Saved synthetic data to {output_path}")
        
        return df
    
    def load_all_datasets(self) -> Dict[str, pd.DataFrame]:
        """
        Load all available summarization datasets from your folder structure.
        """
        datasets = {}
        
        print("\n📥 Loading summarization datasets...")
        
        # Load IN-Abs
        print("  IN-Abs: ", end="")
        try:
            df = self.load_in_abs(sample_size=5000)
            if df is not None and len(df) > 0:
                datasets['in_abs'] = df
                print(f"✅ {len(df)} documents")
            else:
                print("❌ Not found")
        except Exception as e:
            print(f"❌ Error: {e}")
        
        # Load IN-Ext
        print("  IN-Ext: ", end="")
        try:
            df = self.load_in_ext()
            if df is not None and len(df) > 0:
                datasets['in_ext'] = df
                print(f"✅ {len(df)} documents")
            else:
                print("❌ Not found")
        except Exception as e:
            print(f"❌ Error: {e}")
        
        # Load UK-Abs
        print("  UK-Abs: ", end="")
        try:
            df = self.load_uk_abs(sample_size=5000)
            if df is not None and len(df) > 0:
                datasets['uk_abs'] = df
                print(f"✅ {len(df)} documents")
            else:
                print("❌ Not found")
        except Exception as e:
            print(f"❌ Error: {e}")
        
        return datasets
    
    def prepare_training_data(self,
                             datasets: Optional[Dict] = None,
                             test_size: float = 0.1,
                             max_length: int = 1024) -> Dict:
        """
        Prepare data for training summarization model.
        Returns HuggingFace DatasetDict if available, otherwise plain dicts.
        """
        if datasets is None:
            datasets = self.load_all_datasets()
        
        # Combine datasets
        all_data = []
        for name, df in datasets.items():
            if df is not None and len(df) > 0:
                df['source_dataset'] = name
                all_data.append(df)
                logger.info(f"  {name}: {len(df)} documents")
        
        if not all_data:
            logger.warning("No datasets available, creating synthetic data")
            synthetic = self._create_synthetic_summarization_data('combined', n=5000)
            all_data.append(synthetic)
        
        combined_df = pd.concat(all_data, ignore_index=True)
        logger.info(f"Total combined documents: {len(combined_df)}")
        
        # Ensure required columns
        required_cols = ['document', 'summary']
        for col in required_cols:
            if col not in combined_df.columns:
                logger.error(f"Required column '{col}' not found in combined dataframe")
                return None
        
        # Clean and filter
        combined_df = combined_df.dropna(subset=['document', 'summary'])
        combined_df = combined_df[combined_df['document'].str.len() > 100]
        combined_df = combined_df[combined_df['summary'].str.len() > 20]
        
        # Truncate long documents
        combined_df['document'] = combined_df['document'].apply(
            lambda x: x[:10000] if len(x) > 10000 else x
        )
        
        # Add length columns
        combined_df['doc_len'] = combined_df['document'].str.len()
        combined_df['summary_len'] = combined_df['summary'].str.len()
        
        logger.info(f"After filtering: {len(combined_df)} documents")
        logger.info(f"Avg document length: {combined_df['doc_len'].mean():.0f} chars")
        logger.info(f"Avg summary length: {combined_df['summary_len'].mean():.0f} chars")
        
        # Use existing split column if available; otherwise create one
        if 'split' in combined_df.columns:
            train_df = combined_df[combined_df['split'] == 'train']
            test_df = combined_df[combined_df['split'] == 'test']
            
            if len(train_df) > 0 and len(test_df) > 0:
                logger.info(f"Using existing split: Train={len(train_df)}, Test={len(test_df)}")
            else:
                train_df, test_df = self._make_split(combined_df, test_size)
        else:
            train_df, test_df = self._make_split(combined_df, test_size)
        
        logger.info(f"Train set: {len(train_df)} documents")
        logger.info(f"Test set: {len(test_df)} documents")
        
        # Save splits
        train_path = self.processed_dir / 'train_data.csv'
        test_path = self.processed_dir / 'test_data.csv'
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        logger.info(f"Saved train data to {train_path}")
        logger.info(f"Saved test data to {test_path}")
        
        # Return as HuggingFace DatasetDict if available
        try:
            from datasets import Dataset, DatasetDict
            
            # Only keep columns that exist in both dataframes
            keep_cols = ['document', 'summary', 'source_dataset']
            if 'case_type' in train_df.columns:
                keep_cols.append('case_type')
            
            train_dataset = Dataset.from_pandas(train_df[keep_cols].reset_index(drop=True))
            test_dataset = Dataset.from_pandas(test_df[keep_cols].reset_index(drop=True))
            
            dataset_dict = DatasetDict({
                'train': train_dataset,
                'test': test_dataset
            })
            
            return dataset_dict
            
        except ImportError:
            logger.warning("datasets package not available, returning DataFrames")
            return {
                'train': train_df,
                'test': test_df,
                'combined': combined_df
            }

    def _make_split(self, df: pd.DataFrame, test_size: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Helper: create a stratified train/test split.

        WHY stratify on case_type:
            Without stratification, the random split might put all 'constitutional'
            cases in the test set, making your model never train on that category.
            Stratification guarantees proportional representation in both splits.
        
        WHY the try/except:
            sklearn's stratify will fail if any class has fewer than 2 samples
            (can't split 1 sample into train+test). We fall back to a plain split.
        """
        from sklearn.model_selection import train_test_split
        
        stratify_col = df['case_type'] if 'case_type' in df.columns else None
        
        try:
            train_df, test_df = train_test_split(
                df, test_size=test_size, random_state=42, stratify=stratify_col
            )
        except ValueError as e:
            # Happens when a class has < 2 samples — can't stratify
            logger.warning(f"Stratified split failed ({e}), falling back to random split.")
            train_df, test_df = train_test_split(
                df, test_size=test_size, random_state=42
            )
        
        return train_df, test_df
    
    def get_statistics(self, datasets: Optional[Dict] = None) -> Dict:
        """
        Get comprehensive statistics about summarization datasets.
        """
        if datasets is None:
            datasets = self.load_all_datasets()
        
        stats = {}
        
        for name, df in datasets.items():
            if df is not None and len(df) > 0:
                doc_lengths = df['document'].str.len() if 'document' in df.columns else pd.Series([0])
                summary_lengths = df['summary'].str.len() if 'summary' in df.columns else pd.Series([0])
                
                stats[name] = {
                    'total_documents': len(df),
                    'avg_doc_length': float(doc_lengths.mean()),
                    'median_doc_length': float(doc_lengths.median()),
                    'min_doc_length': float(doc_lengths.min()),
                    'max_doc_length': float(doc_lengths.max()),
                    'avg_summary_length': float(summary_lengths.mean()),
                    'median_summary_length': float(summary_lengths.median()),
                    'compression_ratio': float((summary_lengths / doc_lengths).mean()) if doc_lengths.sum() > 0 else 0,
                }
                
                if 'case_type' in df.columns:
                    stats[name]['case_types'] = df['case_type'].value_counts().to_dict()
        
        return stats


def main():
    """Main function to run summarization pipeline"""
    
    # Set up logging so diagnostic messages are visible in terminal
    # WHY basicConfig here: logger.warning() / logger.info() calls in the loader
    # are silent by default unless a handler is configured. This makes all warnings
    # visible so you can see exactly why a dataset falls back to synthetic.
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s"
    )

    print("="*60)
    print("LEGAL SUMMARIZATION DATASET PIPELINE")
    print("="*60)
    
    loader = SummarizationLoader()
    
    # Step 1: Check available datasets
    print("\n📋 Step 1: Available datasets:")
    for name, available in loader.available_datasets.items():
        status = "✅ Available" if available else "❌ Not found"
        print(f"  {name}: {status}")
    
    # Step 2: Load datasets
    print("\n📥 Step 2: Loading datasets...")
    datasets = loader.load_all_datasets()
    
    # Step 3: Get statistics
    print("\n📊 Step 3: Dataset statistics:")
    stats = loader.get_statistics(datasets)
    for name, dataset_stats in stats.items():
        print(f"\n  {name.upper()}:")
        for key, value in dataset_stats.items():
            if isinstance(value, dict):
                print(f"    {key}:")
                for k, v in list(value.items())[:5]:
                    print(f"      {k}: {v}")
            else:
                if isinstance(value, float):
                    print(f"    {key}: {value:.1f}")
                else:
                    print(f"    {key}: {value}")
    
    # Step 4: Prepare training data
    print("\n🔧 Step 4: Preparing training data...")
    training_data = loader.prepare_training_data(datasets)
    
    if training_data:
        if isinstance(training_data, dict) and 'train' in training_data:
            print(f"\n✅ Training data prepared:")
            if hasattr(training_data['train'], 'num_rows'):
                print(f"  Train size: {training_data['train'].num_rows}")
                print(f"  Test size: {training_data['test'].num_rows}")
            else:
                print(f"  Train size: {len(training_data['train'])}")
                print(f"  Test size: {len(training_data['test'])}")
    
    print(f"\n✅ Pipeline complete! All outputs saved to: {loader.processed_dir}")
    print("="*60)


if __name__ == "__main__":
    main()