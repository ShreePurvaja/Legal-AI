"""
Data Sampler Module
Creates manageable samples from large datasets for testing and development
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Dict, List, Optional, Tuple, Any
import json
import random
from datetime import datetime, timedelta
from sklearn.model_selection import StratifiedKFold

logger = logging.getLogger(__name__)

class DataSampler:
    """
    Create balanced samples from large datasets
    Useful for testing, development, and creating smaller working datasets
    """
    
    def __init__(self, output_dir: str = "./data/samples"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Data sampler initialized, samples will be saved to {self.output_dir}")
    
    def create_balanced_sample(self, 
                              df: pd.DataFrame,
                              sample_size: int = 100,
                              stratify_col: Optional[str] = None,
                              random_state: int = 42,
                              name: str = "sample") -> pd.DataFrame:
        """
        Create a balanced sample from the dataset
        """
        logger.info(f"Creating balanced sample of size {sample_size}")
        
        if len(df) <= sample_size:
            logger.warning(f"Dataset size ({len(df)}) <= sample size, returning full dataset")
            return df.copy()
        
        if stratify_col and stratify_col in df.columns:
            # Check if stratify column has enough samples per class
            class_counts = df[stratify_col].value_counts()
            min_samples = min(class_counts)
            
            if min_samples < sample_size / len(class_counts):
                logger.warning(f"Not enough samples in some classes for stratification. Using random sampling.")
                sample = df.sample(n=sample_size, random_state=random_state)
            else:
                # Stratified sampling
                try:
                    samples_per_class = int(sample_size / len(class_counts))
                    
                    sample = pd.DataFrame()
                    for class_name in class_counts.index:
                        class_df = df[df[stratify_col] == class_name]
                        n_samples = min(samples_per_class, len(class_df))
                        class_sample = class_df.sample(n=n_samples, random_state=random_state)
                        sample = pd.concat([sample, class_sample])
                    
                    # If we need more samples to reach sample_size, add from remaining
                    if len(sample) < sample_size:
                        remaining = sample_size - len(sample)
                        additional = df.drop(sample.index).sample(n=remaining, random_state=random_state)
                        sample = pd.concat([sample, additional])
                    
                except Exception as e:
                    logger.warning(f"Stratified sampling failed: {e}, using random sampling")
                    sample = df.sample(n=sample_size, random_state=random_state)
        else:
            # Simple random sampling
            sample = df.sample(n=sample_size, random_state=random_state)
        
        # Save sample
        self._save_sample(sample, name, {
            "type": "balanced",
            "sample_size": sample_size,
            "stratify_col": stratify_col,
            "original_size": len(df)
        })
        
        logger.info(f"Created sample with {len(sample)} records")
        return sample
    
    def create_time_based_sample(self,
                                df: pd.DataFrame,
                                date_col: str,
                                start_date: str,
                                end_date: str,
                                sample_size: Optional[int] = None,
                                name: str = "time_sample") -> pd.DataFrame:
        """
        Create sample based on date range
        """
        logger.info(f"Creating time-based sample from {start_date} to {end_date}")
        
        if date_col not in df.columns:
            logger.error(f"Date column '{date_col}' not found")
            return pd.DataFrame()
        
        # Convert to datetime if needed
        if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        
        # Filter by date range
        mask = (df[date_col] >= start_date) & (df[date_col] <= end_date)
        filtered = df[mask].copy()
        
        logger.info(f"Found {len(filtered)} records in date range")
        
        if sample_size and len(filtered) > sample_size:
            filtered = filtered.sample(n=sample_size, random_state=42)
            logger.info(f"Sampled to {sample_size} records")
        
        # Save sample
        self._save_sample(filtered, name, {
            "type": "time_based",
            "start_date": start_date,
            "end_date": end_date,
            "sample_size": len(filtered) if not sample_size else min(sample_size, len(filtered)),
            "original_size": len(df)
        })
        
        return filtered
    
    def create_kfold_samples(self,
                            df: pd.DataFrame,
                            n_splits: int = 5,
                            stratify_col: Optional[str] = None,
                            random_state: int = 42,
                            name_prefix: str = "kfold") -> List[Dict]:
        """
        Create K-fold cross-validation samples
        """
        logger.info(f"Creating {n_splits}-fold cross-validation samples")
        
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        
        samples = []
        
        if stratify_col and stratify_col in df.columns:
            y = df[stratify_col]
        else:
            y = np.zeros(len(df))
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(df, y)):
            train_fold = df.iloc[train_idx].copy()
            val_fold = df.iloc[val_idx].copy()
            
            fold_data = {
                'fold': fold + 1,
                'train': train_fold,
                'validation': val_fold,
                'train_size': len(train_fold),
                'val_size': len(val_fold)
            }
            
            samples.append(fold_data)
            
            # Save each fold
            self._save_sample(train_fold, f"{name_prefix}_fold{fold+1}_train", {
                "type": "kfold_train",
                "fold": fold + 1,
                "total_folds": n_splits
            })
            
            self._save_sample(val_fold, f"{name_prefix}_fold{fold+1}_val", {
                "type": "kfold_validation",
                "fold": fold + 1,
                "total_folds": n_splits
            })
            
            logger.info(f"  Fold {fold + 1}: Train={len(train_fold)}, Val={len(val_fold)}")
        
        return samples
    
    def create_domain_sample(self,
                            df: pd.DataFrame,
                            domain_col: str,
                            domain_value: str,
                            sample_size: Optional[int] = None,
                            name: Optional[str] = None) -> pd.DataFrame:
        """
        Create sample for a specific domain (e.g., criminal cases only)
        """
        if name is None:
            name = f"domain_{domain_value}"
        
        logger.info(f"Creating sample for {domain_col} = {domain_value}")
        
        if domain_col not in df.columns:
            logger.error(f"Column '{domain_col}' not found")
            return pd.DataFrame()
        
        # Filter by domain
        filtered = df[df[domain_col] == domain_value].copy()
        logger.info(f"Found {len(filtered)} records with {domain_col} = {domain_value}")
        
        if sample_size and len(filtered) > sample_size:
            filtered = filtered.sample(n=sample_size, random_state=42)
            logger.info(f"Sampled to {sample_size} records")
        
        # Save sample
        self._save_sample(filtered, name, {
            "type": "domain_sample",
            "domain_col": domain_col,
            "domain_value": domain_value,
            "sample_size": len(filtered) if not sample_size else min(sample_size, len(filtered)),
            "original_size": len(df[df[domain_col] == domain_value])
        })
        
        return filtered
    
    def create_balanced_domain_sample(self,
                                     df: pd.DataFrame,
                                     domain_col: str,
                                     samples_per_domain: int = 50,
                                     random_state: int = 42,
                                     name: str = "balanced_domains") -> pd.DataFrame:
        """
        Create balanced sample across domains
        """
        logger.info(f"Creating balanced sample with {samples_per_domain} per domain")
        
        if domain_col not in df.columns:
            logger.error(f"Column '{domain_col}' not found")
            return pd.DataFrame()
        
        domains = df[domain_col].unique()
        samples = []
        domain_stats = {}
        
        for domain in domains:
            domain_df = df[df[domain_col] == domain]
            n_samples = min(samples_per_domain, len(domain_df))
            
            if n_samples > 0:
                domain_sample = domain_df.sample(n=n_samples, random_state=random_state)
                samples.append(domain_sample)
                domain_stats[domain] = n_samples
                logger.info(f"  {domain}: {n_samples} samples (total: {len(domain_df)})")
        
        if samples:
            result = pd.concat(samples, ignore_index=True)
            
            # Save sample
            self._save_sample(result, name, {
                "type": "balanced_domain",
                "domain_col": domain_col,
                "samples_per_domain": samples_per_domain,
                "domain_stats": domain_stats,
                "total_samples": len(result)
            })
            
            logger.info(f"Total balanced sample size: {len(result)}")
            return result
        else:
            return pd.DataFrame()
    
    def create_random_sample(self,
                            df: pd.DataFrame,
                            sample_size: int = 100,
                            random_state: int = 42,
                            name: str = "random_sample") -> pd.DataFrame:
        """
        Create simple random sample
        """
        logger.info(f"Creating random sample of size {sample_size}")
        
        if len(df) <= sample_size:
            logger.warning(f"Dataset size ({len(df)}) <= sample size, returning full dataset")
            return df.copy()
        
        sample = df.sample(n=sample_size, random_state=random_state)
        
        # Save sample
        self._save_sample(sample, name, {
            "type": "random",
            "sample_size": sample_size,
            "original_size": len(df)
        })
        
        return sample
    
    def create_synthetic_case(self, case_type: str = "random") -> Dict:
        """
        Create a synthetic case for testing
        """
        if case_type == "random":
            case_type = np.random.choice(["criminal", "civil", "constitutional", "bail"])
        
        base_case = {
            "case_id": f"SYN_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{random.randint(1000, 9999)}",
            "filing_date": (datetime.now() - timedelta(days=random.randint(30, 1000))).strftime("%Y-%m-%d"),
            "court": np.random.choice(["Supreme Court", "Delhi High Court", "Bombay High Court", 
                                       "Madras High Court", "Calcutta High Court", "Allahabad High Court"]),
            "judge": f"Justice {random.choice(['A.', 'B.', 'C.', 'D.', 'E.'])} {random.choice(['Sharma', 'Verma', 'Singh', 'Reddy', 'Patel'])}"
        }
        
        if case_type == "criminal":
            case = {
                **base_case,
                "case_type": "criminal",
                "case_title": f"State vs {random.choice(['Ram', 'Shyam', 'Sita', 'Mohan', 'Ramesh'])}",
                "ipc_sections": random.sample(['302', '376', '307', '324', '379', '420', '304', '326'], k=random.randint(1, 3)),
                "days_in_custody": random.randint(30, 800),
                "max_sentence_years": random.choice([3, 5, 7, 10, 14, 20]),
                "has_lawyer": random.choice([True, False]),
                "bail_status": random.choice(["Pending", "Granted", "Rejected"]),
                "crime_type": random.choice(["Murder", "Theft", "Assault", "Fraud", "Rape"]),
                "facts": f"The accused was arrested on {random.choice(['suspicion', 'evidence'])} of committing {random.choice(['murder', 'theft', 'assault'])}. The prosecution alleges that on the date of incident, the accused {random.choice(['used weapon', 'broke into house', 'caused hurt'])}."
            }
        
        elif case_type == "bail":
            case = {
                **base_case,
                "case_type": "bail",
                "case_title": f"Bail Application of {random.choice(['Ram', 'Shyam', 'Sita', 'Mohan'])}",
                "crime_section": random.choice(['302', '376', '307', '324', '379', '420']),
                "days_in_custody": random.randint(30, 500),
                "has_lawyer": random.choice([True, False]),
                "bail_outcome": random.choice(["Granted", "Rejected", "Pending"]),
                "is_urgent": random.choice([True, False]),
                "grounds": random.choice(["No criminal antecedents", "Long incarceration", "Investigation complete", "Witnesses examined"])
            }
        
        elif case_type == "civil":
            case = {
                **base_case,
                "case_type": "civil",
                "case_title": f"{random.choice(['Ram', 'Shyam', 'Sita'])} vs {random.choice(['State', 'Corporation', 'Private Party', 'Municipal Corporation'])}",
                "dispute_type": random.choice(["property", "contract", "tort", "family", "land"]),
                "financial_value": random.randint(100000, 10000000),
                "has_lawyer": random.choice([True, False]),
                "status": random.choice(["Pending", "Disposed", "Partially Disposed"]),
                "relief_sought": random.choice(["Possession", "Damages", "Injunction", "Specific Performance"])
            }
        
        else:  # constitutional
            case = {
                **base_case,
                "case_type": "constitutional",
                "case_title": f"Writ Petition by {random.choice(['Ram', 'Shyam', 'Sita', 'NGO'])}",
                "articles": random.sample(['14', '19', '21', '32', '226', '136'], k=random.randint(1, 3)),
                "public_importance": random.choice([True, False]),
                "has_lawyer": random.choice([True, False]),
                "status": random.choice(["Pending", "Disposed"]),
                "issue": random.choice(["Service matter", "Taxation", "Fundamental Rights", "Election dispute"])
            }
        
        return case
    
    def create_synthetic_dataset(self, 
                                n_cases: int = 1000,
                                case_types: Optional[List[str]] = None,
                                random_state: int = 42,
                                name: str = "synthetic_dataset") -> pd.DataFrame:
        """
        Create a complete synthetic dataset for testing
        """
        logger.info(f"Creating synthetic dataset with {n_cases} cases")
        np.random.seed(random_state)
        random.seed(random_state)
        
        if case_types is None:
            case_types = ["criminal", "civil", "constitutional", "bail"]
        
        cases = []
        for i in range(n_cases):
            case_type = np.random.choice(case_types)
            case = self.create_synthetic_case(case_type)
            case["id"] = i + 1
            cases.append(case)
        
        df = pd.DataFrame(cases)
        
        # Add urgency scores for relevant cases
        if 'days_in_custody' in df.columns:
            df['urgency_score'] = 0
            
            # Long custody
            mask = df['days_in_custody'] > 180
            df.loc[mask, 'urgency_score'] += 40
            df.loc[df['days_in_custody'] > 365, 'urgency_score'] += 20
            
            # No lawyer
            if 'has_lawyer' in df.columns:
                df.loc[df['has_lawyer'] == False, 'urgency_score'] += 30
            
            # Bail status
            if 'bail_status' in df.columns:
                df.loc[df['bail_status'] == 'Pending', 'urgency_score'] += 20
                df.loc[df['bail_status'] == 'Rejected', 'urgency_score'] += 15
            elif 'bail_outcome' in df.columns:
                df.loc[df['bail_outcome'] == 'Pending', 'urgency_score'] += 20
                df.loc[df['bail_outcome'] == 'Rejected', 'urgency_score'] += 15
            
            # Severe crimes
            severe_sections = ['302', '376', '307']
            if 'ipc_sections' in df.columns:
                for idx, sections in df['ipc_sections'].items():
                    if isinstance(sections, list) and any(s in str(sections) for s in severe_sections):
                        df.loc[idx, 'urgency_score'] += 10
            
            df['urgency_score'] = df['urgency_score'].clip(0, 100)
            df['is_urgent'] = (df['urgency_score'] >= 60).astype(int)
        
        # Save dataset
        self._save_sample(df, name, {
            "type": "synthetic",
            "n_cases": n_cases,
            "case_types": case_types,
            "columns": df.columns.tolist()
        })
        
        logger.info(f"Created synthetic dataset with columns: {df.columns.tolist()}")
        return df
    
    def _save_sample(self, df: pd.DataFrame, name: str, metadata: Dict):
        """
        Save sample to disk with metadata
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = name.replace(" ", "_").lower()
        
        # Save data
        csv_path = self.output_dir / f"{safe_name}_{timestamp}.csv"
        df.to_csv(csv_path, index=False)
        
        # Save metadata
        metadata_path = self.output_dir / f"{safe_name}_{timestamp}_metadata.json"
        metadata.update({
            "filename": str(csv_path),
            "timestamp": timestamp,
            "rows": len(df),
            "columns": df.columns.tolist()
        })
        
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, default=str)
        
        logger.info(f"Saved sample to {csv_path} with metadata")
    
    def load_sample(self, name: str, timestamp: Optional[str] = None) -> pd.DataFrame:
        """
        Load a previously saved sample
        """
        if timestamp:
            pattern = f"{name}_{timestamp}.csv"
        else:
            # Get latest
            files = list(self.output_dir.glob(f"{name}_*.csv"))
            if not files:
                logger.error(f"No sample found with name {name}")
                return None
            pattern = sorted(files)[-1].name
        
        file_path = self.output_dir / pattern
        if not file_path.exists():
            logger.error(f"Sample file not found: {file_path}")
            return None
        
        logger.info(f"Loading sample from {file_path}")
        return pd.read_csv(file_path)


def main():
    """Main function to demonstrate data sampling"""
    print("="*60)
    print("DATA SAMPLER DEMO")
    print("="*60)
    
    sampler = DataSampler()
    
    # Create synthetic dataset for demo
    print("\n📊 Creating synthetic dataset...")
    df = sampler.create_synthetic_dataset(n_cases=5000, name="demo_full")
    print(f"  Created {len(df)} synthetic cases")
    
    # Create different types of samples
    print("\n🔧 Creating samples...")
    
    # 1. Random sample
    random_sample = sampler.create_random_sample(df, sample_size=100, name="demo_random")
    print(f"  Random sample: {len(random_sample)} cases")
    
    # 2. Balanced sample by case type
    balanced_sample = sampler.create_balanced_sample(
        df, sample_size=200, stratify_col='case_type', name="demo_balanced"
    )
    print(f"  Balanced sample: {len(balanced_sample)} cases")
    print(f"    Distribution: {balanced_sample['case_type'].value_counts().to_dict()}")
    
    # 3. Domain sample (criminal only)
    criminal_sample = sampler.create_domain_sample(
        df, domain_col='case_type', domain_value='criminal', sample_size=100, name="demo_criminal"
    )
    print(f"  Criminal sample: {len(criminal_sample)} cases")
    
    # 4. Balanced domain sample
    balanced_domains = sampler.create_balanced_domain_sample(
        df, domain_col='case_type', samples_per_domain=50, name="demo_balanced_domains"
    )
    print(f"  Balanced domains: {len(balanced_domains)} cases")
    
    # 5. K-fold samples
    kfold_samples = sampler.create_kfold_samples(
        df, n_splits=3, stratify_col='case_type', name_prefix="demo_kfold"
    )
    print(f"  K-fold samples: {len(kfold_samples)} folds created")
    
    print(f"\n✅ All samples saved to: {sampler.output_dir}")
    print("="*60)


if __name__ == "__main__":
    main()