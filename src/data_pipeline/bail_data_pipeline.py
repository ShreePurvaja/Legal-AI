"""
Load and process IndianBailJudgments-1200 dataset
Handles your specific data structure with lists in JSON
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import logging
from typing import Dict, List, Optional, Tuple, Any
from sklearn.model_selection import train_test_split
import glob
import re
from datetime import datetime
import os
import ast  # For safely evaluating strings that might be lists

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class BailDatasetLoader:
    """
    Load and process the IndianBailJudgments-1200 dataset
    Handles your specific data structure with lists in JSON
    """
    
    def __init__(self, data_dir: str = None):
        """
        Initialize with automatic path detection
        """
        if data_dir is None:
            # Get project root (D:\LegalAI)
            project_root = Path(__file__).parent.parent.parent
            self.data_dir = project_root / "data" / "raw" / "indian_bail"
        else:
            self.data_dir = Path(data_dir)
        
        self.processed_dir = Path("./data/processed/bail_processed")
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        # PDF directory
        self.pdf_dir = self.data_dir / "IndianBailJudgments-1200_PDFS"
        
        logger.info(f"Data directory: {self.data_dir}")
        logger.info(f"PDF directory: {self.pdf_dir}")
        
        # Check if files exist
        self.json_file = self.data_dir / "indian_bail_judgments.json"
        self.csv_file = self.data_dir / "indian_bail_judgments.csv"
        self.excel_file = self.data_dir / "indian_bail_judgments.xlsx"
        
        logger.info(f"JSON file exists: {self.json_file.exists()}")
        logger.info(f"CSV file exists: {self.csv_file.exists()}")
        logger.info(f"Excel file exists: {self.excel_file.exists()}")
        logger.info(f"PDF directory exists: {self.pdf_dir.exists()}")
        
        if self.pdf_dir.exists():
            pdf_files = list(self.pdf_dir.glob("*.PDF")) + list(self.pdf_dir.glob("*.pdf"))
            logger.info(f"Found {len(pdf_files)} PDF files")
    
    def load_data(self) -> pd.DataFrame:
        """
        Load bail dataset from your actual files
        """
        # Try JSON first (your main dataset with proper list structures)
        if self.json_file.exists():
            logger.info(f"Loading data from {self.json_file}")
            df = self._load_json(self.json_file)
            if df is not None and len(df) > 0:
                logger.info(f"Successfully loaded {len(df)} records from JSON")
                return df
        
        # Try CSV next
        if self.csv_file.exists():
            logger.info(f"Loading data from {self.csv_file}")
            df = self._load_csv(self.csv_file)
            if df is not None and len(df) > 0:
                logger.info(f"Successfully loaded {len(df)} records from CSV")
                return df
        
        # Try Excel last
        if self.excel_file.exists():
            logger.info(f"Loading data from {self.excel_file}")
            df = self._load_excel(self.excel_file)
            if df is not None and len(df) > 0:
                logger.info(f"Successfully loaded {len(df)} records from Excel")
                return df
        
        # If no files found
        logger.error("No dataset files found! Please check the paths.")
        return pd.DataFrame()
    
    def _load_json(self, file_path: Path) -> Optional[pd.DataFrame]:
        """Load from JSON file - handles your list structures"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Your JSON is a list of 1200 objects
            if isinstance(data, list):
                df = pd.DataFrame(data)
                logger.info(f"JSON loaded: {len(df)} records, {len(df.columns)} columns")
                return df
            else:
                logger.error(f"Unexpected JSON structure: {type(data)}")
                return None
            
        except Exception as e:
            logger.error(f"Error loading JSON: {e}")
            return None
    
    def _load_csv(self, file_path: Path) -> Optional[pd.DataFrame]:
        """Load from CSV file - handles lists stored as strings"""
        try:
            # Try different encodings
            encodings = ['utf-8', 'latin1', 'iso-8859-1', 'cp1252']
            for encoding in encodings:
                try:
                    df = pd.read_csv(file_path, encoding=encoding)
                    logger.info(f"CSV loaded with {encoding}: {len(df)} records")
                    
                    # Convert string representations of lists back to actual lists
                    list_columns = ['ipc_sections', 'legal_issues', 'legal_principles_discussed']
                    for col in list_columns:
                        if col in df.columns:
                            df[col] = df[col].apply(self._safe_eval_list)
                    
                    return df
                except UnicodeDecodeError:
                    continue
                except Exception as e:
                    logger.debug(f"Error with {encoding}: {e}")
                    continue
            
            # Try with default
            df = pd.read_csv(file_path)
            logger.info(f"CSV loaded with default encoding: {len(df)} records")
            return df
            
        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            return None
    
    def _load_excel(self, file_path: Path) -> Optional[pd.DataFrame]:
        """Load from Excel file"""
        try:
            df = pd.read_excel(file_path)
            logger.info(f"Excel loaded: {len(df)} records")
            
            # Convert string representations of lists back to actual lists
            list_columns = ['ipc_sections', 'legal_issues', 'legal_principles_discussed']
            for col in list_columns:
                if col in df.columns:
                    df[col] = df[col].apply(self._safe_eval_list)
            
            return df
        except Exception as e:
            logger.error(f"Error loading Excel: {e}")
            return None
    
    def _safe_eval_list(self, x):
        """Safely evaluate string that might represent a list"""
        if pd.isna(x):
            return []
        if isinstance(x, list):
            return x
        try:
            # Try to evaluate the string as a Python literal
            result = ast.literal_eval(str(x))
            if isinstance(result, list):
                return result
            return [str(x)]
        except:
            # If it's a comma-separated string
            if isinstance(x, str) and ',' in x:
                return [item.strip() for item in x.split(',')]
            return [str(x)]
    
    def explore_data(self, df: pd.DataFrame):
        """Print basic information about the dataset"""
        print("\n" + "="*60)
        print("DATASET EXPLORATION")
        print("="*60)
        
        print(f"\n📊 Basic Info:")
        print(f"  Total records: {len(df)}")
        print(f"  Total columns: {len(df.columns)}")
        
        print(f"\n📋 Column Names:")
        for i, col in enumerate(df.columns[:20]):  # Show first 20 columns
            print(f"  {i+1}. {col}")
        
        if len(df.columns) > 20:
            print(f"  ... and {len(df.columns) - 20} more")
        
        print(f"\n🔍 Data Types:")
        print(df.dtypes.value_counts())
        
        print(f"\n📈 Missing Values:")
        missing = df.isnull().sum()
        missing = missing[missing > 0].sort_values(ascending=False)
        if len(missing) > 0:
            for col, count in missing.head(10).items():
                print(f"  {col}: {count} missing ({count/len(df)*100:.1f}%)")
        else:
            print("  No missing values found")
        
        # Check list columns
        print(f"\n📋 List Columns Sample:")
        list_cols = ['ipc_sections', 'legal_issues', 'legal_principles_discussed']
        for col in list_cols:
            if col in df.columns:
                sample = df[col].iloc[0]
                print(f"  {col}: {type(sample)} - {str(sample)[:100]}...")
    
    def map_pdf_to_cases(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Map PDF files to cases based on source_filename
        """
        if not self.pdf_dir.exists():
            logger.warning(f"PDF directory not found: {self.pdf_dir}")
            df['pdf_path'] = None
            return df
        
        # Get all PDF files
        pdf_files = list(self.pdf_dir.glob("*.PDF")) + list(self.pdf_dir.glob("*.pdf"))
        logger.info(f"Found {len(pdf_files)} PDF files")
        
        # Create mapping from filename to full path
        pdf_map = {}
        for pdf_path in pdf_files:
            pdf_map[pdf_path.name] = str(pdf_path)
        
        # Add PDF path to dataframe using source_filename
        if 'source_filename' in df.columns:
            df['pdf_path'] = df['source_filename'].map(pdf_map)
        else:
            df['pdf_path'] = None
        
        # Count mapped PDFs
        mapped_count = df['pdf_path'].notna().sum()
        logger.info(f"Mapped {mapped_count} cases to PDF files")
        
        return df
    
    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract key features from the data
        Handles list-type columns properly
        """
        logger.info("Extracting features...")
        
        # Try to extract days in custody from facts
        df['days_in_custody'] = 0
        if 'facts' in df.columns:
            for idx, facts in df['facts'].items():
                if pd.isna(facts) or not isinstance(facts, str):
                    continue
                facts_str = str(facts).lower()
                # Look for patterns like "in custody for 120 days", "detained for 6 months", etc.
                patterns = [
                    r'(\d+)\s*days?\s+in\s+custody',
                    r'(\d+)\s*days?\s+detention',
                    r'under\s+trial\s+for\s+(\d+)\s*days?',
                    r'jail\s+for\s+(\d+)\s*days?',
                    r'(\d+)\s*months?\s+in\s+custody',
                    r'(\d+)\s*years?\s+in\s+custody',
                    r'custody\s+for\s+(\d+)\s*days?',
                    r'detained\s+for\s+(\d+)\s*days?',
                    r'incarcerated\s+for\s+(\d+)\s*days?'
                ]
                for pattern in patterns:
                    match = re.search(pattern, facts_str)
                    if match:
                        value = int(match.group(1))
                        if 'month' in pattern:
                            value = value * 30
                        elif 'year' in pattern:
                            value = value * 365
                        df.loc[idx, 'days_in_custody'] = value
                        break
        
        # Try to extract lawyer information from facts
        df['has_lawyer'] = False
        if 'facts' in df.columns:
            for idx, facts in df['facts'].items():
                if pd.isna(facts) or not isinstance(facts, str):
                    continue
                facts_str = str(facts).lower()
                lawyer_indicators = ['advocate', 'counsel', 'lawyer', 'represented by', 'appearing for', 
                                     'senior counsel', 'defence counsel', 'legal representative']
                if any(indicator in facts_str for indicator in lawyer_indicators):
                    df.loc[idx, 'has_lawyer'] = True
        
        # Extract crime severity based on IPC sections
        df['crime_severity'] = 5  # Default medium
        severe_sections = ['302', '376', '307', '304', '396', '364', '326', '395', '120B']  # Most severe
        very_severe = ['302', '376']  # Murder, Rape - highest severity
        
        if 'ipc_sections' in df.columns:
            for idx, sections in df['ipc_sections'].items():

                # Handle missing values safely
                if sections is None or (isinstance(sections, float) and pd.isna(sections)):
                    continue

                sections_list = []

                # Case 1: already a list (JSON dataset)
                if isinstance(sections, list):
                    sections_list = [str(s).strip() for s in sections]

                # Case 2: string representation of list
                elif isinstance(sections, str):
                    sections_list = self._safe_eval_list(sections)

                # Case 3: other type
                else:
                    sections_list = [str(sections)]
                
                sections_str = ' '.join(sections_list)
                
                # Check for very severe IPC sections
                if any(sev in sections_str for sev in very_severe):
                    df.loc[idx, 'crime_severity'] = 10
                # Check for severe IPC sections
                elif any(sev in sections_str for sev in severe_sections):
                    df.loc[idx, 'crime_severity'] = 8
                # Default to medium
                else:
                    df.loc[idx, 'crime_severity'] = 5
        
        # Check for special laws (UA(P) Act, etc.)
        df['has_special_laws'] = False
        if 'special_laws' in df.columns:
            special_mask = df['special_laws'].notna() & (df['special_laws'].astype(str).str.len() > 2)
            df.loc[special_mask, 'has_special_laws'] = True
            # Increase severity for special laws
            df.loc[special_mask, 'crime_severity'] = df.loc[special_mask, 'crime_severity'].apply(lambda x: max(x, 9))
        
        # Check if bail was cancelled
        df['is_bail_cancellation'] = False
        if 'bail_cancellation_case' in df.columns:
            df['is_bail_cancellation'] = df['bail_cancellation_case'].fillna(False)
        
        # Check if landmark case
        df['is_landmark'] = False
        if 'landmark_case' in df.columns:
            df['is_landmark'] = df['landmark_case'].fillna(False)
        
        # Use detailed bail outcome if available
        df['bail_outcome_final'] = df['bail_outcome']
        if 'bail_outcome_label_detailed' in df.columns:
            # Use detailed where available, fall back to simple
            df['bail_outcome_final'] = df['bail_outcome_label_detailed'].fillna(df['bail_outcome'])
        
        # Log the distribution of crime severity
        logger.info(f"Crime severity distribution:\n{df['crime_severity'].value_counts().sort_index()}")
        
        return df
    
    def calculate_urgency_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate urgency score for each case
        """
        logger.info("Calculating urgency scores...")
        
        # Initialize score
        df['urgency_score'] = 0
        df['urgency_factors'] = ''
        df['needs_legal_aid'] = False
        
        # Factor 1: Days in custody
        if 'days_in_custody' in df.columns:
            days = df['days_in_custody'].fillna(0)
            
            # Score based on days
            df['custody_score'] = 0
            df.loc[days > 730, 'custody_score'] = 40  # > 2 years
            df.loc[(days > 365) & (days <= 730), 'custody_score'] = 30  # 1-2 years
            df.loc[(days > 180) & (days <= 365), 'custody_score'] = 20  # 6-12 months
            df.loc[(days > 90) & (days <= 180), 'custody_score'] = 10  # 3-6 months
            
            df['urgency_score'] += df['custody_score']
            df.loc[df['custody_score'] > 0, 'urgency_factors'] += 'long_custody;'
        
        # Factor 2: Crime severity
        if 'crime_severity' in df.columns:
            df['crime_severity'] = pd.to_numeric(df['crime_severity'], errors='coerce').fillna(5)
            
            severe_mask = df['crime_severity'] >= 8
            df.loc[severe_mask, 'urgency_score'] += 20
            df.loc[severe_mask, 'urgency_factors'] += 'severe_crime;'
            
            very_severe_mask = df['crime_severity'] >= 10
            df.loc[very_severe_mask, 'urgency_score'] += 10  # Additional 10
            df.loc[very_severe_mask, 'urgency_factors'] += 'very_severe_crime;'
        
        # Factor 3: Legal representation
        if 'has_lawyer' in df.columns:
            no_lawyer = df['has_lawyer'] == False
            df.loc[no_lawyer, 'urgency_score'] += 30
            df.loc[no_lawyer, 'urgency_factors'] += 'no_lawyer;'
            df.loc[no_lawyer, 'needs_legal_aid'] = True
        
        # Factor 4: Bail outcome
        if 'bail_outcome_final' in df.columns:
            outcome_lower = df['bail_outcome_final'].astype(str).str.lower()
            
            # Check for pending
            pending = outcome_lower.str.contains('pending', na=False)
            df.loc[pending, 'urgency_score'] += 20
            df.loc[pending, 'urgency_factors'] += 'bail_pending;'
            
            # Check for rejected
            rejected = outcome_lower.str.contains('reject', na=False)
            df.loc[rejected, 'urgency_score'] += 15
            df.loc[rejected, 'urgency_factors'] += 'bail_rejected;'
        
        # Factor 5: Special laws (UA(P) Act, etc.)
        if 'has_special_laws' in df.columns:
            df.loc[df['has_special_laws'], 'urgency_score'] += 15
            df.loc[df['has_special_laws'], 'urgency_factors'] += 'special_laws;'
        
        # Factor 6: Bail cancellation case
        if 'is_bail_cancellation' in df.columns:
            df.loc[df['is_bail_cancellation'], 'urgency_score'] += 25
            df.loc[df['is_bail_cancellation'], 'urgency_factors'] += 'bail_cancellation;'
        
        # Cap at 100
        df['urgency_score'] = df['urgency_score'].clip(0, 100)
        
        # Create urgency levels
        def get_level(score):
            if score >= 80:
                return 'CRITICAL'
            elif score >= 60:
                return 'HIGH'
            elif score >= 40:
                return 'MEDIUM'
            elif score >= 20:
                return 'LOW'
            else:
                return 'ROUTINE'
        
        df['urgency_level'] = df['urgency_score'].apply(get_level)
        
        # Binary classification
        df['is_urgent'] = (df['urgency_score'] >= 60).astype(int)
        
        # Print distribution
        logger.info(f"Urgency distribution:\n{df['urgency_level'].value_counts()}")
        
        # Show sample of high urgency cases
        high_urgency = df[df['urgency_score'] >= 60].head(3)
        if len(high_urgency) > 0:
            logger.info("\nSample high urgency cases:")
            for idx, row in high_urgency.iterrows():
                logger.info(f"  Case {row.get('case_id', 'Unknown')}: Score={row['urgency_score']}, Factors={row['urgency_factors']}")
        
        return df
    
    def save_outputs(self, df: pd.DataFrame):
        """
        Save processed data in CSV format
        """
        logger.info("Saving outputs...")
        
        # Save main dataframe as CSV
        csv_path = self.processed_dir / 'bail_processed.csv'
        df.to_csv(csv_path, index=False, encoding='utf-8')
        logger.info(f"Saved main data to {csv_path}")
        
        # Calculate statistics
        stats = {
            'total_cases': len(df),
            'avg_urgency_score': float(df['urgency_score'].mean()),
            'median_urgency_score': float(df['urgency_score'].median()),
            'critical_cases': int((df['urgency_level'] == 'CRITICAL').sum()),
            'high_cases': int((df['urgency_level'] == 'HIGH').sum()),
            'medium_cases': int((df['urgency_level'] == 'MEDIUM').sum()),
            'low_cases': int((df['urgency_level'] == 'LOW').sum()),
            'routine_cases': int((df['urgency_level'] == 'ROUTINE').sum()),
            'cases_needing_legal_aid': int(df['needs_legal_aid'].sum()),
            'cases_with_special_laws': int(df['has_special_laws'].sum()) if 'has_special_laws' in df.columns else 0,
            'bail_cancellation_cases': int(df['is_bail_cancellation'].sum()) if 'is_bail_cancellation' in df.columns else 0,
        }
        
        # Add bail outcome stats
        if 'bail_outcome_final' in df.columns:
            stats['bail_outcome_distribution'] = df['bail_outcome_final'].value_counts().head(10).to_dict()
        
        stats_path = self.processed_dir / 'bail_statistics.json'
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2)
        logger.info(f"Saved statistics to {stats_path}")
        
        # Save legal aid candidates
        legal_aid = df[df['needs_legal_aid'] == True].copy()
        if len(legal_aid) > 0:
            legal_aid['referral_date'] = datetime.now().date()
            legal_aid['referral_authority'] = 'District Legal Services Authority'
            legal_aid['referral_priority'] = legal_aid['urgency_level']
            legal_aid_path = self.processed_dir / 'legal_aid_candidates.csv'
            legal_aid.to_csv(legal_aid_path, index=False)
            logger.info(f"Saved {len(legal_aid)} legal aid candidates")
        
        # Save PDF mapping
        if 'pdf_path' in df.columns:
            pdf_mapping = df[['case_id', 'source_filename', 'pdf_path']].dropna()
            pdf_path = self.processed_dir / 'pdf_mapping.csv'
            pdf_mapping.to_csv(pdf_path, index=False)
            logger.info(f"Saved PDF mapping for {len(pdf_mapping)} files")
    
    def prepare_training_data(self, df: Optional[pd.DataFrame] = None) -> Dict:
        """
        Prepare data for training urgency prediction model
        """
        if df is None:
            df = pd.read_csv(self.processed_dir / 'bail_processed.csv')
        
        logger.info("Preparing training data...")
        
        # Select features for model
        feature_cols = []
        
        # Numeric features
        numeric_features = ['days_in_custody', 'crime_severity', 'urgency_score']
        feature_cols.extend([f for f in numeric_features if f in df.columns])
        
        # Boolean features
        bool_features = ['has_lawyer', 'needs_legal_aid', 'has_special_laws', 'is_bail_cancellation']
        feature_cols.extend([f for f in bool_features if f in df.columns])
        
        # Create feature matrix
        available_features = [f for f in feature_cols if f in df.columns]
        X = df[available_features].copy()
        
        # Target variable
        y = df['is_urgent'] if 'is_urgent' in df.columns else None
        
        # Fill missing values
        X = X.fillna(0)
        
        if y is not None:
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            logger.info(f"Training data prepared: {X_train.shape[0]} train, {X_test.shape[0]} test")
            logger.info(f"Features: {available_features}")
            
            return {
                'X_train': X_train,
                'X_test': X_test,
                'y_train': y_train,
                'y_test': y_test,
                'feature_names': available_features,
                'df': df
            }
        else:
            return {
                'X': X,
                'feature_names': available_features,
                'df': df
            }


def main():
    """Main function to run the bail data pipeline"""
    print("="*60)
    print("INDIAN BAIL JUDGMENTS DATASET PIPELINE")
    print("="*60)
    
    # Initialize loader
    loader = BailDatasetLoader()
    
    # Step 1: Load data
    print("\n📥 Step 1: Loading data from your files...")
    df = loader.load_data()
    
    if len(df) == 0:
        print("❌ No data loaded. Please check your files.")
        return
    
    print(f"✅ Loaded {len(df)} records")
    
    # Step 2: Explore data
    print("\n🔍 Step 2: Exploring dataset...")
    loader.explore_data(df)
    
    # Step 3: Map PDFs
    print("\n📄 Step 3: Mapping PDF files to cases...")
    df = loader.map_pdf_to_cases(df)
    
    # Step 4: Extract features
    print("\n⚙️ Step 4: Extracting features...")
    df = loader.extract_features(df)
    
    # Step 5: Calculate urgency
    print("\n⚠️ Step 5: Calculating urgency scores...")
    df = loader.calculate_urgency_score(df)
    
    # Step 6: Save outputs
    print("\n💾 Step 6: Saving processed data...")
    loader.save_outputs(df)
    
    # Step 7: Show summary
    print("\n📊 Step 7: Final Summary")
    print("="*40)
    print(f"Total cases processed: {len(df)}")
    print(f"Cases with PDFs: {df['pdf_path'].notna().sum()}")
    print(f"Cases with lawyers: {df['has_lawyer'].sum() if 'has_lawyer' in df.columns else 'N/A'}")
    print(f"Cases needing legal aid: {(df['has_lawyer'] == False).sum() if 'has_lawyer' in df.columns else 'N/A'}")
    print(f"Cases with special laws: {df['has_special_laws'].sum() if 'has_special_laws' in df.columns else 'N/A'}")
    
    print(f"\nUrgency Distribution:")
    if 'urgency_level' in df.columns:
        for level, count in df['urgency_level'].value_counts().items():
            print(f"  {level}: {count} cases")
    
    print(f"\n✅ Pipeline complete! All outputs saved to: {loader.processed_dir}")
    print("="*60)


if __name__ == "__main__":
    main()