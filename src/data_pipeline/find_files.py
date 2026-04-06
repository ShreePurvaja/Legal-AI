import os
from pathlib import Path

print("="*60)
print("FILE LOCATION DIAGNOSTIC")
print("="*60)

# Current working directory
current_dir = Path.cwd()
print(f"\n📂 Current directory: {current_dir}")

# Check common locations
search_paths = [
    current_dir,
    current_dir.parent,
    current_dir.parent.parent,
    current_dir.parent.parent / "data" / "raw",
    Path("D:/LegalAI/data/raw"),
    Path("D:/LegalAI/data"),
    Path.home() / "Downloads",
    Path("D:/Downloads"),
]

print("\n🔍 Searching for your bail judgment files...")
print("-" * 40)

found_files = []

for search_path in search_paths:
    if not search_path.exists():
        continue
    
    print(f"\nChecking: {search_path}")
    
    # Look for the specific files
    json_files = list(search_path.rglob("indian_bail_judgments.json"))
    csv_files = list(search_path.rglob("indian_bail_judgments.csv"))
    excel_files = list(search_path.rglob("indian_bail_judgments.xlsx"))
    pdf_dirs = list(search_path.rglob("IndianBailJudgments-1200_PDFS"))
    
    for f in json_files:
        print(f"  ✅ Found JSON: {f}")
        found_files.append(('json', f))
    
    for f in csv_files:
        print(f"  ✅ Found CSV: {f}")
        found_files.append(('csv', f))
    
    for f in excel_files:
        print(f"  ✅ Found Excel: {f}")
        found_files.append(('excel', f))
    
    for d in pdf_dirs:
        print(f"  ✅ Found PDF directory: {d}")
        pdf_count = len(list(d.glob("*.PDF")) + list(d.glob("*.pdf")))
        print(f"     Contains {pdf_count} PDF files")
        found_files.append(('pdf_dir', d))

print("\n" + "="*60)
if found_files:
    print("\n✅ FOUND YOUR FILES!")
    print("\n📋 Summary:")
    for file_type, path in found_files:
        print(f"  {file_type.upper()}: {path}")
    
    print("\n💡 To fix the pipeline, update the data_dir path in bail_data_pipeline.py")
    print("   Change line 32 to point to the directory containing your files.")
else:
    print("\n❌ Could not find your files.")
    print("\n📌 Please tell me where you saved these files:")
    print("   - indian_bail_judgments.json")
    print("   - indian_bail_judgments.csv")
    print("   - indian_bail_judgments.xlsx")
    print("   - IndianBailJudgments-1200_PDFS/ folder")
print("="*60)