import pandas as pd
import os
from pathlib import Path
import re

def clean_source_files(data_dir):
    """Renames source files in the data directory to remove timestamps."""
    data_path = Path(data_dir)
    for csv_file in data_path.glob("*.csv"):
        # Pattern to find timestamps in filename (e.g., _202510291724_)
        # Matches: _(8 digits)(4 digits)
        new_name = re.sub(r'_(\d{8})\d{4}', r'_\1', csv_file.name)
        if new_name != csv_file.name:
            print(f"Renaming source: {csv_file.name} -> {new_name}")
            csv_file.rename(data_path / new_name)

def split_data_daily(data_dir, output_dir):
    data_path = Path(data_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # First, clean source file names in the data directory
    clean_source_files(data_dir)

    csv_files = list(data_path.glob("*.csv"))
    
    for csv_file in csv_files:
        print(f"Processing {csv_file.name}...")
        try:
            # Read file (tab separated)
            df = pd.read_csv(csv_file, sep='\t')
            df.columns = [col.strip('<> ') for col in df.columns]
            
            if 'DATE' not in df.columns:
                # Try comma
                df = pd.read_csv(csv_file, sep=',')
                df.columns = [col.strip('<> ') for col in df.columns]
                if 'DATE' not in df.columns:
                    continue
            
            # Extract pair
            pair_match = re.match(r'^([A-Z]{6})', csv_file.stem)
            pair = pair_match.group(1) if pair_match else csv_file.stem.split('_')[0]
            
            for date, group in df.groupby('DATE'):
                # Format: PAIR_YYYY-MM-DD.csv
                date_str = date.replace('.', '-')
                output_filename = f"{pair}_{date_str}.csv"
                output_file_path = output_path / output_filename
                
                group = group.sort_values('TIME')
                
                if output_file_path.exists():
                    existing_df = pd.read_csv(output_file_path)
                    combined_df = pd.concat([existing_df, group]).drop_duplicates().sort_values(['DATE', 'TIME'])
                    combined_df.to_csv(output_file_path, index=False)
                else:
                    group.to_csv(output_file_path, index=False)
                
        except Exception as e:
            print(f"Error processing {csv_file.name}: {e}")

if __name__ == "__main__":
    split_data_daily("data", ".")
    print("All tasks complete. Source files renamed and day-wise data exported.")
