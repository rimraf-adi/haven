import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
import os
from tqdm import tqdm

def generate_ticks(row):
    """
    Generates synthetic ticks for a given OHLC row using a Brownian bridge-like approach
    constrained to hit High and Low.
    """
    open_price = row['OPEN']
    high_price = row['HIGH']
    low_price = row['LOW']
    close_price = row['CLOSE']
    tick_vol = int(row['TICKVOL']) if row['TICKVOL'] > 0 else 10 # Default to 10 if volume is 0 or missing
    
    # Create timestamps roughly distributed within the minute
    # Start time is taken from DATE + TIME
    try:
        start_time = pd.to_datetime(f"{row['DATE']} {row['TIME']}")
    except:
        return None

    # Generate random time offsets (in milliseconds)
    time_offsets = np.sort(np.random.randint(0, 60000, tick_vol))
    tick_times = start_time + pd.to_timedelta(time_offsets, unit='ms')
    
    # We need to generate a price path: O -> ... -> H -> ... -> L -> ... -> C (or L before H)
    # Simplified strategy:
    # 1. Determine key points: Open, High, Low, Close
    # 2. Randomly decide if High comes before Low or vice-versa (unless O=H or O=L implies order)
    
    # Basic logic for ordering H and L
    if high_price == low_price: # Flat bar
        prices = np.full(tick_vol, open_price)
    else:
        # 4 segments: O -> p1, p1 -> p2, p2 -> C containing H and L
        # We model this by picking indices for H and L
        
        # Ensure we have enough ticks for at least start, H, L, end
        if tick_vol < 4:
            # Just interpolate linearly if vol is super low
            prices = np.linspace(open_price, close_price, tick_vol)
            # Force min/max
            if tick_vol > 1:
                if np.random.random() > 0.5:
                    prices[1] = high_price
                    if tick_vol > 2: prices[2] = low_price
                else: 
                    prices[1] = low_price
                    if tick_vol > 2: prices[2] = high_price
        else:
            # Randomly pick indices for High and Low
            # Indices between 1 and n-2
            idx1 = np.random.randint(1, tick_vol - 1)
            idx2 = np.random.randint(1, tick_vol - 1)
            while idx1 == idx2:
                idx2 = np.random.randint(1, tick_vol - 1)
            
            first_idx, second_idx = min(idx1, idx2), max(idx1, idx2)
            
            # Randomly determine which comes first
            # Bias: If Open is closer to High, maybe High comes first? 
            # Pure stochastic: 50/50
            if np.random.random() > 0.5:
                # O -> H -> L -> C
                p_peak1, p_peak2 = high_price, low_price
            else:
                # O -> L -> H -> C
                p_peak1, p_peak2 = low_price, high_price
                
            # Brownian Bridge / Random Walk interpolation
            # We construct segments
            
            # Segment 1: O -> Peak1
            seg1_len = first_idx + 1 # include endpoint
            seg1 = brownian_bridge(open_price, p_peak1, seg1_len)
            
            # Segment 2: Peak1 -> Peak2
            seg2_len = second_idx - first_idx + 1
            seg2 = brownian_bridge(p_peak1, p_peak2, seg2_len)
            
            # Segment 3: Peak2 -> C
            seg3_len = tick_vol - second_idx
            seg3 = brownian_bridge(p_peak2, close_price, seg3_len)
            
            # Concatenate (careful with overlaps)
            prices = np.concatenate([seg1[:-1], seg2[:-1], seg3])
            
            # Enforce High/Low bounds (simple clipping might distort, but ensures validity)
            # Since we forced visiting H and L, strictly speaking we just need to clamp 
            # any overshoots, though standard BB shouldn't overshoot wildly if volatility is low.
            # But here we just clip to be safe.
            prices = np.clip(prices, low_price, high_price)

    return pd.DataFrame({
        'timestamp': tick_times,
        'price': prices,
        'volume': 1 # Assume 1 tick vol per tick or distribute real volume
    })

def brownian_bridge(start, end, n, volatility=0.0001):
    """
    Generates a Brownian bridge from start to end with n steps.
    """
    if n <= 1:
        return np.array([start])
    
    dt = 1 / (n - 1)
    t = np.linspace(0, 1, n)
    
    # Wiener process
    W = np.zeros(n)
    white_noise = np.random.normal(0, np.sqrt(dt), n - 1)
    W[1:] = np.cumsum(white_noise)
    
    # Brownian bridge construction
    B = start + W - t * (W[-1] - (end - start))
    return B

def process_directory(input_dir, output_dir):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    files = list(input_path.glob("*.csv"))
    print(f"Found {len(files)} files in {input_dir}")
    
    for file in tqdm(files):
        try:
            df = pd.read_csv(file)
            
            # Collect all ticks for the day
            all_ticks = []
            
            for _, row in df.iterrows():
                ticks_df = generate_ticks(row)
                if ticks_df is not None:
                    all_ticks.append(ticks_df)
            
            if not all_ticks:
                print(f"No ticks generated for {file.name}")
                continue
                
            day_ticks = pd.concat(all_ticks)
            day_ticks = day_ticks.sort_values('timestamp')
            
            # Format output filename
            # Input: EURUSD_2025-10-29.csv -> Output: EURUSD_ticks_2025-10-29.parquet
            out_name = file.stem.replace('_M1', '') + '_ticks.parquet'
            
            # Save to parquet
            table = pa.Table.from_pandas(day_ticks)
            pq.write_table(table, output_path / out_name)
            
        except Exception as e:
            print(f"Error processing {file.name}: {e}")

if __name__ == "__main__":
    # Setup directories
    dirs = ['eurusd', 'gbpusd']
    
    for d in dirs:
        print(f"Processing {d}...")
        process_directory(d, f"{d}_ticks")
        print(f"Finished {d}")
