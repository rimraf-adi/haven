import numpy as np
import pandas as pd

def adaptive_laguerre_filter(src, length=14, median_length=5):
    """
    Implements the Adaptive Laguerre Filter (ALF) based on the Pine Script by Alex Orekhov (everget).
    
    Parameters:
    - src: pandas Series or numpy array of prices (close).
    - length: int, lookback length for HH/LL of difference.
    - median_length: int, length for rolling median of alpha calculation.
    
    Returns:
    - pandas Series containing the ALF values.
    """
    # Convert to numpy for fast indexing
    if isinstance(src, pd.Series):
        src_arr = src.values
        index = src.index
    else:
        src_arr = np.array(src)
        index = None
        
    n = len(src_arr)
    alf_arr = np.zeros(n)
    
    # Internal buffers
    diff_buffer = np.zeros(n)
    ratio_buffer = np.zeros(n)
    
    # Initialization
    # In Pine Script:
    # nz(x, y) returns x if x is not NaN, else y.
    # Recursive variables start at 0 or first value depending on usage.
    # L0..L3 usually track price, so init with first price is stable.
    
    prev_L0 = src_arr[0]
    prev_L1 = src_arr[0]
    prev_L2 = src_arr[0]
    prev_L3 = src_arr[0]
    
    prev_alf = src_arr[0] # Initial guess for alf[1]
    
    # Default alpha if not calculable
    prev_alpha = 2.0 / (length + 1)
    
    for i in range(n):
        s = src_arr[i]
        
        # 1. Diff = abs(src - nz(alf[1], src))
        # For i=0, prev_alf is src_arr[0], so diff=0. Matches logic.
        d = abs(s - prev_alf)
        diff_buffer[i] = d
        
        # 2. HH, LL
        start_idx = max(0, i - length + 1)
        window_diff = diff_buffer[start_idx : i+1]
        
        if len(window_diff) > 0:
            hh = np.max(window_diff)
            ll = np.min(window_diff)
        else:
            hh, ll = d, d
            
        # 3. Alpha calculation
        rang = hh - ll
        
        if rang != 0:
            # Calculate ratio
            r = (d - ll) / rang
            ratio_buffer[i] = r
            
            # Median of ratio
            m_start = max(0, i - median_length + 1)
            window_ratio = ratio_buffer[m_start : i+1]
            current_alpha = np.median(window_ratio)
        else:
            # If range is 0 using prev_alpha is the fallback
            ratio_buffer[i] = ratio_buffer[i-1] if i > 0 else 0.5 
            current_alpha = prev_alpha

        # 4. Filter Loop
        alpha2 = 1.0 - current_alpha
        
        # L0 := alpha * src + alpha2 * nz(L0[1], src)
        l0 = current_alpha * s + alpha2 * prev_L0
        
        # L1 := nz(L0[1], src) + alpha2 * (nz(L1[1], src) - L0)
        # Note: In the Pine code provided:
        # L1 uses L0[1] (prev_L0) and L1[1] (prev_L1) and current L0 (l0)
        l1 = prev_L0 + alpha2 * (prev_L1 - l0)
        
        # L2 := nz(L1[1], src) + alpha2 * (nz(L2[1], src) - L1)
        l2 = prev_L1 + alpha2 * (prev_L2 - l1)
        
        # L3 := nz(L2[1], src) + alpha2 * (nz(L3[1], src) - L2)
        l3 = prev_L2 + alpha2 * (prev_L3 - l2)
        
        # 5. Final ALF
        # alf := (L0 + 2 * L1 + 2 * L2 + L3) / 6
        curr_alf = (l0 + 2 * l1 + 2 * l2 + l3) / 6.0
        alf_arr[i] = curr_alf
        
        # Update state for next iteration
        prev_L0, prev_L1, prev_L2, prev_L3 = l0, l1, l2, l3
        prev_alf = curr_alf
        prev_alpha = current_alpha

    if index is not None:
        return pd.Series(alf_arr, index=index)
    return alf_arr
