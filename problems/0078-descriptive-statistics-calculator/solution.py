import numpy as np
from collections import Counter
def descriptive_statistics(data: list | np.ndarray) -> dict:
    """
    Calculate various descriptive statistics metrics for a given dataset.
    
    Args:
        data: List or numpy array of numerical values
    
    Returns:
        Dictionary containing mean, median, mode, variance, standard deviation,
        percentiles (25th, 50th, 75th), and interquartile range (IQR)
    """
    # Your code here
    dict={}
    data.sort()
    a=np.array(data)
    counts = Counter(a.tolist())
    max_freq = max(counts.values())
    mode_val = min(val for val, freq in counts.items() if freq == max_freq)
    l=np.size(a)
    dict["mean"]=float(np.mean(a))
    dict["median"]=float(a[l//2] if l%2==1 else (a[l//2]+a[(l//2)-1])/2)
    dict["mode"]=mode_val
    dict["variance"]=float(np.var(a))
    dict["standard_deviation"]=float(np.std(a))
    dict["25th_percentile"]=float(np.percentile(a,25))
    dict["50th_percentile"]=float(np.percentile(a,50))
    dict["75th_percentile"]=float(np.percentile(a,75))
    dict["interquartile_range"]=dict["75th_percentile"]-dict["25th_percentile"]
    return dict
    pass