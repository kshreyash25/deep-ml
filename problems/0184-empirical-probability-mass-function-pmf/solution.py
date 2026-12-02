from collections import Counter
import numpy as np
def empirical_pmf(samples):
    """
    Given an iterable of integer samples, return a list of (value, probability)
    pairs sorted by value ascending.
    """
    # TODO: Implement the function
    a=np.array(samples)
    counts=Counter(a.tolist())
    l=[tuple([m,counts[m]/np.size(a)]) for m in counts]
    return l
    pass