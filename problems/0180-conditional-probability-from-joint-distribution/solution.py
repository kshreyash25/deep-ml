def conditional_probability(joint_distribution: dict) -> float:
    """
    Compute conditional probability P(A|B) from a joint probability distribution.

    Args:
        joint_distribution (dict): dictionary with keys ('A','B'), ('A','`B'), ('`A','B'), ('`A','`B')

    Returns:
        float: Conditional probability P(A|B)
    """
    # Your code here
    den=0
    num=0
    for keys in joint_distribution:
        if 'B' in keys:
            den+=joint_distribution[keys]
            
    for keys in joint_distribution:
        if 'B' in keys and 'A' in keys:
            num+=joint_distribution[keys]
    return num/den
    pass