import numpy as np
import math 
class SimilaritySearch:
    def l2_normalize(a):
        a = np.array(a)
        normalized = 0
        for i in a:
            normalized += i**2
        normalized = math.sqrt(normalized)
        return a/normalized
    
    def cossim(a, b):
        return SimilaritySearch.l2_normalize(a) @ SimilaritySearch.l2_normalize(b)
    