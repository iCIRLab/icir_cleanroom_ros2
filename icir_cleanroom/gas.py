import math
import numpy as np

def concentration(source, x, y):
    """ 가스 발생원(source)에서 (x, y)까지 멀수록 작아지는 농도."""
    source_x, source_y, strength, sigma = source
    distance_sq = (x - source_x) ** 2 + (y - source_y) ** 2
    return strength * np.exp(-distance_sq / (2.0 * sigma ** 2))