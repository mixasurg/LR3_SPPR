import numpy as np
import pandas as pd

def to_ndarray(df: pd.DataFrame) -> np.ndarray:
    return df.to_numpy(dtype=float)