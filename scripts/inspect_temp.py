import numpy as np
from pathlib import Path

base = Path(__file__).resolve().parent.parent
path = base / "temperature_field.npy"
arr = np.load(path)
print("path:", path)
print("shape:", arr.shape)
print("dtype:", arr.dtype)
print("any NaN:", np.isnan(arr).any())
if np.isnan(arr).any():
    print("nan count:", np.isnan(arr).sum())
print("nanmin:", np.nanmin(arr))
print("nanmax:", np.nanmax(arr))
print("sample values:", arr.flatten()[:10])
