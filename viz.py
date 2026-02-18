import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# LOAD DATA FROM main.py
# ============================================================

T_field = np.load(Path("F:/Faculty Grant/PINN only/temperature_field.npy"))

base = Path(__file__).resolve().parent
geom = np.load(base / "geometry.npz")
RADIUS = geom["RADIUS"]
HEIGHT = geom["HEIGHT"]
z1 = geom["z1"]
z2 = geom["z2"]

Nr, Nz = T_field.shape

r = np.linspace(0, RADIUS, Nr)
z = np.linspace(0, HEIGHT, Nz)

Z, R = np.meshgrid(z, r)

# ============================================================
# PLOT
# ============================================================

plt.figure(figsize=(6,5), dpi=150)

# Handle NaNs in the temperature field:
if np.isnan(T_field).all():
	raise RuntimeError(
		"temperature_field.npy contains only NaN values — cannot plot.\n"
		"Please check the data generation step (main.py) or provide a valid file."
	)

# Mask invalid values so contourf ignores NaNs
T_masked = np.ma.masked_invalid(T_field)

tmin = np.nanmin(T_field)
tmax = np.nanmax(T_field)
if tmin == tmax:
	tmin -= 0.5
	tmax += 0.5

levels = np.linspace(tmin, tmax, 80)

contour = plt.contourf(Z, R, T_masked, levels=levels)
plt.colorbar(contour, label="Temperature (K)")

plt.axvline(z1, linestyle="--")
plt.axvline(z2, linestyle="--")

plt.text(z1/2, RADIUS*1.02, "Copper", ha="center")
plt.text((z1+z2)/2, RADIUS*1.02, "CF Composite", ha="center")
plt.text((z2+HEIGHT)/2, RADIUS*1.02, "Wood", ha="center")

plt.xlabel("z (m)")
plt.ylabel("r (m)")
plt.title("PINN Predicted Temperature Field")

plt.tight_layout()
plt.show()
