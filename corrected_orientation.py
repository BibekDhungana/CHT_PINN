import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# 1. PINN Model Definition
# -------------------------------
class PINN(nn.Module):
    def __init__(self, layers):
        super(PINN, self).__init__()
        self.activation = nn.Tanh()
        layer_list = []
        for i in range(len(layers) - 1):
            layer_list.append(nn.Linear(layers[i], layers[i+1]))
        self.layers = nn.ModuleList(layer_list)
        for m in self.layers:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def scale_inputs(self, R, Z, tau):
        Rs = 2.0 * (R - 0.5)
        Zs = 2.0 * (Z - 0.5)
        taus = 2.0 * (tau - 0.5)
        return Rs, Zs, taus

    def forward(self, R, Z, tau):
        Rs, Zs, taus = self.scale_inputs(R, Z, tau)
        z = torch.cat([Rs, Zs, taus], dim=1)
        for i in range(len(self.layers) - 1):
            z = self.activation(self.layers[i](z))
        theta = self.layers[-1](z)
        return theta

# -------------------------------
# 2. Automatic Differentiation
# -------------------------------
def gradients(u, x, order=1):
    if order == 1:
        return torch.autograd.grad(
            u, x, grad_outputs=torch.ones_like(u),
            create_graph=True, retain_graph=True)[0]
    if order == 2:
        first = gradients(u, x, order=1)
        return torch.autograd.grad(
            first, x, grad_outputs=torch.ones_like(first),
            create_graph=True, retain_graph=True)[0]

# -------------------------------
# 3. Geometry and Material Properties
# -------------------------------
R_max = 1.0   # Outer radius (non-dimensional)
L1 = 0.33     # Copper thickness (bottom)
L2 = 0.33     # Carbon fiber thickness (middle)
L3 = 0.34     # Wood thickness (top)
L_total = L1 + L2 + L3

# Layer boundaries along z
z1 = L1
z2 = L1 + L2
z3 = L_total

# Conductivities (example values)
k_r_cu, k_z_cu = 1.0, 1.0
k_r_cf, k_z_cf = 0.2, 1.2
k_r_wood, k_z_wood = 0.05, 0.15

q_in = 1.0    # Heat flux at bottom

# -------------------------------
# 4. Collocation Points Generation
# -------------------------------
def generate_points(N):
    R = np.random.uniform(0, R_max, N)
    Z = np.random.uniform(0, L_total, N)
    tau = np.random.uniform(0, 1, N)
    return torch.tensor(R, dtype=torch.float32).reshape(-1,1), \
           torch.tensor(Z, dtype=torch.float32).reshape(-1,1), \
           torch.tensor(tau, dtype=torch.float32).reshape(-1,1)

N_total = 500
R_all, Z_all, tau_all = generate_points(N_total)

def assign_materials(Z):
    k_r = torch.zeros_like(Z)
    k_z = torch.zeros_like(Z)
    for i in range(len(Z)):
        if Z[i] <= z1:
            k_r[i], k_z[i] = k_r_cu, k_z_cu
        elif Z[i] <= z2:
            k_r[i], k_z[i] = k_r_cf, k_z_cf
        else:
            k_r[i], k_z[i] = k_r_wood, k_z_wood
    return k_r, k_z

k_r_all, k_z_all = assign_materials(Z_all)

N_train = int(0.8 * N_total)
train_idx = np.random.choice(N_total, N_train, replace=False)
test_idx = np.setdiff1d(np.arange(N_total), train_idx)

R_train, Z_train, tau_train = R_all[train_idx], Z_all[train_idx], tau_all[train_idx]
k_r_train, k_z_train = k_r_all[train_idx], k_z_all[train_idx]

R_test, Z_test, tau_test = R_all[test_idx], Z_all[test_idx], tau_all[test_idx]
k_r_test, k_z_test = k_r_all[test_idx], k_z_all[test_idx]

# -------------------------------
# 5. Boundary Collocation Points
# -------------------------------
N_b = 100
tau_b = torch.linspace(0, 1, N_b).reshape(-1,1)
R_b = torch.linspace(0, R_max, N_b).reshape(-1,1)

# Bottom (heat flux)
R_bottom = R_b
Z_bottom = torch.full((N_b,1), 0.0)
tau_bottom = tau_b
k_z_bottom = torch.full((N_b,1), k_z_cu)

# Top (insulated)
R_top = R_b
Z_top = torch.full((N_b,1), L_total)
tau_top = tau_b
k_z_top = torch.full((N_b,1), k_z_wood)

# Outer radius (insulated)
R_outer = torch.full((N_b,1), R_max)
Z_outer = torch.linspace(0, L_total, N_b).reshape(-1,1)
tau_outer = tau_b
k_r_outer = torch.zeros_like(Z_outer)
for i in range(N_b):
    if Z_outer[i] <= z1:
        k_r_outer[i] = k_r_cu
    elif Z_outer[i] <= z2:
        k_r_outer[i] = k_r_cf
    else:
        k_r_outer[i] = k_r_wood

# Center (insulated)
R_center = torch.full((N_b,1), 0.0)
Z_center = torch.linspace(0, L_total, N_b).reshape(-1,1)
tau_center = tau_b
k_r_center = torch.zeros_like(Z_center)
for i in range(N_b):
    if Z_center[i] <= z1:
        k_r_center[i] = k_r_cu
    elif Z_center[i] <= z2:
        k_r_center[i] = k_r_cf
    else:
        k_r_center[i] = k_r_wood

# -------------------------------
# 6. Model Instantiation
# -------------------------------
layers = [3, 64, 64, 64, 64, 64, 64, 64, 64, 1]
model = PINN(layers)

# -------------------------------
# 7. Physics and Boundary Loss Functions
# -------------------------------
def pde_loss(model, R, Z, tau, k_r, k_z):
    R.requires_grad_(True)
    Z.requires_grad_(True)
    tau.requires_grad_(True)
    theta = model(R, Z, tau)
    theta_R = gradients(theta, R, order=1)
    theta_RR = gradients(theta, R, order=2)
    theta_Z = gradients(theta, Z, order=1)
    theta_ZZ = gradients(theta, Z, order=2)
    theta_tau = gradients(theta, tau, order=1)
    res = []
    for i in range(len(R)):
        r = R[i]
        kr = k_r[i]
        kz = k_z[i]
        term_r = (1/r) * kr * theta_R[i] + kr * theta_RR[i] if r > 0 else kr * theta_RR[i]
        term_z = kz * theta_ZZ[i]
        res_i = theta_tau[i] - (term_r + term_z)
        res.append(res_i**2)
    return torch.mean(torch.stack(res))

def heat_flux_loss(model, R, Z, tau, k_z, q_in):
    Z.requires_grad_(True)
    theta = model(R, Z, tau)
    theta_Z = gradients(theta, Z, order=1)
    loss = torch.mean((-k_z * theta_Z - q_in)**2)
    return loss

def insulated_z_loss(model, R, Z, tau, k_z):
    Z.requires_grad_(True)
    theta = model(R, Z, tau)
    theta_Z = gradients(theta, Z, order=1)
    loss = torch.mean((-k_z * theta_Z)**2)
    return loss

def insulated_r_loss(model, R, Z, tau, k_r):
    R.requires_grad_(True)
    theta = model(R, Z, tau)
    theta_R = gradients(theta, R, order=1)
    loss = torch.mean((-k_r * theta_R)**2)
    return loss

# -------------------------------
# 8. Training Loop and Loss Tracking
# -------------------------------
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
epochs = 3000
loss_history = []

for epoch in range(epochs):
    optimizer.zero_grad()
    L_pde = pde_loss(model, R_train, Z_train, tau_train, k_r_train, k_z_train)
    L_heat_flux = heat_flux_loss(model, R_bottom, Z_bottom, tau_bottom, k_z_bottom, q_in)
    L_insulated_top = insulated_z_loss(model, R_top, Z_top, tau_top, k_z_top)
    L_insulated_outer = insulated_r_loss(model, R_outer, Z_outer, tau_outer, k_r_outer)
    L_insulated_center = insulated_r_loss(model, R_center, Z_center, tau_center, k_r_center)
    loss = L_pde + L_heat_flux + L_insulated_top + L_insulated_outer + L_insulated_center
    loss.backward()
    optimizer.step()
    loss_history.append(loss.item())
    if epoch % 500 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.6f}")

# -------------------------------
# 9. Post-Processing: Loss Plot
# -------------------------------
plt.figure(figsize=(8,5))
plt.plot(loss_history)
plt.xlabel('Epoch')
plt.ylabel('Total Loss')
plt.title('PINN Training Loss History')
plt.grid()
plt.show()

# -------------------------------
# 10. Post-Processing: Temperature Contour Plot
# -------------------------------
R_grid = np.linspace(0, R_max, 100)
Z_grid = np.linspace(0, L_total, 100)
RR, ZZ = np.meshgrid(R_grid, Z_grid)
RR_flat = torch.tensor(RR.flatten(), dtype=torch.float32).reshape(-1,1)
ZZ_flat = torch.tensor(ZZ.flatten(), dtype=torch.float32).reshape(-1,1)
tau_flat = torch.zeros_like(RR_flat)  # Steady-state

k_r_flat, k_z_flat = assign_materials(ZZ_flat)
with torch.no_grad():
    theta_flat = model(RR_flat, ZZ_flat, tau_flat).numpy()
theta_contour = theta_flat.reshape(100, 100)

plt.figure(figsize=(8,6))
plt.contourf(R_grid, Z_grid, theta_contour, levels=50, cmap='inferno')
plt.colorbar(label='Non-dimensional Temperature')
plt.xlabel('Radius')
plt.ylabel('Thickness (z)')
plt.title('Temperature Contour at Center Vertical Plane (Steady-State)')
plt.show()

# Plot temperature vs radius at mid-thickness (z = L_total/2, tau = 0)
R_plot = np.linspace(0, R_max, 200)
Z_mid = np.full_like(R_plot, L_total/2)
tau_plot = np.zeros_like(R_plot)
R_plot_torch = torch.tensor(R_plot, dtype=torch.float32).reshape(-1,1)
Z_mid_torch = torch.tensor(Z_mid, dtype=torch.float32).reshape(-1,1)
tau_plot_torch = torch.tensor(tau_plot, dtype=torch.float32).reshape(-1,1)
k_r_mid, k_z_mid = assign_materials(Z_mid_torch)
with torch.no_grad():
    theta_radius = model(R_plot_torch, Z_mid_torch, tau_plot_torch).numpy()

plt.figure(figsize=(8,5))
plt.plot(R_plot, theta_radius, label='Temperature vs Radius (mid-thickness)')
plt.xlabel('Radius')
plt.ylabel('Non-dimensional Temperature')
plt.title('Temperature Profile vs Radius at Mid-thickness')
plt.grid()
plt.legend()
plt.show()

# Plot temperature vs thickness at mid-radius (r = R_max/2, tau = 0)
Z_plot = np.linspace(0, L_total, 200)
R_mid = np.full_like(Z_plot, R_max/2)
tau_plot = np.zeros_like(Z_plot)
R_mid_torch = torch.tensor(R_mid, dtype=torch.float32).reshape(-1,1)
Z_plot_torch = torch.tensor(Z_plot, dtype=torch.float32).reshape(-1,1)
tau_plot_torch = torch.tensor(tau_plot, dtype=torch.float32).reshape(-1,1)
k_r_mid, k_z_mid = assign_materials(Z_plot_torch)
with torch.no_grad():
    theta_thickness = model(R_mid_torch, Z_plot_torch, tau_plot_torch).numpy()

plt.figure(figsize=(8,5))
plt.plot(Z_plot, theta_thickness, label='Temperature vs Thickness (mid-radius)')
plt.xlabel('Thickness (z)')
plt.ylabel('Non-dimensional Temperature')
plt.title('Temperature Profile vs Thickness at Mid-radius')
plt.grid()
plt.legend()
plt.show()