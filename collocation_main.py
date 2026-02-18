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
# 3. Material Properties and Layer Boundaries
# -------------------------------
R1 = 0.33   # Copper outer radius
R2 = 0.66   # Carbon fiber outer radius
R3 = 1.0    # Wood outer radius

k_r_cu, k_z_cu = 1.0, 1.0
k_r_cf, k_z_cf = 0.2, 1.2
k_r_wood, k_z_wood = 0.05, 0.15

rho_cp = 1.0  # For simplicity

# Heat flux at inner radius (Neumann BC)
q_in = 1.0

# -------------------------------
# 4. Collocation Points Generation
# -------------------------------
def generate_points(N):
    R = np.random.uniform(0, R3, N)
    Z = np.random.uniform(0, 1, N)
    tau = np.random.uniform(0, 1, N)
    return torch.tensor(R, dtype=torch.float32).reshape(-1,1), \
           torch.tensor(Z, dtype=torch.float32).reshape(-1,1), \
           torch.tensor(tau, dtype=torch.float32).reshape(-1,1)

N_total = 500
R_all, Z_all, tau_all = generate_points(N_total)

def assign_materials(R):
    k_r = torch.zeros_like(R)
    k_z = torch.zeros_like(R)
    for i in range(len(R)):
        if R[i] <= R1:
            k_r[i], k_z[i] = k_r_cu, k_z_cu
        elif R[i] <= R2:
            k_r[i], k_z[i] = k_r_cf, k_z_cf
        else:
            k_r[i], k_z[i] = k_r_wood, k_z_wood
    return k_r, k_z

k_r_all, k_z_all = assign_materials(R_all)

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
N_b = 200
tau_b = torch.linspace(0, 1, N_b).reshape(-1,1)
Z_b = torch.linspace(0, 1, N_b).reshape(-1,1)
R_b = torch.linspace(0, R3, N_b).reshape(-1,1)

# Inner radius (heat flux BC)
R_inner = torch.full((N_b,1), 0.0)
Z_inner = Z_b
tau_inner = tau_b
k_r_inner = torch.full((N_b,1), k_r_cu)

# Outer radius (insulated)
R_outer = torch.full((N_b,1), R3)
Z_outer = Z_b
tau_outer = tau_b
k_r_outer = torch.full((N_b,1), k_r_wood)

# Top surface (insulated)
R_top = R_b
Z_top = torch.full((N_b,1), 1.0)
tau_top = tau_b
k_z_top = torch.full((N_b,1), k_z_wood)

# Bottom surface (insulated)
R_bottom = R_b
Z_bottom = torch.full((N_b,1), 0.0)
tau_bottom = tau_b
k_z_bottom = torch.full((N_b,1), k_z_cu)

# -------------------------------
# 6. Model Instantiation
# -------------------------------
layers = [3, 64, 64, 64, 64, 64, 64, 64, 64, 1]
model = PINN(layers)

# -------------------------------
# 7. Physics Loss Function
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
        term_r = (1/r) * kr * theta_R[i] + kr * theta_RR[i]
        term_z = kz * theta_ZZ[i]
        res_i = theta_tau[i] - (term_r + term_z)
        res.append(res_i**2)
    return torch.mean(torch.stack(res))

# Heat flux at inner radius
def heat_flux_loss(model, R, Z, tau, k_r, q_in):
    R.requires_grad_(True)
    theta = model(R, Z, tau)
    theta_R = gradients(theta, R, order=1)
    loss = torch.mean((-k_r * theta_R - q_in)**2)
    return loss

# Insulated boundary at outer radius
def insulated_loss(model, R, Z, tau, k_r):
    R.requires_grad_(True)
    theta = model(R, Z, tau)
    theta_R = gradients(theta, R, order=1)
    loss = torch.mean((-k_r * theta_R)**2)
    return loss

# Insulated top/bottom surfaces
def insulated_z_loss(model, R, Z, tau, k_z):
    Z.requires_grad_(True)
    theta = model(R, Z, tau)
    theta_Z = gradients(theta, Z, order=1)
    loss = torch.mean((-k_z * theta_Z)**2)
    return loss

# -------------------------------
# 8. Training Loop
# -------------------------------
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
epochs = 3000

for epoch in range(epochs):
    optimizer.zero_grad()
    L_pde = pde_loss(model, R_train, Z_train, tau_train, k_r_train, k_z_train)
    L_heat_flux = heat_flux_loss(model, R_inner, Z_inner, tau_inner, k_r_inner, q_in)
    L_insulated_outer = insulated_loss(model, R_outer, Z_outer, tau_outer, k_r_outer)
    L_insulated_top = insulated_z_loss(model, R_top, Z_top, tau_top, k_z_top)
    L_insulated_bottom = insulated_z_loss(model, R_bottom, Z_bottom, tau_bottom, k_z_bottom)
    loss = L_pde + L_heat_flux + L_insulated_outer + L_insulated_top + L_insulated_bottom
    loss.backward()
    optimizer.step()
    if epoch % 500 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.6f}")

# -------------------------------
# 9. Prediction and Evaluation
# -------------------------------
with torch.no_grad():
    theta_pred_test = model(R_test, Z_test, tau_test).numpy()
    # Compare theta_pred_test with OpenFOAM results

# Example: Plot temperature profile at tau=0 (steady-state)
R_plot = torch.linspace(0, R3, 200).reshape(-1,1)
Z_plot = torch.zeros_like(R_plot)
tau_plot = torch.zeros_like(R_plot)
k_r_plot, k_z_plot = assign_materials(R_plot)
theta_plot = model(R_plot, Z_plot, tau_plot).detach().numpy()

plt.figure(figsize=(8,5))
plt.plot(R_plot.numpy(), theta_plot, label='PINN Prediction')
plt.xlabel('Radius')
plt.ylabel('Non-dimensional Temperature')
plt.title('PINN Solution for Axisymmetric Anisotropic Composite Wall with BCs')
plt.legend()
plt.grid()
plt.show()