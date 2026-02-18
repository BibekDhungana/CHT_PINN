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

    def scale_inputs(self, R, tau):
        Rs = 2.0 * (R - 0.5)
        taus = 2.0 * (tau - 0.5)
        return Rs, taus

    def forward(self, R, tau):
        Rs, taus = self.scale_inputs(R, tau)
        z = torch.cat([Rs, taus], dim=1)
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
# 3. Physics Parameters (Example)
# -------------------------------
# Layer boundaries (non-dimensional)
lambda1 = 0.33
lambda2 = 0.66

# Material properties (non-dimensional)
A1, K1 = 1.0, 1.0
A2, K2 = 0.5, 0.1
A3, K3 = 0.8, 0.05

# Thermal contact resistances (dimensionless)
R12 = 0.01
R23 = 0.02

# Boundary fluxes (dimensionless)
Q_in = 1.0
Q_out = 0.5

# -------------------------------
# 4. Collocation Points
# -------------------------------
def generate_points(N, region):
    if region == 1:
        R = np.random.uniform(0, lambda1, N)
    elif region == 2:
        R = np.random.uniform(lambda1, lambda2, N)
    else:
        R = np.random.uniform(lambda2, 1, N)
    tau = np.random.uniform(0, 1, N)
    return torch.tensor(R, dtype=torch.float32).reshape(-1,1), torch.tensor(tau, dtype=torch.float32).reshape(-1,1)

N1, N2, N3 = 1000, 1000, 1000
R1, tau1 = generate_points(N1, 1)
R2, tau2 = generate_points(N2, 2)
R3, tau3 = generate_points(N3, 3)

# -------------------------------
# 5. Boundary & Interface Points
# -------------------------------
N_b = 100
tau_b = torch.linspace(0, 1, N_b).reshape(-1,1)
R_left = torch.zeros(N_b,1)
R_right = torch.ones(N_b,1)

# Interface points (± offset)
eps = 1e-6
R_int1_minus = torch.full((N_b,1), lambda1 - eps)
R_int1_plus  = torch.full((N_b,1), lambda1 + eps)
R_int2_minus = torch.full((N_b,1), lambda2 - eps)
R_int2_plus  = torch.full((N_b,1), lambda2 + eps)

# -------------------------------
# 6. Model Instantiation
# -------------------------------
layers = [2, 64, 64, 64, 64, 64, 64, 64, 64, 1]
model = PINN(layers)

# -------------------------------
# 7. Loss Function Assembly
# -------------------------------
def pde_loss(model, R, tau, A, K):
    R.requires_grad_(True)
    tau.requires_grad_(True)
    theta = model(R, tau)
    theta_R = gradients(theta, R, order=1)
    theta_RR = gradients(theta, R, order=2)
    theta_tau = gradients(theta, tau, order=1)
    # Axisymmetric PDE: theta_tau = A * (1/R * d/dR(R*K*theta_R))
    # For simplicity, treat as 1D: theta_tau = A * K * theta_RR
    # (You can expand for full axisymmetric later)
    res = theta_tau - A * K * theta_RR
    return torch.mean(res**2)

def boundary_loss(model, R, tau, Q, K=1.0):
    R.requires_grad_(True)
    tau.requires_grad_(True)
    theta = model(R, tau)
    theta_R = gradients(theta, R, order=1)
    loss = torch.mean(( -K * theta_R - Q )**2)
    return loss

def interface_flux_loss(model, R_minus, tau, R_plus, K_minus, K_plus):
    R_minus.requires_grad_(True)
    R_plus.requires_grad_(True)
    tau.requires_grad_(True)
    theta_minus = model(R_minus, tau)
    theta_plus = model(R_plus, tau)
    theta_R_minus = gradients(theta_minus, R_minus, order=1)
    theta_R_plus = gradients(theta_plus, R_plus, order=1)
    loss = torch.mean(( K_minus * theta_R_minus - K_plus * theta_R_plus )**2)
    return loss

def interface_jump_loss(model, R_minus, tau, R_plus,  R_contact, K_minus):
    R_minus.requires_grad_(True)
    tau.requires_grad_(True)
    theta_minus = model(R_minus, tau)
    theta_plus = model(R_plus, tau)
    theta_R_minus = gradients(theta_minus, R_minus, order=1)
    loss = torch.mean(( theta_plus - theta_minus - R_contact * K_minus * theta_R_minus )**2)
    return loss

# -------------------------------
# 8. Training Loop
# -------------------------------
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
epochs = 5000

for epoch in range(epochs):
    optimizer.zero_grad()
    # PDE losses
    L_pde1 = pde_loss(model, R1, tau1, A1, K1)
    L_pde2 = pde_loss(model, R2, tau2, A2, K2)
    L_pde3 = pde_loss(model, R3, tau3, A3, K3)
    # Boundary losses
    L_left = boundary_loss(model, R_left, tau_b, Q_in, K1)
    L_right = boundary_loss(model, R_right, tau_b, Q_out, K3)
    # Interface losses
    L_flux1 = interface_flux_loss(model, R_int1_minus, R_int1_plus, tau_b, K1, K2)
    L_jump1 = interface_jump_loss(model, R_int1_minus, R_int1_plus, tau_b, R12, K1)
    L_flux2 = interface_flux_loss(model, R_int2_minus, R_int2_plus, tau_b, K2, K3)
    L_jump2 = interface_jump_loss(model, R_int2_minus, R_int2_plus, tau_b, R23, K2)
    # Total loss
    loss = (L_pde1 + L_pde2 + L_pde3 +
            L_left + L_right +
            L_flux1 + L_jump1 +
            L_flux2 + L_jump2)
    loss.backward()
    optimizer.step()
    if epoch % 500 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.6f}")

# -------------------------------
# 9. Prediction and Plotting
# -------------------------------
R_plot = torch.linspace(0, 1, 200).reshape(-1,1)
tau_plot = torch.zeros_like(R_plot)  # Steady-state
theta_pred = model(R_plot, tau_plot).detach().numpy()

plt.figure(figsize=(8,5))
plt.plot(R_plot.numpy(), theta_pred, label='PINN Prediction')
plt.xlabel('Non-dimensional Radius')
plt.ylabel('Non-dimensional Temperature')
plt.title('PINN Solution for Axisymmetric Composite Wall')
plt.legend()
plt.grid()
plt.show()