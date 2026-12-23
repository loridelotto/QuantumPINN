import torch

from quantumpinn.circuit import model, n_qubits, parameter_shift_derivative
from quantumpinn.problem import x_min, x_max, n_points, u0, lam, kappa, residual


torch.set_default_dtype(torch.float64)


def loss_function(x, theta, u0, lam, kappa):

    u = model(x, theta, u0)
    du = parameter_shift_derivative(x, theta)

    r = residual(x, u, du, lam, kappa)

    return torch.mean(r**2)


# Circuit configuration
depth = 5

# Parameter initialization
torch.manual_seed(0)

theta = 2 * torch.pi * torch.rand(depth, n_qubits, 3)
theta.requires_grad_(True)

# Collocation points
x = torch.linspace(x_min, x_max, n_points)

# Training configuration
learning_rate = 0.03
n_steps = 600

# Initialize optimizer
optimizer = torch.optim.Adam([theta], lr=learning_rate)

# Store loss history
loss_history = []

# Training loop
for step in range(n_steps):

    optimizer.zero_grad()

    loss = loss_function(x, theta, u0, lam, kappa)

    loss.backward()

    optimizer.step()

    loss_history.append(loss.item())

    if step % 50 == 0 or step == n_steps - 1:
        print(f"Step {step}: Loss = {loss.item():.6f}")

# Save trained parameters and loss history
torch.save({
    "theta": theta.detach(),
    "loss_history": loss_history
}, "trained_model.pt")