import numpy as np
import torch
import pennylane as qml
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64) # big floats for more precission


# Exact result used to grade the result, never used in training
def exact_solution(x, lam, kappa, u0): 
    return u0 * torch.exp(-kappa * lam * x) * torch.cos(lam * x)
    # u(x) = u0 * e^(-κλx) * cos(λx)


# 'How good is our guess' 
def residual(f, df, x, lam, kappa):
    return df + lam * f * (kappa + torch.tan(lam* x))


# Testing residual for actual solution, should give ~0 for the residual:
lam, kappa = 8.0, 0.1
x = torch.linspace(0, 0.9, 20, requires_grad=True) # track 'x' so we can differentiate with respect to it
u = exact_solution(x, lam, kappa, 1.0)
du = torch.autograd.grad(u.sum(), x)[0] # Exact solution of u'(x), computed by pytorch
print(residual(u, du, x, lam, kappa))


##### Feature Map ######

# Every qubit gets an RY rotation
def feature_map(x, n_qubits, kind):
    for j in range(n_qubits):
        if kind == "product": # simplest possible map, 6=max. polynomial degree
            angle = torch.arcsin(x)

        elif kind == "cheb": # Chebyshev map, 12=max. polynomial degree
            angle = 2 * torch.arccos(x)

        elif kind == "chebT": # Tower map, 42=max. polynomial degree
            angle = 2 * (j + 1) * torch.arccos(x)
        
        qml.RY(angle, wires=j) 


##### Ansatz ######

# actually trainable part
def ansatz(theta, n_qubits):
    for layer in theta: # one round of rotations + cnots per layer

        # rotate the qubits, any combination of RZ/RX/RY can be used to perform any desired qubit rotation
        for j in range(n_qubits):
            qml.RZ(layer[j, 0], wires=j)
            qml.RX(layer[j, 1], wires=j)
            qml.RZ(layer[j, 2], wires=j)

        # entangle neighboring qubits
        for j in range(n_qubits - 1):
            qml.CNOT(wires=[j, j + 1])


##### Circuit ######

n_qubits, depth = 6, 5
dev = qml.device("default.qubit", wires=n_qubits) # simulates quantum computer


# x goes in -> feature map -> ansatz -> measure, one number comes out for each x
@qml.qnode(dev, diff_method="backprop") # turns the function into a circuit that pytorch can differentiate
def circuit(x, theta, kind):
    feature_map(x, n_qubits, kind)
    ansatz(theta, n_qubits)

    total_z = sum(qml.Z(j) for j in range(n_qubits)) # sum of z components of all qubits added up
    return qml.expval(total_z) # average measurement result, between -6 and 6 (since 6 qubits)


# testing circuit with random angles:
theta = 2 * torch.pi * torch.rand(depth, n_qubits, 3)
print(circuit(x, theta, "chebT"))


##### Model, loss & training ######

# Models guess for u(x), built as u(0) + circuit output at a certain x - circuit output at 0
def model(x, theta, kind, u0):
    x_start = torch.zeros(1)
    return u0 + circuit(x, theta, kind) - circuit(x_start, theta, kind)


# Loss-function --> how good/bad was our guess? 0 means perfect guess
def loss_function(x, theta, kind, u0, lam, kappa):
    f = model(x, theta, kind, u0)
    df = torch.autograd.grad(f.sum(), x, create_graph=True)[0] # f'(x), create_graph lets us differentiate again for theta
    return torch.mean(residual(f, df, x, lam, kappa) ** 2)


# Setting paramaters
kind, u0 = "chebT", 1.0
n_steps, learning_rate = 600, 0.03

torch.manual_seed(0)
theta = 2 * torch.pi * torch.rand(depth, n_qubits, 3) # random starting angles
theta.requires_grad_(True) # track theta so we can differentiate with respect to it

# Using Adam optimizer to tweak theta 
optimizer = torch.optim.Adam([theta], lr=learning_rate)
losses = []

# Clean gradients, compute loss, check if raising up/down betters or worsens the loss
# lastly, change all angles slightly in the direction that minimizes the loss
for step in range(n_steps):
    optimizer.zero_grad()
    loss = loss_function(x, theta, kind, u0, lam, kappa)
    loss.backward()
    optimizer.step()

    # keeping loss values for visualisation 
    losses.append(loss.item())
    if step % 50 == 0 or step == n_steps - 1:
        print("step", step, "loss", loss.item())


##### Plotting ######

x_plot = torch.linspace(0, 0.9, 200) 
with torch.no_grad():
    f_plot = model(x_plot, theta, kind, u0)
u_plot = exact_solution(x_plot, lam, kappa, u0)
print("largest error:", torch.max(torch.abs(f_plot - u_plot)).item())

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))

left.plot(x_plot, u_plot, "k--", label="exact solution")
left.plot(x_plot, f_plot, label="QPINN")
left.set_xlabel("x")
left.set_ylabel("u(x)")
left.legend()

right.semilogy(losses) 
right.set_xlabel("training step")
right.set_ylabel("loss")

fig.tight_layout()
fig.savefig("qpinn_result.png")
plt.show()
