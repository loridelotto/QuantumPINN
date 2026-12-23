import torch

torch.set_default_dtype(torch.float64)

# Physical parameters
lam = 8.0
kappa = 0.1
u0 = 1.0

# Training interval
x_min = 0.0
x_max = 0.9
n_points = 20


def exact_solution(x, lam, kappa, u0):
    return u0 * torch.exp(-kappa * lam * x) * torch.cos(lam * x)


def exact_derivative(x, lam, kappa, u0):
    return -u0 * lam * torch.exp(-kappa * lam * x) * (
        kappa * torch.cos(lam * x) + torch.sin(lam * x)
    )


def residual(x, u, du, lam, kappa):
    return du + lam * u * (kappa + torch.tan(lam * x))


if __name__ == "__main__":

    # Generate collocation points
    x = torch.linspace(x_min, x_max, n_points, requires_grad=True)

    # Evaluate analytical solution
    u = exact_solution(x, lam, kappa, u0)

    # Automatic differentiation
    du = torch.autograd.grad(u.sum(), x)[0]

    # Verify derivative
    du_exact = exact_derivative(x, lam, kappa, u0)
    print("Derivative correct:", torch.allclose(du, du_exact))

    # Verify residual
    r = residual(x, u, du, lam, kappa)

    print("Maximum residual:", torch.max(torch.abs(r)))
    print("Residual correct:", torch.allclose(
        r, torch.zeros_like(r), atol=1e-10
    ))