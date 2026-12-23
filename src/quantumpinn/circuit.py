import pennylane as qml
import torch

from quantumpinn.feature_map import product_feature_map
from quantumpinn.ansatz import ansatz


n_qubits = 6

dev = qml.device("default.qubit", wires=n_qubits)


@qml.qnode(dev, interface="torch", diff_method="backprop")
def circuit(x, theta, shift_wire=None, shift=0.0):

    product_feature_map(x, n_qubits, shift_wire, shift)

    ansatz(theta, n_qubits)

    total_z = sum(qml.Z(j) for j in range(n_qubits))

    return qml.expval(total_z)


def parameter_shift_derivative(x, theta):

    derivative = 0.0

    for j in range(n_qubits):

        f_plus = circuit(x, theta, shift_wire=j, shift=torch.pi / 2)
        f_minus = circuit(x, theta, shift_wire=j, shift=-torch.pi / 2)

        derivative = derivative + (f_plus - f_minus)

    return derivative / (2 * torch.sqrt(1 - x**2))

#create a model that satisfies the boundary condition u(0) = u0
def model(x, theta, u0):
    x_start = x.new_tensor(0.0)

    return u0 + circuit(x, theta) - circuit(x_start, theta)