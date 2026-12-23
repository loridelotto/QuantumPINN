import pennylane as qml
import torch


def product_feature_map(x, n_qubits, shift_wire=None, shift=0.0):

    angle = torch.arcsin(x)

    for j in range(n_qubits):
        rotation = angle + shift if j == shift_wire else angle
        qml.RY(rotation, wires=j)