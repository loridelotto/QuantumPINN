import pennylane as qml

#optimize parameters: theta[layer, qubit, rotation]

def ansatz(theta, n_qubits):

    for layer in theta:

        for j in range(n_qubits):
            qml.RZ(layer[j, 0], wires=j)
            qml.RX(layer[j, 1], wires=j)
            qml.RZ(layer[j, 2], wires=j)

        for j in range(n_qubits - 1):
            qml.CNOT(wires=[j, j + 1])