"""Two control models for the variational quantum classifier (v12).

Both are trained by v09's ``train_quantum_vqc``, the loop that trains the
ablation variants and reproduces the classifier of the main experiment. Only
the model that the loop builds is replaced, so the data, the synthetic
balancing, the early-stopping split, the optimiser, the schedule and the seed
are those of the reference model on the same split.

no_entangler       The reference circuit without its ring of CNOT gates. The
                   four qubits never interact. Same parameters (1,473) and,
                   from the same seed, the same initial values as the
                   reference.
random_projection  No circuit. Twelve fixed random features of the sixteen
                   inputs, cos(w.x + b), followed by the head of the
                   classifier (12 -> 64 -> 1, 897 trainable parameters). The
                   weights w are drawn from N(0, 1/16), so that each
                   projection of the standardised inputs has unit variance,
                   and the phases b uniformly from [0, 2 pi). Neither is
                   trained.
reference          The unmodified model through the same replacement. It must
                   reproduce the AUC of the main experiment on the same split
                   exactly (consistency check).

For the two circuit models the length of each qubit's Bloch vector at the
readout is measured on the trained model. Without the ring it must be 1.

The definitions were fixed before any of the models was run.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pennylane as qml
import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "v11"))
import run_task as R11  # noqa: E402  (v11's task runner: loads the v06 models and v09's encoding VQC)

V09 = R11._v09
_EncodingVQC = V09.EncodingVQC                  # the unmodified model class
N_LAYERS, N_QUBITS, N_FEATURES = V09.N_LAYERS, V09.N_QUBITS, V09.N_FEATURES
N_READOUT = 3 * N_QUBITS


def _circuit_without_entangler():
	"""v09's circuit for the reference encoding, minus the CNOT ring."""
	encode = V09.ENCODINGS["data_reuploading"][0]
	dev = qml.device("default.qubit", wires=N_QUBITS)

	@qml.qnode(dev, interface="torch", diff_method="backprop")
	def circuit(inputs, weights_enc, weights_var):
		for layer in range(N_LAYERS):
			encode(inputs, layer, weights_enc)
			for q in range(N_QUBITS):
				qml.RZ(weights_var[layer, q, 0], wires=q)
				qml.RX(weights_var[layer, q, 1], wires=q)
		out = []
		for q in range(N_QUBITS):
			out.append(qml.expval(qml.PauliZ(q)))
		for q in range(N_QUBITS):
			out.append(qml.expval(qml.PauliX(q)))
		for q in range(N_QUBITS):
			out.append(qml.expval(qml.PauliY(q)))
		return out

	return circuit


def no_entangler(encoding=None):
	# Built as the reference model, so that the random draws of its weights
	# are the same; only the circuit is exchanged.
	model = _EncodingVQC(encoding="data_reuploading")
	model.circuit = _circuit_without_entangler()
	return model


class RandomProjection(nn.Module):
	"""Twelve fixed random features of the inputs, then the classifier's head."""

	def __init__(self, encoding=None):
		super().__init__()
		self.register_buffer("w", torch.randn(N_READOUT, N_FEATURES) / math.sqrt(N_FEATURES))
		self.register_buffer("b", 2.0 * math.pi * torch.rand(N_READOUT))
		self.post_net = nn.Sequential(
			nn.Linear(N_READOUT, 64),
			nn.GELU(),
			nn.Dropout(0.1),
			nn.Linear(64, 1),
			nn.Sigmoid(),
		)

	def forward(self, x):
		return self.post_net(torch.cos(x @ self.w.T + self.b)).squeeze(-1)

	def count_parameters(self):
		return sum(p.numel() for p in self.parameters() if p.requires_grad)


MODELS = {"reference": _EncodingVQC, "no_entangler": no_entangler,
		  "random_projection": RandomProjection}


def bloch_lengths(model, X):
	"""Length of each qubit's Bloch vector at the readout, over the rows of X.

	The twelve outputs of the circuit are the Z, X and Y components of the
	four qubits. A qubit that is not entangled with the others is in a pure
	state and its vector has length 1; entanglement shortens it.
	"""
	model.eval()
	rows = []
	with torch.no_grad():
		for x in torch.FloatTensor(X):
			q = torch.stack(model.circuit(x, model.weights_enc, model.weights_var))
			rows.append(torch.linalg.norm(q.double().reshape(3, N_QUBITS), dim=0))
	L = torch.stack(rows)
	return {"mean": float(L.mean()), "min": float(L.min()), "max": float(L.max())}


def train(name: str, fold_data, **kwargs):
	"""Train control ``name`` with v09's training loop."""
	built = []

	def build(encoding=None):
		built.append(MODELS[name](encoding=encoding))
		return built[-1]

	V09.EncodingVQC = build
	try:
		res = V09.train_quantum_vqc(fold_data, encoding="data_reuploading", **kwargs)
	finally:
		V09.EncodingVQC = _EncodingVQC
	res["encoding"] = name
	# Measured on the trained model, after the loop has returned: it cannot
	# affect the training.
	if hasattr(built[-1], "circuit"):
		res["bloch_length"] = bloch_lengths(built[-1], fold_data["X_val"])
	return res
