"""Encoding-ablation VQC for v09.

Same variational structure, post-net, optimiser, and training schedule as
v06.model_quantum_vqc.DataReuploadingVQC. The ONLY thing that varies is
how the input is loaded into the quantum register, selected by the
``encoding`` argument (see encodings.py).
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

_THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS.parent / "v06"))
from preprocess_gse76809 import apply_smote_to_fold  # noqa: E402

from quantum_encodings import (  # noqa: E402
	ENCODINGS, FROZEN_ENCODINGS, N_QUBITS, ONCE_PROJECTIONS,
)

N_LAYERS = 8
N_FEATURES = 16


def _build_qnode(encoding_fn, needs_enc_weights):
	dev = qml.device("default.qubit", wires=N_QUBITS)

	@qml.qnode(dev, interface="torch", diff_method="backprop")
	def circuit(inputs, weights_enc, weights_var):
		for layer in range(N_LAYERS):
			encoding_fn(inputs, layer, weights_enc if needs_enc_weights else None)
			for q in range(N_QUBITS):
				qml.RZ(weights_var[layer, q, 0], wires=q)
				qml.RX(weights_var[layer, q, 1], wires=q)
			for q in range(N_QUBITS):
				qml.CNOT(wires=[q, (q + 1) % N_QUBITS])
		# Multi-basis measurement, 3 * N_QUBITS = 12 outputs (same as v06)
		out = []
		for q in range(N_QUBITS):
			out.append(qml.expval(qml.PauliZ(q)))
		for q in range(N_QUBITS):
			out.append(qml.expval(qml.PauliX(q)))
		for q in range(N_QUBITS):
			out.append(qml.expval(qml.PauliY(q)))
		return out

	return circuit


class EncodingVQC(nn.Module):
	"""v06-equivalent VQC with a swappable encoding stage."""

	def __init__(self, encoding: str = "data_reuploading"):
		super().__init__()
		if encoding not in ENCODINGS:
			raise KeyError(f"unknown encoding '{encoding}'; "
						   f"available: {list(ENCODINGS)}")
		self.encoding_name = encoding
		encoding_fn, needs_enc = ENCODINGS[encoding]
		self.needs_enc = needs_enc
		self.circuit = _build_qnode(encoding_fn, needs_enc)

		# Encoding weights only used by data_reuploading (and the v10 variants)
		if needs_enc and encoding in FROZEN_ENCODINGS:
			# Same random draw as the learned projection, but not trained.
			self.register_buffer(
				"weights_enc",
				torch.randn(N_LAYERS, N_QUBITS, N_FEATURES) * 0.1)
		elif needs_enc:
			self.weights_enc = nn.Parameter(
				torch.randn(N_LAYERS, N_QUBITS, N_FEATURES) * 0.1)
		else:
			# Dummy buffer so the qnode signature is stable across encodings
			self.register_buffer(
				"weights_enc",
				torch.zeros(N_LAYERS, N_QUBITS, N_FEATURES),
			)
		self.weights_var = nn.Parameter(
			torch.randn(N_LAYERS, N_QUBITS, 2) * 0.3)

		self.post_net = nn.Sequential(
			nn.Linear(3 * N_QUBITS, 64),
			nn.GELU(),
			nn.Dropout(0.1),
			nn.Linear(64, 1),
			nn.Sigmoid(),
		)

	def forward(self, x):
		outs = []
		for i in range(x.shape[0]):
			q = self.circuit(x[i], self.weights_enc, self.weights_var)
			outs.append(torch.stack(q))
		return self.post_net(torch.stack(outs).float()).squeeze(-1)

	def count_parameters(self):
		n = sum(p.numel() for p in self.parameters() if p.requires_grad)
		if self.encoding_name in ONCE_PROJECTIONS and self.encoding_name not in FROZEN_ENCODINGS:
			# Only weights_enc[0] enters the circuit; the other layers' slices
			# get zero gradient and never move.
			n -= (N_LAYERS - 1) * N_QUBITS * N_FEATURES
		return n


def train_quantum_vqc(fold_data, encoding: str = "data_reuploading",
					   epochs: int = 80, batch_size: int = 24, lr: float = 0.005,
					   patience: int = 15, use_smote: bool = True,
					   random_state: int = 2026, init_seed=None,
					   bound_inputs: bool = True, stop_data=None,
					   restore_best: bool = False, early_stopping: bool = True):
	"""Same training procedure as v06 — only the encoding changes.

	bound_inputs=False switches off the tanh bounding of the angle, dense_angle
	and iqp inputs. It exists only for the control run that measures the effect
	of the bounding; every other run uses the default.

	stop_data, restore_best and early_stopping (added for v10) have the same
	meaning as in v06's train_quantum_vqc; the defaults reproduce the earlier
	code, including defects D13 and D14.
	"""
	X_train = fold_data["X_train"]
	X_val = fold_data["X_val"]
	y_train = fold_data["y_train"]
	y_val = fold_data["y_val"]

	if use_smote:
		X_train, y_train = apply_smote_to_fold(X_train, y_train, random_state=random_state)

	def _prepare(X):
		# amplitude encoding needs unit-norm inputs
		if encoding == "amplitude":
			return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-10)
		if encoding in ("angle", "dense_angle", "iqp") and bound_inputs:
			# Bound the StandardScaler z-scores to (-1, 1) before they become
			# rotation angles. Without this, |z| > 1 makes RY(x*pi) wrap past
			# +/-pi around the Bloch circle, confounding the "single-shot
			# encodings underperform" result with a scaling artefact.
			# data_reuploading (and the projections of v10) are exempt: their
			# encoding weights already rescale the inputs.
			return np.tanh(X)
		return X

	X_train = _prepare(X_train)
	X_val_use = _prepare(X_val)

	X_train_t = torch.FloatTensor(X_train)
	y_train_t = torch.FloatTensor(y_train)
	X_val_t = torch.FloatTensor(X_val_use)

	# The set the stopping rule monitors: the scored set (default) or a
	# separate early-stopping set (v10).
	if stop_data is not None:
		X_stop_t = torch.FloatTensor(_prepare(stop_data[0]))
		y_stop = np.asarray(stop_data[1])
	else:
		X_stop_t, y_stop = X_val_t, y_val

	if init_seed is not None:
		torch.manual_seed(int(init_seed))
	model = EncodingVQC(encoding=encoding)
	print(f"    [{encoding}] params={model.count_parameters()}")

	criterion = nn.BCELoss()
	opt = torch.optim.Adam(model.parameters(), lr=lr)
	sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

	best_auc, best_state, bad = 0.0, None, 0
	best_epoch = last_epoch = 0   # bookkeeping only
	for epoch in range(epochs):
		last_epoch = epoch + 1
		model.train()
		perm = torch.randperm(len(X_train_t))
		Xs, ys = X_train_t[perm], y_train_t[perm]
		for start in range(0, len(Xs), batch_size):
			xb = Xs[start:start + batch_size]
			yb = ys[start:start + batch_size]
			opt.zero_grad()
			loss = criterion(model(xb), yb)
			loss.backward()
			torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
			opt.step()
		sched.step()
		if early_stopping and ((epoch + 1) % 3 == 0 or epoch == epochs - 1):
			model.eval()
			with torch.no_grad():
				vp = model(X_stop_t).numpy()
			try:
				vauc = roc_auc_score(y_stop, vp)
			except ValueError:
				vauc = 0.5
			if vauc > best_auc:
				best_auc, bad = vauc, 0
				best_state = (copy.deepcopy(model.state_dict()) if restore_best
							  else model.state_dict().copy())
				best_epoch = epoch + 1
			else:
				bad += 1
			if bad >= patience:
				print(f"    [{encoding}] early stop epoch {epoch+1}")
				break

	if best_state is not None:
		model.load_state_dict(best_state)
	model.eval()
	with torch.no_grad():
		probs = model(X_val_t).numpy()
	preds = (probs >= 0.5).astype(int)
	try:
		auc = roc_auc_score(y_val, probs)
	except ValueError:
		auc = 0.5
	acc = accuracy_score(y_val, preds)
	f1 = f1_score(y_val, preds, zero_division=0)
	# Bookkeeping lines (do not change any result).
	print(f"    [{encoding}] [training log] best val AUC {best_auc:.4f} at epoch {best_epoch}; "
		  f"last epoch run {last_epoch}; init_seed={init_seed}")
	print(f"    [{encoding}] -> AUC: {auc:.4f}, Acc: {acc:.4f}, F1: {f1:.4f}")
	return {
		"encoding": encoding,
		"auc_roc": auc,
		"accuracy": acc,
		"f1_score": f1,
		"predictions": probs,
		"pred_binary": preds,
		"y_true": y_val,
		"best_val_auc": best_auc,
		"best_epoch": best_epoch,
		"last_epoch": last_epoch,
		"init_seed": init_seed,
		"restored_best": bool(restore_best and best_state is not None),
	}
