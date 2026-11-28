"""Three measurements on the models of the reported run (v13).

kernel_cost   The time of the quantum-kernel arm of the final training run
              when the kernel matrices are computed from state vectors and
              their overlaps, against the time per entry of v06's
              compute-uncompute circuit. The scores must be those of v11.
              The training states are prepared once for each of the two
              matrices: 2 * n_train + n_test preparations.
vqc_cost      The time of a training epoch of the variational classifier when
              the circuit is executed once per sample (v06) and once per
              mini-batch (same circuit, same weights), and of an epoch of its
              classical twin.
readout       The operators that the 12 single-qubit observables of the
              classifier stand for on the state before the last ring of CNOT
              gates, checked against the circuit.

They are run alone, before the other tasks, so that the times are those of an
otherwise idle machine with one processor thread.
"""

from __future__ import annotations

import itertools
import json
import time

import numpy as np
import torch
import torch.nn as nn

import nested as N

R11, D, QK = N.R11, N.D, N.QK
import model_classical_mlp as MLP  # noqa: E402
import model_quantum_vqc as VQC  # noqa: E402
from preprocess_gse76809 import apply_smote_to_fold  # noqa: E402

V11_RESULTS = N._ROOT / "v11" / "results"


def v11_result(task: str) -> dict:
	return json.loads(R11.part_path(V11_RESULTS, task).read_text())["result"]


# --------------------------------------------------------------------------- #
# The quantum kernel
# --------------------------------------------------------------------------- #

def kernel_cost(d, pool, test, n_entries=300):
	fd = R11.features(d, pool, test)
	y_tr, g_tr = d["y"][pool], d["patient"][pool]
	X_tr, X_te = fd["X_train_pca"], fd["X_val_pca"]
	if R11.SMOKE:
		n_entries = 20

	# 1. v06's circuit, one execution per entry.
	circuit = QK.create_feature_map_circuit()
	rng = np.random.RandomState(D.SEED)
	pairs = [(rng.randint(len(X_tr)), rng.randint(len(X_tr))) for _ in range(n_entries)]
	circuit(X_tr[0], X_tr[1])                                    # first call: set-up
	t0 = time.perf_counter()
	by_circuit = np.array([float(circuit(X_tr[i], X_tr[j])[0]) for i, j in pairs])
	per_entry = (time.perf_counter() - t0) / n_entries
	n_train, n_test = len(X_tr), len(X_te)
	entries = n_train * (n_train + 1) // 2 + n_test * n_train    # as in the reported run

	# 2. From state vectors. The training states are prepared for each of the two matrices, so there are
	#    2 * n_train + n_test preparations; "state_vectors" below counts the samples.
	t0 = time.perf_counter()
	K_tr = N.kernel_from_states(X_tr, X_tr, symmetric=True)
	K_te = N.kernel_from_states(X_te, X_tr)
	t_matrices = time.perf_counter() - t0
	diff = float(np.abs(by_circuit - np.array([K_tr[i, j] for i, j in pairs])).max())

	# 3. The whole arm of v11 (matrices, tuning of C, fit, scores) on state vectors.
	t0 = time.perf_counter()
	with N.searching("plain"):
		res = R11.train_quantum_kernel(fd, tune_C=True, groups=g_tr, symmetric_fast=True)
	t_arm = time.perf_counter() - t0
	stored = v11_result("holdout:qk")["quantum_kernel"]
	out = {
		"n_train": n_train, "n_test": n_test, "entries": int(entries),
		"circuit_entries_timed": n_entries, "circuit_seconds_per_entry": per_entry,
		"circuit_seconds_projected": per_entry * entries,
		"state_vectors": n_train + n_test, "state_vector_seconds_matrices": t_matrices,
		"state_vector_seconds_arm": t_arm,
		"max_entry_difference": diff,
		"best_params": res["best_params"], "auc": float(res["auc_roc"]),
		"reported_run": {"time_s": stored["time_s"], "auc": stored["auc"], "best_params": stored["best_params"],
						 "seconds_per_entry": stored["time_s"] / entries},
	}
	if not R11.SMOKE:
		out["max_score_difference"] = float(np.abs(np.ravel(res["predictions"]) - np.asarray(stored["scores"])).max())
		assert res["best_params"] == stored["best_params"] and out["max_score_difference"] < 1e-9, \
			"the state-vector kernel does not reproduce the reported run"

	# 4. The classical twin on the same inputs, for the ratio.
	t0 = time.perf_counter()
	with N.searching("plain"):
		svm = R11.train_classical_svm(fd, score="decision", groups=g_tr)
	out["classical_twin_seconds"] = time.perf_counter() - t0
	if not R11.SMOKE:
		twin = v11_result("holdout:classical")["classical_svm"]
		assert svm["best_params"] == twin["best_params"] and np.array_equal(np.ravel(svm["predictions"]), twin["scores"])
		out["reported_run"]["classical_twin_time_s"] = twin["time_s"]
	return out


# --------------------------------------------------------------------------- #
# The variational classifier
# --------------------------------------------------------------------------- #

def batched_circuit():
	"""The circuit of v06 with a mini-batch as its input: every rotation that
	depends on the data takes one angle per sample."""
	import pennylane as qml
	dev = qml.device("default.qubit", wires=VQC.N_QUBITS)

	@qml.qnode(dev, interface="torch", diff_method="backprop")
	def circuit(inputs, weights_enc, weights_var):
		for layer in range(VQC.N_LAYERS):
			angles = inputs @ weights_enc[layer].T                 # (batch, qubits)
			for q in range(VQC.N_QUBITS):
				qml.RY(angles[:, q], wires=q)
			for q in range(VQC.N_QUBITS):
				qml.RZ(weights_var[layer, q, 0], wires=q)
				qml.RX(weights_var[layer, q, 1], wires=q)
			for q in range(VQC.N_QUBITS):
				qml.CNOT(wires=[q, (q + 1) % VQC.N_QUBITS])
		out = []
		for q in range(VQC.N_QUBITS):
			out.append(qml.expval(qml.PauliZ(q)))
		for q in range(VQC.N_QUBITS):
			out.append(qml.expval(qml.PauliX(q)))
		for q in range(VQC.N_QUBITS):
			out.append(qml.expval(qml.PauliY(q)))
		return out

	return circuit


class BatchedVQC(VQC.DataReuploadingVQC):
	"""v06's classifier with one circuit execution per mini-batch."""

	def __init__(self):
		super().__init__()
		self.circuit = batched_circuit()

	def forward(self, x):
		q = torch.stack(self.circuit(x, self.weights_enc, self.weights_var), dim=1).float()
		return self.post_net(q).squeeze(-1)


def _epochs(model, X, y, epochs, seed, batch_size=24, lr=0.005):
	"""The training loop of v06 without evaluation; returns seconds per epoch."""
	torch.manual_seed(seed)
	criterion = nn.BCELoss()
	opt = torch.optim.Adam(model.parameters(), lr=lr)
	model.train()
	t0 = time.perf_counter()
	for _ in range(epochs):
		perm = torch.randperm(len(X))
		Xs, ys = X[perm], y[perm]
		for start in range(0, len(Xs), batch_size):
			opt.zero_grad()
			loss = criterion(model(Xs[start:start + batch_size]), ys[start:start + batch_size])
			loss.backward()
			torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
			opt.step()
	return (time.perf_counter() - t0) / epochs


def vqc_cost(d, pool, test, epochs=2):
	seed = D.holdout_seed(0)
	nd, _, info = N.neural_inputs(d, pool, test, seed, nested=False)
	X, y = apply_smote_to_fold(nd["X_train"], nd["y_train"], random_state=2026)
	X, y = torch.FloatTensor(X), torch.FloatTensor(y)
	if R11.SMOKE:
		X, y, epochs = X[:48], y[:48], 1

	torch.manual_seed(seed)
	per_sample = VQC.DataReuploadingVQC()
	batched = BatchedVQC()
	batched.load_state_dict(per_sample.state_dict())
	per_sample.eval(); batched.eval()
	with torch.no_grad():
		same_start = float((per_sample(X[:48]) - batched(X[:48])).abs().max())

	t_sample = _epochs(per_sample, X, y, epochs, seed)
	t_batch = _epochs(batched, X, y, epochs, seed)
	drift = max(float((a - b).abs().max()) for a, b in zip(per_sample.parameters(), batched.parameters()))
	per_sample.eval(); batched.eval()
	with torch.no_grad():
		same_end = float((per_sample(X[:48]) - batched(X[:48])).abs().max())

	torch.manual_seed(seed)
	twin = MLP.MatchedMLP()
	_epochs(twin, X, y, 1, seed)                                  # first pass: set-up
	t_twin = _epochs(twin, X, y, 20 if not R11.SMOKE else 2, seed)

	stored = [v11_result(f"holdout:neural:s{s}") for s in range(R11.N_HOLDOUT_SEEDS)] if not R11.SMOKE else []
	return {
		"rows": int(len(X)), "batch_size": 24, "epochs_timed": int(epochs), "parameters": per_sample.count_parameters(),
		"seconds_per_epoch_per_sample": t_sample, "seconds_per_epoch_batched": t_batch,
		"seconds_per_epoch_classical_twin": t_twin,
		"max_output_difference_before": same_start, "max_output_difference_after": same_end,
		"max_parameter_difference_after": drift,
		"reported_run": {"vqc_time_s": float(np.mean([s["quantum_vqc"]["time_s"] for s in stored])) if stored else None,
						 "twin_time_s": float(np.mean([s["classical_mlp"]["time_s"] for s in stored])) if stored else None},
	}


# --------------------------------------------------------------------------- #
# The readout
# --------------------------------------------------------------------------- #

_P = {"I": np.eye(2, dtype=complex), "X": np.array([[0, 1], [1, 0]], complex),
	  "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1]).astype(complex)}


def _kron(ops):
	out = np.array([[1]], complex)
	for o in ops:
		out = np.kron(out, o)
	return out


def _cnot(c, t, n):
	a, b = [_P["I"]] * n, [_P["I"]] * n
	a[c] = np.diag([1, 0]).astype(complex)
	b[c], b[t] = np.diag([0, 1]).astype(complex), _P["X"]
	return _kron(a) + _kron(b)


def readout():
	"""For every single-qubit observable P_q measured after the last ring U:
	the operator U^dagger P_q U, which is what the measurement returns for the
	state before the ring. Each is one Pauli string with sign +1 or -1."""
	import pennylane as qml
	n = VQC.N_QUBITS
	U = np.eye(2 ** n, dtype=complex)
	for q in range(n):                                           # the order of the circuit
		U = _cnot(q, (q + 1) % n, n) @ U
	strings = ["".join(s) for s in itertools.product("IXYZ", repeat=n)]
	table = {}
	for name in "ZXY":
		for q in range(n):
			ops = [_P["I"]] * n
			ops[q] = _P[name]
			H = U.conj().T @ _kron(ops) @ U
			coef = {s: float(np.trace(_kron([_P[c] for c in s]) @ H).real) / 2 ** n for s in strings}
			(s, c), = [(s, c) for s, c in coef.items() if abs(c) > 1e-9]
			assert abs(abs(c) - 1) < 1e-9
			table[f"{name}{q}"] = {"string": s, "sign": int(round(c)), "qubits": sum(ch != "I" for ch in s)}

	# Check on the circuit itself: random weights and input, the 12 values of
	# v06's circuit against the 12 strings measured before the last ring.
	dev = qml.device("default.qubit", wires=n)

	@qml.qnode(dev, interface="torch", diff_method="backprop")
	def before_last_ring(inputs, weights_enc, weights_var):
		for layer in range(VQC.N_LAYERS):
			for q in range(n):
				qml.RY(torch.dot(weights_enc[layer, q], inputs), wires=q)
			for q in range(n):
				qml.RZ(weights_var[layer, q, 0], wires=q)
				qml.RX(weights_var[layer, q, 1], wires=q)
			if layer < VQC.N_LAYERS - 1:
				for q in range(n):
					qml.CNOT(wires=[q, (q + 1) % n])
		return [qml.expval(qml.pauli.string_to_pauli_word(table[f"{name}{q}"]["string"]))
				for name in "ZXY" for q in range(n)]

	torch.manual_seed(D.SEED)
	full = VQC.create_quantum_circuit()
	worst = 0.0
	for _ in range(20):
		x, we, wv = torch.randn(VQC.N_FEATURES), torch.randn(VQC.N_LAYERS, n, VQC.N_FEATURES), torch.randn(VQC.N_LAYERS, n, 2)
		a = torch.stack(full(x, we, wv))
		b = torch.stack(before_last_ring(x, we, wv))
		signs = torch.tensor([table[f"{name}{q}"]["sign"] for name in "ZXY" for q in range(n)], dtype=b.dtype)
		worst = max(worst, float((a - signs * b).abs().max()))
	assert worst < 1e-6, "the strings do not reproduce the readout of the circuit"
	return {"observables": table, "states_checked": 20, "max_difference_on_circuit": worst,
			"min_qubits": min(v["qubits"] for v in table.values()), "max_qubits": max(v["qubits"] for v in table.values())}
