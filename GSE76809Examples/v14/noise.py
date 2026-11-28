"""The two quantum models with gate noise, readout errors and shots (v14).

The reported run simulates both quantum models without noise and with exact
expectation values. The thesis expects this to favour them and says that the
size of the effect was not measured. Here it is measured for one simple noise
model, on the data, the splits, the seeds and the training code of the
reported run (v11).

The noise model has one strength p:

  after every two-qubit gate   a two-qubit depolarising channel, probability p
  after every one-qubit gate   a one-qubit depolarising channel, probability p / 10
  at the readout               every measured bit is flipped with probability p

"Probability" is the probability of a Pauli error, as in PennyLane's
``DepolarizingChannel``. The model has no idle errors, no crosstalk, no
coherent errors, and every qubit is connected to every other. It is not the
model of a particular device. With ``shots`` an expectation value or a kernel
entry is the mean of that many simulated measurements.

Quantum kernel. On a device an entry is the frequency of the outcome 0...0
after U(x) and the inverse of U(x'). With noise after every gate that
probability is Tr(sigma(x') rho(x)): rho(x) is the state that the noisy U(x)
prepares, and sigma(x') is the readout operator carried back through the noisy
inverse circuit, which is U(x') applied to the readout operator with the noise
before every gate (a depolarising channel is its own adjoint). So two density
matrices per sample give every entry. The training matrix, the test matrix,
the tuning of C and the fit are those of the reported run.

Variational classifier. Its circuit (4 qubits, 8 layers) is simulated as a
density matrix in torch, so that it can be trained by v06's training loop with
the noise in place. The X and Y readouts need one and two more one-qubit gates
before the measurement, which carry noise as well. The classifier is trained
without noise and then run with noise, and trained with the noise in place;
training always uses exact expectation values, so the cost of estimating
gradients from shots is not part of this experiment.

Both simulators are checked against PennyLane's ``default.mixed`` and, without
noise, against the circuits of the reported run (task ``check:noise``).
"""

from __future__ import annotations

import itertools

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import stages as S

N, R11, D, QK = S.N, S.R11, S.D, S.QK
import model_quantum_vqc as VQC  # noqa: E402

LEVELS = [0.0, 0.001, 0.003, 0.01, 0.03]
SHOTS = [None, 10000, 1000, 100]
KERNEL_DRAWS = 5            # kernel matrices drawn for every number of shots
VQC_DRAWS = 20              # readouts of the evaluation fold drawn for every number of shots

_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_HAD = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_SDG = np.array([[1, 0], [0, -1j]], dtype=complex)


def rates(p):
	return {"two_qubit": p, "one_qubit": p / 10.0, "readout": p}


class Tables:
	"""Index tables for n qubits; qubit 0 is the most significant bit, as in PennyLane."""

	def __init__(self, n):
		self.n, self.dim = n, 2 ** n
		idx = np.arange(self.dim)
		self.bit = np.array([(idx >> (n - 1 - q)) & 1 for q in range(n)])
		self.sign = 1.0 - 2.0 * self.bit                                       # eigenvalue of Z on qubit q
		self.flip = np.array([idx ^ (1 << (n - 1 - q)) for q in range(n)])    # X on qubit q, as a permutation
		self.same = self.bit[:, :, None] == self.bit[:, None, :]

	def cnot(self, c, t):
		return np.where(self.bit[c] == 1, self.flip[t], np.arange(self.dim))

	def embed(self, op, q):
		out = np.eye(1, dtype=complex)
		for k in range(self.n):
			out = np.kron(out, op if k == q else _I)
		return out

	def readout(self, r):
		"""Probability that the bits of basis state b are all read as those of a: a product over the qubits."""
		m = np.ones((self.dim, self.dim))
		for q in range(self.n):
			m = m * np.where(self.same[q], 1.0 - r, r)
		return m


# --------------------------------------------------------------------------- #
# The quantum kernel
# --------------------------------------------------------------------------- #

_K = Tables(QK.N_QUBITS)
_HK = [_K.embed(_HAD, q) for q in range(_K.n)]


def _gates(X):
	"""The gates of v06's feature map, in order, for a batch of inputs."""
	n = _K.n
	for _ in range(QK.DEPTH):
		for q in range(n):
			yield "h", (q,), None
		for q in range(n):
			yield "rz", (q,), X[:, q]
		for i in range(n):
			for j in range(i + 1, n):
				yield "cnot", (i, j), None
				yield "rz", (j,), X[:, i] * X[:, j]
				yield "cnot", (i, j), None


def _apply(R, kind, qs, theta):
	if kind == "h":
		return _HK[qs[0]] @ R @ _HK[qs[0]]
	if kind == "rz":
		ph = np.exp(-0.5j * theta[:, None] * _K.sign[qs[0]][None, :])
		return ph[:, :, None] * R * ph.conj()[:, None, :]
	perm = _K.cnot(*qs)
	return R[:, perm][:, :, perm]


def _depolarise(R, qs, lam):
	"""(1 - lam) R + lam (R with the qubits qs replaced by the maximally mixed state)."""
	if lam == 0.0:
		return R
	M = R
	for q in qs:
		T = M * _K.same[q]
		M = 0.5 * (T + T[:, _K.flip[q]][:, :, _K.flip[q]])
	return (1.0 - lam) * R + lam * M


def kernel_states(X, p, sigma=True, chunk=64):
	"""rho(x) and sigma(x) of the docstring for every row of X, as (rows, 64, 64) arrays."""
	r = rates(p)
	lam = {1: 4.0 * r["one_qubit"] / 3.0, 2: 16.0 * r["two_qubit"] / 15.0}
	X = np.asarray(X, dtype=np.float64)
	zero = np.zeros((_K.dim, _K.dim), dtype=complex)
	zero[0, 0] = 1.0
	read = np.diag(_K.readout(r["readout"])[0]).astype(complex)        # the operator "all bits read as 0"
	rho = np.empty((len(X), _K.dim, _K.dim), dtype=complex)
	sig = np.empty_like(rho) if sigma else None
	for s in range(0, len(X), chunk):
		x = X[s:s + chunk]
		A = np.repeat(zero[None], len(x), axis=0)
		B = np.repeat(read[None], len(x), axis=0) if sigma else None
		for kind, qs, theta in _gates(x):
			A = _depolarise(_apply(A, kind, qs, theta), qs, lam[len(qs)])          # noise after the gate
			if sigma:
				B = _apply(_depolarise(B, qs, lam[len(qs)]), kind, qs, theta)      # noise before the gate
		rho[s:s + chunk] = A
		if sigma:
			sig[s:s + chunk] = B
	return rho, sig


def kernel_entries(rho1, sigma2):
	"""K[i, j] = Tr(sigma2_j rho1_i): the probability of reading 0...0 after U(x1_i) and the inverse of U(x2_j)."""
	return np.real(rho1.reshape(len(rho1), -1).conj() @ sigma2.reshape(len(sigma2), -1).T)


def _measured(K, shots, rng, symmetric=False):
	"""The matrix as estimated from ``shots`` measurements per entry. Of the
	training matrix only the upper triangle is measured, as in the reported run."""
	if shots is not None:
		K = rng.binomial(shots, np.clip(K, 0.0, 1.0)) / shots
	return np.triu(K) + np.triu(K, 1).T if symmetric else K


def _fit_kernel(fd, groups, K_train, K_val):
	"""The kernel arm of the reported run on given matrices."""
	queue = [K_train, K_val]
	saved = QK.compute_kernel_matrix
	QK.compute_kernel_matrix = lambda X1, X2, circuit=None, symmetric=False: queue.pop(0)
	try:
		return R11.train_quantum_kernel(fd, tune_C=True, groups=groups, symmetric_fast=True)
	finally:
		QK.compute_kernel_matrix = saved


def kernel_run(d, tr, va, split_id, stored=None):
	fd = R11.features(d, tr, va)
	y_tr, g_tr = d["y"][tr], d["patient"][tr]
	if R11.SMOKE:
		keep = np.concatenate([np.where(y_tr == 0)[0][:8], np.where(y_tr == 1)[0][:22]])
		fd = dict(fd, X_train_pca=fd["X_train_pca"][keep], y_train=y_tr[keep],
				  X_val_pca=fd["X_val_pca"][:12], y_val=fd["y_val"][:12])
		g_tr = g_tr[keep]
	X_tr, X_va, y_va = fd["X_train_pca"], fd["X_val_pca"], fd["y_val"]
	off = ~np.eye(len(X_tr), dtype=bool)
	out = {"n_train": int(len(X_tr)), "n_val": int(len(X_va)), "levels": {}}
	for li, p in enumerate(LEVELS):
		rho_tr, sig_tr = kernel_states(X_tr, p)
		rho_va, _ = kernel_states(X_va, p, sigma=False)
		K_tr, K_va = kernel_entries(rho_tr, sig_tr), kernel_entries(rho_va, sig_tr)
		level = {"mean_diagonal": float(np.diag(K_tr).mean()), "median_off_diagonal": float(np.median(K_tr[off])),
				 "sd_off_diagonal": float(K_tr[off].std()), "shots": {}}
		for shots in SHOTS:
			aucs, Cs = [], []
			for draw in range(1 if shots is None else KERNEL_DRAWS):
				rng = np.random.default_rng([D.SEED, split_id, li, shots or 0, draw])
				res = _fit_kernel(fd, g_tr, _measured(K_tr, shots, rng, symmetric=True), _measured(K_va, shots, rng))
				aucs.append(float(res["auc_roc"]))
				Cs.append(res["best_params"]["C"])
				if p == 0.0 and shots is None and stored is not None and not R11.SMOKE:
					diff = float(np.abs(np.ravel(res["predictions"]) - np.asarray(stored["scores"])).max())
					assert res["best_params"] == stored["best_params"] and diff < 1e-9, \
						"without noise the kernel arm does not reproduce the reported run"
					out["max_score_difference_from_reported_run"] = diff
			level["shots"][str(shots)] = {"auc": float(np.mean(aucs)), "aucs": aucs, "C": Cs}
		out["levels"][str(p)] = level
	return out


# --------------------------------------------------------------------------- #
# The variational classifier
# --------------------------------------------------------------------------- #

_V = Tables(VQC.N_QUBITS)


def _super(kraus):
	"""Matrix of a channel on the row-major vector of a density matrix."""
	return sum(np.kron(k, k.conj()) for k in kraus)


def _kron4(m):
	"""Kronecker product of the four 2 x 2 matrices m[..., q, :, :], qubit 0 first."""
	out = torch.einsum("...ij,...kl,...mn,...op->...ikmojlnp", m[..., 0, :, :], m[..., 1, :, :],
					   m[..., 2, :, :], m[..., 3, :, :])
	return out.reshape(*m.shape[:-3], 16, 16)


class VQCSim:
	"""v06's circuit as a density matrix, for a batch of inputs, with the noise of strength p."""

	def __init__(self, p):
		r = rates(p)
		self.p, n, dim = p, _V.n, _V.dim
		p1, p2 = r["one_qubit"], r["two_qubit"]
		paulis = (_I, _X, _Y, _Z)
		one = np.eye(dim * dim, dtype=complex)
		for q in range(n):
			one = _super([np.sqrt(1 - p1) * np.eye(dim)] + [np.sqrt(p1 / 3) * _V.embed(s, q) for s in paulis[1:]]) @ one
		ring = np.eye(dim * dim, dtype=complex)
		for q in range(n):
			c, t = q, (q + 1) % n
			cnot = np.zeros((dim, dim), dtype=complex)
			cnot[_V.cnot(c, t), np.arange(dim)] = 1.0
			kraus = [np.sqrt(1 - p2) * np.eye(dim)] + [
				np.sqrt(p2 / 15) * _V.embed(a, c) @ _V.embed(b, t)
				for a, b in itertools.product(paulis, paulis) if not (a is _I and b is _I)]
			ring = _super(kraus) @ np.kron(cnot, cnot.conj()) @ ring
		self.one = torch.tensor(one.T.copy()) if p1 > 0 else None        # transposed: applied to row vectors
		self.ring = torch.tensor(ring.T.copy())
		h = _V.embed(_HAD, 0)
		for q in range(1, n):
			h = h @ _V.embed(_HAD, q)
		sdg = _V.embed(_SDG, 0)
		for q in range(1, n):
			sdg = sdg @ _V.embed(_SDG, q)
		# Basis change before the measurement and the number of one-qubit gates it takes per qubit.
		self.bases = [(None, 0), (torch.tensor(h), 1), (torch.tensor(h @ sdg), 2)]      # Z, X, Y
		self.confusion = torch.tensor(_V.readout(r["readout"]))
		self.sign = torch.tensor(_V.sign.T.copy())                        # (16, 4)

	def _noise(self, rho):
		if self.one is None:
			return rho
		return (rho.reshape(-1, 256) @ self.one).reshape(-1, 16, 16)

	def state(self, x, w_enc, w_var):
		rho = torch.zeros(x.shape[0], 16, 16, dtype=torch.complex128)
		rho[:, 0, 0] = 1.0
		for layer in range(VQC.N_LAYERS):
			a = 0.5 * (x @ w_enc[layer].T)                                  # RY(w . x) on every qubit
			c, s = torch.cos(a), torch.sin(a)
			u = _kron4(torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)).to(torch.complex128)
			rho = self._noise(u @ rho @ u.transpose(1, 2))
			ph = torch.exp(-0.5j * (self.sign @ w_var[layer, :, 0]).to(torch.complex128))      # RZ
			rho = self._noise(ph[None, :, None] * rho * ph.conj()[None, None, :])
			b = 0.5 * w_var[layer, :, 1]                                    # RX
			cb, sb = torch.cos(b).to(torch.complex128), -1j * torch.sin(b).to(torch.complex128)
			u = _kron4(torch.stack([torch.stack([cb, sb], -1), torch.stack([sb, cb], -1)], -2))
			rho = self._noise(u @ rho @ u.conj().T)
			rho = (rho.reshape(-1, 256) @ self.ring).reshape(-1, 16, 16)    # the ring of CNOT gates
		return rho

	def probabilities(self, rho):
		"""Distribution of the 16 outcomes when all qubits are measured in the Z, the X and the Y basis."""
		out = []
		for v, gates in self.bases:
			r = rho if v is None else v @ rho @ v.conj().T
			for _ in range(gates):
				r = self._noise(r)
			out.append(torch.real(torch.diagonal(r, dim1=1, dim2=2)) @ self.confusion)
		return torch.stack(out, 1)                                          # (rows, 3, 16)

	def expectations(self, x, w_enc, w_var, shots=None, rng=None):
		"""The 12 readout values of v06's circuit: Z, X and Y of the four qubits."""
		pr = self.probabilities(self.state(x, w_enc, w_var))
		if shots is not None:
			q = np.clip(pr.detach().numpy(), 0.0, None)
			q = q / q.sum(axis=-1, keepdims=True)
			pr = torch.tensor(rng.multinomial(shots, q) / shots)
		return (pr @ self.sign).reshape(x.shape[0], 12)


_SIMS = {}


def sim(p):
	if p not in _SIMS:
		_SIMS[p] = VQCSim(p)
	return _SIMS[p]


class NoisyVQC(VQC.DataReuploadingVQC):
	"""The classifier of v06 with its circuit simulated as a density matrix:
	the same parameters and, from the same seed, the same initial values."""

	p = 0.0

	def forward(self, x):
		q = sim(self.p).expectations(x.double(), self.weights_enc.double(), self.weights_var.double())
		return self.post_net(q.float()).squeeze(-1)

	def scores(self, X, p, shots=None, rng=None):
		with torch.no_grad():
			q = sim(p).expectations(torch.as_tensor(X).double(), self.weights_enc.double(),
									self.weights_var.double(), shots, rng)
			return self.post_net(q.float()).squeeze(-1).numpy()


def train_vqc(fold_data, p, **kwargs):
	"""v06's training loop on the classifier with the noise of strength p in place."""
	built = []

	def build(n_features=VQC.N_FEATURES):
		model = NoisyVQC(n_features=n_features)
		model.p = p
		built.append(model)
		return model

	saved = VQC.DataReuploadingVQC
	VQC.DataReuploadingVQC = build
	try:
		res = VQC.train_quantum_vqc(fold_data, **kwargs)
	finally:
		VQC.DataReuploadingVQC = saved
	return res, built[-1]


def _evaluate(model, X, y, p, split_id, li):
	out = {}
	for shots in SHOTS:
		aucs = []
		for draw in range(1 if shots is None else VQC_DRAWS):
			rng = np.random.default_rng([D.SEED, split_id, li, shots or 0, draw, 7])
			aucs.append(float(roc_auc_score(y, model.scores(X, p, shots, rng))))
		out[str(shots)] = {"auc": float(np.mean(aucs)), "sd_over_draws": float(np.std(aucs))}
	return out


def vqc_run(d, tr, va, seed, split_id):
	nd, kw, info = N.neural_inputs(d, tr, va, seed, nested=False)      # data and inner split of the reported run
	X, y = np.asarray(nd["X_val"], dtype=np.float32), np.asarray(nd["y_val"])
	out = {"info": info, "trained_without_noise": {}, "trained_with_noise": {}, "training": {}}
	for li, p in enumerate(LEVELS):
		res, model = train_vqc(nd, p, epochs=R11.EPOCHS, patience=R11.PATIENCE, init_seed=seed, **kw)
		out["training"][str(p)] = {"auc": float(res["auc_roc"]), "best_epoch": int(res["best_epoch"]),
								   "last_epoch": int(res["last_epoch"]), "best_val_auc": float(res["best_val_auc"])}
		if p == 0.0:
			for lj, q in enumerate(LEVELS):
				out["trained_without_noise"][str(q)] = _evaluate(model, X, y, q, split_id, lj)
			assert abs(out["trained_without_noise"]["0.0"]["None"]["auc"] - res["auc_roc"]) < 1e-12
		else:
			out["trained_with_noise"][str(p)] = _evaluate(model, X, y, p, split_id, li)
			assert abs(out["trained_with_noise"][str(p)]["None"]["auc"] - res["auc_roc"]) < 1e-12
	return out


# --------------------------------------------------------------------------- #
# Checks against PennyLane
# --------------------------------------------------------------------------- #

def _two_qubit_kraus(p2):
	return [np.sqrt(1 - p2) * np.eye(4)] + [np.sqrt(p2 / 15) * np.kron(a, b)
											for a, b in itertools.product((_I, _X, _Y, _Z), repeat=2)
											if not (a is _I and b is _I)]


def check(d, pool, test):
	import pennylane as qml

	p = 0.01
	r = rates(p)
	rng = np.random.RandomState(D.SEED)
	out = {"p": p}

	# 1. The kernel without noise against the state vectors of v13.
	fd = R11.features(d, pool, test)
	X = fd["X_train_pca"][rng.choice(len(pool), 10, replace=False)]
	rho, sig = kernel_states(X, 0.0)
	out["kernel_without_noise"] = float(np.abs(kernel_entries(rho, sig) - N.kernel_from_states(X, X)).max())

	# 2. The kernel with noise against the compute-uncompute circuit on default.mixed.
	n = QK.N_QUBITS
	dev = qml.device("default.mixed", wires=n)
	k2 = _two_qubit_kraus(r["two_qubit"])

	def noisy(op, wires):
		if len(wires) == 1:
			qml.DepolarizingChannel(r["one_qubit"], wires=wires[0])
		else:
			qml.QubitChannel(k2, wires=wires)

	def ops(x):
		for _ in range(QK.DEPTH):
			for q in range(n):
				yield qml.Hadamard, (), [q]
			for q in range(n):
				yield qml.RZ, (x[q],), [q]
			for i in range(n):
				for j in range(i + 1, n):
					yield qml.CNOT, (), [i, j]
					yield qml.RZ, (x[i] * x[j],), [j]
					yield qml.CNOT, (), [i, j]

	@qml.qnode(dev)
	def overlap(x1, x2):
		for gate, par, wires in ops(x1):
			gate(*par, wires=wires)
			noisy(gate, wires)
		for gate, par, wires in reversed(list(ops(x2))):
			qml.adjoint(gate(*par, wires=wires))
			noisy(gate, wires)
		for q in range(n):
			qml.BitFlip(r["readout"], wires=q)
		return qml.probs(wires=range(n))

	rho, sig = kernel_states(X[:4], p)
	K = kernel_entries(rho, sig)
	out["kernel_with_noise"] = float(max(abs(float(overlap(X[i], X[j])[0]) - K[i, j])
										 for i, j in ((0, 0), (0, 1), (1, 0), (2, 3), (3, 1))))
	out["kernel_entries_checked"] = 5

	# 3. The classifier without noise against the circuit of the reported run.
	torch.manual_seed(D.SEED)
	w_enc = (torch.randn(VQC.N_LAYERS, VQC.N_QUBITS, VQC.N_FEATURES) * 0.3).double()
	w_var = torch.randn(VQC.N_LAYERS, VQC.N_QUBITS, 2).double()
	x = torch.tensor(fd["X_train"][:6]).double()
	circuit = VQC.create_quantum_circuit()
	ref = torch.stack([torch.stack(circuit(row, w_enc, w_var)) for row in x])
	out["classifier_without_noise"] = float((sim(0.0).expectations(x, w_enc, w_var) - ref).abs().max())

	# 4. The classifier with noise against default.mixed, the three bases as three circuits.
	nq = VQC.N_QUBITS
	dev4 = qml.device("default.mixed", wires=nq)

	we, wv = w_enc.numpy(), w_var.numpy()

	@qml.qnode(dev4)
	def readout(row, basis):
		for layer in range(VQC.N_LAYERS):
			for q in range(nq):
				qml.RY(float(we[layer, q] @ row), wires=q)
				qml.DepolarizingChannel(r["one_qubit"], wires=q)
			for q in range(nq):
				qml.RZ(float(wv[layer, q, 0]), wires=q)
				qml.DepolarizingChannel(r["one_qubit"], wires=q)
				qml.RX(float(wv[layer, q, 1]), wires=q)
				qml.DepolarizingChannel(r["one_qubit"], wires=q)
			for q in range(nq):
				qml.CNOT(wires=[q, (q + 1) % nq])
				qml.QubitChannel(k2, wires=[q, (q + 1) % nq])
		for q in range(nq):
			if basis == "Y":
				qml.adjoint(qml.S(wires=q))
				qml.DepolarizingChannel(r["one_qubit"], wires=q)
			if basis in "XY":
				qml.Hadamard(wires=q)
				qml.DepolarizingChannel(r["one_qubit"], wires=q)
			qml.BitFlip(r["readout"], wires=q)
		return [qml.expval(qml.PauliZ(q)) for q in range(nq)]

	mine = sim(p).expectations(x[:3], w_enc, w_var)
	ref = torch.tensor(np.array([np.concatenate([np.array(readout(row, b), dtype=float) for b in "ZXY"])
									for row in x[:3].numpy()]))
	out["classifier_with_noise"] = float((mine - ref).abs().max())

	# 5. Shots: the mean of many measurements approaches the exact value.
	many = sim(p).expectations(x[:3], w_enc, w_var, shots=4_000_000, rng=np.random.default_rng(D.SEED))
	out["classifier_shots"] = float((many - mine).abs().max())

	assert out["kernel_without_noise"] < 1e-10 and out["kernel_with_noise"] < 1e-10, out
	assert out["classifier_without_noise"] < 1e-10 and out["classifier_with_noise"] < 1e-10, out
	assert out["classifier_shots"] < 5e-3, out
	return out
