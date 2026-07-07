# Chapter 4 — Mathematical & Computational Foundations for Quantum Machine Learning

*(Target: ~16 pages)*

This chapter builds the minimal toolkit needed for the rest of the thesis: the
**linear algebra** underlying quantum states, the **PyTorch** automatic-
differentiation framework used for all trainable models, and **PennyLane**, the
library that makes quantum circuits differentiable and trainable inside PyTorch.

---

## 4.1 Linear-algebra preliminaries

### 4.1.1 Complex vectors and Dirac notation
- Column vectors as quantum states; the ket $|\psi\rangle \in \mathbb{C}^n$ and
  bra $\langle\psi|$ (conjugate transpose).
- A single qubit lives in $\mathbb{C}^2$:
  $|\psi\rangle = \alpha|0\rangle + \beta|1\rangle$, with
  $\alpha,\beta \in \mathbb{C}$.

### 4.1.2 Inner products, norms, normalisation
- Inner product $\langle\phi|\psi\rangle$; norm $\||\psi\rangle\| =
  \sqrt{\langle\psi|\psi\rangle}$.
- Normalisation constraint $|\alpha|^2 + |\beta|^2 = 1$ and its probabilistic
  (Born-rule) meaning.

### 4.1.3 Matrices as operators
- Linear maps as matrices acting on state vectors.
- **Hermitian** matrices ($A = A^\dagger$) represent observables; real
  eigenvalues are measurement outcomes.
- **Unitary** matrices ($U^\dagger U = I$) represent quantum gates; they preserve
  norm (reversible, probability-conserving evolution).

### 4.1.4 Eigenvalues, eigenvectors, spectral view
- Eigen-decomposition of Hermitian observables.
- Expectation value $\langle\psi|A|\psi\rangle$ as the mean measurement outcome —
  the scalar the VQC ultimately reads out.

### 4.1.5 Tensor products and multi-qubit systems
- The Kronecker/tensor product $\otimes$ combines subsystems:
  $n$ qubits live in $\mathbb{C}^{2^n}$ (exponential state space).
- Product states vs **entangled** states (non-factorisable).
- Why the exponential dimension is both the promise and the simulation
  bottleneck of quantum computing.

### 4.1.6 The Pauli matrices
- $X, Y, Z$ (and $I$) as the fundamental single-qubit observables/gates.
- Rotation gates $R_X(\theta), R_Y(\theta), R_Z(\theta) = e^{-i\theta P/2}$ used
  throughout the VQC.

---

## 4.2 Quantum computing fundamentals
- Qubits, the Bloch sphere, single- and multi-qubit gates.
- Superposition, entanglement, and measurement / expectation values.
- Circuits: gates applied left-to-right; measurement collapses the state.
- **NISQ era:** decoherence, gate error, limited qubits; simulators vs hardware.

---

## 4.3 Variational quantum circuits (VQCs)
- Parameterised gates $U(\boldsymbol\theta)$; a circuit as a trainable function.
- Hybrid quantum–classical loop: circuit output → loss → gradient → update.
- Gradients via the **parameter-shift rule** and via backpropagation through a
  differentiable simulator.
- The classical post-processing "head" that maps expectation values to a label.

## 4.4 Data encoding / feature maps
- Angle, dense-angle, amplitude, IQP, and **data-reuploading** encodings.
- Encoding as the map from classical features $x$ to a quantum state
  $|\phi(x)\rangle$ — the ablation subject of Chapter 10.

## 4.5 Quantum kernels
- The quantum feature-space / kernel view; fidelity kernels feeding a classical
  SVM.

## 4.6 Expressivity, barren plateaus, and trainability
- Circuit expressivity vs optimisation difficulty; vanishing gradients at
  depth/width.

## 4.7 Arguments for and against quantum advantage in ML
- Theoretical separations and their assumptions; dequantisation and classical
  simulability caveats.

---

## 4.8 PyTorch basics
- **Tensors:** n-dimensional arrays with GPU/CPU backends; the classical analogue
  of state vectors in code.
- **Autograd:** dynamic computation graphs; `requires_grad`, `.backward()`, and
  reverse-mode automatic differentiation.
- **`nn.Module`:** encapsulating trainable parameters (`nn.Parameter`), layers
  (`nn.Linear`), and non-linearities (GELU, sigmoid).
- **Optimisers and schedulers:** Adam, learning-rate cosine annealing,
  gradient clipping.
- **Training loop anatomy:** forward pass → loss (`BCELoss`) → `backward()` →
  `optimizer.step()`.
- Why PyTorch is the common substrate: it lets the VQC and the MLP be trained by
  *identical* machinery, enabling fair parameter-matched comparison.

## 4.9 PennyLane basics
- **QNodes:** a quantum circuit wrapped as a differentiable Python function
  (`@qml.qnode(dev, interface="torch", diff_method="backprop")`).
- **Devices:** `default.qubit` (state-vector simulator) and noisy variants.
- **Templates and gates:** `qml.RY`, `qml.RZ`, `qml.CNOT`,
  `qml.AmplitudeEmbedding`, measurement via `qml.expval(qml.PauliZ(...))`.
- **PyTorch interface:** circuit parameters become `nn.Parameter`s, so gradients
  flow seamlessly from the classical head, through the measurement, into the
  circuit weights.
- **Hybrid model pattern:** encode features → variational layers → entangle →
  multi-basis measurement → classical post-net (the exact recipe used in
  Chapters 7, 9, and 10).
