import numpy as np
import pytest
from qiskit.primitives import BackendSamplerV2
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.transpiler import CouplingMap
from qiskit_machine_learning.kernels import (
    FidelityQuantumKernel,
    FidelityStatevectorKernel,
)

from pyriemann_qiskit.classification import QuanticSVM
from pyriemann_qiskit.utils.hyper_params_factory import gen_zz_feature_map
from pyriemann_qiskit.utils.quantum_provider import (
    SymbFidelityStatevectorKernel,
    get_quantum_kernel,
    get_simulator,
)


@pytest.mark.parametrize("n_samples", [3, 5])
def test_symbolic_kernel_parallel_evaluates_every_row(n_samples):
    """Parallel evaluation must include rows when n_jobs exceeds or does not
    divide the number of input samples.
    """
    kernel = SymbFidelityStatevectorKernel.__new__(SymbFidelityStatevectorKernel)
    kernel.n_jobs = 4
    kernel.function = lambda x, y: np.array([x + y])

    x_vec = np.arange(n_samples, dtype=np.float64)
    y_vec = np.array([10.0, 20.0])

    result = kernel.evaluate(x_vec, y_vec)
    expected = (x_vec[:, np.newaxis] + y_vec[np.newaxis, :]) ** 2

    np.testing.assert_allclose(result, expected)


def test_symbolic_kernel_parallel_handles_empty_input():
    """An empty input should return an empty kernel matrix."""
    kernel = SymbFidelityStatevectorKernel.__new__(SymbFidelityStatevectorKernel)
    kernel.n_jobs = 4
    kernel.function = lambda x, y: np.array([x + y])

    result = kernel.evaluate(np.array([], dtype=np.float64))

    assert result.shape == (0, 0)


def _get_device_like_backend():
    # Basis gates and connectivity of a device, without noise
    return GenericBackendV2(
        num_qubits=4, coupling_map=CouplingMap.from_line(4), noise_info=False, seed=42
    )


@pytest.mark.parametrize(
    "get_backend, use_fidelity_state_vector_kernel",
    [(get_simulator, False), (_get_device_like_backend, True)],
)
def test_fidelity_quantum_kernel(
    rndstate, get_backend, use_fidelity_state_vector_kernel
):
    """FidelityQuantumKernel runs on simulators and devices, and its values are
    those of the exact kernel, up to the sampling noise.
    """
    X = rndstate.rand(4, 3)
    gen_feature_map = gen_zz_feature_map()
    feature_map = gen_feature_map(X.shape[1])
    sampler = BackendSamplerV2(
        backend=get_backend(), options={"default_shots": 4096, "seed_simulator": 42}
    )

    kernel = get_quantum_kernel(
        feature_map,
        gen_feature_map,
        sampler,
        use_fidelity_state_vector_kernel,
        use_qiskit_symb=False,
    )
    assert isinstance(kernel, FidelityQuantumKernel)

    expected = FidelityStatevectorKernel(feature_map=feature_map).evaluate(X)
    np.testing.assert_allclose(kernel.evaluate(X), expected, atol=0.05)


def test_quantic_svm_with_fidelity_quantum_kernel(get_dataset):
    """QuanticSVM can be used without the statevector kernel."""
    X, y = get_dataset(n_samples=6, n_features=2, n_classes=2, type="bin")
    clf = QuanticSVM(
        quantum=True, verbose=False, seed=42, use_fidelity_state_vector_kernel=False
    )
    np.testing.assert_array_equal(clf.fit(X, y).predict(X), y)
