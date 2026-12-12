"""Reproduce the natural-log QThresh10 benchmarks and reference design."""

import argparse
import csv
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.fft import dct
from scipy.special import erf, erfcinv, ndtri

C = 1.6
RHO = 0.2
P_MIN = 1 / 32
DELTA = 1e-3
NOISE_SEED = 20261127
DJ_SHOT_SEED = 20261227
TOY_SHOT_SEED = 3
TOY_TRUTH = np.array([4, 4, 4, 4, -4, -4, 0, 0], dtype=float)
TOY_NOISY = np.array([4.35, 4.82, 4.33, 2.70, -3.09, -3.55, -0.54, 0.58])
WAVELETS = {"Doppler": "Symmlet 4", "Blocks": "Haar",
            "Bumps": "Daub3", "HeaviSine": "Symmlet 4"}


def readout_backend(requested):
    """Resolve the circuit or ideal-probability sampling backend."""
    if requested == "multinomial":
        return requested
    try:
        import qiskit
        import qiskit_aer
    except ImportError:
        if requested == "aer":
            raise
        return "multinomial"
    print(f"Qiskit {qiskit.__version__}, Aer {qiskit_aer.__version__}", flush=True)
    return "aer"


FILTERS = {
    "Haar": np.array([1, 1]) / np.sqrt(2),
    "Daub3": np.array([0.3326705529500826, 0.8068915093110925, 0.4598775021184915,
                       -0.1350110200102546, -0.0854412738820267, 0.0352262918857095]),
    "Symmlet 4": np.array([0.032223100604042702, -0.012603967262037833,
                          -0.099219543576847216, 0.29785779560527736,
                          0.80373875180591614, 0.49761866763201545,
                          -0.02963552764599851, -0.075765714789273325]),
}


@lru_cache
def periodic_dwt(size, levels, wavelet):
    h = FILTERS[wavelet]
    g = (-1)**np.arange(len(h)) * h[::-1]
    scaling = np.eye(size)
    details = []
    for _ in range(levels):
        indices = (2 * np.arange(len(scaling) // 2)[:, None]
                   + np.arange(len(h))) % len(scaling)
        samples = scaling[indices]
        details.append(np.einsum("k,ikn->in", g, samples))
        scaling = np.einsum("k,ikn->in", h, samples)
    w = np.vstack([scaling, *reversed(details)])
    np.testing.assert_allclose(w @ w.T, np.eye(size), atol=1e-10)
    return w


def dj_signal(name, size, rsnr, sigma):
    t = (np.arange(size) + 0.5) / size
    loc = np.array([.1, .13, .15, .23, .25, .40, .44, .65, .76, .78, .81])
    if name == "Doppler":
        f = np.sqrt(t * (1 - t)) * np.sin(2 * np.pi * 1.05 / (t + .05))
    elif name == "Blocks":
        height = np.array([4, -5, 3, -4, 5, -4.2, 2.1, 4.3, -3.1, 2.1, -4.2])
        f = np.sum(height * (1 + np.sign(t[:, None] - loc)) / 2, axis=1)
    elif name == "Bumps":
        height = np.array([4, 5, 3, 4, 5, 4.2, 2.1, 4.3, 3.1, 5.1, 4.2])
        width = np.array([.005, .005, .006, .01, .01, .03, .01, .01, .005, .008, .005])
        f = np.sum(height * (1 + np.abs((t[:, None] - loc) / width))**-4, axis=1)
    elif name == "HeaviSine":
        f = 4 * np.sin(4 * np.pi * t) - np.sign(t - .3) - np.sign(.72 - t)
    return f * (rsnr * sigma / np.sqrt(np.mean(f**2)))

def sign_polynomial(gamma, delta, extra_modes=0):
    k = erfcinv(delta / 3) / gamma
    samples = 8 * (1 << math.ceil(math.log2(16 * k + 64)))
    theta = np.pi * (np.arange(samples) + 0.5) / samples
    coefficients = dct(erf(k * np.cos(theta)), type=2) / samples
    coefficients[::2] = 0
    tail = np.cumsum(np.abs(coefficients[::-1]))[::-1]
    degree = int(np.flatnonzero(tail < delta / 3)[0]) - 1
    if degree % 2 == 0:
        degree += 1
    return coefficients[:degree + 1 + 2 * extra_modes] / (1 + delta / 3)


def detail_bands(size, coarse):
    indices = np.arange(size)
    boundaries = 2 ** np.arange(coarse.bit_length() - 1, size.bit_length() - 1)
    return {
        int(start).bit_length() - 1: indices[start:2 * start]
        for start in boundaries
    }

def compact_circuit(y, w, weights):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import StatePreparation, UCRYGate, UnitaryGate

    size = len(y)
    n = size.bit_length() - 1
    signal = list(range(n))
    flag, ref = n, n + 1
    circuit = QuantumCircuit(n + 2)
    # The last qubit is the reference label: zero = signal, one = reference.
    reference = np.full(size, 1 / np.sqrt(size))
    branch_state = np.r_[y / np.linalg.norm(y), reference] / np.sqrt(2)
    circuit.append(StatePreparation(branch_state), signal + [ref])
    circuit.append(UnitaryGate(w, label="Periodic DWT"), signal)
    angles = np.r_[2 * np.arccos(weights), np.zeros(size)]
    circuit.append(UCRYGate(angles.tolist()), [flag, *signal, ref])
    circuit.append(UnitaryGate(w.T, label="Inverse DWT"), signal)
    circuit.h(ref)
    return circuit


def sign_contrast(probabilities, size, norm):
    # Reference and success flag are the two most significant physical bits.
    p_plus = probabilities[:size]
    p_minus = probabilities[2 * size:3 * size]
    return norm * np.sqrt(size) * (p_plus - p_minus)


def run_aer(circuit, size, norm, shots, seed):
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    simulator = AerSimulator(method="statevector", max_parallel_threads=2, seed_simulator=seed)
    snapshot = circuit.copy()
    snapshot.save_probabilities()
    prepared = transpile(snapshot, simulator, optimization_level=0)
    probabilities = np.asarray(simulator.run(prepared).result().data(0)["probabilities"])
    exact = sign_contrast(probabilities, size, norm)

    p_joint = probabilities[:size].sum() + probabilities[2 * size:3 * size].sum()
    success = 2 * p_joint - 1
    if shots is None:
        return exact, None, success

    measured = circuit.copy()
    measured.measure_all()
    executable = transpile(measured, simulator, optimization_level=0)
    counts = simulator.run(executable, shots=shots).result().get_counts()
    frequencies = np.zeros(4 * size)
    for bits, count in counts.items():
        frequencies[int(bits.replace(" ", ""), 2)] += count / shots
    np.testing.assert_allclose(frequencies.sum(), 1)
    estimate = sign_contrast(frequencies, size, norm)
    return exact, estimate, success


def build_mask(y, w, coarse, c, levelwise, sigma, rho=RHO, p_min=P_MIN,
               delta=DELTA, extra_modes=0, energy_scale=True):
    """Build hard and polynomial weights for the same coefficient cutoffs."""
    n = len(y)
    d = w @ y
    norm = np.linalg.norm(y)
    bands = detail_bands(n, coarse)
    m = len(bands[max(bands)])
    factor = np.concatenate([
        np.full(len(ix), c * np.log(len(ix) if levelwise else n))
        for ix in bands.values()
    ])
    cutoffs = sigma * np.sqrt(factor)
    alpha = (cutoffs / norm)**2
    active = (factor > 0) & (alpha > 0)
    scale_bound = np.max(factor) / m if energy_scale else np.max(alpha)
    block_scale = max(1., float(scale_bound))
    beta = ((d[coarse:] / norm)**2 - alpha) / block_scale
    weights = np.ones(n)
    gamma, polynomial = None, np.array([0.])
    if np.any(active):
        width = np.minimum(alpha[active], factor[active] * p_min / m)
        gamma = rho * float(np.min(width)) / (2 * block_scale)
        polynomial = sign_polynomial(gamma, delta, extra_modes)
        response = np.polynomial.chebyshev.chebval(beta[active], polynomial)
        weights[coarse + np.flatnonzero(active)] = np.clip((1 + response) / 2, 0, 1)
    keep = np.r_[np.ones(coarse, dtype=bool), abs(d[coarse:]) > cutoffs]
    return dict(hard=w.T @ (d * keep), weights=weights, norm=norm, beta=beta,
                gamma=gamma, polynomial=polynomial, keep=keep, degree=len(polynomial)-1,
                cutoffs={j: cutoffs[ix[0] - coarse] for j, ix in bands.items()})


def signed_experiment(y, w, weights, norm, shots, seed, readout):
    n = len(y)
    smooth = w.T @ (weights * (w @ y))
    u = smooth / norm
    success = np.dot(u, u)
    if readout == "aer":
        exact, estimate, circuit_success = run_aer(
            compact_circuit(y, w, weights), n, norm, shots, seed)
        np.testing.assert_allclose(exact, smooth, atol=1e-8)
        np.testing.assert_allclose(circuit_success, success, atol=1e-8)
    else:
        exact, estimate = smooth, None
        if shots is not None:
            reference = 1 / np.sqrt(n)
            p_plus = (u + reference)**2 / 4
            p_minus = (u - reference)**2 / 4
            p_failure = max(0., 1 - p_plus.sum() - p_minus.sum())
            counts = np.random.default_rng(seed).multinomial(
                shots, np.r_[p_plus, p_minus, p_failure])
            estimate = norm * np.sqrt(n) * (counts[:n] - counts[n:2*n]) / shots
    sd = None
    if shots is not None:
        sd = np.sqrt(((n * u**2 + 1) / 2 - u**2) * norm**2 / shots)
    return exact, estimate, sd, success


def rmse(x, y):
    return float(np.sqrt(np.mean((x - y)**2)))


def run_signal(truth, noisy, w, coarse, sigma_true, c, shots, shot_seed,
               readout, extra_modes=0, rho=RHO, p_min=P_MIN, delta=DELTA):
    """Compare both rules on one draw and share its finest-band scale estimates."""
    d = w @ noisy
    finest = d[len(d)//2:]
    sigmas = {"MLE": np.sqrt(np.mean(finest**2)),
              "MAD": np.median(abs(finest)) / ndtri(.75)}
    if sigma_true is not None:
        sigmas["True"] = sigma_true
    results = {}
    for levelwise, rule in ((False, "Global"), (True, "Levelwise")):
        for scale, sigma in sigmas.items():
            mask = build_mask(noisy, w, coarse, c, levelwise, sigma, rho, p_min,
                              delta, extra_modes, energy_scale=scale == "MLE")
            n_shots = shots if scale == "MLE" else None
            exact, estimate, sd, success = signed_experiment(
                noisy, w, mask["weights"], mask["norm"], n_shots, shot_seed, readout)
            results[rule, scale] = dict(
                **mask, sigma=sigma, smooth=exact, shots=estimate, sd=sd, success=success,
                hard_rmse=rmse(mask["hard"], truth), smooth_rmse=rmse(exact, truth),
                shot_rmse=None if estimate is None else rmse(estimate, truth))
    return results


def run_toy(c=C, shots=100_000, seed=TOY_SHOT_SEED, readout="aer"):
    w = periodic_dwt(8, 3, "Haar")
    return run_signal(TOY_TRUTH, TOY_NOISY, w, 1, None, c, shots, seed, readout)


def run_dj(size, levels=None, c=C, rsnr=5., sigma=1., shots=None,
           noise_seed=NOISE_SEED, shot_seed=DJ_SHOT_SEED, readout="aer"):
    if not isinstance(size, int) or size < 8 or size & (size - 1):
        raise ValueError("Use a power of two of at least 8.")
    j_max = size.bit_length() - 1
    levels = max(1, j_max - 3) if levels is None else levels
    if not isinstance(levels, int) or not 1 <= levels <= j_max:
        raise ValueError("Choose an integer number of detail levels between 1 and log2(N).")
    if min(c, rsnr, sigma) <= 0 or (shots is not None and shots < 1):
        raise ValueError("Use positive c, RSNR, sigma and shot count.")
    coarse = size // 2**levels
    results = {}
    for i, (name, wavelet) in enumerate(WAVELETS.items()):
        truth = dj_signal(name, size, rsnr, sigma)
        noisy = truth + np.random.default_rng(noise_seed + i).normal(0, sigma, size)
        w = periodic_dwt(size, levels, wavelet)
        print(f"N={size}, {name}", flush=True)
        rows = run_signal(truth, noisy, w, coarse, sigma, c, shots, shot_seed + i,
                          readout, extra_modes=1)
        results[name] = truth, noisy, rows
    return results


def reference_resources():
    """Reference design with p_F at the design floor and 200 paired Doppler draws."""
    rng = np.random.default_rng(NOISE_SEED)
    for n in (8, 16, 32, 64, 128, 256, 512, 1024):
        kappa = 2 * np.log(n) / (n // 2)
        gamma = RHO * kappa * P_MIN / (2 * max(1., kappa))
        kappa_experiment = C * np.log(n) / (n // 2)
        gamma_experiment = RHO * kappa_experiment * P_MIN / (2 * max(1., kappa_experiment))
        degree = len(sign_polynomial(gamma, DELTA)) - 1
        degree_experiment = len(sign_polynomial(gamma_experiment, DELTA)) - 1
        noisy = dj_signal("Doppler", n, np.sqrt(7.), 1.) + rng.normal(size=(200, n))
        fine = (noisy[:, ::2] - noisy[:, 1::2]) / np.sqrt(2)
        p_f = np.mean(np.sum(fine**2, axis=1) / np.sum(noisy**2, axis=1))
        yield dict(n=n, qubits=2 * (n.bit_length()-1) + 5, kappa=kappa, gamma=gamma,
                   degree=degree, degree_experiment=degree_experiment,
                   loader_calls=4 * degree + 1, mean_cutoff=kappa * p_f)


def write_benchmarks(path, experiments):
    rows = []
    for size, signals in experiments.items():
        for name, (truth, noisy, results) in signals.items():
            for (rule, scale), r in results.items():
                rows.append(dict(n=size, signal=name, rule=rule, scale=scale,
                                 sigma=r["sigma"], noisy_rmse=rmse(noisy, truth),
                                 cutoffs=" ".join(f"{j}:{v:.16g}" for j, v in r["cutoffs"].items()),
                                 degree=r["degree"], gamma=r["gamma"], success=r["success"],
                                 kept_details=int(sum(r["keep"]) - 2**min(r["cutoffs"])),
                                 hard_rmse=r["hard_rmse"], smooth_rmse=r["smooth_rmse"],
                                 shot_rmse=r["shot_rmse"]))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readout", choices=["aer", "multinomial"], default="aer")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    readout = readout_backend(args.readout)
    args.output.mkdir(parents=True, exist_ok=True)
    experiments = {
        8: {"Haar toy": (TOY_TRUTH, TOY_NOISY, run_toy(readout=readout))},
        1024: run_dj(1024, shots=1_000_000, readout=readout),
        512: run_dj(512, readout=readout),
    }
    write_benchmarks(args.output / "benchmarks.csv", experiments)
    resources = list(reference_resources())
    with (args.output / "resources.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(resources[0]))
        writer.writeheader()
        writer.writerows(resources)


if __name__ == "__main__":
    main()
