import matplotlib
matplotlib.use("Agg")  # Musi być przed importem pyplot, aby wyłączyć silnik Tcl/Tk
import matplotlib.pyplot as plt

import csv
import math
import os
import secrets
from collections import Counter
from typing import Any

import numpy as np
import scipy.stats as stats
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorSampler
from qiskit.primitives.containers import PrimitiveResult
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2


# =========================== CSPRNG ==================================
def generate_csprng_numbers(n_qubits: int, n_shots: int) -> list[int]:
    max_val = 2**n_qubits
    return [secrets.randbelow(max_val) for _ in range(n_shots)]


# =========================== QRNG ====================================
def generate_dynamic_circuit(n_qubits: int) -> QuantumCircuit:
    qc = QuantumCircuit(n_qubits)
    for n in range(n_qubits):
        qc.h(n)
    return qc


def get_results(qc: QuantumCircuit, n_shots: int) -> PrimitiveResult:
    sampler = StatevectorSampler()
    return sampler.run([qc], shots=n_shots).result()


def generate_and_measure(n_qubits: int, n_shots: int) -> PrimitiveResult:
    dqc = generate_dynamic_circuit(n_qubits)
    dqc.measure_all()
    return get_results(dqc, n_shots)


def generate_and_measure_ibm(
    n_qubits: int, n_shots: int, backend_name: str | None = None
) -> PrimitiveResult:
    qc = generate_dynamic_circuit(n_qubits)
    qc.measure_all()
    return get_results_from_ibm(qc, n_shots, backend_name)


def bitstrings_to_numbers(results: PrimitiveResult) -> list[int]:
    bitstrings = results[0].data.meas.get_bitstrings()
    return [int(b, 2) for b in bitstrings]


# =========================== QRNG-IBM ================================
def get_ibm_backend(n_qubits: int, backend_name: str | None = None):
    token = os.getenv("IBM_QUANTUM_TOKEN")
    instance = os.getenv("IBM_QUANTUM_INSTANCE")
    if not token or not instance:
        raise RuntimeError(
            "Brak zmiennych środowiskowych IBM_QUANTUM_TOKEN lub IBM_QUANTUM_INSTANCE w bieżącej sesji terminala/IDE."
        )

    service = QiskitRuntimeService(
        channel="ibm_cloud",
        token=token,
        instance=instance,
    )
    if backend_name:
        return service.backend(backend_name)
    return service.least_busy(operational=True, simulator=False, min_num_qubits=n_qubits)


def get_results_from_ibm(
    qc: QuantumCircuit, n_shots: int, backend_name: str | None = None
) -> PrimitiveResult:
    backend = get_ibm_backend(qc.num_qubits, backend_name)
    print(f"[IBM QPU] Łączenie z fizycznym urządzeniem: {backend.name}")

    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    isa_circuit = pm.run(qc)

    sampler = SamplerV2(mode=backend)
    job = sampler.run([isa_circuit], shots=n_shots)
    print(f"[IBM QPU] Zadanie wysłane! Job ID: {job.job_id()}")
    print("[IBM QPU] Czekam na wykonanie w kolejce...")

    return job.result()


# =========================== Oryginalne testy serii i rozkładów =============================
def sample_test(n_bits: int, tests: list[int]) -> list[dict[str, int]]:
    results = []
    for test in tests:
        result = generate_and_measure(n_bits, test)
        results.append(result[0].data.meas.get_counts())
    return results


def statictical_distribution(n_bits: int, tests: list[int]) -> list[dict[str, int]]:
    return sample_test(n_bits, tests)


def run_test(tests: list[int]) -> list[list[dict[str, str | int]]]:
    all_test_results = []
    for test in tests:
        result = generate_and_measure(1, test)
        result_list = bitstrings_to_numbers(result)
        if not result_list:
            continue

        runs = []
        current_len = 1
        for i in range(1, len(result_list)):
            if result_list[i] == result_list[i - 1]:
                current_len += 1
            else:
                runs.append({"number": str(result_list[i - 1]), "length": current_len})
                current_len = 1

        runs.append({"number": str(result_list[-1]), "length": current_len})
        all_test_results.append(runs)

    return all_test_results


def run_test_csprng(n_shots: int) -> list[dict[str, str | int]]:
    result_list = generate_csprng_numbers(1, n_shots)
    if not result_list:
        return []

    runs = []
    current_len = 1
    for i in range(1, len(result_list)):
        if result_list[i] == result_list[i - 1]:
            current_len += 1
        else:
            runs.append({"number": str(result_list[i - 1]), "length": current_len})
            current_len = 1

    runs.append({"number": str(result_list[-1]), "length": current_len})
    return runs


def plot_statistical_distribution(n_bits: int, tests: list[int]) -> None:
    results_list = statictical_distribution(n_bits, tests)
    num_states = 2**n_bits
    states = [format(i, f"0{n_bits}b") for i in range(num_states)]

    for idx, shots in enumerate(tests):
        counts = results_list[idx]
        frequencies = [counts.get(s, 0) for s in states]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(states, frequencies, color="skyblue", edgecolor="black")
        ax.set_xlabel("Stan")
        ax.set_ylabel("Liczba zliczeń")
        ax.set_title(f"Rozkład statystyczny QRNG Symulator ({shots} prób, {n_bits} bitów)")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        fig.savefig(f"results/qrng_sim_distribution_{n_bits}_{shots}.png")
        plt.close(fig)


def plot_csprng_distribution(n_bits: int, tests: list[int]) -> None:
    num_states = 2**n_bits
    states = [format(i, f"0{n_bits}b") for i in range(num_states)]

    for shots in tests:
        numbers = generate_csprng_numbers(n_bits, shots)
        counts = Counter(numbers)
        frequencies = [counts.get(i, 0) for i in range(num_states)]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(states, frequencies, color="salmon", edgecolor="black")
        ax.set_xlabel("Wartość")
        ax.set_ylabel("Liczba zliczeń")
        ax.set_title(f"Rozkład statystyczny CSPRNG ({shots} prób, {n_bits} bitów)")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        fig.savefig(f"results/csprng_distribution_{n_bits}_{shots}.png")
        plt.close(fig)


def plot_runs_test_results(test_shots: int) -> None:
    runs_data = run_test([test_shots])[0]
    lengths = [r["length"] for r in runs_data]
    max_len = max(lengths) if lengths else 1

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(lengths, bins=range(1, max_len + 2), align="left", color="lightgreen", edgecolor="black")
    ax.set_xlabel("Długość serii")
    ax.set_ylabel("Częstotliwość występowania")
    ax.set_title(f"Histogram długości serii (Test serii QRNG, {test_shots} prób)")
    ax.set_xticks(range(1, max_len + 1))
    fig.tight_layout()
    fig.savefig(f"results/runs_test_histogram_qrng_{test_shots}.png")
    plt.close(fig)


def plot_csprng_runs_test_results(test_shots: int) -> None:
    runs_data = run_test_csprng(test_shots)
    lengths = [r["length"] for r in runs_data]
    max_len = max(lengths) if lengths else 1

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(lengths, bins=range(1, max_len + 2), align="left", color="orange", edgecolor="black")
    ax.set_xlabel("Długość serii")
    ax.set_ylabel("Częstotliwość występowania")
    ax.set_title(f"Histogram długości serii (Test serii CSPRNG, {test_shots} prób)")
    ax.set_xticks(range(1, max_len + 1))
    fig.tight_layout()
    fig.savefig(f"results/runs_test_histogram_csprng_{test_shots}.png")
    plt.close(fig)


def plot_ibm_runs_test_results(test_shots: int, backend_name: str | None = None) -> None:
    res = generate_and_measure_ibm(1, test_shots, backend_name)
    result_list = bitstrings_to_numbers(res)

    runs = []
    current_len = 1
    for i in range(1, len(result_list)):
        if result_list[i] == result_list[i - 1]:
            current_len += 1
        else:
            runs.append(current_len)
            current_len = 1
    runs.append(current_len)

    max_len = max(runs) if runs else 1
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(runs, bins=range(1, max_len + 2), align="left", color="mediumpurple", edgecolor="black")
    ax.set_xlabel("Długość serii")
    ax.set_ylabel("Częstotliwość występowania")
    ax.set_title(f"Histogram długości serii (IBM QRNG, {test_shots} prób)")
    ax.set_xticks(range(1, max_len + 1))
    fig.tight_layout()
    fig.savefig(f"results/runs_test_histogram_ibm_{test_shots}.png")
    plt.close(fig)


def save_ibm_distribution_from_counts(n_bits: int, n_shots: int, counts: dict[str, int]) -> None:
    num_states = 2**n_bits
    states = [format(i, f"0{n_bits}b") for i in range(num_states)]
    frequencies = [counts.get(s, 0) for s in states]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(states, frequencies, color="purple", edgecolor="black")
    ax.set_xlabel("Stan")
    ax.set_ylabel("Liczba zliczeń")
    ax.set_title(f"Rozkład statystyczny IBM QRNG ({n_shots} prób, {n_bits} bitów)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(f"results/ibm_qrng_distribution_{n_bits}_{n_shots}.png")
    plt.close(fig)


# =========================== Testy Chi-kwadrat + eksport CSV ===========================
def chi_square_test_for_csprng(
    n_qubits: int, n_shots: int, alpha: float = 0.05, verbose: bool = False
) -> tuple[bool, float, float]:
    numbers = generate_csprng_numbers(n_qubits, n_shots)
    counts = Counter(numbers)

    num_states = 2**n_qubits
    observed_counts = [counts.get(i, 0) for i in range(num_states)]
    expected_counts = [n_shots / num_states] * num_states

    chi2_stat, p_value = stats.chisquare(f_obs=observed_counts, f_exp=expected_counts)
    critical_value = stats.chi2.ppf(1 - alpha, num_states - 1)
    passed = bool(chi2_stat <= critical_value)

    if verbose:
        print(f"[CSPRNG | bits={n_qubits} | shots={n_shots}] chi2={chi2_stat:.4f}, p={p_value:.4f}, pass={passed}")

    return passed, float(chi2_stat), float(p_value)


def chi_square_test_for_quantum_rng(
    n_qubits: int,
    n_shots: int,
    alpha: float = 0.05,
    sim: bool = True,
    backend_name: str | None = None,
    verbose: bool = False,
) -> tuple[bool, float, float]:
    qc = generate_dynamic_circuit(n_qubits)
    qc.measure_all()

    res = get_results(qc, n_shots) if sim else get_results_from_ibm(qc, n_shots, backend_name)
    counts = res[0].data.meas.get_counts()

    num_states = 2**n_qubits
    observed_counts = [counts.get(format(i, f"0{n_qubits}b"), 0) for i in range(num_states)]
    expected_counts = [n_shots / num_states] * num_states

    chi2_stat, p_value = stats.chisquare(f_obs=observed_counts, f_exp=expected_counts)
    critical_value = stats.chi2.ppf(1 - alpha, num_states - 1)
    passed = bool(chi2_stat <= critical_value)

    if verbose:
        print(f"[QRNG | bits={n_qubits} | shots={n_shots}] chi2={chi2_stat:.4f}, p={p_value:.4f}, pass={passed}")

    return passed, float(chi2_stat), float(p_value)


def ibm_chi2_batch(
    n_qubits: int,
    n_shots: int,
    chi_runs: int,
    backend_name: str | None = None,
    alpha: float = 0.05,
) -> tuple[list[tuple[bool, float, float]], dict[str, int]]:
    backend = get_ibm_backend(n_qubits, backend_name)
    qc = generate_dynamic_circuit(n_qubits)
    qc.measure_all()
    isa_circuit = generate_preset_pass_manager(optimization_level=1, backend=backend).run(qc)

    job = SamplerV2(mode=backend).run([isa_circuit] * chi_runs, shots=n_shots)
    print(f"[IBM QPU Chi2 | {backend.name} | bits={n_qubits} | shots={n_shots}] Job ID: {job.job_id()}")
    res = job.result()

    num_states = 2**n_qubits
    expected = [n_shots / num_states] * num_states
    critical_value = stats.chi2.ppf(1 - alpha, num_states - 1)
    chi2_results: list[tuple[bool, float, float]] = []

    for i in range(chi_runs):
        counts = res[i].data.meas.get_counts()
        obs = [counts.get(format(s, f"0{n_qubits}b"), 0) for s in range(num_states)]
        chi2_stat, p_value = stats.chisquare(f_obs=obs, f_exp=expected)
        passed = bool(chi2_stat <= critical_value)
        chi2_results.append((passed, float(chi2_stat), float(p_value)))

    first_counts = res[0].data.meas.get_counts()
    return chi2_results, first_counts


def build_chi2_summary_row(
    generator: str,
    n_bits: int,
    n_shots: int,
    runs_data: list[tuple[bool, float, float]],
    alpha: float = 0.05,
) -> dict[str, Any]:
    df = (2**n_bits) - 1
    critical_value = float(stats.chi2.ppf(1 - alpha, df))
    chi2_vals = [r[1] for r in runs_data]
    passed_flags = [r[0] for r in runs_data]

    return {
        "generator": generator,
        "n_bits": n_bits,
        "n_shots": n_shots,
        "chi_runs": len(runs_data),
        "df": df,
        "chi2_critical": round(critical_value, 6),
        "mean_chi2": round(float(np.mean(chi2_vals)), 6),
        "var_chi2": round(float(np.var(chi2_vals, ddof=1)), 6) if len(chi2_vals) > 1 else 0.0,
        "theoretical_mean": df,
        "theoretical_var": 2 * df,
        "pass_rate": round(float(np.mean(passed_flags)), 6),
    }


def export_chi_square_to_csv(
    summary_rows: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    summary_path: str = "results/chi_square_summary.csv",
    raw_path: str = "results/chi_square_raw.csv",
) -> None:
    if summary_rows:
        with open(summary_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    if raw_rows:
        with open(raw_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
            writer.writeheader()
            writer.writerows(raw_rows)


# =========================== Rozbudowane testy zliczania 0 i 1 ===========================
def _monobit_stats(zeros: int, ones: int, alpha: float = 0.05) -> tuple[float, float, bool]:
    total = zeros + ones
    if total == 0:
        return 0.0, 1.0, True
    bias = abs(ones - zeros) / total
    s_obs = abs(ones - zeros) / math.sqrt(total)
    p_value = math.erfc(s_obs / math.sqrt(2.0))
    return bias, p_value, bool(p_value >= alpha)


def _plot_zeros_ones_with_error(
    mean_0: float,
    std_0: float,
    mean_1: float,
    std_1: float,
    n_shots: int,
    n_runs: int,
    title: str,
    filepath: str,
    colors: list[str],
) -> None:
    labels = ["0", "1"]
    means = [mean_0, mean_1]
    stds = [std_0, std_1]

    fig, ax = plt.subplots(figsize=(6, 5))
    bars = ax.bar(labels, means, yerr=stds, capsize=6, color=colors, edgecolor="black")
    ax.axhline(n_shots / 2.0, color="gray", linestyle="--", linewidth=1, label=f"Teoria ({n_shots / 2:.0f})")
    ax.bar_label(bars, fmt="%.1f", padding=4)
    ax.set_ylim(0, max(means) * 1.18 if max(means) > 0 else 1)
    ax.set_xlabel("Wartość bitu")
    ax.set_ylabel(f"Średnia liczba zliczeń (z {n_runs} serii)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(filepath)
    plt.close(fig)


def _plot_ibm_per_qubit_zeros_ones(
    per_qubit_zeros: list[int],
    per_qubit_ones: list[int],
    n_shots: int,
    filepath: str,
) -> None:
    n_qubits = len(per_qubit_zeros)
    x = np.arange(n_qubits)
    width = 0.36

    fig, ax = plt.subplots(figsize=(9, 5))
    b0 = ax.bar(x - width / 2, per_qubit_zeros, width, label="0", color="plum", edgecolor="black")
    b1 = ax.bar(x + width / 2, per_qubit_ones, width, label="1", color="rebeccapurple", edgecolor="black")
    ax.axhline(n_shots / 2.0, color="gray", linestyle="--", linewidth=1, label=f"Teoria ({n_shots / 2:.0f})")
    ax.bar_label(b0, padding=3, fontsize=8)
    ax.bar_label(b1, padding=3, fontsize=8)
    max_y = max(max(per_qubit_zeros, default=0), max(per_qubit_ones, default=0))
    ax.set_ylim(0, max_y * 1.18 if max_y > 0 else 1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"q[{i}]" for i in range(n_qubits)])
    ax.set_xlabel("Kubit fizyczny w obwodzie")
    ax.set_ylabel("Liczba zliczeń")
    ax.set_title(f"Asymetria zliczeń 0 i 1 per-kubit – IBM QPU ({n_shots} prób)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(filepath)
    plt.close(fig)


def run_zeros_and_ones_suite(
    test_variants: list[int],
    n_runs: int = 50,
    ibm_test_variants: list[int] | None = None,
    ibm_qubits: int = 5,
    backend_name: str | None = None,
    alpha: float = 0.05,
) -> None:
    summary_rows: list[dict[str, Any]] = []

    for n_shots in test_variants:
        qrng_0, qrng_1, qrng_pass, qrng_bias = [], [], [], []
        csprng_0, csprng_1, csprng_pass, csprng_bias = [], [], [], []

        for _ in range(n_runs):
            q_bits = bitstrings_to_numbers(generate_and_measure(1, n_shots))
            z_q = q_bits.count(0)
            o_q = q_bits.count(1)
            b_q, _, p_q = _monobit_stats(z_q, o_q, alpha)
            qrng_0.append(z_q)
            qrng_1.append(o_q)
            qrng_bias.append(b_q)
            qrng_pass.append(p_q)

            c_bits = generate_csprng_numbers(1, n_shots)
            z_c = c_bits.count(0)
            o_c = c_bits.count(1)
            b_c, _, p_c = _monobit_stats(z_c, o_c, alpha)
            csprng_0.append(z_c)
            csprng_1.append(o_c)
            csprng_bias.append(b_c)
            csprng_pass.append(p_c)

        for gen_name, z_list, o_list, b_list, pass_list in [
            ("QRNG_SIM", qrng_0, qrng_1, qrng_bias, qrng_pass),
            ("CSPRNG", csprng_0, csprng_1, csprng_bias, csprng_pass),
        ]:
            summary_rows.append({
                "generator": gen_name,
                "n_bits": 1,
                "n_shots": n_shots,
                "n_runs": n_runs,
                "mean_zeros": round(float(np.mean(z_list)), 4),
                "std_zeros": round(float(np.std(z_list, ddof=1)), 4) if n_runs > 1 else 0.0,
                "mean_ones": round(float(np.mean(o_list)), 4),
                "std_ones": round(float(np.std(o_list, ddof=1)), 4) if n_runs > 1 else 0.0,
                "theoretical_mean": n_shots / 2.0,
                "theoretical_std": round(math.sqrt(n_shots) / 2.0, 4),
                "mean_bias": round(float(np.mean(b_list)), 6),
                "monobit_pass_rate": round(float(np.mean(pass_list)), 6),
            })

        _plot_zeros_ones_with_error(
            mean_0=float(np.mean(qrng_0)),
            std_0=float(np.std(qrng_0, ddof=1)) if n_runs > 1 else 0.0,
            mean_1=float(np.mean(qrng_1)),
            std_1=float(np.std(qrng_1, ddof=1)) if n_runs > 1 else 0.0,
            n_shots=n_shots,
            n_runs=n_runs,
            title=f"Zliczenia 0 i 1 - QRNG Symulator ({n_shots} prób x {n_runs} serii)",
            filepath=f"results/zeros_ones_qrng_{n_shots}.png",
            colors=["skyblue", "deepskyblue"],
        )

        _plot_zeros_ones_with_error(
            mean_0=float(np.mean(csprng_0)),
            std_0=float(np.std(csprng_0, ddof=1)) if n_runs > 1 else 0.0,
            mean_1=float(np.mean(csprng_1)),
            std_1=float(np.std(csprng_1, ddof=1)) if n_runs > 1 else 0.0,
            n_shots=n_shots,
            n_runs=n_runs,
            title=f"Zliczenia 0 i 1 - CSPRNG ({n_shots} prób x {n_runs} serii)",
            filepath=f"results/zeros_ones_csprng_{n_shots}.png",
            colors=["salmon", "darksalmon"],
        )

    if ibm_test_variants:
        backend_1q = get_ibm_backend(1, backend_name)
        qc_1q = generate_dynamic_circuit(1)
        qc_1q.measure_all()
        isa_1q = generate_preset_pass_manager(optimization_level=1, backend=backend_1q).run(qc_1q)

        for n_shots in ibm_test_variants:
            job = SamplerV2(mode=backend_1q).run([isa_1q] * n_runs, shots=n_shots)
            print(f"[IBM QPU 0/1 | {backend_1q.name} | 1 kubit | shots={n_shots}] Job ID: {job.job_id()}")
            res = job.result()

            ibm_0, ibm_1, ibm_bias, ibm_pass = [], [], [], []
            for i in range(n_runs):
                counts = res[i].data.meas.get_counts()
                z_i = counts.get("0", 0)
                o_i = counts.get("1", 0)
                b_i, _, p_i = _monobit_stats(z_i, o_i, alpha)
                ibm_0.append(z_i)
                ibm_1.append(o_i)
                ibm_bias.append(b_i)
                ibm_pass.append(p_i)

            summary_rows.append({
                "generator": "IBM_QRNG",
                "n_bits": 1,
                "n_shots": n_shots,
                "n_runs": n_runs,
                "mean_zeros": round(float(np.mean(ibm_0)), 4),
                "std_zeros": round(float(np.std(ibm_0, ddof=1)), 4) if n_runs > 1 else 0.0,
                "mean_ones": round(float(np.mean(ibm_1)), 4),
                "std_ones": round(float(np.std(ibm_1, ddof=1)), 4) if n_runs > 1 else 0.0,
                "theoretical_mean": n_shots / 2.0,
                "theoretical_std": round(math.sqrt(n_shots) / 2.0, 4),
                "mean_bias": round(float(np.mean(ibm_bias)), 6),
                "monobit_pass_rate": round(float(np.mean(ibm_pass)), 6),
            })

            _plot_zeros_ones_with_error(
                mean_0=float(np.mean(ibm_0)),
                std_0=float(np.std(ibm_0, ddof=1)) if n_runs > 1 else 0.0,
                mean_1=float(np.mean(ibm_1)),
                std_1=float(np.std(ibm_1, ddof=1)) if n_runs > 1 else 0.0,
                n_shots=n_shots,
                n_runs=n_runs,
                title=f"Zliczenia 0 i 1 - IBM QPU ({n_shots} prób x {n_runs} serii)",
                filepath=f"results/zeros_ones_ibm_{n_shots}.png",
                colors=["plum", "rebeccapurple"],
            )

        if ibm_qubits > 1:
            backend_nq = get_ibm_backend(ibm_qubits, backend_name)
            qc_nq = generate_dynamic_circuit(ibm_qubits)
            qc_nq.measure_all()
            isa_nq = generate_preset_pass_manager(optimization_level=1, backend=backend_nq).run(qc_nq)

            for n_shots in ibm_test_variants:
                job_nq = SamplerV2(mode=backend_nq).run([isa_nq], shots=n_shots)
                print(
                    f"[IBM QPU per-kubit | {backend_nq.name} | bits={ibm_qubits} | shots={n_shots}] Job ID: {job_nq.job_id()}"
                )
                bitstrings = job_nq.result()[0].data.meas.get_bitstrings()

                per_qubit_zeros = []
                per_qubit_ones = []
                for q_idx in range(ibm_qubits):
                    pos = ibm_qubits - 1 - q_idx
                    z_q = sum(1 for b in bitstrings if b[pos] == "0")
                    o_q = n_shots - z_q
                    per_qubit_zeros.append(z_q)
                    per_qubit_ones.append(o_q)

                total_z = sum(per_qubit_zeros)
                total_o = sum(per_qubit_ones)
                total_bits = n_shots * ibm_qubits
                b_tot, _, p_tot = _monobit_stats(total_z, total_o, alpha)

                summary_rows.append({
                    "generator": "IBM_QRNG_MULTIBIT",
                    "n_bits": ibm_qubits,
                    "n_shots": n_shots,
                    "n_runs": 1,
                    "mean_zeros": float(total_z),
                    "std_zeros": 0.0,
                    "mean_ones": float(total_o),
                    "std_ones": 0.0,
                    "theoretical_mean": total_bits / 2.0,
                    "theoretical_std": round(math.sqrt(total_bits) / 2.0, 4),
                    "mean_bias": round(b_tot, 6),
                    "monobit_pass_rate": 1.0 if p_tot else 0.0,
                })

                _plot_ibm_per_qubit_zeros_ones(
                    per_qubit_zeros=per_qubit_zeros,
                    per_qubit_ones=per_qubit_ones,
                    n_shots=n_shots,
                    filepath=f"results/zeros_ones_per_qubit_ibm_{ibm_qubits}_{n_shots}.png",
                )

    if summary_rows:
        with open("results/zeros_ones_summary.csv", mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)


# =========================== Main =============================
def main() -> None:
    os.makedirs("results", exist_ok=True)

    test_variants = [1000, 10000, 100000, 1000000]
    test_bits = [3, 4, 5]
    chi_runs = 50

    ibm_variants = [1000, 10000]
    ibm_bits = [3, 4, 5]

    chosen_backend = None  # Możesz wpisać np. "ibm_fez", aby wszystkie testy IBM szły na jeden chip

    chi_summary_rows: list[dict[str, Any]] = []
    chi_raw_rows: list[dict[str, Any]] = []

    print("[1/5] Testy lokalne Chi-kwadrat i rozkłady statystyczne...")
    for n_bits in test_bits:
        for n_shots in test_variants:
            qrng_runs = []
            csprng_runs = []

            for run_idx in range(1, chi_runs + 1):
                q_res = chi_square_test_for_quantum_rng(n_qubits=n_bits, n_shots=n_shots, sim=True, verbose=False)
                qrng_runs.append(q_res)
                chi_raw_rows.append({
                    "generator": "QRNG_SIM",
                    "n_bits": n_bits,
                    "n_shots": n_shots,
                    "run_id": run_idx,
                    "chi2_stat": round(q_res[1], 6),
                    "p_value": round(q_res[2], 6),
                    "passed": int(q_res[0]),
                })

                c_res = chi_square_test_for_csprng(n_qubits=n_bits, n_shots=n_shots, verbose=False)
                csprng_runs.append(c_res)
                chi_raw_rows.append({
                    "generator": "CSPRNG",
                    "n_bits": n_bits,
                    "n_shots": n_shots,
                    "run_id": run_idx,
                    "chi2_stat": round(c_res[1], 6),
                    "p_value": round(c_res[2], 6),
                    "passed": int(c_res[0]),
                })

            chi_summary_rows.append(build_chi2_summary_row("QRNG_SIM", n_bits, n_shots, qrng_runs))
            chi_summary_rows.append(build_chi2_summary_row("CSPRNG", n_bits, n_shots, csprng_runs))

        plot_statistical_distribution(n_bits, test_variants)
        plot_csprng_distribution(n_bits, test_variants)

    # Zapis przyrostowy wyników lokalnych przed połączeniem z chmurą IBM
    export_chi_square_to_csv(chi_summary_rows, chi_raw_rows)

    print("[2/5] Lokalne testy serii...")
    for n_shots in test_variants:
        plot_runs_test_results(n_shots)
        plot_csprng_runs_test_results(n_shots)

    print("[3/5] Testy IBM QPU (serie, Chi-kwadrat, rozkłady statystyczne)...")
    ibm_succeeded = False
    try:
        for n_shots in ibm_variants:
            plot_ibm_runs_test_results(n_shots, backend_name=chosen_backend)

        for n_bits in ibm_bits:
            for n_shots in ibm_variants:
                ibm_runs, first_counts = ibm_chi2_batch(
                    n_qubits=n_bits,
                    n_shots=n_shots,
                    chi_runs=chi_runs,
                    backend_name=chosen_backend,
                )
                for run_idx, (passed, chi2_stat, p_val) in enumerate(ibm_runs, start=1):
                    chi_raw_rows.append({
                        "generator": "IBM_QRNG",
                        "n_bits": n_bits,
                        "n_shots": n_shots,
                        "run_id": run_idx,
                        "chi2_stat": round(chi2_stat, 6),
                        "p_value": round(p_val, 6),
                        "passed": int(passed),
                    })

                chi_summary_rows.append(build_chi2_summary_row("IBM_QRNG", n_bits, n_shots, ibm_runs))
                save_ibm_distribution_from_counts(n_bits, n_shots, first_counts)

        ibm_succeeded = True
    except Exception as exc:
        print(f"[OSTRZEŻENIE] Przerwano część IBM QPU z powodu błędu: {exc}")

    print("[4/5] Zapisywanie pełnych wyników Chi-kwadrat do CSV...")
    export_chi_square_to_csv(chi_summary_rows, chi_raw_rows)

    print("[5/5] Rozbudowane testy zliczania 0 i 1...")
    run_zeros_and_ones_suite(
        test_variants=test_variants,
        n_runs=chi_runs,
        ibm_test_variants=ibm_variants if ibm_succeeded else None,
        ibm_qubits=5,
        backend_name=chosen_backend,
    )
    print("Zakończono pomyślnie. Wszystkie pliki zapisano w katalogu results/.")


if __name__ == "__main__":
    main()