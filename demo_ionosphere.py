#!/usr/bin/env python3
"""Train a hidden-layer MLP on all 33 usable Ionosphere variables.

Modes:
- digital: full digital training and unseen-test evaluation.
- update-compare: one identical mini-batch update through NumPy and ngspice.
- full-compare: full digital and ngspice training from identical parameters.
"""

import argparse
import json
from datetime import datetime, timezone
import csv
import io
import time
from analog_optimizer import get_analog_timing, reset_analog_timing
from network import Network
from analog_optimizer import get_analog_timing, reset_analog_timing
from pathlib import Path
import shutil
from zipfile import ZipFile

import numpy as np

from network import Network

HERE = Path(__file__).resolve().parent
DATA_ZIP = HERE / "ionosphere.zip"
ARCHITECTURE = [33, 5, 2]


def load_dataset(seed=42, test_fraction=0.30):
    if not DATA_ZIP.exists():
        raise FileNotFoundError(
            "ionosphere.zip must be in the same folder as this script"
        )

    with ZipFile(DATA_ZIP) as archive:
        raw = archive.read("ionosphere.data").decode("utf-8")

    rows = list(csv.reader(io.StringIO(raw)))
    x_all = np.asarray(
        [[float(value) for value in row[:-1]] for row in rows],
        dtype=float,
    )
    labels = np.asarray(
        [1 if row[-1].strip() == "g" else 0 for row in rows],
        dtype=int,
    )

    # Remove columns that are constant across every row. Ionosphere has one.
    keep_columns = np.ptp(x_all, axis=0) > 0
    x_all = x_all[:, keep_columns]
    if x_all.shape[1] != ARCHITECTURE[0]:
        raise RuntimeError(
            f"Expected {ARCHITECTURE[0]} usable inputs, got {x_all.shape[1]}"
        )

    # Deterministic stratified split so both labels appear in train and test.
    rng = np.random.default_rng(seed)
    train_indices = []
    test_indices = []
    for label in (0, 1):
        indices = np.where(labels == label)[0]
        rng.shuffle(indices)
        test_count = max(1, int(round(len(indices) * test_fraction)))
        test_indices.extend(indices[:test_count])
        train_indices.extend(indices[test_count:])

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    train_indices = np.asarray(train_indices)
    test_indices = np.asarray(test_indices)

    # Standardize using only training data, preventing test-data leakage.
    mean = x_all[train_indices].mean(axis=0)
    std = x_all[train_indices].std(axis=0)
    std[std == 0] = 1.0
    x_all = (x_all - mean) / std

    def pack(indices):
        packed = []
        for index in indices:
            x = x_all[index].reshape(ARCHITECTURE[0], 1)
            y = np.zeros((2, 1))
            y[labels[index], 0] = 1.0
            packed.append((x, y))
        return packed

    return pack(train_indices), pack(test_indices), keep_columns


def parameter_arrays(network):
    return network.weights + network.biases


def parameter_comparison(first, second):
    differences = [
        np.abs(a - b)
        for a, b in zip(parameter_arrays(first), parameter_arrays(second))
    ]
    flattened = np.concatenate([difference.ravel() for difference in differences])
    return {
        "max": float(np.max(flattened)),
        "mean": float(np.mean(flattened)),
        "rmse": float(np.sqrt(np.mean(flattened ** 2))),
    }


def output_comparison(first, second, data):
    first_outputs = first.outputs(data)
    second_outputs = second.outputs(data)
    difference = np.abs(first_outputs - second_outputs)
    first_classes = np.argmax(first_outputs, axis=1)
    second_classes = np.argmax(second_outputs, axis=1)
    return {
        "max": float(np.max(difference)),
        "mean": float(np.mean(difference)),
        "agreement": float(np.mean(first_classes == second_classes)),
    }


def require_ngspice():
    missing = []
    if shutil.which("ngspice") is None:
        missing.append("ngspice executable")
    if not (HERE / "penalty_method.j2").exists():
        missing.append("penalty_method.j2")
    if missing:
        raise RuntimeError("Missing: " + ", ".join(missing))


def new_network(optimizer, seed):
    return Network(ARCHITECTURE, optimizer=optimizer, seed=seed)


def print_header(train, test, keep_columns):
    removed = np.where(~keep_columns)[0].tolist()
    parameter_count = sum(
        weight.size for weight in new_network("digital", 1).weights
    ) + sum(
        bias.size for bias in new_network("digital", 1).biases
    )

    print("IONOSPHERE HIDDEN-LAYER DEMONSTRATION")
    print(f"raw variables:       {len(keep_columns)}")
    print(f"constant removed:    {removed}")
    print(f"usable variables:    {ARCHITECTURE[0]}")
    print(f"architecture:        {ARCHITECTURE}")
    print(f"hidden neurons:      {ARCHITECTURE[1]}")
    print(f"train rows:          {len(train)}")
    print(f"unseen test rows:    {len(test)}")
    print(f"weights and biases:  {parameter_count}")


def train_digital(train, test, epochs, eta, seed):
    network = new_network("digital", seed)
    network.SGD(
        train,
        epochs=epochs,
        mini_batch_size=len(train),
        eta=eta,
        shuffle=False,
        verbose_every=max(1, epochs // 4),
        test_data=test,
    )
    return network


def run_digital(train, test, epochs, eta, seed):
    print("\nTraining DIGITAL hidden-layer network...")
    network = train_digital(train, test, epochs, eta, seed)
    train_accuracy = network.accuracy(train)
    test_accuracy = network.accuracy(test)

    print("\nDIGITAL RESULT")
    print(f"train accuracy:       {train_accuracy:.3%}")
    print(f"unseen test accuracy: {test_accuracy:.3%}")
    print(f"33 inputs accepted:   {'PASS' if network.sizes[0] == 33 else 'FAIL'}")
    print(f"hidden layer present: {'PASS' if len(network.sizes) > 2 else 'FAIL'}")
    print(f"classification test:  {'PASS' if test_accuracy >= 0.80 else 'FAIL'}")
    return 0 if test_accuracy >= 0.80 else 1


def run_update_compare(train, test, eta, seed):
    require_ngspice()
    digital = new_network("digital", seed)
    analog = new_network("analog", seed)
    analog.copy_parameters_from(digital)

    # One full-batch step gives both optimizers exactly the same gradients.
    digital.update_mini_batch(train, eta)
    analog.update_mini_batch(train, eta)

    parameters = parameter_comparison(digital, analog)
    outputs = output_comparison(digital, analog, test)

    print("\nONE-UPDATE ANALOG VERSUS DIGITAL RESULT")
    print(f"parameters compared: {sum(a.size for a in parameter_arrays(digital))}")
    print(f"max parameter diff:  {parameters['max']:.9g}")
    print(f"parameter RMSE:      {parameters['rmse']:.9g}")
    print(f"max output diff:     {outputs['max']:.9g}")
    print(f"class agreement:     {outputs['agreement']:.3%}")

    passed = parameters["max"] < 1e-5 and outputs["agreement"] == 1.0
    print(f"analog update match: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1

def save_analog_timing_graph(chunk_times_s):
    """Plot cumulative simulated SPICE update time by chunk."""
    if not chunk_times_s:
        return None

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; timing graph was not created")
        return None

    chunk_times_ms = np.asarray(chunk_times_s, dtype=float) * 1e3
    cumulative_times_ms = np.cumsum(chunk_times_ms)
    chunk_numbers = np.arange(1, len(chunk_times_ms) + 1)

    figure, axis = plt.subplots()
    axis.plot(chunk_numbers, cumulative_times_ms)

    axis.set_title("Cumulative Analog Simulated Update Time")
    axis.set_xlabel("SPICE update chunk")
    axis.set_ylabel("Cumulative simulated time (ms)")
    axis.grid(True)

    figure.tight_layout()

    graph_path = HERE / "analog_timing_graph.png"
    figure.savefig(graph_path, dpi=200)
    plt.close(figure)

    return graph_path

def run_full_compare(train, test, epochs, eta, seed):
    require_ngspice()

    digital = new_network("digital", seed)
    analog = new_network("analog", seed)
    analog.copy_parameters_from(digital)

    print("\nTraining DIGITAL network...")

    digital_start = time.perf_counter()

    digital.SGD(
        train,
        epochs,
        len(train),
        eta,
        shuffle=False,
        verbose_every=max(1, epochs // 4),
        test_data=test,
    )

    digital_wall_time_s = time.perf_counter() - digital_start


    print("\nTraining ANALOG/ngspice network...")

    reset_analog_timing()
    analog_start = time.perf_counter()

    analog.SGD(
        train,
        epochs,
        len(train),
        eta,
        shuffle=False,
        verbose_every=max(1, epochs // 4),
        test_data=test,
    )

    analog_wall_time_s = time.perf_counter() - analog_start
    analog_timing = get_analog_timing()

    timing_graph_path = save_analog_timing_graph(
        analog_timing["chunk_times_s"]
    )

    if timing_graph_path is not None:
        print(f"Saved analog timing graph to {timing_graph_path}")

    parameters = parameter_comparison(digital, analog)
    outputs = output_comparison(digital, analog, test)

    parameters = parameter_comparison(digital, analog)
    outputs = output_comparison(digital, analog, test)

    # Calculate and save these values while the networks still exist.
    digital_accuracy = digital.accuracy(test)
    analog_accuracy = analog.accuracy(test)
    class_agreement = outputs["agreement"]
    maximum_output_difference = outputs["max"]
    maximum_parameter_difference = parameters["max"]

    print("\nFULL ANALOG VERSUS DIGITAL RESULT")
    print(f"digital test accuracy: {digital_accuracy:.3%}")
    print(f"analog test accuracy:  {analog_accuracy:.3%}")
    print(f"class agreement:       {class_agreement:.3%}")
    print(f"maximum output diff:   {maximum_output_difference:.9g}")
    print(f"maximum parameter diff:{maximum_parameter_difference:.9g}")
    print(f"digital wall-clock time:       {digital_wall_time_s:.6f} s")
    print(f"analog wall-clock time:        {analog_wall_time_s:.6f} s")
    print(f"analog SPICE chunks:           {analog_timing['chunk_count']}")
    print(
        f"analog simulated update time:  "
        f"{analog_timing['total_ms']:.6f} ms"
    )

    results = {
        "digital_accuracy": float(digital_accuracy),
        "analog_accuracy": float(analog_accuracy),
        "class_agreement": float(class_agreement),
        "maximum_output_difference": float(maximum_output_difference),
        "maximum_parameter_difference": float(maximum_parameter_difference),
        "digital_wall_time_seconds": float(digital_wall_time_s),
        "analog_wall_time_seconds": float(analog_wall_time_s),
        "analog_spice_chunk_count": int(analog_timing["chunk_count"]),
        "analog_simulated_update_time_ms": float(
            analog_timing["total_ms"]
        ),
        "analog_chunk_times_ms": [
            float(value * 1e3)
            for value in analog_timing["chunk_times_s"]
        ],
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    results_path = Path(__file__).with_name("latest_results.json")
    results_path.write_text(json.dumps(results, indent=2))

    print(f"Saved API results to {results_path}")

    return 0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("digital", "update-compare", "full-compare"),
        default="digital",
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--eta", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train, test, keep_columns = load_dataset(seed=args.seed)
    print_header(train, test, keep_columns)

    if args.mode == "digital":
        return run_digital(train, test, args.epochs, args.eta, args.seed + 1)
    if args.mode == "update-compare":
        return run_update_compare(train, test, args.eta, args.seed + 1)
    return run_full_compare(
        train, test, args.epochs, args.eta, args.seed + 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
