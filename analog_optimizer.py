"""Analog and digital parameter-update functions for the neural network."""

from pathlib import Path
import re
import subprocess

import numpy as np
from jinja2 import Environment, FileSystemLoader


HERE = Path(__file__).resolve().parent
TEMPLATE_NAME = "penalty_method.j2"
CIRCUIT_NAME = "analog_update_many.cir"
LOG_NAME = "analog_update_many.log"

# One entry is recorded for each successful ngspice update.
_ANALOG_CHUNK_TIMES_S = []


def reset_analog_timing():
    """Clear all recorded simulated SPICE update times."""
    _ANALOG_CHUNK_TIMES_S.clear()


def get_analog_timing():
    """Return timing information for successful SPICE update chunks."""
    chunk_times_s = list(_ANALOG_CHUNK_TIMES_S)
    total_s = sum(chunk_times_s)

    return {
        "chunk_count": len(chunk_times_s),
        "chunk_times_s": chunk_times_s,
        "total_s": total_s,
        "total_ms": total_s * 1e3,
    }


def analog_update_network(
    weights,
    biases,
    nabla_w,
    nabla_b,
    step_size,
):
    """Update all weights and biases through the ngspice circuit."""
    parameters = weights + biases
    gradients = nabla_w + nabla_b

    shapes = [parameter.shape for parameter in parameters]
    sizes = [parameter.size for parameter in parameters]

    old_values = _flatten_arrays(parameters)
    gradient_values = _flatten_arrays(gradients)

    updated_values = np.asarray(
        analog_update_many(
            old_values,
            gradient_values,
            step_size,
        ),
        dtype=float,
    )

    rebuilt_parameters = _rebuild_arrays(
        updated_values,
        shapes,
        sizes,
    )

    number_of_weight_arrays = len(weights)

    new_weights = rebuilt_parameters[:number_of_weight_arrays]
    new_biases = rebuilt_parameters[number_of_weight_arrays:]

    return new_weights, new_biases


def analog_update_many(old_values, gradients, step_size):
    """Run one ngspice update for a flattened collection of parameters."""
    if len(old_values) != len(gradients):
        raise ValueError(
            "old_values and gradients must have the same length"
        )

    if step_size <= 0:
        raise ValueError("step_size must be positive")

    template = _load_template()

    variables = [
        f"w{index}"
        for index in range(len(old_values))
    ]

    initial_values = dict(zip(variables, old_values))
    gradient_expressions = [
        str(gradient)
        for gradient in gradients
    ]

    # R_GAMMA * C_GAMMA = 1 ms.
    #
    # Simulating for step_size milliseconds implements:
    #
    #     new_value = old_value - step_size * gradient
    #
    # This is simulated circuit time, not computer wall-clock time.
    measure_time_s = float(step_size) * 1e-3
    time_step_s = max(measure_time_s / 100.0, 1e-12)
    stop_time_s = measure_time_s + max(
        measure_time_s * 0.10,
        1e-9,
    )

    netlist = template.render(
        title="Multiple Analog Weight Updates",
        variables=variables,
        initial_values=initial_values,
        gradient_expressions=gradient_expressions,
        time_step=f"{time_step_s:.16e}",
        measure_time=f"{measure_time_s:.16e}",
        stop_time=f"{stop_time_s:.16e}",
        constraint_functions=[],
        equality_constraints=[],
        constraint_matrix=[],
    )

    circuit_path = HERE / CIRCUIT_NAME
    log_path = HERE / LOG_NAME

    circuit_path.write_text(netlist, encoding="utf-8")
    log_path.unlink(missing_ok=True)

    _run_ngspice(circuit_path, log_path)

    log_text = log_path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    new_values = _parse_updated_values(
        log_text,
        variables,
        log_path,
    )

    # Record one chunk only after ngspice succeeds and every result
    # has been parsed successfully.
    _ANALOG_CHUNK_TIMES_S.append(measure_time_s)

    return new_values


def analog_update_network_fast(
    weights,
    biases,
    nabla_w,
    nabla_b,
    step_size,
):
    """Digital reference using an exact NumPy gradient update."""
    new_weights = [
        weight - step_size * gradient
        for weight, gradient in zip(weights, nabla_w)
    ]

    new_biases = [
        bias - step_size * gradient
        for bias, gradient in zip(biases, nabla_b)
    ]

    return new_weights, new_biases


def _flatten_arrays(arrays):
    """Flatten multiple NumPy arrays into one Python list."""
    return np.concatenate([
        array.reshape(-1)
        for array in arrays
    ]).tolist()


def _rebuild_arrays(flat_values, shapes, sizes):
    """Rebuild flattened values using their original array shapes."""
    rebuilt = []
    start = 0

    for shape, size in zip(shapes, sizes):
        end = start + size
        rebuilt.append(
            flat_values[start:end].reshape(shape)
        )
        start = end

    return rebuilt


def _load_template():
    """Load the ngspice Jinja template."""
    template_path = HERE / TEMPLATE_NAME

    if not template_path.exists():
        raise FileNotFoundError(
            f"Missing {template_path}. "
            f"Place {TEMPLATE_NAME} in the same folder "
            "as analog_optimizer.py."
        )

    environment = Environment(
        loader=FileSystemLoader(HERE)
    )

    return environment.get_template(TEMPLATE_NAME)


def _run_ngspice(circuit_path, log_path):
    """Run ngspice and confirm that it created its log file."""
    try:
        subprocess.run(
            [
                "ngspice",
                "-b",
                "-o",
                str(log_path),
                str(circuit_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except FileNotFoundError as error:
        raise RuntimeError(
            "ngspice was not found. Confirm that it is installed "
            "and available on your PATH."
        ) from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"ngspice failed while running {circuit_path}"
        ) from error

    if not log_path.exists():
        raise RuntimeError(
            f"ngspice did not create {log_path}"
        )


def _parse_updated_values(log_text, variables, log_path):
    """Extract the final parameter values from an ngspice log."""
    updated_values = []

    number_pattern = r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"

    for variable in variables:
        match = re.search(
            rf"final_{variable}\s*=\s*{number_pattern}",
            log_text,
            flags=re.IGNORECASE,
        )

        if match is None:
            excerpt = _useful_log_excerpt(log_text)

            raise RuntimeError(
                f"Could not find final_{variable} in "
                f"ngspice log: {log_path}\n"
                f"Relevant ngspice output:\n{excerpt}"
            )

        updated_values.append(float(match.group(1)))

    return updated_values


def _useful_log_excerpt(log_text):
    """Return useful error-related lines from an ngspice log."""
    relevant_lines = [
        line
        for line in log_text.splitlines()
        if re.search(
            r"error|fatal|warning|measure|timestep|singular",
            line,
            flags=re.IGNORECASE,
        )
    ]

    selected_lines = relevant_lines or log_text.splitlines()
    return "\n".join(selected_lines[-40:])
