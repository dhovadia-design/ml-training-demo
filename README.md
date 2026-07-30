# Ionosphere Analog vs. Digital Neural Network

This project compares digital neural-network training with analog
weight updates simulated using ngspice.

The network uses 33 Ionosphere input variables, one hidden layer with
5 neurons, and 2 output classes.

## Main Results

The program reports:

- Digital and analog classification accuracy
- Digital and analog wall-clock runtime
- Agreement between analog and digital predictions
- Total modeled analog update time
- Number of successful SPICE update chunks

The modeled analog update time is accumulated simulated circuit time.
It is not ngspice wall-clock runtime or measured circuit settling time.

## Requirements

- Python 3
- ngspice
- Python packages listed in `requirements.txt`

Install the Python packages with:

```bash
pip install -r requirements.txt
```

## Run the Full Comparison

```bash
python demo_ionosphere.py --mode full-compare
```

The program generates:

- `latest_results.json`
- `analog_timing_graph.png`

## Start the API

```bash
uvicorn api:app --reload
```

Then open:

```text
http://127.0.0.1:8000/results
```