# Parity protocol (summary)

The framework always runs at full capacity. Limits apply only to the stock Pi 1.3.0
baseline. Both sides use the same model (Codestral), the same inputs, the same
sandbox delivery check (`evaluate_python_execution` with an artifact required), and
image blocking. Request pacing stays under the provider limit and is excluded from
latency.

Details of the recorded paired batches live in `results/analysis/paired_runs.json`
and the compact records under `results/viseval150/` and `results/corpus54/`.
