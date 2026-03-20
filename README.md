# Optimizing Memory Allocation in Distributed Clusters with Predictive Modeling

Predict peak memory requirements for distributed build jobs using a
combination of feature engineering and machine-learning models.

This project implements an automated ML pipeline that optimizes memory allocation
for CI/CD build systems, minimizing both out-of-memory failures and resource waste
through advanced hyperparameter optimization and business-focused metrics.

## Quick Start

### Prerequisites

Install [Poetry](https://python-poetry.org/) for dependency management:

```console
# Install Poetry (macOS/Linux)
curl -sSL https://install.python-poetry.org | python3 -

# Or via pip
pip install poetry
```

### Setup

```console
# Install dependencies (including development tools)
poetry install --with dev

# Activate the Poetry shell
poetry shell

# Or run commands with poetry run prefix
poetry run python --version
```

### Using Models

```python
from resource_prediction.models import DeployableModel

# Load a trained model
model = DeployableModel.load("artifacts/trained_models/rf_classification.pkl")

# Make predictions (preprocessing happens automatically)
predictions = model.predict(raw_dataframe)

# Get model information
model_info = model.get_model_info()
print(f"Model: {model_info['model_type']} ({model_info['task_type']})")
```

### Training

```console
# Train all models with default parameters (simple and fast)
python main.py --train-default

# Full hyperparameter optimization
python main.py --run-search --task-type classification
```

<p align="center">
  <img src="artifacts/pareto/plots/pareto_focused_plot.png" alt="Pareto Frontier — Waste vs Underallocation trade-off" width="700">
</p>

## Dataset

The build telemetry data used in this project originates from the
[SAP Task Execution Data Set](https://github.com/SAP/task-execution-data-set).
Each record represents job from a distributed CI/CD
system, capturing resource consumption metrics such as peak RSS memory usage,
page cache usage, parallelism settings, and build configuration metadata.
See the [data documentation](docs/data.rst) for the full schema and feature
engineering pipeline.

## Citation

If you use this project in your research, please cite:

```bibtex
@inproceedings{bader2025optimizing,
  title={Optimizing Memory Allocation in Distributed Clusters with Predictive Modeling},
  author={Bader, Jonathan and Blumenthal, Edgar and Eckardt, Marten and Krebs, Justus and Witzke, Joel and Wysokinska, Xemena and Aslan, Haci Ismail and Kao, Odej},
  booktitle={2025 IEEE International Conference on Big Data (BigData)},
  pages={8219--8221},
  year={2025},
  organization={IEEE}
}
```

## Documentation

Full project documentation — including usage guides, CLI reference, architecture
details, supported models, and extension instructions — is available in the
[`docs/`](docs/) directory.

```console
# Build and serve the documentation locally
make serve
```

## License

This project is licensed under the Apache License 2.0 — see the [LICENSE](LICENSE) file for details.
