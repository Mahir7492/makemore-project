# Makemore — character-level name generation

Semester project inspired by Andrej Karpathy's three Makemore tutorials. The five revised notebooks and shared Python scripts provide the current implementation.

## Quick start (Python 3.11 or 3.12)

From this directory:
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python demo.py --model batchnorm --count 20
python -m unittest -v
python train.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Open http://127.0.0.1:5000 for MLflow. The bundled database is historical evidence; rerunning training logs new runs. MLflow artifact locations are local absolute paths tied to the training machine; regenerate runs locally to restore artifact navigation. Models, CSVs, names and plots are also directly accessible in this package.

## Method
The supplied names are cleaned, deduplicated and shuffled using seed 42. All models share the same 80/10/10 name-level split. Each character is mapped to an integer; "." is the start/end token. Bigram uses the final character; MLP and BatchNorm use three characters, 10-dimensional embeddings, and 100 hidden units. Explicit PyTorch tensors, cross-entropy, autograd and manual SGD are used rather than high-level training APIs. BatchNorm tracks moving mean/variance during training and freezes them at inference. Each run uses 20,000 mini-batch updates (64 examples) and learning rate 0.1, reduced to 0.025 for the final 20%. Test data is held out of training. Results are computed directly by the pipeline.

## Files
- `train.py`: shared data, models, training, evaluation, MLflow and plots.
- `demo.py`: reload checkpoints and sample names (no training needed).
- `test_models.py`: data, gradient, inference and checkpoint tests.
- `01_bigram.ipynb` through `05_mlflow_experiments.ipynb`: full cell-by-cell implementations with explicit training loops, evaluation and saved outputs. Open the project folder in VS Code, select the project Python environment, and run the notebooks. Notebook 01, 02 and 04 retrain independently; notebook 03 compares the verified packaged runs; notebook 05 inspects the original MLflow records and logs a clearly labeled evidence replay into notebook_runs/evidence.db. Notebook reproductions are written to notebook_runs/ without overwriting packaged checkpoints.
- `models/*.pth`: tensor dictionaries including vocabulary and BatchNorm running statistics.
- `outputs/`: measured results, per-model curves, histograms, generated names and logs.
- `report.pdf`, `presentation.pptx`: project deliverables.

## Group contributions
Proposed allocation (confirm against actual contributions):
- Mahir Vahora: data preparation, tokenization and Bigram.
- Chinmay Sri Muppalla: MLP, backpropagation and evaluation.
- Mandeep Kaur: BatchNorm, activation/gradient analysis and MLflow.
- All three: comparison, report, presentation and demo.

## References
- Karpathy, Building makemore: https://youtu.be/PaCmpygFfXo
- Karpathy, Part 2: https://youtu.be/TCH_1BHY58I
- Karpathy, Part 3: https://youtu.be/P6sfmUTpUmc
- Dataset: supplied names.txt; original provenance and redistribution permission should be checked before making a public repo.

## GitHub
Create an empty repository, then from the project directory run `git init`, `git add .`, `git commit -m "Makemore semester project"`, `git branch -M main`, `git remote add origin YOUR_REPOSITORY_URL`, and `git push -u origin main`. Confirm dataset permissions and contributions first. No repository has been published automatically.
