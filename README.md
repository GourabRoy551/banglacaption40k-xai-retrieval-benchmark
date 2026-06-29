# BanglaCaption40K XAI Retrieval Benchmark

This repository contains a Bengali image-text retrieval experiment built around a multilingual CLIP-style model. The original work was done in a notebook, then split into Python section files, with saved figures/tables and a compiled LaTeX report.

The experiment covers:

- dataset cleaning and profiling for BanglaCaption-style captions
- train/validation/test splitting by image source
- zero-shot image-to-text and text-to-image retrieval
- lightweight fine-tuning with symmetric InfoNCE loss
- source-wise retrieval analysis
- XAI checks using token ablation and patch perturbation
- error analysis and paper-ready figures

## Repository Structure

```text
.
├── banglacaption40k-xai-retrieval-benchmark.ipynb
├── run_pipeline.py
├── requirements.txt
├── src/
│   ├── 01_environment_setup_and_library_installation.py
│   ├── ...
│   └── 15_error_analysis.py
├── tools/
│   └── export_notebook_to_scripts.ps1
├── paper_outputs/
│   ├── tables/
│   ├── figures/
│   ├── paper_ready/
│   └── models/
└── report/
    ├── main.tex
    ├── main.pdf
    └── figures/
```

The `src/` files are exported notebook sections. They are numbered in execution order and share state like notebook cells. Use `run_pipeline.py` if you want to execute them as one pipeline.

## Main Results

Final cleaned dataset:

| Metric | Value |
|---|---:|
| Final captions | 217,526 |
| Unique image paths | 43,868 |
| Train images | 30,707 |
| Validation images | 6,580 |
| Test images | 6,581 |
| Mean words per caption | 9.55 |
| Captions over 77 CLIP tokens | 0 |

Retrieval performance:

| Setting | Direction | R@1 | R@5 | R@10 | Median rank |
|---|---|---:|---:|---:|---:|
| Zero-shot | Image to Text | 6.17 | 15.33 | 21.26 | 97 |
| Fine-tuned | Image to Text | 17.64 | 39.23 | 50.22 | 10 |
| Zero-shot | Text to Image | 1.59 | 4.61 | 6.91 | 766 |
| Fine-tuned | Text to Image | 11.26 | 27.38 | 37.07 | 24 |

The short version: fine-tuning only 0.33% of the model parameters gave a large retrieval gain. The XAI result is more cautious. Token ablation looked partially faithful, but patch perturbation showed that heatmaps should not be treated as complete causal explanations.

## Setup

Python is required to rerun the pipeline. A GPU is strongly recommended for embedding computation and fine-tuning.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If you use CUDA, install the PyTorch build that matches your CUDA version from the official PyTorch selector, then install the rest of the requirements.

## Dataset Paths

The original notebook used Kaggle paths. The exported setup script now also supports environment variables:

```powershell
$env:DATASET_ROOT = "D:\path\to\banglacaption20k"
$env:OUTPUT_ROOT = "D:\path\to\outputs"
python run_pipeline.py
```

`DATASET_ROOT` should contain `captions.csv` and the image folders used by the CSV paths.

## Re-export The Notebook

To regenerate the numbered Python files from the notebook:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\export_notebook_to_scripts.ps1
```

The exporter splits code by markdown section headings. It also comments notebook-only shell or magic commands and preserves the missing notebook Section 10 as `src/10_fine_tuned_retrieval_evaluation.py`.

## Report

The LaTeX report lives in `report/main.tex`, and the compiled PDF is `report/main.pdf`.

To compile it again:

```powershell
cd report
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The report was written from the saved CSV tables and paper-ready figures under `paper_outputs/`.

## Notes For GitHub

- `paper_outputs.zip` is a duplicate archive and is ignored by Git.
- `paper_outputs/splits/` is ignored because the split CSVs are large generated files.
- The tracked outputs to keep are mainly `paper_outputs/tables/`, `paper_outputs/figures/`, `paper_outputs/paper_ready/`, and `report/`.
- The scripts are exported research code, not a fully refactored Python package. They are meant to preserve the exact experiment flow.
