# Multilingual Entity-Aware Sentiment Analysis for Indian Languages using MuRIL

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jithu810/muril-indic-sentiment/blob/main/notebooks/colab_full_demo.ipynb)

MSc Computer Science major project. MuRIL (`google/muril-base-cased`) fine-tuned for 3-class
sentiment (positive / negative / neutral) on ~131k texts in 10+ Indian languages (native script,
Romanized and code-mixed), with an entity layer (IndicNER + fuzzy entity mapping) that returns a
structured record of sentiment and entities.

## Results (test set, 13,102 unseen texts)
| Metric | Value |
|---|---|
| Accuracy | 0.9839 |
| Weighted F1 | 0.9839 |
| Macro F1 | 0.9835 |
| Validation accuracy (epoch 3) | 0.9864 |
| Train/test exact-duplicate overlap | 0.51 % |

## Layout
```
src/muril_sentiment/   config, data loading, model, entity mapper, pipeline, metrics, plots
notebooks/
  01_data_exploration.ipynb      dataset, label balance, scripts, token lengths, leakage check
  02_training.ipynb              full training pipeline (DEMO_MODE runs a short version)
  03_inference_and_results.ipynb live predictions, test evaluation, entity-aware demo
results/                         metrics (json/csv), cached predictions, figures/ for slides
reports/                         abstract, base paper, presentations
models/muril_sentiment/          trained weights (not committed: large)
data/                            dataset + entity CSV (not committed)
```

## Running
Everything the notebooks need is inside this folder, so the project runs offline and from any location:
```
models/muril_sentiment/   fine-tuned weights, tokenizer, training logs (runs/)
data/indic_sentiment/     dataset: train 104,814 / validation 13,102 / test 13,102
data/entity/              bilingual multi-entity CSV (28,476 rows)
```
1. Python 3.11 with the packages in `requirements.txt`.
2. Open the notebooks in order (VS Code or Jupyter, kernel = Python 3.11).
3. If `models/muril_sentiment/` is missing, the same weights are loaded from the Hub
   (`sreejith8100/indian_output`); if `data/indic_sentiment/` is missing, notebook 01 downloads it.
4. IndicNER (`ai4bharat/IndicNER`) is gated on the Hub: accept its terms and run
   `huggingface-cli login` once. Without it, the entity layer falls back to fuzzy name matching.

## Running on Google Colab (full dataset)
`notebooks/colab_full_demo.ipynb` (badge above) clones this repository and the dataset
(`git clone https://huggingface.co/datasets/sreejith8100/indic_sentiment_analyzer_cleaned`), then:
- **Part A** evaluates the final model on all 13,102 test texts (~2-3 min on a T4),
- **Part B** shows live and entity-aware predictions,
- **Part C** trains MuRIL on all 104,814 training texts (set `EPOCHS = 3` to reproduce the final run).

Select `Runtime → Change runtime type → T4 GPU`. The fine-tuned model is private: add a Hugging Face
token as `HF_TOKEN` in Colab's Secrets panel (never in a notebook cell).

Training is never needed to run the demo: the full run (3 epochs, 2 h 12 min) was done on a Colab GPU.
