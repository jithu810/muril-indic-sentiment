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
webapp/                          FastAPI demo site (app.py) + static UI (index.html, styles.css, app.js)
run_webapp.bat                   one-click start of the demo site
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

## Web demo (FastAPI, runs on this laptop)
Double-click `run_webapp.bat` (or run `python -m webapp` in the project folder). The model loads once
(~10-60 s) and the browser opens http://127.0.0.1:8000 automatically.
- **Analyse:** type or pick an example (Malayalam, Manglish, Hindi, Hinglish, Tamil, English, people);
  shows sentiment, probability strip, script, MuRIL's WordPiece tokens, detected people and JSON output.
  "Many sentences" analyses up to 50 lines at once.
- **Model results:** test metrics, per-class table and all evaluation charts from `results/figures/`.
- **Meaning space (3D, three.js):** 1,500 test sentences inside MuRIL, layer 0 to 12. Early layers group
  sentences by language/script, the last layer by sentiment (separation 0.18 at layer 0 to 14.64 at layer 12).
  Sentences you analyse fly into the space. Built once with `python scripts/build_embedding_space.py`
  (about 2 minutes on the GPU; output `results/embedding_space.json`). `?tab=space&layer=12` opens it directly.
- `http://127.0.0.1:8000/?q=<sentence>` opens with a sentence already analysed; `?tab=results` opens the results.
- API: `POST /api/predict {"text": ...}`, `POST /api/batch {"texts": [...]}`, `GET /api/info`, docs at `/docs`.
- Options: `MSC_PORT` (default 8000), `MSC_USE_NER=0` skips the IndicNER download attempt (faster offline start).
The server listens on 127.0.0.1 only, so it is not reachable from other machines.

## Running on Google Colab (full dataset)
`notebooks/colab_full_demo.ipynb` (badge above) clones this repository and the dataset
(`git clone https://huggingface.co/datasets/sreejith8100/indic_sentiment_analyzer_cleaned`), then:
- **Part A** evaluates the final model on all 13,102 test texts (~2-3 min on a T4),
- **Part B** shows live and entity-aware predictions,
- **Part C** trains MuRIL on all 104,814 training texts (set `EPOCHS = 3` to reproduce the final run).

Select `Runtime → Change runtime type → T4 GPU`. The fine-tuned model is private: add a Hugging Face
token as `HF_TOKEN` in Colab's Secrets panel (never in a notebook cell).

Training is never needed to run the demo: the full run (3 epochs, 2 h 12 min) was done on a Colab GPU.
