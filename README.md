# README.md

# VideoMate – Instagram Virality Prediction (Food NYC)

VideoMate predicts whether an Instagram post will land in the **top quartile of engagement** (“Hot”). The project builds **multimodal content features** (image + audio), computes a **Story Coherence Index (SCI)**, merges **engagement** and **influencer** signals, trains iterative models (Iterations 1–5), and evaluates the final model on a **saved, exact test split**.

The repository runs locally or in **Google Colab**. For Colab, keep the project folder named **`videomate_pipeline`** under **My Drive**.

---

## How to obtain similar data (for others reproducing this)

You can assemble a comparable dataset without our private files:

1. **Discover creators** with Google using a focused query such as:

   ```
   site:instagram.com "Food NYC"
   ```

   Collect influencer usernames from the results.

2. **Scrape Instagram posts** using the Apify Instagram Scraper:
   [https://apify.com/apify/instagram-scraper](https://apify.com/apify/instagram-scraper)
   The API returns **JSON** with per-post metadata (captions, hashtags, counts) and **media URLs** (images/videos). You must **download** the media assets yourself.

3. **Produce a JSONL** like ours that includes each post’s metadata **and** the downloaded media (or resolvable local paths). In our project, this file is named:

   ```
   data/raw/posts_pg_export.jsonl
   ```

   and contains **1,099 posts** from **30 Food NYC influencers** with images/Reels plus fields like `likescount`, `commentscount`, etc.
   **Size note:** this file is **\~3.57 GB** and **not uploaded** here.

> If you do not have this JSONL, you can still run later notebooks with our processed CSVs (SCI and feature merges), but the *content-summarization* notebook requires the raw media or resolvable paths to it.

---

## Folder layout

```
videomate_pipeline/
├─ data/
│  ├─ raw/
│  │  ├─ posts_pg_export.jsonl       # ~3.57 GB (NOT in repo)
│  │  └─ followerscount.csv          # columns: username, followersCount
│  └─ processed/
│     ├─ iter1_with_new_sci.csv
│     ├─ iter2_with_new_sci.csv
│     ├─ iter2_with_comments.csv
│     ├─ iter2_with_newSCI_Comments_followers.csv
│     └─ testset_iter5_logreg_comm_follow.csv  # exact saved hold-out
├─ logs/                              # TensorBoard runs
│  ├─ iter1_logreg/
│  ├─ iter2_logreg/
│  ├─ iter3_xgb/
│  ├─ iter4_logreg_comments/
│  └─ iter5_logreg_comm_follow/
├─ models/
│  ├─ iter1/
│  ├─ iter2/
│  ├─ iter3/
│  ├─ iter4/
│  └─ iter5/
│     ├─ model.joblib
│     ├─ metrics.json                 # includes likes_threshold
│     └─ test_ids.txt                 # manifest of held-out rows
├─ Audio_image_vid_summary_pipeline.ipynb
├─ Training_videomate_pipeline.ipynb
├─ Eval.ipynb
├─ requirements.txt
└─ README.md
```

---

## Environment setup

### Local

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Install `ffmpeg` (needed for audio extraction / Whisper):

* macOS: `brew install ffmpeg`
* Ubuntu/Debian: `sudo apt-get install ffmpeg`
* Windows: install from ffmpeg.org and add to PATH.

### Google Colab

* Place the **entire** folder at `My Drive/videomate_pipeline`.
* In each notebook, mount Drive:

  ```python
  from pathlib import Path
  from google.colab import drive
  drive.mount('/content/drive', force_remount=True)
  REPO = Path('/content/drive/MyDrive/videomate_pipeline')
  ```
* Colab comes with `ffmpeg`/other python libraries used and CUDA. 
---
## Notebook flow (end-to-end)

### 1) `Audio_image_vid_summary_pipeline.ipynb` — Build content features (BLIP + Whisper) and SCI

**Inputs**

* `data/raw/posts_pg_export.jsonl` (**\~3.57 GB**, not in repo)

  * Contains downloaded media (images/Reels) and per-post metadata.

**What it does**

* **Loads the JSONL** and iterates posts.
* **Frame selection** (first frame; and middle frame for Iter-2 spec).
* **Visual summary** with `Salesforce/blip-image-captioning-base` (BLIP).
* **Audio extraction** from video (via `ffmpeg`) and **transcription** with `openai/whisper-base` (Whisper), using 15s (Iter-1) and 60s (Iter-2) windows.
* **Caption + hashtag cleaning** (lowercase, split CamelCase, drop low-signal tags).
* **Embeddings** with Sentence-BERT (`all-MiniLM-L6-v2`) for caption+hashtags, image summary, and audio summary.
* **SCI computation** (cosine similarities; image+audio average with fallback).
* **Outputs**

  * `data/processed/iter1_with_new_sci.csv` (SCI\_v1\_new, is\_video, core fields)
  * `data/processed/iter2_with_new_sci.csv` (SCI\_v2\_new, is\_video, core fields)

> Tip: If you already have these two processed CSVs, you can skip running BLIP/Whisper.

---

### 2) `Training_videomate_pipeline.ipynb` — Train Iterations 1–5 and save exact test split

**Inputs**

* `data/processed/iter1_with_new_sci.csv`
* `data/processed/iter2_with_new_sci.csv`
* `data/raw/followerscount.csv` (join by `ownerusername` ↔ `username`, both lowercased)
* `data/raw/posts_pg_export.jsonl` (parsed once to cache `commentscount.parquet`)

**What it does**

* **Iteration 1:** Logistic Regression with content-only features (SCI\_v1\_new + basics).
* **Iteration 2:** Logistic Regression with richer content features (SCI\_v2\_new + basics).
* **Iteration 3:** XGBoost on Iter-2 features (CPU `tree_method="hist"`).
* **Merge engagement & influencer signals**

  * Extract and cache `commentscount.parquet` from the JSONL (once).
  * Merge `commentscount` by `id` (ensure `id` is `str` in both frames).
  * Merge `followerscount` by `ownerusername` ←→ `username`; compute `followers_log = log1p(followerscount)`.
  * Save `data/processed/iter2_with_newSCI_Comments_followers.csv`.
* **Iteration 4:** Logistic Regression using Iter-2 + `commentscount`.
* **Iteration 5 (final):** Logistic Regression using Iter-2 + `commentscount` + `followers_log`.
  Feature set:

  ```
  ["SCI_v2_new","videoduration","timestamp_hour","is_video","commentscount","followers_log"]
  ```

**Artifacts & telemetry**

* Saves each model under `models/iterN/` with `model.joblib` and `metrics.json`.
* Logs scalars & **confusion matrix** to TensorBoard under `logs/<run_name>/`.
* **Saves the exact held-out test split** for Iter-5 to:

  ```
  data/processed/testset_iter5_logreg_comm_follow.csv
  ```

  and writes a `models/iter5/test_ids.txt` manifest.

**TensorBoard**

```bash
tensorboard --logdir logs
```

or in a notebook:

```python
%load_ext tensorboard
%tensorboard --logdir logs --port 0
```

---

### 3) `Eval.ipynb` — Evaluate the final model on the saved test set

**Purpose:** Run the **Iteration-5** model on the **exact** held-out rows saved during training.

**What it does**

* Loads `models/iter5/model.joblib` and `models/iter5/metrics.json` (to reuse the training **likes\_threshold**).
* Loads `data/processed/testset_iter5_logreg_comm_follow.csv`.
* Computes and prints: `roc_auc`, `f1`, `prec25`, `lift25`, `likes_threshold`.
* Displays the **confusion matrix** inline.
* Optionally saves `models/iter5/eval_from_saved_testset.json`.

> 🔎 **Quick note:** `Eval.ipynb` is **only** for running the **final Iteration-5 model** on the **saved test feature dataset**—it does not re-split or retrain.

---

## Data & merge caveats

* **IDs as strings**: Cast `id` to `str` before merges to avoid dtype mismatches.
* **Followers join**: Join `ownerusername` (from posts) to `username` (followers CSV), both `str.strip().lower()`. If duplicates exist in followers CSV, keep last.
* **Large file**: `posts_pg_export.jsonl` (\~3.57 GB) is parsed **once** to cache `commentscount.parquet`; subsequent runs reuse the Parquet.

---

## Reproducibility

* The training **likes threshold** (75th percentile of likes) is persisted in each run’s `metrics.json` as `likes_threshold`.
* Iter-5’s **exact test set** is saved in `data/processed/` with predictions and labels, and its **ID manifest** is written to `models/iter5/test_ids.txt`.
* Random seed fixed at `42`; splits are **stratified**.

---

## License / usage

* Code is provided for academic use.
* Respect Instagram’s terms of service; do not redistribute original media.

---


