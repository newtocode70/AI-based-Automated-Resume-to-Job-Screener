# Automated Resume Job Role Screener

A Streamlit application for comparing a batch of PDF resumes with a target job description. It predicts each resume's top three job categories, calculates TF-IDF cosine similarity to the job description, highlights matching and missing keywords, and provides a ranked candidate table.

> **Use responsibly:** This tool provides decision support, not hiring recommendations. Predictions and similarity scores can be inaccurate or biased. Review resumes yourself and do not use automated scores as the sole basis for employment decisions.

## Features

- Upload multiple text-based PDF resumes in one batch.
- Extract selectable PDF text with `pdfplumber`; scanned or unreadable PDFs are flagged because OCR is not included.
- Predict the top three roles and their model scores.
- Compare resume and job-description TF-IDF vectors and show an alignment score and keyword gaps.
- Filter by predicted role, inspect individual candidates, and export the leaderboard to CSV.
- View test-set performance, a classification report, model comparison, and confusion matrix.

## Project layout

```text
.
├── app.py
├── requirements.txt
├── artifacts/
│   ├── best_model.joblib
│   ├── tfidf_vectorizer.joblib
│   ├── label_encoder.joblib
│   ├── evaluation_results.json
│   ├── model_comparison.csv
│   ├── model_comparison.png
│   └── confusion_matrix.png
├── data/
│   ├── Resume/Resume.csv       # Local training input; not required to run the app
│   └── processed/              # Generated train, validation, and test CSVs
└── src/
    ├── cleaner.py
    ├── preprocess_and_split.py
    └── train_and_evaluate.py
```

## Setup

Python 3.10 or later is recommended.

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

The text cleaner downloads the NLTK `stopwords` and `wordnet` resources on first use if they are missing, so initial preprocessing or app startup requires internet access.

## Train and evaluate

Obtain the Kaggle Resume dataset and place `Resume.csv` at `data/Resume/Resume.csv` (or `data/Resume.csv`). Then run these commands from the project root:

```bash
python -m src.preprocess_and_split
python -m src.train_and_evaluate
```

Preprocessing removes duplicate resumes, cleans the text, and creates stratified 70/15/15 train, validation, and test splits under `data/processed/`. The preprocessing metadata is saved as `split_metadata.json`.

The training step fits a `(1, 2)`-gram TF-IDF vectorizer on the training split, selects among Multinomial Naive Bayes, Logistic Regression, Linear SVM, and Random Forest configurations using validation macro F1, then evaluates the selected model once on the test split. It writes the model, vectorizer, label encoder, test metrics, model-comparison table and chart, and test confusion matrix to `artifacts/`.

The generated joblib model should be loaded with a compatible scikit-learn version. If you retrain the model, commit or deploy its matching vectorizer and label encoder as well.

## Run the application

From the project root, after the artifacts have been generated:

```bash
streamlit run app.py
```

Enter or load a sample job description, optionally choose a predicted-role filter, upload one or more PDF resumes, and select **Screen resumes**. Download the ranked results from the leaderboard.

Uploaded resume text is processed for the current app session and is not written to project files. Avoid uploading resumes unless you are authorized to process them.

## Deploy on Streamlit Community Cloud

1. Push the application source, `requirements.txt`, and the required files in `artifacts/` to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository, select the branch, and set the main file to `app.py`.
3. Deploy the app. No Kaggle dataset is needed at runtime if the model artifacts are included.

**Protect personal data:** Do not publish `Resume.csv`, individual resume PDFs, `archive.zip`, or generated train/validation/test CSVs in a public repository. Add them to `.gitignore` and confirm they are not tracked before pushing. The trained model artifacts are required for deployment; review your data-use and sharing obligations before publishing them.

## Current evaluation

Results from the included evaluation artifacts (2,481 unique resumes after deduplication; 373 test examples):

| Metric | Score |
|---|---:|
| Selected model | Random Forest (`trees=200, leaf=2`) |
| Test accuracy | 0.729 |
| Test macro F1 | 0.679 |
| Test weighted F1 | 0.712 |

These are dataset-level metrics, not a guarantee of performance on new resumes. See `artifacts/evaluation_results.json`, `artifacts/classification_report.txt`, and `artifacts/confusion_matrix.png` for details.
