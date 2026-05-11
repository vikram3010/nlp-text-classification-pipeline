# NLP Text Classification Pipeline

End-to-end NLP text classification pipeline with preprocessing, vectorization, supervised learning, evaluation, and performance reporting.

## Project Overview

This project demonstrates a practical machine learning workflow for classifying text into sentiment or intent categories. It includes data loading, text cleaning, TF-IDF feature extraction, model training, validation, evaluation metrics, saved model artifacts, and an inference script for predicting labels on new text.

## Why This Project Matters

Text classification is a core NLP task used in customer feedback analysis, support ticket routing, content moderation, social media analytics, review mining, and business intelligence. This project is structured like a production-ready academic or portfolio project so recruiters can quickly understand the full machine learning lifecycle.

## Key Features

- Text preprocessing and normalization
- TF-IDF vectorization with unigram and bigram features
- Train/test split with stratification
- Logistic Regression classifier
- Accuracy, precision, recall, F1-score, and confusion matrix reporting
- Saved model pipeline using `joblib`
- Command-line prediction script
- Clean folder structure for reproducibility

## Repository Structure

```text
nlp-text-classification-pipeline/
├── assets/
│   └── nlp_pipeline_architecture.png
├── data/
│   └── sample_text_classification.csv
├── notebooks/
│   └── nlp_text_classification_demo.ipynb
├── outputs/
│   └── .gitkeep
├── src/
│   ├── predict.py
│   ├── train.py
│   └── utils.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF
- Logistic Regression
- Matplotlib
- Joblib

## Dataset

The repository includes a small sample dataset for demonstration. The pipeline can be easily adapted to larger real-world datasets such as customer reviews, support tickets, social media posts, or news categories.

Expected CSV format:

```text
text,label
"The model performs very well",positive
"The service was slow and confusing",negative
```

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/vikram3010/nlp-text-classification-pipeline.git
cd nlp-text-classification-pipeline
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python src/train.py --data data/sample_text_classification.csv --output outputs/nlp_text_classifier.joblib
```

### 5. Run prediction

```bash
python src/predict.py --model outputs/nlp_text_classifier.joblib --text "The dashboard is clean and very useful"
```

## Example Output

```text
Predicted label: positive
Confidence: 0.84
```

## Model Workflow

1. Load labeled text data
2. Clean and normalize text
3. Split into train and test sets
4. Convert text into TF-IDF features
5. Train Logistic Regression classifier
6. Evaluate using classification metrics
7. Save model pipeline
8. Use saved model for inference

## Results Reported

The training script prints:

- Accuracy
- Weighted precision
- Weighted recall
- Weighted F1-score
- Classification report
- Confusion matrix

## Portfolio Relevance

This project highlights practical skills in NLP, supervised machine learning, text preprocessing, model evaluation, reproducibility, and clean Python project design.

## Author

Sai Vikram Karna Ananth Balasingam  
MS Data Science, University of Maryland, College Park  
GitHub: [vikram3010](https://github.com/vikram3010)
