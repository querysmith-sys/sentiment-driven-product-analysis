# Sentiment-Driven Product Analysis

An interactive benchmark comparing VADER, TF-IDF with Logistic Regression, and a Bidirectional LSTM on Amazon product-review sarcasm.

## Dataset

This project uses Elena Filatova's public Amazon Sarcasm Corpus:

https://github.com/ef2020/SarcasmAmazonReviewsCorpus

The cleaned dataset contains only `headline` and `is_sarcastic`. Reviews paired as ironic and regular for the same product share a split group, preventing paired reviews from appearing in both training and test data.

The title-only conversion contains:

- 1,240 usable records
- 992 training records
- 248 test records
- 436 sarcastic and 804 regular records

The source title is used as the `headline` field.

## Reproduce the dataset

```bash
git clone --depth 1 https://github.com/ef2020/SarcasmAmazonReviewsCorpus.git /tmp/SarcasmAmazonReviewsCorpus
```

Extract `Ironic.rar` into `/tmp/SarcasmAmazonReviewsCorpus/Ironic` and `Regular.rar` into `/tmp/SarcasmAmazonReviewsCorpus/Regular`. On Ubuntu/Debian:

```bash
sudo apt update
sudo apt install -y p7zip-full p7zip-rar

cd /tmp/SarcasmAmazonReviewsCorpus
7z x Ironic.rar -oIronic
7z x Regular.rar -oRegular
```

From the project directory:

```bash
venv/bin/python build_sarcasm_dataset.py \
  /tmp/SarcasmAmazonReviewsCorpus \
  --field title \
  --test 0.2 \
  --seed 42

venv/bin/python validate_dataset.py
```

Use `--field review` instead of `--field title` to convert complete review bodies. The repository currently provides the title-only conversion.

## Run the experiment

```bash
python3 -m venv venv
venv/bin/python -m pip install -r requirements.txt
venv/bin/python build_sarcasm_dataset.py /tmp/SarcasmAmazonReviewsCorpus --field title --test 0.2 --seed 42
venv/bin/python validate_dataset.py
venv/bin/python train-lstm.py
venv/bin/python evaluate_models.py
```

Training outputs:

- `sarcasm_lstm_model.keras`
- `tokenizer.pickle`
- `accuracy_plot.png`
- `test_metrics.json`
- `baseline_test_metrics.json`

## Run the Streamlit dashboard

```bash
venv/bin/streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`.

## Results

The fixed 248-record test split produced:

| Method | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| VADER negative-polarity heuristic | 72.18% | 72.73% | 28.57% | 41.03% | 71.36% |
| TF-IDF with Logistic Regression | 65.32% | 48.75% | 46.43% | 47.56% | 67.76% |
| Bidirectional LSTM | 64.11% | 47.47% | 55.95% | 51.37% | 64.79% |

Formal confusion matrices:

| Method | True Literal / Predicted Literal | True Literal / Predicted Sarcastic | True Sarcastic / Predicted Literal | True Sarcastic / Predicted Sarcastic |
|---|---:|---:|---:|---:|
| VADER | 155 | 9 | 60 | 24 |
| TF-IDF | 123 | 41 | 45 | 39 |
| Bidirectional LSTM | 112 | 52 | 37 | 47 |

## Images

The result visualizations are stored in `images/`:

- `dataset_split.png`
- `model_comparison.png`
- `confusion_matrices.png`
- `accuracy_plot.png`

### Dataset split

![Pair-safe train/test split](images/dataset_split.png)

### Model comparison

![Model comparison](images/model_comparison.png)

### Confusion matrices

![Confusion matrices](images/confusion_matrices.png)

### LSTM training accuracy

![LSTM training accuracy](accuracy_plot.png)

## Limitations

- This experiment uses review titles rather than complete review bodies.
- The corpus is crowd-derived and may contain dated or noisy labels.
- The test set is small and has 164 literal and 84 sarcastic records.
- The LSTM result is a single seeded run; repeated seeds or cross-validation are needed before strong claims.
- **License status:** the source repository has no visible `LICENSE` file and does not state an explicit reuse or redistribution license. Its `ReadMe` describes the data as available for sarcasm/irony analysis experiments. Public availability is not the same as a legal redistribution license; confirm written permission from the corpus author or a legal adviser before redistributing the raw or converted dataset or using it commercially.

The MIT license in this repository applies only to this project's original code and documentation. It does not grant rights to Filatova's Amazon Sarcasm Corpus or its third-party review text.

## Project files

- `app.py`: Streamlit dashboard
- `train-lstm.py`: LSTM training and test evaluation
- `evaluate_models.py`: VADER and LSTM example comparison
- `build_sarcasm_dataset.py`: corpus conversion and pair-safe split
- `validate_dataset.py`: schema, label, duplicate, and split validation
- `datasets/dataset_manifest.json`: corpus and split metadata
