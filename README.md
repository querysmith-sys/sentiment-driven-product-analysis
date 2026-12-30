# Sentiment-Driven Product Analysis: Sarcasm Detection Benchmark

## Dataset

This repository uses Filatova's Amazon product-review sarcasm corpus:

```bash
venv/bin/python build_sarcasm_dataset.py /path/to/SarcasmAmazonReviewsCorpus --field title --test 0.2 --seed 42
venv/bin/python validate_dataset.py
```

The cleaned dataset retains only `headline` and `is_sarcastic`. Paired ironic/regular reviews are assigned to the same split to reduce leakage. The source title is used when `--field title` is selected.

This project provides an interactive benchmarking system that evaluates and compares two distinct sentiment analysis approaches: **VADER (Lexicon/Rule-Based)** and a **Custom Bidirectional LSTM (Sequential Deep Learning)**. It specifically showcases how deep learning resolves a massive core limitation of traditional lexicon analyzers: **semantic inversion (sarcasm)** in product reviews.

---
![Project Image](/images/sarcasm_dashboard_1.png)
![Project Image](/images/sarcasm_dashboard_2.png)
---

## 🔬 Project Overview & Core Concept

Traditional sentiment analysis models frequently fail when encountering sarcastic feedback. For instance, a review stating, *"The laptop gets so hot it can fry an egg, amazing feature."* is explicitly negative. However, keyword-reliant models see positive words like `"amazing"` or `"feature"` and mistakenly classify the overall text as positive. 

This repository implements a custom-trained **Long Short-Term Memory (LSTM)** neural network to act as a sequential validator, parsing context changes that rule-based systems overlook.

---

##  Model Architectures Explained

### 1. VADER (Valence Aware Dictionary and sEntiment Reasoner)
* **What it is:** VADER is a highly popular, open-source rule-based sentiment analysis tool specifically tuned for social media and short text streams. 
* **How it works:** It uses a static lexicon (a dictionary mapping specific words to emotional intensities) combined with grammatical heuristics (like punctuation strength or capitalization).
* **Limitation:** Because it computes values by aggregating individual word scores in isolation, it completely misses contextual semantic shifts. If positive modifiers are appended to a catastrophic product failure, VADER gets tricked.

### 2. Custom Bidirectional LSTM (Long Short-Term Memory)
* **What it is:** An LSTM is a specialized type of Recurrent Neural Network (RNN) capable of learning long-term dependencies and tracking sequential context patterns.
* **How a Custom LSTM is Created:** 1. **Tokenization & Padding:** Text is mapped into an integer vocabulary matrix, normalized to a static sequence length.
  2. **Embedding Layer:** Words are projected into low-dimensional dense vector spaces where contextually related terms sit close together.
  3. **Bidirectional Processing:** The network reads sentences simultaneously from left-to-right and right-to-left. This allows its memory cell gates to associate initial product failure statements directly with sarcastic sign-offs at the end of a string.
  4. **Dense & Dropout Layers:** Intermediary layers regularize the learned parameters before running a Sigmoid activation function to map a structural sarcasm probability value between `0` and `1`.

---

##  Created a Dashboard for Model Comparison based on User Input

The project includes a web application built using **Streamlit**. The app provides a clean interface where users can type any custom product review and inspect the calculation pipeline of both models side-by-side in real-time:
* **VADER Breakdown:** Displays the final classification along with the exact compound polarity score.
* **LSTM Breakdown:** Outputs a specialized **Sarcasm Probability Index** calculating how likely the input contains hidden structural irony.
* **Architectural Analysis:** Dynamically surfaces an educational breakdown explaining *why* a model succeeded or failed based on its underlying mathematical architecture.

---

##  Local Setup & Installation

Follow these steps to clone the repository, install dependencies, and launch the web interface locally.

### 1. Clone the Repository
```bash
git clone [https://github.com/querysmith-sys/sentiment-driven-product-analysis.git](https://github.com/querysmith-sys/sentiment-driven-product-analysis.git)

```