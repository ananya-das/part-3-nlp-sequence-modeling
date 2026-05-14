# part-3-nlp-sequence-modeling

# NLP Sequence Modeling

## Objective

This project demonstrates a complete Natural Language Processing (NLP) pipeline using a customer support text classification dataset.

The project compares:

- Traditional NLP vectorization techniques (TF-IDF)
- Sequence-based deep learning using LSTM

The goal is to understand how text is converted into numerical form and how sequence models improve NLP tasks.

# Project Structure

```text
part-3-nlp-sequence-modeling/
│
├── README.md
├── notebook.ipynb
├── requirements.txt
└── results/
    ├── model_evaluation.csv
    └── sample_predictions.txt
```

---

# Dataset

Dataset used: https://drive.google.com/drive/folders/16lHceA9Y0e3BMD6Ru3sOl7PP7yO2_s50

```text
customer_support_text_classification.csv
```

The dataset contains customer support messages along with sentiment labels.

Target classes:

- Positive
- Neutral
- Negative

---

# Task 1 — Dataset Understanding

The dataset was loaded using Pandas and analyzed to understand:

- Number of records
- Target classes
- Sample text records
- Average text length
- Class distribution

Visualization was also created to observe class distribution.

Implemented using:

- Pandas
- Matplotlib

---

# Task 2 — Text Preprocessing

Text preprocessing was performed to clean and standardize the text data before model training.

The following preprocessing steps were implemented:

- Lowercasing
- Removing special characters
- Tokenization
- Stopword removal
- Retaining important negation words such as:
  - not
  - no
  - never

This helped improve sentiment prediction quality.

# Task 3 — Text Vectorization

TF-IDF vectorization was used to convert text into numerical format.

Why text must be converted into vectors:

Machine learning and deep learning models can only process numerical data. Vectorization converts text into numerical representations so models can learn patterns, word importance, and relationships between words.

Technique used:

- TF-IDF (Term Frequency–Inverse Document Frequency)

TF-IDF helps identify important words while reducing the influence of very common words.

# Task 4 — Baseline Model

A traditional machine learning baseline model was implemented using:

```text
TF-IDF + Logistic Regression
```

Steps performed:

- Train-test split
- Model training
- Prediction generation
- Accuracy evaluation
- Classification report generation
- Confusion matrix visualization

Evaluation metrics used:

- Accuracy
- Precision
- Recall
- F1-score

Results were saved in:

```text
results/model_evaluation.csv
```

---

# Task 5 — Sequence Model (LSTM)

A sequence-based deep learning model was implemented using LSTM.
```text
Text → Tokenizer → Sequences → Padding → Embedding → LSTM → Dense Layer → Prediction
```

Implemented components:

- Tokenizer-based sequences
- Sequence padding
- Embedding layer
- LSTM layer
- Dense output layer

Loss Function:

```text
sparse_categorical_crossentropy
```

Evaluation Metric:

```text
accuracy
```

The LSTM model preserves word order and contextual relationships better than traditional vectorization approaches.

Sample predictions were saved in:

```text
results/sample_predictions.txt
```

---

# Task 6 — Attention and Transformer Reflection

## Why RNNs Struggle With Long-Term Dependencies

Standard RNNs process sequences step by step, but earlier information may gradually fade due to vanishing gradients. This makes long sequences difficult to remember.

## How LSTMs Help with memory

LSTMs use memory cells and gates to retain important information and forget irrelevant information, allowing them to handle long-term dependencies better than standard RNNs.

## What attention solves in sequence-to-sequence tasks

Attention mechanisms help models focus on the most important words in a sequence instead of compressing everything into a single hidden state.

This improves performance on long and complex sentences.

## Why transformers are important in modern NLP and Generative AI

Transformers use attention mechanisms and process text in parallel, making them faster and more effective than RNNs and LSTMs.

Modern Generative AI models such as:

- GPT
- BERT
- T5

are all transformer-based.

Transformers are widely used for:

- Text generation
- Translation
- Summarization
- Chatbots
- Conversational AI
- Traditional text vectorization using TF-IDF
- Logistic Regression baseline modeling
- Sequence modeling using LSTM
- Importance of embeddings and contextual learning
- Attention and transformer concepts in modern NLP

The project highlights how sequence-aware deep learning models improve contextual understanding compared to traditional NLP methods.
