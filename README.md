# Sentiment Analysis — NLP Progression

Systematic comparison of four sentiment analysis approaches on SST-2,
demonstrating the progression from classical ML to BERT fine-tuning.

---

## Results

| Approach | Test Accuracy | Key Insight |
|---|---|---|
| TF-IDF + Logistic Regression | 75.4% | Fast, interpretable, strong baseline |
| LSTM (random embeddings) | 71.8% | Beaten by TF-IDF — embeddings need data |
| LSTM + GloVe (pre-trained) | 80.7% | +9% from pre-trained knowledge |
| **BERT fine-tuned** | **90.8%** | +10% from contextual embeddings |

**Key finding:** Classical TF-IDF beat raw LSTM by 3.7%. Pre-trained
knowledge (GloVe → BERT) is the primary driver of accuracy improvement.

---

## Project Structure

```
sentiment-analysis-nlp/
├── notebooks/
│   ├── 01_tfidf_baseline.ipynb          # TF-IDF + Logistic Regression
│   ├── 02_lstm_random.ipynb             # LSTM with random embeddings
│   ├── 03_lstm_glove.ipynb              # LSTM + GloVe pre-trained
│   └── 04_bert_finetuning.ipynb         # BERT (run on Google Colab + GPU)
├── sentiment_project.py                  # All three non-BERT approaches
├── bert_finetuning.py                   # BERT fine-tuning script
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Dataset

[SST-2 (Stanford Sentiment Treebank)](https://github.com/clairett/pytorch-sentiment-classification)
— 6,920 movie review sentences, binary labels (positive/negative).
Split: 5,536 train / 1,384 test (80/20 stratified).

---

## How to Run

```bash
git clone https://github.com/YOUR-USERNAME/sentiment-analysis-nlp.git
cd sentiment-analysis-nlp
pip install -r requirements.txt

# Run approaches 1-3 (local)
python sentiment_project.py

# Run BERT fine-tuning (Google Colab + GPU recommended)
# Upload bert_finetuning.py to Colab and run
```

---

## BERT Training Curve

```
Epoch 1: Loss 0.4815  Train Acc 0.754
Epoch 2: Loss 0.2319  Train Acc 0.918  ← 16% jump — transfer learning
Epoch 3: Loss 0.1131  Train Acc 0.968
Test Accuracy: 0.908
```

The epoch 2 jump from 75% to 92% is the signature of transfer learning —
110M pre-trained parameters just needed fine-tuning direction.
