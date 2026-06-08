"""
sentiment_project.py
--------------------
Sentiment analysis on SST-2 comparing three approaches:
  1. TF-IDF + Logistic Regression  (75.4%)
  2. LSTM with random embeddings   (71.8%)
  3. LSTM + GloVe pre-trained      (80.7%)

Usage:
    python sentiment_project.py

Note: For BERT fine-tuning (90.8%) see bert_finetuning.py (requires GPU)
"""

import os
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import re
import warnings
warnings.filterwarnings("ignore")

RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ── 1. LOAD DATA ──────────────────────────────────────────────
print("=" * 60)
print("SENTIMENT ANALYSIS — NLP PROGRESSION")
print("=" * 60)

print("\nLoading SST-2 dataset...")
df = pd.read_csv(
    "https://raw.githubusercontent.com/clairett/pytorch-sentiment-classification/master/data/SST2/train.tsv",
    delimiter="\t", header=None, names=["text", "label"]
)
print(f"Samples: {len(df)}  |  Labels: {df['label'].value_counts().to_dict()}")

# ── 2. PREPROCESSING ──────────────────────────────────────────
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean"] = df["text"].apply(clean_text)

train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=RANDOM_SEED, stratify=df["label"]
)
y_train = train_df["label"].values
y_test  = test_df["label"].values
print(f"Train: {len(train_df)}  Test: {len(test_df)}")

# ── 3. APPROACH 1: TF-IDF + LOGISTIC REGRESSION ──────────────
print("\n" + "=" * 60)
print("APPROACH 1: TF-IDF + Logistic Regression")
print("=" * 60)

tfidf = TfidfVectorizer(
    max_features=20000, ngram_range=(1, 2),
    stop_words="english", min_df=2
)
X_train_tfidf = tfidf.fit_transform(train_df["clean"])
X_test_tfidf  = tfidf.transform(test_df["clean"])

lr = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
lr.fit(X_train_tfidf, y_train)
y_pred    = lr.predict(X_test_tfidf)
tfidf_acc = accuracy_score(y_test, y_pred)

print(f"Test Accuracy: {tfidf_acc:.4f}")
print(classification_report(y_test, y_pred, target_names=["negative", "positive"]))

# ── 4. VOCABULARY FOR LSTM ────────────────────────────────────
PAD_IDX, UNK_IDX = 0, 1
word_counts = Counter(" ".join(train_df["clean"]).split())
vocab = {"<PAD>": PAD_IDX, "<UNK>": UNK_IDX}
for word, count in word_counts.items():
    if count >= 2:
        vocab[word] = len(vocab)
print(f"Vocabulary size: {len(vocab):,}")

MAX_LEN = 64

def text_to_indices(text, vocab, max_len=MAX_LEN):
    return [vocab.get(w, UNK_IDX) for w in text.split()[:max_len]]

class SSTDataset(Dataset):
    def __init__(self, texts, labels):
        self.data   = [torch.tensor(text_to_indices(t, vocab), dtype=torch.long)
                       for t in texts]
        self.labels = torch.tensor(labels, dtype=torch.float)
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx], self.labels[idx]

def collate_fn(batch):
    seqs, labels = zip(*batch)
    return pad_sequence(seqs, batch_first=True, padding_value=0), torch.stack(labels)

train_ds     = SSTDataset(train_df["clean"].tolist(), y_train.tolist())
test_ds      = SSTDataset(test_df["clean"].tolist(),  y_test.tolist())
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True,  collate_fn=collate_fn)
test_loader  = DataLoader(test_ds,  batch_size=64, shuffle=False, collate_fn=collate_fn)

# ── 5. LSTM MODEL ─────────────────────────────────────────────
class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim,
                 num_layers=2, dropout=0.4, embedding_matrix=None, freeze=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if embedding_matrix is not None:
            self.embedding.weight = nn.Parameter(
                torch.FloatTensor(embedding_matrix),
                requires_grad=not freeze
            )
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, dropout=dropout, bidirectional=True
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        emb       = self.embedding(x)
        _, (h, _) = self.lstm(emb)
        final     = torch.cat([h[-2], h[-1]], dim=1)
        return self.classifier(final)

def train_evaluate(model, train_loader, test_loader, epochs=5, lr=0.001, label="Model"):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss, correct = 0, 0
        for X_b, y_b in train_loader:
            pred  = model(X_b).squeeze(1)
            loss  = criterion(pred, y_b)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            correct    += ((torch.sigmoid(pred) >= 0.5).float() == y_b).sum().item()
        train_acc = correct / len(train_loader.dataset)
        print(f"  Epoch {epoch+1}/{epochs}  Loss: {total_loss/len(train_loader):.4f}  Train Acc: {train_acc:.4f}")

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_b, y_b in test_loader:
            pred = (torch.sigmoid(model(X_b).squeeze(1)) >= 0.5).float()
            all_preds.extend(pred.tolist())
            all_labels.extend(y_b.tolist())

    test_acc = accuracy_score(all_labels, all_preds)
    print(f"\n{label} Test Accuracy: {test_acc:.4f}")
    print(classification_report(all_labels, all_preds, target_names=["negative", "positive"]))
    return test_acc

# ── 6. APPROACH 2: LSTM RANDOM EMBEDDINGS ─────────────────────
print("\n" + "=" * 60)
print("APPROACH 2: LSTM (random embeddings)")
print("=" * 60)

lstm_model = SentimentLSTM(len(vocab), embed_dim=128, hidden_dim=256)
print(f"Parameters: {sum(p.numel() for p in lstm_model.parameters()):,}")
lstm_acc = train_evaluate(lstm_model, train_loader, test_loader,
                           epochs=5, label="LSTM (random embeddings)")

# ── 7. APPROACH 3: LSTM + GLOVE ───────────────────────────────
print("\n" + "=" * 60)
print("APPROACH 3: LSTM + Pre-trained GloVe")
print("=" * 60)

try:
    import gensim.downloader as api
    print("Loading GloVe embeddings (glove-wiki-gigaword-100, ~130MB)...")
    glove     = api.load("glove-wiki-gigaword-100")
    EMBED_DIM = 100

    embedding_matrix = np.zeros((len(vocab), EMBED_DIM))
    found = 0
    for word, idx in vocab.items():
        if word in glove:
            embedding_matrix[idx] = glove[word]
            found += 1
        else:
            embedding_matrix[idx] = np.random.normal(0, 0.1, EMBED_DIM)
    print(f"GloVe coverage: {found}/{len(vocab)} ({found/len(vocab)*100:.1f}%)")

    glove_model = SentimentLSTM(
        len(vocab), embed_dim=EMBED_DIM, hidden_dim=256,
        embedding_matrix=embedding_matrix, freeze=False
    )
    print(f"Parameters: {sum(p.numel() for p in glove_model.parameters()):,}")
    glove_acc = train_evaluate(glove_model, train_loader, test_loader,
                                epochs=5, label="LSTM + GloVe")
except Exception as e:
    print(f"GloVe loading failed: {e}")
    glove_acc = None

# ── 8. FINAL SUMMARY ──────────────────────────────────────────
print("\n" + "=" * 60)
print("FINAL RESULTS SUMMARY")
print("=" * 60)

results = {
    "TF-IDF + Logistic Regression": tfidf_acc,
    "LSTM (random embeddings)":     lstm_acc,
}
if glove_acc:
    results["LSTM + GloVe (pre-trained)"] = glove_acc
results["BERT fine-tuned (Colab GPU)"] = 0.908  # from separate run

for name, acc in results.items():
    bar = "█" * int(acc * 40)
    print(f"  {name:35} {acc:.4f}  {bar}")

print("\nFor BERT fine-tuning (90.8%) run: python bert_finetuning.py (requires GPU)")
