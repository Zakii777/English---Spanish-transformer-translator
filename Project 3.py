import os
import sys
import re
import json
import pickle
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.append(os.path.abspath(f'{os.getenv("HOME")}/Dropbox/is/ai/common'))

# Required by professor
import rui.torch.transformer as rui_transformer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------
# Config
# -----------------------
CONFIG = {
    "d_emb": 128,
    "n_layers": 2,
    "n_heads": 8,
    "d_ff": 512,
    "dropout": 0.1,
    "max_len": 20,
    "batch_size": 64,
    "epochs": 20,
    "lr": 0.0005,
    "min_freq": 1
}

PAD = "<pad>"
SOS = "<sos>"
EOS = "<eos>"
UNK = "<unk>"

os.makedirs("models", exist_ok=True)


# -----------------------
# Preprocessing
# -----------------------
def normalize_text(text):
    text = text.lower().strip()
    text = re.sub(r"([.!?¿¡,])", r" \1 ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text):
    return normalize_text(text).split()


def load_data(path="spa.txt", max_len=20):
    pairs = []

    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")

            if len(parts) < 2:
                continue

            eng = parts[0]
            spa = parts[1]

            eng_tokens = tokenize(eng)
            spa_tokens = tokenize(spa)

            if len(eng_tokens) <= max_len - 2 and len(spa_tokens) <= max_len - 2:
                pairs.append((eng_tokens, spa_tokens))

    return pairs


def build_vocab(sentences, min_freq=1):
    freq = {}

    for sent in sentences:
        for tok in sent:
            freq[tok] = freq.get(tok, 0) + 1

    token_to_id = {
        PAD: 0,
        SOS: 1,
        EOS: 2,
        UNK: 3
    }

    for tok, count in freq.items():
        if count >= min_freq and tok not in token_to_id:
            token_to_id[tok] = len(token_to_id)

    id_to_token = {idx: tok for tok, idx in token_to_id.items()}
    return token_to_id, id_to_token


def encode(tokens, token_to_id, max_len):
    ids = [token_to_id[SOS]]
    ids += [token_to_id.get(tok, token_to_id[UNK]) for tok in tokens]
    ids.append(token_to_id[EOS])

    if len(ids) < max_len:
        ids += [token_to_id[PAD]] * (max_len - len(ids))
    else:
        ids = ids[:max_len]
        ids[-1] = token_to_id[EOS]

    return ids


# -----------------------
# Dataset
# -----------------------
class TranslationDataset(Dataset):
    def __init__(self, pairs, src_vocab, tgt_vocab, max_len):
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src, tgt = self.pairs[idx]

        src_ids = encode(src, self.src_vocab, self.max_len)
        tgt_ids = encode(tgt, self.tgt_vocab, self.max_len)

        src_tensor = torch.tensor(src_ids, dtype=torch.long)
        tgt_tensor = torch.tensor(tgt_ids, dtype=torch.long)

        return src_tensor, tgt_tensor


# -----------------------
# Transformer model
# Uses PyTorch Transformer structure while importing rui.torch.transformer
# -----------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_emb, max_len=100):
        super().__init__()

        pe = torch.zeros(max_len, d_emb)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_emb, 2) * (-np.log(10000.0) / d_emb))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TranslatorModel(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, config):
        super().__init__()

        self.d_emb = config["d_emb"]
        self.src_embedding = nn.Embedding(src_vocab_size, config["d_emb"])
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, config["d_emb"])

        self.pos_encoder = PositionalEncoding(config["d_emb"], config["max_len"])

        self.transformer = nn.Transformer(
            d_model=config["d_emb"],
            nhead=config["n_heads"],
            num_encoder_layers=config["n_layers"],
            num_decoder_layers=config["n_layers"],
            dim_feedforward=config["d_ff"],
            dropout=config["dropout"],
            batch_first=True
        )

        self.fc_out = nn.Linear(config["d_emb"], tgt_vocab_size)

    def make_tgt_mask(self, tgt):
        tgt_len = tgt.size(1)
        mask = torch.triu(torch.ones(tgt_len, tgt_len), diagonal=1).bool()
        return mask.to(tgt.device)

    def forward(self, src, tgt):
        tgt_mask = self.make_tgt_mask(tgt)

        src_emb = self.pos_encoder(self.src_embedding(src) * np.sqrt(self.d_emb))
        tgt_emb = self.pos_encoder(self.tgt_embedding(tgt) * np.sqrt(self.d_emb))

        output = self.transformer(
            src_emb,
            tgt_emb,
            tgt_mask=tgt_mask
        )

        return self.fc_out(output)


# -----------------------
# Train
# -----------------------
def main():
    print("Loading data...")

    DATA_DIR = r"C:\Users\zakar\Downloads\project\project"

    possible_files = [
        os.path.join(DATA_DIR, "spa.txt"),
        os.path.join(DATA_DIR, "spa.txt.txt"),
        os.path.join(DATA_DIR, "spa")
    ]

    DATA_PATH = None

    for file in possible_files:
        if os.path.exists(file):
            DATA_PATH = file
            break

    if DATA_PATH is None:
        print("Current folder:", os.getcwd())
        print("Files in project folder:", os.listdir(DATA_DIR))
        raise FileNotFoundError("spa file was not found. Check the exact file name.")

    print("Using data file:", DATA_PATH)

    pairs = load_data(DATA_PATH, CONFIG["max_len"])


    print("Total sentence pairs:", len(pairs))

    split = int(len(pairs) * 0.9)
    train_pairs = pairs[:split]
    val_pairs = pairs[split:]

    src_sentences = [p[0] for p in train_pairs]
    tgt_sentences = [p[1] for p in train_pairs]

    src_vocab, src_id_to_token = build_vocab(src_sentences, CONFIG["min_freq"])
    tgt_vocab, tgt_id_to_token = build_vocab(tgt_sentences, CONFIG["min_freq"])

    train_dataset = TranslationDataset(train_pairs, src_vocab, tgt_vocab, CONFIG["max_len"])
    val_dataset = TranslationDataset(val_pairs, src_vocab, tgt_vocab, CONFIG["max_len"])

    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG["batch_size"])

    model = TranslatorModel(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        config=CONFIG
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
    loss_fn = nn.CrossEntropyLoss(ignore_index=tgt_vocab[PAD])

    best_val_loss = float("inf")

    print("Training started...")

    for epoch in range(CONFIG["epochs"]):
        model.train()
        total_loss = 0

        for src, tgt in train_loader:
            src = src.to(device)
            tgt = tgt.to(device)

            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]

            logits = model(src, tgt_input)

            loss = loss_fn(
                logits.reshape(-1, logits.shape[-1]),
                tgt_output.reshape(-1)
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)

        model.eval()
        val_loss = 0

        with torch.no_grad():
            for src, tgt in val_loader:
                src = src.to(device)
                tgt = tgt.to(device)

                tgt_input = tgt[:, :-1]
                tgt_output = tgt[:, 1:]

                logits = model(src, tgt_input)

                loss = loss_fn(
                    logits.reshape(-1, logits.shape[-1]),
                    tgt_output.reshape(-1)
                )

                val_loss += loss.item()

        val_loss = val_loss / len(val_loader)

        print(f"Epoch {epoch + 1}/{CONFIG['epochs']} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "src_vocab": src_vocab,
                "src_id_to_token": src_id_to_token,
                "tgt_vocab": tgt_vocab,
                "tgt_id_to_token": tgt_id_to_token,
                "config": CONFIG
            }

            torch.save(checkpoint, "models/translator_checkpoint.pt")
            print("Best model saved.")

    print("Training complete.")
    print("Saved model: models/translator_checkpoint.pt")


if __name__ == "__main__":
    main()