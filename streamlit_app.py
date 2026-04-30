import os
import re
import torch
import torch.nn as nn
import numpy as np
import streamlit as st

# ------------------- STREAMLIT PAGE CONFIG -------------------
st.set_page_config(page_title="English to Spanish Translator", page_icon="🌍")

# ------------------- DEVICE -------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PAD = "<pad>"
SOS = "<sos>"
EOS = "<eos>"
UNK = "<unk>"


# ------------------- TEXT PROCESSING -------------------
def normalize_text(text):
    text = text.lower().strip()
    text = re.sub(r"([.!?¿¡,])", r" \1 ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text):
    return normalize_text(text).split()


def encode_sentence(sentence, vocab, max_len):
    tokens = tokenize(sentence)

    ids = [vocab[SOS]]
    ids += [vocab.get(tok, vocab[UNK]) for tok in tokens]
    ids.append(vocab[EOS])

    if len(ids) < max_len:
        ids += [vocab[PAD]] * (max_len - len(ids))
    else:
        ids = ids[:max_len]
        ids[-1] = vocab[EOS]

    return torch.tensor(ids, dtype=torch.long).unsqueeze(0)


# ------------------- MODEL CLASSES -------------------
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
            batch_first=True
        )

        self.fc_out = nn.Linear(config["d_emb"], tgt_vocab_size)

    def make_tgt_mask(self, tgt):
        tgt_len = tgt.size(1)
        return torch.triu(torch.ones(tgt_len, tgt_len), diagonal=1).bool().to(tgt.device)

    def forward(self, src, tgt):
        tgt_mask = self.make_tgt_mask(tgt)

        src_emb = self.pos_encoder(self.src_embedding(src) * np.sqrt(self.d_emb))
        tgt_emb = self.pos_encoder(self.tgt_embedding(tgt) * np.sqrt(self.d_emb))

        output = self.transformer(src_emb, tgt_emb, tgt_mask=tgt_mask)
        return self.fc_out(output)


# ------------------- LOAD MODEL -------------------
@st.cache_resource
def load_model():
    checkpoint_path = os.path.join("models", "translator_checkpoint.pt")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    src_vocab = checkpoint["src_vocab"]
    tgt_vocab = checkpoint["tgt_vocab"]
    tgt_id_to_token = checkpoint["tgt_id_to_token"]
    config = checkpoint["config"]

    model = TranslatorModel(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        config=config
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, src_vocab, tgt_vocab, tgt_id_to_token, config


# ------------------- TRANSLATION FUNCTION -------------------
def translate(sentence, model, src_vocab, tgt_vocab, tgt_id_to_token, config):
    model.eval()

    src = encode_sentence(sentence, src_vocab, config["max_len"]).to(device)
    tgt_ids = [tgt_vocab[SOS]]

    with torch.no_grad():
        for _ in range(config["max_len"]):
            tgt_tensor = torch.tensor(tgt_ids, dtype=torch.long).unsqueeze(0).to(device)

            logits = model(src, tgt_tensor)
            next_id = logits[:, -1, :].argmax(dim=-1).item()

            if next_id == tgt_vocab[EOS]:
                break

            tgt_ids.append(next_id)

    words = []

    for idx in tgt_ids[1:]:
        word = tgt_id_to_token.get(idx, UNK)

        if word not in [PAD, SOS, EOS]:
            words.append(word)

    translation = " ".join(words)

    translation = translation.replace(" .", ".")
    translation = translation.replace(" ,", ",")
    translation = translation.replace(" !", "!")
    translation = translation.replace(" ?", "?")

    return translation


# ------------------- APP INTERFACE -------------------
model, src_vocab, tgt_vocab, tgt_id_to_token, config = load_model()

st.title("English to Spanish Translator")
st.write("This app uses a trained Transformer model to translate English sentences into Spanish.")

sentence = st.text_input("Enter an English sentence:")

if st.button("Translate"):
    if sentence.strip() == "":
        st.warning("Please enter an English sentence.")
    else:
        translation = translate(sentence, model, src_vocab, tgt_vocab, tgt_id_to_token, config)
        st.success(f"Spanish Translation: {translation}")

st.markdown("---")
st.caption("Note: The model works best with short and simple English sentences.")