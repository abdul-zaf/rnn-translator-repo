"""
Seq2Seq RNN Translation Model  ─  v2
─────────────────────────────────────────────────────────────────────────────
New in v2:
  • Loads any Kaggle/Tatoeba TSV dataset  (any language pair)
  • Bahdanau Attention  (AttentionDecoder)
  • Beam Search decoding
  • Checkpointing  (save / resume training)
  • Auto GPU/CPU detection

Imports: torch, torch.nn, torch.nn.functional, random, time, os, json (stdlib)
─────────────────────────────────────────────────────────────────────────────
Kaggle dataset setup
─────────────────────────────────────────────────────────────────────────────
1. Download any Tatoeba/Anki pair from Kaggle, e.g.:
     https://www.kaggle.com/datasets/lonnieqin/english-to-french-translation
2. The file should be a TSV with two columns:  <source>\t<target>
3. Run:
     python rnn_translation_v2.py --data fra.txt --src_col 0 --tgt_col 1
─────────────────────────────────────────────────────────────────────────────
"""

import os
import json
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

# ──────────────────────────────────────────────
# CONFIG  (edit these or pass via CLI args)
# ──────────────────────────────────────────────
DEFAULT_CONFIG = {
    "data_file"   : "en-fr.csv",          # path to TSV file; None = use built-in demo data
    "src_col"     : 0,             # column index for source language
    "tgt_col"     : 1,             # column index for target language
    "max_pairs"   : 10_000,        # cap dataset size (set higher for big files)
    "max_len"     : 12,            # skip sentences longer than this many words
    "embed_size"  : 128,
    "hidden_size" : 256,
    "epochs"      : 8_000,
    "lr"          : 0.005,
    "print_every" : 1_000,
    "beam_width"  : 3,
    "checkpoint"  : "checkpoint.pt",  # save/load path
}

SOS, EOS, UNK = "<SOS>", "<EOS>", "<UNK>"

# ──────────────────────────────────────────────
# 1. BUILT-IN DEMO DATA  (used when no file given)
# ──────────────────────────────────────────────
DEMO_PAIRS = [
    ("hello","bonjour"),("goodbye","au revoir"),("thank you","merci"),
    ("please","s'il vous plaît"),("yes","oui"),("no","non"),
    ("good morning","bonjour"),("good night","bonne nuit"),
    ("how are you","comment allez vous"),("i am fine","je vais bien"),
    ("what is your name","quel est votre nom"),("my name is john","mon nom est john"),
    ("i love you","je t'aime"),("where is the bathroom","où sont les toilettes"),
    ("i am hungry","j'ai faim"),("i am tired","je suis fatigué"),
    ("the cat is small","le chat est petit"),("the dog is big","le chien est grand"),
    ("i want water","je veux de l'eau"),("the sky is blue","le ciel est bleu"),
    ("i like music","j'aime la musique"),("she is happy","elle est heureuse"),
    ("he is sad","il est triste"),("we are friends","nous sommes amis"),
    ("the book is interesting","le livre est intéressant"),
    ("i speak english","je parle anglais"),
    ("do you speak french","parlez vous français"),
    ("i do not understand","je ne comprends pas"),
    ("can you help me","pouvez vous m'aider"),("i am lost","je suis perdu"),
]

# ──────────────────────────────────────────────
# 2. DATA LOADING
# ──────────────────────────────────────────────
def load_pairs(filepath, src_col=0, tgt_col=1, max_pairs=10_000, max_len=20):
    """Load TSV/tab-delimited file from Kaggle/Tatoeba."""
    pairs = []
    with open(filepath, encoding="utf-8") as f:
        next(f)
        for line in f:
            parts = line.strip().split(",")
            if len(parts) <= max(src_col, tgt_col):
                continue
            src = parts[src_col].lower().strip()
            tgt = parts[tgt_col].lower().strip()
            # skip overly long sentences
            if len(src.split()) > max_len or len(tgt.split()) > max_len:
                continue
            pairs.append((src, tgt))
            if len(pairs) >= max_pairs:
                break
    return pairs

# 3. VOCABULARY
class Vocab:
    def __init__(self):
        self.word2idx = {SOS: 0, EOS: 1, UNK: 2}
        self.idx2word = {0: SOS, 1: EOS, 2: UNK}
        self.n_words = 3

    def add_sentence(self, sentence):
        for word in sentence.split():
            if word not in self.word2idx:
                self.word2idx[word] = self.n_words
                self.idx2word[self.n_words] = word
                self.n_words += 1

    def to_dict(self):
        return {"word2idx": self.word2idx, "idx2word": {int(k): v for k, v in self.idx2word.items()}, "n_words": self.n_words}

    @classmethod
    def from_dict(cls, d):
        v = cls()
        v.word2idx = d["word2idx"]
        v.idx2word = {int(k): v2 for k, v2 in d["idx2word"].items()}
        v.n_words = d["n_words"]
        return v

def build_vocabs(pairs):
    src_vocab, tgt_vocab = Vocab(), Vocab()
    for src, tgt in pairs:
        src_vocab.add_sentence(src)
        tgt_vocab.add_sentence(tgt)
    return src_vocab, tgt_vocab

def sentence_to_tensor(vocab, sentence, device):
    idxs = [vocab.word2idx.get(w, vocab.word2idx[UNK]) for w in sentence.split()]
    idxs.append(vocab.word2idx[EOS])
    return torch.tensor(idxs, dtype=torch.long, device=device).unsqueeze(1)

# 4. MODEL  — Encoder + Attention Decoder
class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        self.gru = nn.GRU(embed_size, hidden_size, batch_first=False)

    def forward(self, x):
        # x: (seq_len, 1)
        embedded = self.embedding(x)           # (seq, 1, embed)
        outputs, hidden = self.gru(embedded)   # outputs: (seq, 1, hidden)
        return outputs, hidden                 # keep all encoder outputs for attention


class AttentionDecoder(nn.Module):
    """Bahdanau-style additive attention decoder."""
    def __init__(self, vocab_size, embed_size, hidden_size, max_len=20):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding  = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        self.attn_W     = nn.Linear(hidden_size, hidden_size)   # score encoder outputs
        self.attn_U     = nn.Linear(hidden_size, hidden_size)   # score decoder hidden
        self.attn_v     = nn.Linear(hidden_size, 1)             # collapse to scalar
        self.gru        = nn.GRU(embed_size + hidden_size, hidden_size)
        self.fc         = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden, encoder_outputs):
        """
        x               : (1,)         current decoder token
        hidden          : (1, 1, H)    decoder hidden state
        encoder_outputs : (src_len, 1, H)
        """
        embedded = self.embedding(x.unsqueeze(0))   # (1, 1, embed)

        # attention score 
        # hidden: (1,1,H) → (src_len,1,H) via broadcast
        src_len = encoder_outputs.size(0)
        h_expand = hidden.expand(src_len, -1, -1)       # (src_len, 1, H)
        score = self.attn_v(
            torch.tanh(self.attn_W(encoder_outputs) + self.attn_U(h_expand))
        )                                                # (src_len, 1, 1)
        attn_weights = F.softmax(score, dim=0)           # (src_len, 1, 1)

        # scontext vector 
        context = (attn_weights * encoder_outputs).sum(0, keepdim=True)  # (1, 1, H)

        # GRU step 
        gru_input = torch.cat([embedded, context], dim=2)   # (1, 1, embed+H)
        out, hidden = self.gru(gru_input, hidden)            # (1, 1, H)
        pred = self.fc(out.squeeze(0))                       # (1, vocab)
        return pred, hidden, attn_weights.squeeze()

# 5. CHECKPOINTING
def save_checkpoint(path, encoder, decoder, enc_opt, dec_opt,
                    epoch, src_vocab, tgt_vocab, config):
    torch.save({
        "epoch"       : epoch,
        "encoder"     : encoder.state_dict(),
        "decoder"     : decoder.state_dict(),
        "enc_opt"     : enc_opt.state_dict(),
        "dec_opt"     : dec_opt.state_dict(),
        "src_vocab"   : src_vocab.to_dict(),
        "tgt_vocab"   : tgt_vocab.to_dict(),
        "config"      : config,
    }, path)
    print(f"  ✓ Checkpoint saved → {path}")

def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device)
    cfg  = ckpt["config"]
    src_vocab = Vocab.from_dict(ckpt["src_vocab"])
    tgt_vocab = Vocab.from_dict(ckpt["tgt_vocab"])
    encoder = Encoder(src_vocab.n_words, cfg["embed_size"], cfg["hidden_size"]).to(device)
    decoder = AttentionDecoder(tgt_vocab.n_words, cfg["embed_size"], cfg["hidden_size"]).to(device)
    encoder.load_state_dict(ckpt["encoder"])
    decoder.load_state_dict(ckpt["decoder"])
    enc_opt = torch.optim.Adam(encoder.parameters(), lr=cfg["lr"])
    dec_opt = torch.optim.Adam(decoder.parameters(), lr=cfg["lr"])
    enc_opt.load_state_dict(ckpt["enc_opt"])
    dec_opt.load_state_dict(ckpt["dec_opt"])
    print(f"  ✓ Checkpoint loaded from {path}  (epoch {ckpt['epoch']})")
    return encoder, decoder, enc_opt, dec_opt, src_vocab, tgt_vocab, ckpt["epoch"], cfg

# 6. TRAINING
def train_step(src_tensor, tgt_tensor, encoder, decoder,
               enc_opt, dec_opt, criterion, tgt_vocab, device,
               teacher_forcing_ratio=0.5):
    enc_opt.zero_grad()
    dec_opt.zero_grad()

    encoder_outputs, hidden = encoder(src_tensor)

    dec_input = torch.tensor([tgt_vocab.word2idx[SOS]], device=device)
    loss = 0

    for t in range(tgt_tensor.size(0)):
        out, hidden, _ = decoder(dec_input, hidden, encoder_outputs)
        loss += criterion(out, tgt_tensor[t])
        use_teacher = random.random() < teacher_forcing_ratio
        dec_input = tgt_tensor[t] if use_teacher else out.argmax(1)

    loss.backward()
    nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(decoder.parameters()), 1.0)
    enc_opt.step()
    dec_opt.step()
    return loss.item() / tgt_tensor.size(0)


def train(pairs, src_vocab, tgt_vocab, encoder, decoder, device, cfg,
          start_epoch=0, enc_opt=None, dec_opt=None):

    if enc_opt is None:
        enc_opt = torch.optim.Adam(encoder.parameters(), lr=cfg["lr"])
    if dec_opt is None:
        dec_opt = torch.optim.Adam(decoder.parameters(), lr=cfg["lr"])
    criterion = nn.CrossEntropyLoss()

    epochs      = cfg["epochs"]
    print_every = cfg["print_every"]
    ckpt_path   = cfg["checkpoint"]

    print(f"\n{'─'*55}")
    print(f"  Training  (epochs {start_epoch+1}–{epochs}, {len(pairs)} pairs)")
    print(f"{'─'*55}")

    total_loss = 0
    t0 = time.time()

    for epoch in range(start_epoch + 1, epochs + 1):
        src, tgt = random.choice(pairs)
        src_t = sentence_to_tensor(src_vocab, src, device)
        tgt_t = sentence_to_tensor(tgt_vocab, tgt, device)
        loss = train_step(src_t, tgt_t, encoder, decoder,
                          enc_opt, dec_opt, criterion, tgt_vocab, device)
        total_loss += loss

        if epoch % print_every == 0:
            avg = total_loss / print_every
            elapsed = time.time() - t0
            print(f"  Epoch {epoch:>6} | Loss: {avg:.4f} | {elapsed:.1f}s")
            total_loss = 0
            save_checkpoint(ckpt_path, encoder, decoder, enc_opt, dec_opt,
                            epoch, src_vocab, tgt_vocab, cfg)

    print(f"{'─'*55}")
    print(f"  Done in {time.time()-t0:.1f}s\n")


# 7. INFERENCE  — Greedy + Beam Search
def translate_greedy(sentence, encoder, decoder, src_vocab, tgt_vocab, device, max_len=20):
    encoder.eval(); decoder.eval()
    with torch.no_grad():
        src_t = sentence_to_tensor(src_vocab, sentence.lower(), device)
        enc_out, hidden = encoder(src_t)
        dec_input = torch.tensor([tgt_vocab.word2idx[SOS]], device=device)
        words = []
        for _ in range(max_len):
            out, hidden, _ = decoder(dec_input, hidden, enc_out)
            top = out.argmax(1).item()
            if top == tgt_vocab.word2idx[EOS]:
                break
            words.append(tgt_vocab.idx2word.get(top, UNK))
            dec_input = torch.tensor([top], device=device)
    return " ".join(words)


def translate_beam(sentence, encoder, decoder, src_vocab, tgt_vocab,
                   device, max_len=20, beam_width=3):
    """Beam search decoding. Returns best hypothesis."""
    encoder.eval(); decoder.eval()
    with torch.no_grad():
        src_t = sentence_to_tensor(src_vocab, sentence.lower(), device)
        enc_out, hidden = encoder(src_t)

        sos = tgt_vocab.word2idx[SOS]
        eos = tgt_vocab.word2idx[EOS]

        # beam: list of (log_prob, token_ids, hidden)
        beams = [(0.0, [sos], hidden)]
        completed = []

        for _ in range(max_len):
            candidates = []
            for log_prob, tokens, h in beams:
                last = torch.tensor([tokens[-1]], device=device)
                out, new_h, _ = decoder(last, h, enc_out)
                log_probs = F.log_softmax(out, dim=1).squeeze(0)  # (vocab,)
                topk_lp, topk_idx = log_probs.topk(beam_width)
                for lp, idx in zip(topk_lp.tolist(), topk_idx.tolist()):
                    candidates.append((log_prob + lp, tokens + [idx], new_h))

            # keep top beam_width by score
            candidates.sort(key=lambda x: x[0], reverse=True)
            beams = []
            for cand in candidates:
                if cand[1][-1] == eos:
                    completed.append(cand)
                else:
                    beams.append(cand)
                if len(beams) == beam_width:
                    break
            if not beams:
                break

        best = max(completed or beams, key=lambda x: x[0])
        tokens = [t for t in best[1][1:] if t != eos]
        return " ".join(tgt_vocab.idx2word.get(t, UNK) for t in tokens)


# 8. MAIN
def parse_args():
    """Minimal arg parser (no argparse needed)."""
    import sys
    cfg = dict(DEFAULT_CONFIG)
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--data"       and i+1 < len(args): cfg["data_file"]   = args[i+1]
        if a == "--src_col"    and i+1 < len(args): cfg["src_col"]     = int(args[i+1])
        if a == "--tgt_col"    and i+1 < len(args): cfg["tgt_col"]     = int(args[i+1])
        if a == "--max_pairs"  and i+1 < len(args): cfg["max_pairs"]   = int(args[i+1])
        if a == "--epochs"     and i+1 < len(args): cfg["epochs"]      = int(args[i+1])
        if a == "--hidden"     and i+1 < len(args): cfg["hidden_size"] = int(args[i+1])
        if a == "--beam"       and i+1 < len(args): cfg["beam_width"]  = int(args[i+1])
        if a == "--checkpoint" and i+1 < len(args): cfg["checkpoint"]  = args[i+1]
        if a == "--resume":                          cfg["resume"]      = True
    return cfg


def main():
    cfg = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")

    # ── Resume from checkpoint? ──────────────
    resume = cfg.get("resume", False)
    if resume and os.path.exists(cfg["checkpoint"]):
        encoder, decoder, enc_opt, dec_opt, src_vocab, tgt_vocab, start_epoch, cfg = \
            load_checkpoint(cfg["checkpoint"], device)
        pairs = DEMO_PAIRS  # reuse demo if no file (checkpoint has vocab already)
        if cfg.get("data_file"):
            pairs = load_pairs(cfg["data_file"], cfg["src_col"],
                               cfg["tgt_col"], cfg["max_pairs"], cfg["max_len"])
    else:
        # Load data 
        if cfg["data_file"]:
            print(f"\n  Loading data from: {cfg['data_file']}")
            pairs = load_pairs(cfg["data_file"], cfg["src_col"],
                               cfg["tgt_col"], cfg["max_pairs"], cfg["max_len"])
            print(f"  Loaded {len(pairs)} pairs")
        else:
            print("\n  No --data file given. Using built-in EN→FR demo data.")
            pairs = DEMO_PAIRS

        src_vocab, tgt_vocab = build_vocabs(pairs)
        print(f"  Vocab sizes — SRC: {src_vocab.n_words}  TGT: {tgt_vocab.n_words}")

        encoder = Encoder(src_vocab.n_words, cfg["embed_size"], cfg["hidden_size"]).to(device)
        decoder = AttentionDecoder(tgt_vocab.n_words, cfg["embed_size"], cfg["hidden_size"]).to(device)
        enc_opt = dec_opt = None
        start_epoch = 0

    enc_params = sum(p.numel() for p in encoder.parameters())
    dec_params = sum(p.numel() for p in decoder.parameters())
    print(f"  Model params — Encoder: {enc_params:,}  Decoder: {dec_params:,}")

    # Train 
    if cfg.get("data_file"):
        pairs = load_pairs(cfg["data_file"], cfg["src_col"],
                           cfg["tgt_col"], cfg["max_pairs"], cfg["max_len"])
    else:
        pairs = DEMO_PAIRS

    train(pairs, src_vocab, tgt_vocab, encoder, decoder, device, cfg,
          start_epoch=start_epoch, enc_opt=enc_opt, dec_opt=dec_opt)

    # Evaluate 
    sample = pairs[:min(10, len(pairs))]
    print("  Sample translations:")
    print(f"  {'Source':<28} {'Expected':<22} {'Greedy':<22} {'Beam'}")
    print(f"  {'─'*28} {'─'*22} {'─'*22} {'─'*20}")
    for src, tgt in sample:
        g = translate_greedy(src, encoder, decoder, src_vocab, tgt_vocab, device)
        b = translate_beam(src, encoder, decoder, src_vocab, tgt_vocab, device,
                           beam_width=cfg["beam_width"])
        print(f"  {src:<28} {tgt:<22} {g:<22} {b}")

    # Interactive loop 
    print(f"\n{'─'*55}")
    print("  Interactive Translator")
    print("  Commands:  :greedy  :beam  :quit")
    print(f"{'─'*55}")
    mode = "beam"
    while True:
        try:
            user = input(f"\n  [{mode}] SRC> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user:
            continue
        if user == ":quit":
            break
        if user == ":greedy":
            mode = "greedy"; print("  → Switched to greedy decoding"); continue
        if user == ":beam":
            mode = "beam";   print("  → Switched to beam search");     continue

        if mode == "beam":
            result = translate_beam(user, encoder, decoder, src_vocab, tgt_vocab,
                                    device, beam_width=cfg["beam_width"])
        else:
            result = translate_greedy(user, encoder, decoder, src_vocab, tgt_vocab, device)
        print(f"  TGT> {result}")

    print("\n  Goodbye!\n")


if __name__ == "__main__":
    main()