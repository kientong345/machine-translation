import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class Encoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_dim, num_layers, dropout, pad_id=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            emb_dim, hidden_dim, num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0, batch_first=True
        )

    def forward(self, src, src_lens):
        emb = self.dropout(self.embedding(src))
        packed = pack_padded_sequence(emb, src_lens.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, (h, c) = self.lstm(packed)
        enc_out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=src.size(1))
        return enc_out, (h, c)


class Attention(nn.Module):
    """
    Alignment score formulas:
    - Bahdanau (additive): score(h_t, h_s) = v^T * tanh(W_q * h_t + W_k * h_s)
    - Luong (general):     score(h_t, h_s) = h_t^T * W_a * h_s
    """

    def __init__(self, hidden_dim, attn_type="bahdanau"):
        super().__init__()
        self.attn_type = attn_type
        if attn_type == "bahdanau":
            self.w_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.w_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.v = nn.Linear(hidden_dim, 1, bias=False)
        elif attn_type == "luong":
            self.w_a = nn.Linear(hidden_dim, hidden_dim, bias=False)
        else:
            raise ValueError(f"Unknown attention type: {attn_type}")

    def forward(self, query, enc_out, src_mask):
        # query: (B, H), enc_out: (B, S, H), src_mask: (B, S) bool (True = valid token)
        if self.attn_type == "bahdanau":
            energy = torch.tanh(self.w_q(query).unsqueeze(1) + self.w_k(enc_out))
            scores = self.v(energy).squeeze(-1)  # (B, S)
        else:
            scores = torch.bmm(self.w_a(query).unsqueeze(1), enc_out.transpose(1, 2)).squeeze(1)

        scores = scores.masked_fill(~src_mask, -1e9)
        weights = F.softmax(scores, dim=-1)  # (B, S)
        context = torch.bmm(weights.unsqueeze(1), enc_out).squeeze(1)  # (B, H)
        return context, weights


class Decoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_dim, num_layers, dropout, attn_type=None, pad_id=0):
        super().__init__()
        self.attn_type = attn_type
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.attn = Attention(hidden_dim, attn_type) if attn_type else None

        lstm_in = emb_dim + hidden_dim if attn_type == "bahdanau" else emb_dim
        self.lstm = nn.LSTM(
            lstm_in, hidden_dim, num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0, batch_first=True
        )
        if attn_type == "bahdanau":
            self.fc = nn.Linear(hidden_dim * 2, vocab_size)
        elif attn_type == "luong":
            self.w_c = nn.Linear(hidden_dim * 2, hidden_dim)
            self.fc = nn.Linear(hidden_dim, vocab_size)
        else:
            self.fc = nn.Linear(hidden_dim, vocab_size)

    def step(self, token, state, enc_out, src_mask):
        # token: (B,)
        emb = self.dropout(self.embedding(token))  # (B, E)
        if self.attn_type == "bahdanau":
            ctx, weights = self.attn(state[0][-1], enc_out, src_mask)
            out, new_state = self.lstm(torch.cat([emb, ctx], dim=-1).unsqueeze(1), state)
            logits = self.fc(torch.cat([out.squeeze(1), ctx], dim=-1))
        elif self.attn_type == "luong":
            out, new_state = self.lstm(emb.unsqueeze(1), state)
            out = out.squeeze(1)
            ctx, weights = self.attn(out, enc_out, src_mask)
            attn_vec = torch.tanh(self.w_c(torch.cat([ctx, out], dim=-1)))
            logits = self.fc(attn_vec)
        else:
            out, new_state = self.lstm(emb.unsqueeze(1), state)
            logits = self.fc(out.squeeze(1))
            weights = None
        return logits, new_state, weights


class Seq2Seq(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, emb_dim, hidden_dim, num_layers, dropout, attn_type=None, pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.tgt_vocab = tgt_vocab
        self.encoder = Encoder(src_vocab, emb_dim, hidden_dim, num_layers, dropout, pad_id)
        self.decoder = Decoder(tgt_vocab, emb_dim, hidden_dim, num_layers, dropout, attn_type, pad_id)

    def encode(self, src, src_lens):
        enc_out, state = self.encoder(src, src_lens)
        src_mask = src != self.pad_id
        return enc_out, state, src_mask

    def forward(self, src, src_lens, tgt, teacher_forcing_ratio=1.0):
        enc_out, state, src_mask = self.encode(src, src_lens)
        bsz, tgt_len = tgt.shape
        outputs = torch.zeros(bsz, tgt_len - 1, self.tgt_vocab, device=src.device)
        tok = tgt[:, 0]
        for t in range(1, tgt_len):
            logits, state, _ = self.decoder.step(tok, state, enc_out, src_mask)
            outputs[:, t - 1] = logits
            use_tf = random.random() < teacher_forcing_ratio
            tok = tgt[:, t] if use_tf else logits.argmax(dim=-1)
        return outputs


if __name__ == "__main__":
    src = torch.tensor([[4, 5, 6, 0], [7, 8, 0, 0]])
    src_lens = torch.tensor([3, 2])
    tgt = torch.tensor([[2, 9, 10, 3], [2, 11, 3, 0]])
    for attn in (None, "bahdanau", "luong"):
        m = Seq2Seq(20, 25, 16, 32, 2, 0.1, attn_type=attn)
        out = m(src, src_lens, tgt)
        assert out.shape == (2, 3, 25)
    print("Model check OK: none, bahdanau, luong")
