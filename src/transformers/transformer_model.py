import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=512):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


class _TransformerDecoderWrapper(nn.Module):
    """Wraps nn.TransformerDecoder to expose .step(tok, state, enc_out, src_mask) for src/decode.py."""

    def __init__(self, tgt_vocab, d_model, nhead, num_layers, dim_feedforward, dropout, pad_id=0):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(tgt_vocab, d_model, padding_idx=pad_id)
        self.pos = PositionalEncoding(d_model, dropout)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers, norm=nn.LayerNorm(d_model))
        self.fc = nn.Linear(d_model, tgt_vocab)

    def decode_seq(self, tgt_in, memory, src_pad_mask, tgt_pad_mask=None):
        t_len = tgt_in.size(1)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(t_len, device=tgt_in.device, dtype=torch.bool)
        x = self.pos(self.embedding(tgt_in) * math.sqrt(self.d_model))
        out = self.decoder(
            x, memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=src_pad_mask,
        )
        return self.fc(out)

    def step(self, tok, state, enc_out, src_mask):
        # ponytail: recomputes prefix without KV-cache; keeps decode.py shared with RNN
        prefix = tok.unsqueeze(1) if state is None else torch.cat([state, tok.unsqueeze(1)], dim=1)
        logits = self.decode_seq(prefix, enc_out, src_mask)[:, -1, :]
        return logits, prefix, None


class TransformerSeq2Seq(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=256, nhead=4, num_layers=3, dim_feedforward=512, dropout=0.2, pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.d_model = d_model
        self.src_emb = nn.Embedding(src_vocab, d_model, padding_idx=pad_id)
        self.src_pos = PositionalEncoding(d_model, dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, norm=nn.LayerNorm(d_model))
        self.decoder = _TransformerDecoderWrapper(
            tgt_vocab, d_model, nhead, num_layers, dim_feedforward, dropout, pad_id
        )
        self._init_weights()

    def _init_weights(self):
        for emb in (self.src_emb, self.decoder.embedding):
            nn.init.normal_(emb.weight, mean=0.0, std=self.d_model ** -0.5)
            nn.init.constant_(emb.weight[self.pad_id], 0.0)
        for p in self.parameters():
            if p.dim() > 1 and p is not self.src_emb.weight and p is not self.decoder.embedding.weight:
                nn.init.xavier_uniform_(p)

    def encode(self, src, src_lens=None):
        src_pad_mask = src == self.pad_id
        x = self.src_pos(self.src_emb(src) * math.sqrt(self.d_model))
        memory = self.encoder(x, src_key_padding_mask=src_pad_mask)
        return memory, None, src_pad_mask

    def forward(self, src, src_lens, tgt, teacher_forcing_ratio=1.0):
        memory, _, src_pad_mask = self.encode(src, src_lens)
        tgt_in = tgt[:, :-1]
        tgt_pad_mask = tgt_in == self.pad_id
        return self.decoder.decode_seq(tgt_in, memory, src_pad_mask, tgt_pad_mask)


if __name__ == "__main__":
    src = torch.tensor([[4, 5, 6, 0], [7, 8, 0, 0]])
    src_lens = torch.tensor([3, 2])
    tgt = torch.tensor([[2, 9, 10, 3], [2, 11, 3, 0]])
    m = TransformerSeq2Seq(20, 25, d_model=32, nhead=4, num_layers=2, dim_feedforward=64)
    out = m(src, src_lens, tgt)
    assert out.shape == (2, 3, 25)
    print("TransformerSeq2Seq check OK")
