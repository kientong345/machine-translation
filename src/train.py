import argparse
from pathlib import Path
import random
import time
import torch
import torch.nn as nn

from data import PAD_ID, load_config, prepare_data
from model import Seq2Seq


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None, clip=1.0):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, n_batches = 0.0, 0
    with torch.set_grad_enabled(is_train):
        for src, src_lens, tgt in loader:
            src, src_lens, tgt = src.to(device), src_lens.to(device), tgt.to(device)
            logits = model(src, src_lens, tgt, teacher_forcing_ratio=1.0)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
            total_loss += loss.item()
            n_batches += 1
    return total_loss / max(n_batches, 1)


def train_model(name, attn_type, cfg, loaders, src_vocab, tgt_vocab, device):
    mcfg, tcfg = cfg["model"], cfg["train"]
    model = Seq2Seq(
        src_vocab, tgt_vocab,
        mcfg["emb_dim"], mcfg["hidden_dim"], mcfg["num_layers"], mcfg["dropout"],
        attn_type=attn_type, pad_id=PAD_ID,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=tcfg["lr"])
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    out_dir = Path(tcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{name}_best.pt"

    best_val = float("inf")
    print(f"\n=== Training {name} (attention={attn_type}) on {device} ===")
    for epoch in range(1, tcfg["epochs"] + 1):
        t0 = time.perf_counter()
        tr_loss = run_epoch(model, loaders["train"], criterion, device, optimizer, tcfg["clip"])
        va_loss = run_epoch(model, loaders["val"], criterion, device)
        dt = time.perf_counter() - t0
        mark = ""
        if va_loss < best_val:
            best_val = va_loss
            torch.save({"model_state": model.state_dict(), "attn_type": attn_type, "config": cfg}, ckpt_path)
            mark = " *"
        print(f"Epoch {epoch:02d}/{tcfg['epochs']} | train={tr_loss:.4f} | val={va_loss:.4f} | {dt:.1f}s{mark}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mode", choices=["baseline", "attention", "both"], default="both")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["train"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loaders, _, sp_en, sp_vi = prepare_data(args.config, print_stats=True)
    src_vocab, tgt_vocab = sp_en.get_piece_size(), sp_vi.get_piece_size()

    if args.mode in ("baseline", "both"):
        train_model("baseline", None, cfg, loaders, src_vocab, tgt_vocab, device)
    if args.mode in ("attention", "both"):
        train_model("attention", cfg["model"]["attention"], cfg, loaders, src_vocab, tgt_vocab, device)


if __name__ == "__main__":
    main()
