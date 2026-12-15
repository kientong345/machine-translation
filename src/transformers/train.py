import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from data import PAD_ID, load_config, prepare_data
from train import set_seed
from transformer_model import TransformerSeq2Seq

DEFAULT_TCFG = {
    "d_model": 256,
    "nhead": 4,
    "num_layers": 3,
    "dim_feedforward": 512,
    "dropout": 0.3,
    "lr": 0.0007,
    "weight_decay": 0.0001,
    "warmup_steps": 1000,
    "label_smoothing": 0.1,
    "epochs": 25,
}


def train_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, clip):
    model.train()
    use_amp = device.type == "cuda"
    total_loss, n_batches = 0.0, 0
    for src, src_lens, tgt in loader:
        src, src_lens, tgt = src.to(device), src_lens.to(device), tgt.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(src, src_lens, tgt)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def val_epoch(model, loader, criterion, device):
    model.eval()
    use_amp = device.type == "cuda"
    total_loss, n_batches = 0.0, 0
    for src, src_lens, tgt in loader:
        src, src_lens, tgt = src.to(device), src_lens.to(device), tgt.to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(src, src_lens, tgt)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tcfg = {**DEFAULT_TCFG, **cfg.get("transformer", {})}
    tr_cfg = cfg["train"]

    set_seed(tr_cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loaders, _, sp_en, sp_vi = prepare_data(args.config, print_stats=False)
    model = TransformerSeq2Seq(
        sp_en.get_piece_size(), sp_vi.get_piece_size(),
        d_model=tcfg["d_model"], nhead=tcfg["nhead"], num_layers=tcfg["num_layers"],
        dim_feedforward=tcfg["dim_feedforward"], dropout=tcfg["dropout"], pad_id=PAD_ID,
    ).to(device)

    epochs = tcfg.get("epochs", tr_cfg["epochs"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tcfg["lr"], betas=(0.9, 0.98), eps=1e-9, weight_decay=tcfg.get("weight_decay", 0.0001)
    )
    total_steps = max(epochs * len(loaders["train"]), 1)
    warmup = min(max(tcfg["warmup_steps"], 1), total_steps)

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=tcfg["label_smoothing"])

    out_dir = Path(tr_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "transformer_best.pt"

    best_val = float("inf")
    total_time = 0.0
    print(f"\n=== Training transformer ({tcfg['num_layers']}L, d={tcfg['d_model']}, h={tcfg['nhead']}, Pre-LN) on {device} ===")
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        tr_loss = train_epoch(model, loaders["train"], criterion, optimizer, scheduler, scaler, device, tr_cfg["clip"])
        va_loss = val_epoch(model, loaders["val"], criterion, device)
        dt = time.perf_counter() - t0
        total_time += dt
        mark = ""
        if va_loss < best_val:
            best_val = va_loss
            torch.save(
                {"model_state": model.state_dict(), "tcfg": tcfg, "config": cfg, "train_time_sec": total_time},
                ckpt_path,
            )
            mark = " *"
        print(f"Epoch {epoch:02d}/{epochs} | train={tr_loss:.4f} | val={va_loss:.4f} | {dt:.1f}s{mark}")

    print(f"Done. Total train time: {total_time:.1f}s ({total_time / epochs:.1f}s/epoch) | Best val={best_val:.4f}")


if __name__ == "__main__":
    main()
