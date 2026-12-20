import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sacrebleu
import torch

from data import PAD_ID, load_config, prepare_data
from decode import decode_dataset
from evaluate import eval_by_length
from transformer_model import TransformerSeq2Seq


def load_transformer(ckpt_path, src_vocab, tgt_vocab, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    tcfg = ckpt["tcfg"]
    model = TransformerSeq2Seq(
        src_vocab, tgt_vocab,
        d_model=tcfg["d_model"], nhead=tcfg["nhead"], num_layers=tcfg["num_layers"],
        dim_feedforward=tcfg["dim_feedforward"], dropout=tcfg["dropout"], pad_id=PAD_ID,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt.get("train_time_sec")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["train"]["output_dir"])

    _, splits, sp_en, sp_vi = prepare_data(args.config, print_stats=False)
    test_pairs = splits["test"]
    refs = [vi for _, vi in test_pairs]

    tf_ckpt = out_dir / "transformer_best.pt"
    if not tf_ckpt.exists():
        raise FileNotFoundError(f"{tf_ckpt} not found. Run src/transformers/train.py first.")

    tf_model, tf_train_sec = load_transformer(tf_ckpt, sp_en.get_piece_size(), sp_vi.get_piece_size(), device)
    if tf_train_sec is not None:
        print(f"Transformer train time (to best ckpt): {tf_train_sec:.1f}s")

    max_len = cfg["decode"]["max_decode_len"]
    alpha = cfg["decode"]["length_norm_alpha"]

    print(f"\n=== Transformer Evaluation (n={len(test_pairs)}) ===")
    print(f"{'Strategy':<20} | {'sacreBLEU':>9} | {'Decode (s)':>10} | {'ms/sent':>8}")
    print("-" * 56)
    hyps_cache = {"transformer": {}}
    for label, method, tag in (("greedy", "greedy", "greedy"), ("beam k=5 (ln=True)", "beam", "beam_k5_ln")):
        hyps, dt = decode_dataset(
            tf_model, test_pairs, sp_en, sp_vi, device,
            method=method, beam_size=5, length_norm=True, alpha=alpha, max_len=max_len,
        )
        hyps_cache["transformer"][tag] = hyps
        bleu = sacrebleu.corpus_bleu(hyps, [refs], force=True).score
        print(f"{label:<20} | {bleu:9.2f} | {dt:10.2f} | {dt / len(test_pairs) * 1000:8.1f}")

    tf_out_dir = out_dir / "transformer"
    tf_out_dir.mkdir(parents=True, exist_ok=True)
    eval_by_length({"transformer": tf_model}, test_pairs, sp_en, sp_vi, hyps_cache, 0, tf_out_dir)
    eval_by_length({"transformer": tf_model}, test_pairs, sp_en, sp_vi, hyps_cache, 5, tf_out_dir)


if __name__ == "__main__":
    main()
