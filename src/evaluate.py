import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import sacrebleu
import torch

from data import PAD_ID, load_config, prepare_data
from decode import beam_search_decode, decode_dataset, greedy_decode
from model import Seq2Seq


def load_checkpoint(ckpt_path, src_vocab, tgt_vocab, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mcfg = ckpt["config"]["model"]
    model = Seq2Seq(
        src_vocab, tgt_vocab,
        mcfg["emb_dim"], mcfg["hidden_dim"], mcfg["num_layers"], mcfg["dropout"],
        attn_type=ckpt["attn_type"], pad_id=PAD_ID,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def eval_decoding_strategies(model, name, pairs, refs, sp_en, sp_vi, cfg, device, beam_k=5):
    dcfg = cfg["decode"]
    max_len = dcfg["max_decode_len"]
    alpha = dcfg["length_norm_alpha"]

    configs = [("greedy", "greedy", "greedy", 1, False)]
    if name == "attention":
        for k in dcfg["beam_sizes"]:
            for ln in (False, True):
                tag = f"beam_k{k}_ln" if ln else None
                configs.append((f"beam k={k} (ln={ln})", tag, "beam", k, ln))
    elif beam_k > 0:
        configs.append((f"beam k={beam_k} (ln=True)", f"beam_k{beam_k}_ln", "beam", beam_k, True))

    print(f"\n=== Decoding Comparison ({name}, n={len(pairs)}) ===")
    print(f"{'Strategy':<24} | {'sacreBLEU':>9} | {'Time (s)':>8} | {'ms/sent':>8}")
    print("-" * 58)
    cached_hyps = {}
    for label, tag, method, k, ln in configs:
        hyps, dt = decode_dataset(
            model, pairs, sp_en, sp_vi, device,
            method=method, beam_size=k, length_norm=ln, alpha=alpha, max_len=max_len,
        )
        if tag:
            cached_hyps[tag] = hyps
        bleu = sacrebleu.corpus_bleu(hyps, [refs], force=True).score
        print(f"{label:<24} | {bleu:9.2f} | {dt:8.2f} | {dt / len(pairs) * 1000:8.1f}")
    return cached_hyps


def _score_bins(bins, pairs, src_lens, hyps_by_model):
    bleu_res = {name: [] for name in hyps_by_model}
    ratio_res = {name: [] for name in hyps_by_model}
    counts = []
    for label, lo, hi in bins:
        idxs = [i for i, l in enumerate(src_lens) if lo <= l <= hi]
        counts.append(len(idxs))
        refs = [pairs[i][1] for i in idxs]
        ref_words = max(sum(len(r.split()) for r in refs), 1)
        row = f"{label:<16} (n={len(idxs):4d})"
        for name, hyps in hyps_by_model.items():
            sub_hyps = [hyps[i] for i in idxs]
            score = sacrebleu.corpus_bleu(sub_hyps, [refs], force=True).score if idxs else 0.0
            ratio = sum(len(h.split()) for h in sub_hyps) / ref_words if idxs else 0.0
            bleu_res[name].append(score)
            ratio_res[name].append(ratio)
            row += f" | {name}={score:.2f} (len={ratio:.2f})"
        print(row)
    return bleu_res, ratio_res, counts


def _plot_bins(results, x_labels, ylabel, title, out_path, kind="bar", ref_line=None):
    x = list(range(len(x_labels)))
    width = 0.35
    fig, ax = plt.subplots(figsize=(max(7.5, len(x_labels) * 0.95), 4.4))
    for i, (name, vals) in enumerate(results.items()):
        if kind == "line":
            ax.plot(x, vals, marker="o", linewidth=2, label=name)
        else:
            offset = (i - (len(results) - 1) / 2) * width
            ax.bar([p + offset for p in x], vals, width, label=name)
    if ref_line is not None:
        ax.axhline(ref_line, color="gray", linestyle="--", linewidth=1, label=f"ideal ({ref_line})")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="both" if kind == "line" else "y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def eval_by_length(models, pairs, sp_en, sp_vi, hyps_cache, beam_k, out_dir):
    src_lens = [len(sp_en.encode(en)) for en, _ in pairs]
    coarse_bins = [("short (<=15)", 0, 15), ("medium (16-30)", 16, 30), ("long (>30)", 31, 10**9)]
    fine_bins = [(f"{lo}-{lo + 9}", lo, lo + 9) for lo in range(1, 81, 10)]
    tag = f"beam_k{beam_k}_ln" if beam_k > 0 else "greedy"
    hyps_by_model = {name: hyps_cache[name][tag] for name in models if tag in hyps_cache.get(name, {})}
    if not hyps_by_model:
        return

    print(f"\n=== Performance by Source Length ({tag}) ===")
    coarse_bleu, _, _ = _score_bins(coarse_bins, pairs, src_lens, hyps_by_model)
    _plot_bins(
        coarse_bleu, [b[0] for b in coarse_bins],
        "sacreBLEU", f"BLEU by Source Length ({tag})", out_dir / f"bleu_by_length_{tag}.png", kind="bar",
    )

    print(f"\n=== Fine-grained BLEU & Length Ratio ({tag}) ===")
    fine_bleu, fine_ratio, counts = _score_bins(fine_bins, pairs, src_lens, hyps_by_model)
    valid = [i for i, n in enumerate(counts) if n > 0]
    fine_labels = [f"{fine_bins[i][0]}\n(n={counts[i]})" for i in valid]
    fine_bleu = {k: [v[i] for i in valid] for k, v in fine_bleu.items()}
    fine_ratio = {k: [v[i] for i in valid] for k, v in fine_ratio.items()}

    _plot_bins(
        fine_bleu, fine_labels,
        "sacreBLEU", f"Seq2Seq Bottleneck: BLEU vs Source Length ({tag})",
        out_dir / f"bleu_by_length_fine_{tag}.png", kind="bar",
    )
    _plot_bins(
        fine_ratio, fine_labels,
        "Length Ratio (pred / ref)", f"Seq2Seq Bottleneck: Length Ratio vs Source Length ({tag})",
        out_dir / f"length_ratio_by_length_{tag}.png", kind="bar", ref_line=1.0,
    )


def plot_attention_examples(model, pairs, sp_en, sp_vi, max_len, device, out_dir, num_examples=5):
    candidates = [(en, vi) for en, vi in pairs if 8 <= len(sp_en.encode(en)) <= 28]
    step = max(len(candidates) // num_examples, 1)
    selected = candidates[::step][:num_examples]

    for idx, (en, vi) in enumerate(selected, 1):
        src_ids = sp_en.encode(en)
        src = torch.tensor([src_ids], dtype=torch.long, device=device)
        src_lens = torch.tensor([len(src_ids)], dtype=torch.long, device=device)
        out_ids, attn = greedy_decode(model, src, src_lens, max_len=max_len)
        if attn is None or len(out_ids) == 0:
            continue

        src_toks = [sp_en.id_to_piece(i) for i in src_ids]
        tgt_toks = [sp_vi.id_to_piece(i) for i in out_ids]

        fig, ax = plt.subplots(figsize=(max(6, len(src_toks) * 0.45), max(4, len(tgt_toks) * 0.4)))
        ax.imshow(attn.numpy(), cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(src_toks)))
        ax.set_xticklabels(src_toks, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(tgt_toks)))
        ax.set_yticklabels(tgt_toks, fontsize=8)
        ax.set_xlabel("Source (EN)")
        ax.set_ylabel("Predicted (VI)")
        ax.set_title(f"Sample {idx}: {en[:60]}")
        plt.tight_layout()
        fig.savefig(out_dir / f"attn_{idx}.png", dpi=150)
        plt.close(fig)
        print(f"[Attn {idx}] EN: {en}\n         PRED: {sp_vi.decode(out_ids)}\n         REF : {vi}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--beam-k", type=int, default=5, help="Beam size (ln=True) for length plots; 0 for greedy")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["train"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    _, splits, sp_en, sp_vi = prepare_data(args.config, print_stats=False)
    test_pairs = splits["test"]
    refs = [vi for _, vi in test_pairs]
    src_vocab, tgt_vocab = sp_en.get_piece_size(), sp_vi.get_piece_size()

    models = {}
    for name in ("baseline", "attention"):
        ckpt = out_dir / f"{name}_best.pt"
        if ckpt.exists():
            models[name] = load_checkpoint(ckpt, src_vocab, tgt_vocab, device)

    if not models:
        raise FileNotFoundError(f"No checkpoints found in {out_dir}. Run src/train.py first.")

    hyps_cache = {}
    for name, model in models.items():
        hyps_cache[name] = eval_decoding_strategies(model, name, test_pairs, refs, sp_en, sp_vi, cfg, device, args.beam_k)

    eval_by_length(models, test_pairs, sp_en, sp_vi, hyps_cache, args.beam_k, out_dir)

    if "attention" in models:
        print("\n=== Saving Attention Visualizations ===")
        plot_attention_examples(models["attention"], test_pairs, sp_en, sp_vi, cfg["decode"]["max_decode_len"], device, out_dir)


if __name__ == "__main__":
    main()
