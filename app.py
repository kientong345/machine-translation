import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import gradio as gr
import matplotlib.pyplot as plt
import sentencepiece as spm
import torch

from data import load_config
from decode import beam_search_decode, greedy_decode
from evaluate import load_checkpoint

cfg = load_config("config.yaml")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data_dir = Path(cfg["data"]["data_dir"])
out_dir = Path(cfg["train"]["output_dir"])

sp_en = spm.SentencePieceProcessor(model_file=str(data_dir / "spm_en.model"))
sp_vi = spm.SentencePieceProcessor(model_file=str(data_dir / "spm_vi.model"))

models = {}
for name in ("attention", "baseline"):
    ckpt = out_dir / f"{name}_best.pt"
    if ckpt.exists():
        models[name] = load_checkpoint(ckpt, sp_en.get_piece_size(), sp_vi.get_piece_size(), device)

if not models:
    raise FileNotFoundError(f"No .pt checkpoints found in {out_dir}")


def plot_attention(attn, src_ids, out_ids):
    src_toks = [sp_en.id_to_piece(i) for i in src_ids]
    tgt_toks = [sp_vi.id_to_piece(i) for i in out_ids]
    fig, ax = plt.subplots(figsize=(max(5, len(src_toks) * 0.45), max(3.5, len(tgt_toks) * 0.4)))
    ax.imshow(attn.numpy(), cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(src_toks)))
    ax.set_xticklabels(src_toks, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(tgt_toks)))
    ax.set_yticklabels(tgt_toks, fontsize=8)
    ax.set_xlabel("Source (EN)")
    ax.set_ylabel("Predicted (VI)")
    plt.tight_layout()
    return fig


def translate(text, model_name, strategy, beam_size, length_norm):
    text = " ".join(text.strip().split())
    if not text:
        return "", "0.0 ms", None

    model = models[model_name]
    src_ids = sp_en.encode(text)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_lens = torch.tensor([len(src_ids)], dtype=torch.long, device=device)
    max_len = cfg["decode"]["max_decode_len"]
    alpha = cfg["decode"]["length_norm_alpha"]

    t0 = time.perf_counter()
    if strategy == "Greedy":
        out_ids, attn = greedy_decode(model, src, src_lens, max_len=max_len)
    else:
        out_ids, attn = beam_search_decode(
            model, src, src_lens, beam_size=int(beam_size), max_len=max_len, length_norm=length_norm, alpha=alpha
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000

    fig = plot_attention(attn, src_ids, out_ids) if (attn is not None and out_ids) else None
    return sp_vi.decode(out_ids), f"{elapsed_ms:.1f} ms", fig


default_model = "attention" if "attention" in models else next(iter(models))

demo = gr.Interface(
    fn=translate,
    inputs=[
        gr.Textbox(lines=3, label="English", placeholder="Enter an English sentence..."),
        gr.Radio(list(models.keys()), value=default_model, label="Model"),
        gr.Radio(["Greedy", "Beam Search"], value="Beam Search", label="Decoding Strategy"),
        gr.Slider(1, 10, value=5, step=1, label="Beam Size (k)"),
        gr.Checkbox(value=True, label="Length Normalization"),
    ],
    outputs=[
        gr.Textbox(lines=3, label="Vietnamese"),
        gr.Textbox(label="Decode Time"),
        gr.Plot(label="Attention Matrix"),
    ],
    examples=[
        ["Hello, how are you today?", default_model, "Beam Search", 5, True],
        ["Machine translation helps people communicate across different languages.", default_model, "Beam Search", 5, True],
        ["Although the weather was cold and rainy, we decided to walk to the university campus.", default_model, "Beam Search", 5, True],
    ],
    title="EN → VI Machine Translation (Seq2Seq + Attention)",
)

if __name__ == "__main__":
    demo.launch(share="google.colab" in sys.modules)
