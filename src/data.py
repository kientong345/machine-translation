from pathlib import Path
import html
import statistics
import yaml
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from datasets import load_dataset
import sentencepiece as spm

PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


def load_config(path="config.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _clean(text):
    return " ".join(html.unescape(text).strip().split())


def load_iwslt15(cfg):
    base = f"https://huggingface.co/datasets/{cfg['dataset']}/resolve/refs%2Fconvert%2Fparquet/{cfg['config_name']}"
    ds = load_dataset(
        "parquet",
        data_files={
            "train": f"{base}/train/0000.parquet",
            "validation": f"{base}/validation/0000.parquet",
            "test": f"{base}/test/0000.parquet",
        },
    )
    n_train = cfg["train_size"]
    n_val = cfg.get("val_size", 1500)

    def extract(split, limit=None):
        pairs = []
        for item in ds[split]:
            tr = item["translation"]
            en, vi = _clean(tr["en"]), _clean(tr["vi"])
            if en and vi:
                pairs.append((en, vi))
            if limit and len(pairs) >= limit:
                break
        return pairs

    train_val = extract("train", n_train + n_val)
    return {
        "train": train_val[:n_train],
        "val": train_val[n_train:],
        "test": extract("test"),
    }


def train_spm(texts, model_prefix, vocab_size, model_type="bpe"):
    model_file = Path(f"{model_prefix}.model")
    if model_file.exists():
        sp = spm.SentencePieceProcessor(model_file=str(model_file))
        return sp

    txt_path = Path(f"{model_prefix}.txt")
    txt_path.write_text("\n".join(texts), encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(txt_path),
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type=model_type,
        pad_id=PAD_ID,
        unk_id=UNK_ID,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        character_coverage=0.9995,
    )
    txt_path.unlink(missing_ok=True)
    return spm.SentencePieceProcessor(model_file=str(model_file))


def compute_stats(splits, sp_en, sp_vi, max_len):
    train_en_words = {w for en, _ in splits["train"] for w in en.lower().split()}
    train_vi_words = {w for _, vi in splits["train"] for w in vi.lower().split()}

    print(f"Vocab size -> EN: {sp_en.get_piece_size()}, VI: {sp_vi.get_piece_size()}")
    for name, pairs in splits.items():
        en_lens = [len(sp_en.encode(en)) for en, _ in pairs]
        vi_lens = [len(sp_vi.encode(vi)) for _, vi in pairs]

        en_toks = [t for en, _ in pairs for t in sp_en.encode(en)]
        vi_toks = [t for _, vi in pairs for t in sp_vi.encode(vi)]
        en_sp_oov = sum(t == UNK_ID for t in en_toks) / len(en_toks) * 100
        vi_sp_oov = sum(t == UNK_ID for t in vi_toks) / len(vi_toks) * 100

        en_w = [w for en, _ in pairs for w in en.lower().split()]
        vi_w = [w for _, vi in pairs for w in vi.lower().split()]
        en_w_oov = sum(w not in train_en_words for w in en_w) / len(en_w) * 100
        vi_w_oov = sum(w not in train_vi_words for w in vi_w) / len(vi_w) * 100

        en_fert, vi_fert = len(en_toks) / len(en_w), len(vi_toks) / len(vi_w)
        en_comp = sum(len(en.encode("utf-8")) for en, _ in pairs) / len(en_toks)
        vi_comp = sum(len(vi.encode("utf-8")) for _, vi in pairs) / len(vi_toks)

        over_max = sum(l > max_len for l in en_lens) / len(en_lens) * 100
        print(
            f"[{name:5s}] n={len(pairs):5d} | "
            f"EN subword len min/mean/max={min(en_lens)}/{statistics.mean(en_lens):.1f}/{max(en_lens)} (>{max_len}: {over_max:.1f}%) | "
            f"VI len mean={statistics.mean(vi_lens):.1f} | "
            f"Word OOV EN/VI={en_w_oov:.2f}%/{vi_w_oov:.2f}% | "
            f"Subword UNK EN/VI={en_sp_oov:.3f}%/{vi_sp_oov:.3f}% | "
            f"Fertility EN/VI={en_fert:.2f}/{vi_fert:.2f} | "
            f"Comp(B/tok) EN/VI={en_comp:.2f}/{vi_comp:.2f}"
        )


class TranslationDataset(Dataset):
    def __init__(self, pairs, sp_en, sp_vi, max_len=80, filter_long=True):
        self.samples = []
        for en, vi in pairs:
            src = sp_en.encode(en)
            tgt = [BOS_ID] + sp_vi.encode(vi) + [EOS_ID]
            if filter_long and (len(src) > max_len or len(tgt) > max_len):
                continue
            self.samples.append((torch.tensor(src, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch):
    src_list, tgt_list = zip(*batch)
    src_lens = torch.tensor([len(s) for s in src_list], dtype=torch.long)
    src_pad = pad_sequence(src_list, batch_first=True, padding_value=PAD_ID)
    tgt_pad = pad_sequence(tgt_list, batch_first=True, padding_value=PAD_ID)
    return src_pad, src_lens, tgt_pad


def prepare_data(cfg_path="config.yaml", print_stats=False):
    cfg = load_config(cfg_path)
    dcfg = cfg["data"]
    data_dir = Path(dcfg["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)

    splits = load_iwslt15(dcfg)
    sp_en = train_spm([en for en, _ in splits["train"]], data_dir / "spm_en", dcfg["vocab_size"], dcfg["subword_type"])
    sp_vi = train_spm([vi for _, vi in splits["train"]], data_dir / "spm_vi", dcfg["vocab_size"], dcfg["subword_type"])

    if print_stats:
        compute_stats(splits, sp_en, sp_vi, dcfg["max_len"])

    bs = cfg["train"]["batch_size"]
    train_ds = TranslationDataset(splits["train"], sp_en, sp_vi, dcfg["max_len"], filter_long=True)
    val_ds = TranslationDataset(splits["val"], sp_en, sp_vi, dcfg["max_len"], filter_long=False)
    test_ds = TranslationDataset(splits["test"], sp_en, sp_vi, dcfg["max_len"], filter_long=False)

    loaders = {
        "train": DataLoader(train_ds, batch_size=bs, shuffle=True, collate_fn=collate_fn),
        "val": DataLoader(val_ds, batch_size=bs, shuffle=False, collate_fn=collate_fn),
        "test": DataLoader(test_ds, batch_size=bs, shuffle=False, collate_fn=collate_fn),
    }
    return loaders, splits, sp_en, sp_vi


if __name__ == "__main__":
    loaders, _, sp_en, sp_vi = prepare_data(print_stats=True)
    src, src_lens, tgt = next(iter(loaders["train"]))
    assert src.shape[0] == tgt.shape[0] and (tgt[:, 0] == BOS_ID).all()
    print(f"Batch check OK: src={tuple(src.shape)}, tgt={tuple(tgt.shape)}")
