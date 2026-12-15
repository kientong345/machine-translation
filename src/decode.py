import time
import torch
import torch.nn.functional as F

from data import BOS_ID, EOS_ID


@torch.no_grad()
def greedy_decode(model, src, src_lens, max_len=100):
    model.eval()
    enc_out, state, src_mask = model.encode(src, src_lens)
    tok = torch.tensor([BOS_ID], dtype=torch.long, device=src.device)
    tokens, attns = [], []

    for _ in range(max_len):
        logits, state, w = model.decoder.step(tok, state, enc_out, src_mask)
        next_id = int(logits.argmax(dim=-1).item())
        if next_id == EOS_ID:
            break
        tokens.append(next_id)
        if w is not None:
            attns.append(w.squeeze(0).cpu())
        tok = torch.tensor([next_id], dtype=torch.long, device=src.device)

    attn_mat = torch.stack(attns) if attns else None
    return tokens, attn_mat


@torch.no_grad()
def beam_search_decode(model, src, src_lens, beam_size=5, max_len=100, length_norm=True, alpha=0.6):
    model.eval()
    enc_out, state, src_mask = model.encode(src, src_lens)

    def norm_score(log_prob, length):
        if not length_norm:
            return log_prob
        return log_prob / (((5.0 + max(length, 1)) / 6.0) ** alpha)

    # beam item: (log_prob, tokens, state, attns)
    beams = [(0.0, [BOS_ID], state, [])]
    completed = []

    for _ in range(max_len):
        candidates = []
        for lp, seq, st, attns in beams:
            tok = torch.tensor([seq[-1]], dtype=torch.long, device=src.device)
            logits, new_st, w = model.decoder.step(tok, st, enc_out, src_mask)
            log_probs = F.log_softmax(logits, dim=-1).squeeze(0)
            top_lp, top_ids = log_probs.topk(beam_size)
            w_cpu = w.squeeze(0).cpu() if w is not None else None

            for k in range(beam_size):
                nid = int(top_ids[k].item())
                nlp = lp + float(top_lp[k].item())
                if nid == EOS_ID:
                    completed.append((nlp, seq[1:], attns))
                else:
                    new_attns = attns + ([w_cpu] if w_cpu is not None else [])
                    candidates.append((nlp, seq + [nid], new_st, new_attns))

        if not candidates:
            break
        candidates.sort(key=lambda x: norm_score(x[0], len(x[1]) - 1), reverse=True)
        beams = candidates[:beam_size]
        if len(completed) >= beam_size:
            break

    if completed:
        best_lp, best_seq, best_attns = max(completed, key=lambda x: norm_score(x[0], len(x[1])))
    else:
        _, best_seq, _, best_attns = max(beams, key=lambda x: norm_score(x[0], len(x[1]) - 1))
        best_seq = best_seq[1:]

    attn_mat = torch.stack(best_attns) if best_attns else None
    return best_seq, attn_mat


def decode_dataset(model, pairs, sp_en, sp_vi, device, method="greedy", beam_size=1, length_norm=True, alpha=0.6, max_len=100):
    hyps = []
    t0 = time.perf_counter()
    for en, _ in pairs:
        src_ids = sp_en.encode(en)
        src = torch.tensor([src_ids], dtype=torch.long, device=device)
        src_lens = torch.tensor([len(src_ids)], dtype=torch.long, device=device)
        if method == "greedy":
            out_ids, _ = greedy_decode(model, src, src_lens, max_len=max_len)
        else:
            out_ids, _ = beam_search_decode(model, src, src_lens, beam_size=beam_size, max_len=max_len, length_norm=length_norm, alpha=alpha)
        hyps.append(sp_vi.decode(out_ids))
    return hyps, time.perf_counter() - t0


if __name__ == "__main__":
    from model import Seq2Seq

    m = Seq2Seq(20, 25, 16, 32, 2, 0.1, attn_type="bahdanau")
    s = torch.tensor([[4, 5, 6]])
    sl = torch.tensor([3])
    g_toks, g_attn = greedy_decode(m, s, sl, max_len=5)
    assert len(g_toks) <= 5 and (g_attn is None or g_attn.shape[1] == 3)
    for ln in (False, True):
        b_toks, _ = beam_search_decode(m, s, sl, beam_size=3, max_len=5, length_norm=ln)
        assert len(b_toks) <= 5
    print("Decode check OK")
