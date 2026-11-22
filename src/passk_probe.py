"""RL-readiness probe (pass@k on twin pairs): does the model ALREADY solve twin pairs some of the time?

Why. RL (e.g. GRPO) mostly sharpens answers the model can already sample (Yue et al. 2025). Before training, measure how
often sampled answers get BOTH twins of a pair right, and whether the model's answers depend on which twin it sees at all.

The test set is motion-mode twins (scenes_modes.py): the twins share an identical last frame, and only questions whose
labels differ between the twins are scored (q['differs']). Reward for one sample = 1 if both twins are answered correctly.
Reference points:
  random guessing                -> pair reward 0.25 per sample
  a model blind to the twin gap  -> same answer distribution on both twins: pair reward p(1-p) <= 0.25, sensitivity 0
So "RL has something to sharpen" means: twin sensitivity clearly > 0 AND pair reward clearly > 0.25 on some pairs.
Note that with two-option answers pass@k alone is uninformative (random guessing gets pass@16 = 99%), so the report
always prints the random-guessing value next to it.

Two modes:
  answer : one-word answer, as in every other stage. The probability of each option comes from the two option tokens'
           logits at --temperature, so the expected reward is computed exactly (no sampling). One forward per scene with
           the cached vision features. Minutes on an A100.
  reason : the model writes its reasoning, then 'Answer: <word>'; k sampled generations per twin per question. This is
           what a GRPO rollout would look like. Slower (raw frames through the processor, generate()).

Usage (from the workspace, after the data stage; run.py sets SPATIAL_LLM_WORK, or set it yourself):
  python passk_probe.py --mode answer --split eval10 --n_pairs 300
  python passk_probe.py --mode reason --split eval10 --n_pairs 50 --k 8
  python passk_probe.py --mode answer --init_lora path/to/lora.pt     # e.g. a teammate's SFT LoRA in sts.py's format
Writes one JSON line (summary + per-question rows) to --out and prints the summary.
"""
import argparse, json, os, re, time
import numpy as np

HERE = os.environ.get('SPATIAL_LLM_WORK') or os.path.dirname(os.path.abspath(__file__))
CHANCE = 0.25

REASON_SUFFIX = ("First describe, frame by frame, where each of the two balls is and how it moves, including any stop, "
                 "jump or turn before it leaves the view. Then say where each ball will be at the asked time. "
                 "End with exactly one line of the form 'Answer: <word>', where <word> is {a} or {b}.")


# ------------------------------------------------------------------ scoring (pure numpy; tested on CPU)
def pair_items(rows):
    """rows: one per (pair, twin, t, qtype) with p_correct (probability or empirical rate) and p_opt1 (prob. of option 1).
    Returns one item per pair-question with both twins present and differing labels."""
    by = {}
    for r in rows:
        if r['differs']:
            by.setdefault((r['pair'], r['t'], r['qtype']), {})[r['twin']] = r
    items = []
    for key, tw in sorted(by.items()):
        if set(tw) != {0, 1}:
            continue
        a, b = tw[0], tw[1]
        items.append(dict(pair=key[0], t=key[1], qtype=key[2], mode=a.get('mode'),
                          reward=a['p_correct'] * b['p_correct'],          # P(both right) for one independent sample each
                          sens=abs(a['p_opt1'] - b['p_opt1']),             # 0 = same answer distribution on both twins
                          n=min(a.get('n', 0), b.get('n', 0))))
    return items


def summarize(items, k_list=(1, 4, 16), n_boot=1000, seed=0):
    pairs = sorted({it['pair'] for it in items})
    per = {p: [it for it in items if it['pair'] == p] for p in pairs}
    rng = np.random.default_rng(seed)

    def boot(f):
        vals = [f([it for p in rng.choice(pairs, len(pairs)) for it in per[p]]) for _ in range(n_boot)]
        return [round(float(np.percentile(vals, q)), 4) for q in (2.5, 97.5)]

    mean_r = lambda xs: float(np.mean([x['reward'] for x in xs]))
    mean_s = lambda xs: float(np.mean([x['sens'] for x in xs]))
    r = np.array([it['reward'] for it in items])
    out = dict(
        n_pair_questions=len(items), n_pairs=len(pairs),
        pair_reward=round(mean_r(items), 4), pair_reward_ci=boot(mean_r), chance=CHANCE,
        twin_sensitivity=round(mean_s(items), 4), twin_sensitivity_ci=boot(mean_s),
        frac_reward_gt_0_5=round(float(np.mean(r > 0.5)), 4),              # pair-questions the model mostly gets right
        frac_reward_gt_chance=round(float(np.mean(r > CHANCE)), 4),
        # GRPO learns only from groups whose rewards differ; for a group of G samples that is 1 - r^G - (1-r)^G
        frac_groups_with_signal_G8=round(float(np.mean(1 - r ** 8 - (1 - r) ** 8)), 4),
        greedy_both_right=None,
        pass_at_k={}, pass_at_k_random={})
    for k in k_list:
        out['pass_at_k'][k] = round(float(np.mean(1 - (1 - r) ** k)), 4)    # expected pass@k from P(both right)
        out['pass_at_k_random'][k] = round(1 - (1 - CHANCE) ** k, 4)
    if items and 'greedy' in items[0]:
        out['greedy_both_right'] = round(float(np.mean([it['greedy'] for it in items])), 4)
    by_mode = {}
    for it in items:
        if it.get('mode'):
            by_mode.setdefault(it['mode'], []).append(it)
    out['by_mode'] = {m: dict(n=len(v), pair_reward=round(mean_r(v), 4), twin_sensitivity=round(mean_s(v), 4))
                      for m, v in sorted(by_mode.items())}
    lo_r, lo_s = out['pair_reward_ci'][0], out['twin_sensitivity_ci'][0]
    out['verdict'] = ('RL has signal: pair reward above chance and answers depend on the twin' if lo_r > CHANCE and lo_s > 0.05
                      else 'answers depend on the twin, but pair reward is not above chance: RL signal is weak'
                      if lo_s > 0.05 else
                      'no signal: the model answers both twins (nearly) the same way; RL on this model would mostly learn a bias')
    return out


def parse_answer(text, options):
    """Last 'Answer: <option>' in the text -> option index, else None (counted as wrong)."""
    pat = r'answer\s*[:\-]?\s*\**\s*(' + '|'.join(re.escape(o) for o in options) + r')\b'
    m = re.findall(pat, text, flags=re.IGNORECASE)
    if not m:
        return None
    return [o.lower() for o in options].index(m[-1].lower())


def reason_question(q):
    """Swap the one-word instruction of a question for the reasoning instruction."""
    base = re.sub(r'\s*Answer with one word:.*$', '', q['question']).rstrip()
    return base + ' ' + REASON_SUFFIX.format(a=q['options'][0], b=q['options'][1])


# ------------------------------------------------------------------ model runs (GPU)
def scored_scenes(split, n_pairs):
    import sts
    for i in range(n_pairs):
        for tw in (0, 1):
            sc = sts.load(split, 2 * i + tw)
            qs = [q for q in sc['questions'] if q.get('differs')]
            if qs:
                yield 2 * i + tw, sc, qs


def run_answer(proc, model, split, n_pairs, temperature):
    import torch, sts
    rows = []
    with torch.no_grad():
        for idx, sc, qs in scored_scenes(split, n_pairs):
            fv = sts.vis_feats(model, proc, split, idx, sc['frames'])
            enc = sts.encode_cached(proc, [(fv, q['question']) for q in qs])
            lg = model(**enc, logits_to_keep=1).logits[:, -1].float()
            for j, q in enumerate(qs):
                o = sts.opt_ids(proc, q)
                p1 = float(torch.softmax(lg[j, o] / temperature, -1)[1])
                rows.append(dict(pair=sc['pair'], twin=sc['twin'], mode=sc.get('mode'), t=q['t'], qtype=q['qtype'],
                                 label=q['label'], differs=True, p_opt1=p1, p_correct=p1 if q['label'] == 1 else 1 - p1,
                                 greedy_ok=int((p1 > 0.5) == (q['label'] == 1))))
    return rows


def run_reason(proc, model, split, n_pairs, k, temperature, max_new_tokens):
    import torch, sts
    sts.INPUT = 'images'
    rows, examples = [], []
    with torch.no_grad():
        for idx, sc, qs in scored_scenes(split, n_pairs):
            for q in qs:
                rq = dict(q, question=reason_question(q))
                enc = sts.encode_batch(proc, sc['frames'], [rq])
                out = model.generate(**enc, do_sample=True, temperature=temperature, top_p=1.0, num_return_sequences=k,
                                     max_new_tokens=max_new_tokens, pad_token_id=proc.tokenizer.pad_token_id)
                texts = proc.tokenizer.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
                preds = [parse_answer(t, q['options']) for t in texts]
                c = sum(p == q['label'] for p in preds)
                n1 = sum(p == 1 for p in preds)
                rows.append(dict(pair=sc['pair'], twin=sc['twin'], mode=sc.get('mode'), t=q['t'], qtype=q['qtype'],
                                 label=q['label'], differs=True, n=k, c=c, p_correct=c / k, p_opt1=n1 / k,
                                 unparsed=sum(p is None for p in preds)))
                if len(examples) < 6:
                    examples.append(dict(pair=sc['pair'], twin=sc['twin'], question=rq['question'], label=q['label'],
                                         samples=texts[:2]))
            print(f'scene {idx} done', flush=True)
    return rows, examples


def add_pair_extras(items, rows, mode):
    """answer mode: also record whether the greedy (most likely) answer gets both twins right."""
    if mode != 'answer':
        return items
    g = {(r['pair'], r['t'], r['qtype'], r['twin']): r['greedy_ok'] for r in rows}
    for it in items:
        it['greedy'] = g[(it['pair'], it['t'], it['qtype'], 0)] * g[(it['pair'], it['t'], it['qtype'], 1)]
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='answer', choices=['answer', 'reason'])
    ap.add_argument('--split', default='eval10', help='a motion-mode twin split (eval9, eval9s, eval10..eval13)')
    ap.add_argument('--n_pairs', type=int, default=300)
    ap.add_argument('--k', type=int, default=8, help='reason mode: samples per twin per question')
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--max_new_tokens', type=int, default=384)
    ap.add_argument('--init_lora', default='', help='LoRA weights in sts.py --save_lora format; empty = untrained model')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(HERE, 'passk_probe.jsonl'))
    a = ap.parse_args()

    import torch, sts
    torch.manual_seed(a.seed)
    proc, model, params, _ = sts.build(a.seed, None)       # LoRA B starts at zero: the untrained model
    if a.init_lora:
        sts.swap_lora(params, [v.to('cuda') for v in torch.load(a.init_lora)])
    model.eval()
    t0 = time.time()
    examples = []
    if a.mode == 'answer':
        rows = run_answer(proc, model, a.split, a.n_pairs, a.temperature)
    else:
        rows, examples = run_reason(proc, model, a.split, a.n_pairs, a.k, a.temperature, a.max_new_tokens)
    items = add_pair_extras(pair_items(rows), rows, a.mode)
    summ = summarize(items, k_list=(1, 4, a.k) if a.mode == 'reason' else (1, 4, 16))
    if a.mode == 'reason':
        summ['unparsed_rate'] = round(sum(r['unparsed'] for r in rows) / max(1, sum(r['n'] for r in rows)), 4)
    res = dict(probe='passk', mode=a.mode, split=a.split, n_pairs=a.n_pairs, k=a.k, temperature=a.temperature,
               init_lora=a.init_lora, seconds=round(time.time() - t0), summary=summ, examples=examples, rows=rows)
    with open(a.out, 'a') as fh:
        fh.write(json.dumps(res) + '\n')
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
