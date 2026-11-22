"""Self-notebook experiment: can the VLM learn to keep the harness's notebook itself, one frame at a time?

Three arms, identical data (train8 + train9 twin videos), identical LoRA, identical harness targets:
  answer_only : 8 frames + question -> answer word                         (does answer supervision alone teach motion?)
  trace_all   : 8 frames + question -> all 8 notes + forecast + answer      (distil the harness in ONE pass; ~ teammate's SFT)
  notebook    : frame t + its own previous note -> updated note (t = 0..7); then last frame + t=7 note + question ->
                forecast + answer                                           (distil the harness FRAME BY FRAME; new)
At test time no arm gets the tracker, the measuring part or the calculator: the model only sees frames and its own notes.
Hypothesis: the model reads a single frame well but cannot combine 8 frames in one pass, so notebook >> trace_all.

Teacher (--teacher): 'agent' = the notebook agent's own traces (harness on the measuring part's estimated positions,
the professor's setup); 'exact' = the same harness on exact positions (ceiling: how much do the teacher's errors cost?).

Evaluation on the sealed twins (default eval14, never tuned on), twin accuracy = both twins right (random 25%, last-frame-only 0%):
  notebook    : 'chain'       its own notes all the way (the headline number)
                'oracle_note' the harness's exact t=7 note, then its own forecast (isolates the final reasoning step)
  trace_all   : its own generated trace
  answer_only : option-token logits, as every other stage in this repo (--epochs 0 gives the untrained model)
Also reported: reading error of 'seen' positions vs the exact ones, visibility accuracy, error of the t=7 estimate.

Usage (workspace prepared by `python run.py data` and, for the tuned harness, `python run.py rules`):
  python self_notebook.py --arm notebook --quick                # smoke test, ~5 min
  python self_notebook.py --arm answer_only --epochs 0          # untrained baseline
  python self_notebook.py --arm answer_only
  python self_notebook.py --arm trace_all
  python self_notebook.py --arm notebook
  python self_notebook.py --summary                             # one table of every finished run
Outputs: <workspace>/notebook_runs/<arm>_s<seed><tag>/ (lora.pt, train_log.json, eval_<split>.json,
rows_<split>_<variant>.json; the rows files are readable by m_pairacc.py).
"""
import argparse, json, os, random, re, time
import numpy as np

HERE = os.environ.get('SPATIAL_LLM_WORK') or os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, 'notebook_runs')
N_VIDEOS = {'train8': 1200, 'train9': 600}


# ------------------------------------------------------------------ data
def load_meta(split, i):
    import sts
    sc = sts.load(split, i)
    sc.pop('frames')
    return sc


def load_frames(split, i):
    z = np.load(os.path.join(HERE, 'sts_data', split, f'{i:05d}.npz'))
    return z['frames']


def load_teacher(teacher, splits):
    """'exact': harness on exact positions (ceiling). 'agent': harness on the measuring part's estimates, i.e. the
    notebook agent's own traces (needs <split>_est_tracks.json from `python run.py estimator`)."""
    if teacher == 'exact':
        return None
    est = {}
    for sp in splits:
        f = os.path.join(HERE, f'{sp}_est_tracks.json')
        if not os.path.exists(f):
            raise SystemExit(f'--teacher agent needs {f} (run `python run.py estimator` first), or use --teacher exact')
        est[sp] = json.load(open(f))
    return est


def build_train(arm, splits, n_videos, P, seed, q_per_video, est=None, mix_direct=0.0):
    import notebook_data as N
    rng = np.random.default_rng(seed)
    vids = [(sp, i) for sp in splits for i in range(N_VIDEOS[sp])]
    rng.shuffle(vids)
    vids = vids[:n_videos] if n_videos else vids
    ex = []
    for sp, i in vids:
        tt = est[sp][i] if est is not None else None
        for e in N.video_examples(load_meta(sp, i), P, arm, rng, q_per_video=q_per_video, teacher_tracks=tt, mix_direct=mix_direct):
            ex.append(dict(e, split=sp, idx=i))
    return ex, len(vids)


# ------------------------------------------------------------------ model I/O
def chat(proc, n_images, text):
    content = [{'type': 'image'}] * n_images + [{'type': 'text', 'text': text}]
    return proc.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True, tokenize=False)


def images_of(split, idx, frames_idx, cache):
    from PIL import Image
    key = (split, idx)
    if key not in cache:
        if len(cache) > 64:
            cache.clear()
        cache[key] = load_frames(split, idx)
    return [Image.fromarray(cache[key][t]) for t in frames_idx]


def train_batch(proc, batch, cache):
    """Prompt tokens (with images) + target tokens; loss on the target only. Left padding, like generation."""
    import torch
    tok = proc.tokenizer
    end = tok.convert_tokens_to_ids('<|im_end|>')
    rows, pix, grids, extra_keys = [], [], [], None
    for e in batch:
        imgs = images_of(e['split'], e['idx'], e['frames'], cache)
        enc = proc(text=[chat(proc, len(imgs), e['prompt'])], images=imgs, return_tensors='pt')
        ids = enc['input_ids'][0]
        tgt = torch.tensor(tok(e['target'], add_special_tokens=False)['input_ids'] + [end])
        per_tok = {k: v[0] for k, v in enc.items() if k not in ('input_ids', 'attention_mask') and
                   torch.is_tensor(v) and v.dim() == 2 and v.shape == enc['input_ids'].shape}
        extra_keys = list(per_tok)
        rows.append((ids, tgt, per_tok))
        pix.append(enc['pixel_values']); grids.append(enc['image_grid_thw'])
    L = max(len(i) + len(t) for i, t, _ in rows)
    pad = tok.pad_token_id
    ids_b = torch.full((len(rows), L), pad); att = torch.zeros((len(rows), L), dtype=torch.long)
    lab = torch.full((len(rows), L), -100)
    ext = {k: torch.zeros((len(rows), L), dtype=rows[0][2][k].dtype) for k in extra_keys}
    for r, (ids, tgt, per_tok) in enumerate(rows):
        seq = torch.cat([ids, tgt]); n = len(seq)
        ids_b[r, L - n:] = seq; att[r, L - n:] = 1; lab[r, L - len(tgt):] = tgt
        for k in extra_keys:
            ext[k][r, L - n:L - len(tgt)] = per_tok[k]
    out = dict(input_ids=ids_b, attention_mask=att, labels=lab, pixel_values=torch.cat(pix), image_grid_thw=torch.cat(grids), **ext)
    return {k: v.to('cuda') for k, v in out.items()}


def gen_batch(proc, model, items, max_new_tokens, cache):
    """items: [(split, idx, frame indices, prompt)] -> generated texts (greedy)."""
    import torch
    imgs, texts = [], []
    for sp, i, fr, prompt in items:
        im = images_of(sp, i, fr, cache)
        imgs += im; texts.append(chat(proc, len(im), prompt))
    enc = proc(text=texts, images=imgs, return_tensors='pt', padding=True)
    enc = {k: v.to('cuda') for k, v in enc.items()}
    with torch.no_grad():
        out = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=proc.tokenizer.pad_token_id)
    return [s.strip() for s in proc.tokenizer.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)]


def option_logits(proc, model, items, cache):
    """items: [(split, idx, frame indices, prompt, options)] -> P(option 1) from the two option tokens."""
    import torch, sts
    imgs, texts = [], []
    for sp, i, fr, prompt, _ in items:
        im = images_of(sp, i, fr, cache)
        imgs += im; texts.append(chat(proc, len(im), prompt))
    enc = proc(text=texts, images=imgs, return_tensors='pt', padding=True)
    enc = {k: v.to('cuda') for k, v in enc.items()}
    with torch.no_grad():
        lg = model(**enc, logits_to_keep=1).logits[:, -1].float()
    out = []
    for k, it in enumerate(items):
        o = sts.opt_ids(proc, dict(options=it[4]))
        out.append(float(torch.softmax(lg[k, o], -1)[1]))
    return out


# ------------------------------------------------------------------ training
def train(proc, model, params, ex, a, log):
    import torch
    if not ex or a.epochs == 0:
        return 0.0
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    mb = a.micro_batch or {'notebook': 8, 'trace_all': 2, 'answer_only': 4}[a.arm]
    accum = max(1, a.batch // mb)
    rnd = random.Random(a.seed)
    total = max(1, a.epochs * (len(ex) // (mb * accum)))
    cache, step, t0, losses = {}, 0, time.time(), []
    model.train()
    for ep in range(a.epochs):
        order = list(range(len(ex))); rnd.shuffle(order)
        for b0 in range(0, len(order) - mb * accum + 1, mb * accum):
            lr = a.lr * min(1.0, (step + 1) / a.warmup) * (0.5 * (1 + np.cos(np.pi * step / max(1, total))))
            for g in opt.param_groups:
                g['lr'] = lr
            opt.zero_grad()
            tot = 0.0
            for m in range(accum):
                batch = [ex[j] for j in order[b0 + m * mb: b0 + (m + 1) * mb]]
                enc = train_batch(proc, batch, cache)
                loss = model(**enc).loss / accum
                loss.backward(); tot += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); step += 1; losses.append(tot)
            if step % 20 == 0 or step == total:
                msg = dict(epoch=ep, step=step, of=total, loss=round(float(np.mean(losses[-20:])), 4), lr=lr, sec=round(time.time() - t0))
                log.append(msg); print(json.dumps(msg), flush=True)
    model.eval()
    return time.time() - t0


# ------------------------------------------------------------------ evaluation
def eval_videos(split, n_pairs):
    return [2 * p + tw for p in range(n_pairs) for tw in (0, 1)]


def row(meta, q, ok, **kw):
    return dict(pair=meta['pair'], twin=meta['twin'], mode=meta.get('mode'), t=q['t'], qtype=q['qtype'], label=q['label'],
                differs=bool(q.get('differs')), correct=int(ok), **kw)


def note_errors(pred_notes, gold_notes):
    """reading error of 'seen', visibility agreement, and error of the t=7 estimate (metres)."""
    seen_err, vis_ok, est7 = [], [], []
    for t, (pn, gn) in enumerate(zip(pred_notes, gold_notes)):
        for pb, gb in zip(pn, gn):
            vis_ok.append(int((pb['seen'] is not None) == (gb['seen'] is not None)))
            if pb['seen'] is not None and gb['seen'] is not None:
                seen_err.append(float(np.linalg.norm(pb['seen'] - gb['seen'])))
            if t == 7 and gb['est'] is not None:
                est7.append(float(np.linalg.norm(pb['est'] - gb['est'])) if pb['est'] is not None else float('nan'))
    return seen_err, vis_ok, est7


def evaluate(proc, model, a, P):
    import notebook_data as N
    vids = eval_videos(a.eval_split, a.n_eval_pairs)
    metas = {i: load_meta(a.eval_split, i) for i in vids}
    gold = {i: N.harness_notes(metas[i]['tracks'], P) for i in vids}
    qs_of = {i: [q for q in metas[i]['questions'] if q.get('differs')] for i in vids}
    cache, variants, errs, examples = {}, {}, dict(seen=[], vis=[], est7=[]), []
    bs = a.eval_batch
    sp = a.eval_split

    def add_errs(e):
        errs['seen'] += e[0]; errs['vis'] += e[1]; errs['est7'] += e[2]

    # 'direct': every arm is also scored with NO notes at test time (8 frames + the plain question -> option logits).
    # This is the professor's comparison: did training on the harness's traces make the model itself better?
    rows = []
    items = [(i, q) for i in vids for q in qs_of[i]]
    for b0 in range(0, len(items), bs):
        chunk = items[b0:b0 + bs]
        p1 = option_logits(proc, model, [(sp, i, list(range(8)), q['question'], q['options']) for i, q in chunk], cache)
        for (i, q), p in zip(chunk, p1):
            rows.append(row(metas[i], q, (p > 0.5) == (q['label'] == 1), p_opt1=p))
    variants['direct'] = rows
    if a.arm == 'answer_only' or a.direct_only:
        pass
    elif a.arm == 'trace_all':
        rows = []
        items = [(i, q) for i in vids for q in qs_of[i]]
        for b0 in range(0, len(items), bs):
            chunk = items[b0:b0 + bs]
            outs = gen_batch(proc, model, [(sp, i, list(range(8)), N.trace_prompt(metas[i]['names'], metas[i]['tracks'], q))
                                           for i, q in chunk], a.max_trace_tokens, cache)
            for (i, q), txt in zip(chunk, outs):
                y = N.parse_answer(txt, q['options'])
                lines = {}
                for l in txt.split('\n'):
                    m = re.match(r'\s*t=(\d)\.', l)
                    if m:
                        lines.setdefault(int(m.group(1)), l)
                pred = [N.parse_note(lines.get(t, ''), metas[i]['names']) for t in range(8)]
                add_errs(note_errors(pred, gold[i][0]))
                rows.append(row(metas[i], q, y == q['label'], parsed=y is not None))
                if len(examples) < 4:
                    examples.append(dict(video=i, question=q['question'], output=txt))
            print(f'trace_all eval {b0 + len(chunk)}/{len(items)}', flush=True)
        variants['trace'] = rows

    else:   # notebook
        notes = {i: [] for i in vids}
        for b0 in range(0, len(vids), bs):
            chunk = vids[b0:b0 + bs]
            prev = {i: 'none yet.' for i in chunk}
            for t in range(8):
                outs = gen_batch(proc, model, [(sp, i, [t], N.step_prompt(metas[i]['names'], metas[i]['tracks'], t, prev[i]))
                                               for i in chunk], a.max_note_tokens, cache)
                for i, txt in zip(chunk, outs):
                    notes[i].append(txt); prev[i] = txt
            print(f'notebook notes {b0 + len(chunk)}/{len(vids)}', flush=True)
        for i in vids:
            add_errs(note_errors([N.parse_note(n, metas[i]['names']) for n in notes[i]], gold[i][0]))
        for variant in ('chain', 'oracle_note'):
            rows = []
            items = [(i, q) for i in vids for q in qs_of[i]]
            for b0 in range(0, len(items), bs):
                chunk = items[b0:b0 + bs]
                note7 = lambda i: notes[i][7] if variant == 'chain' else N.format_note(7, metas[i]['names'], gold[i][0][7])
                outs = gen_batch(proc, model, [(sp, i, [7], N.final_prompt(metas[i]['names'], metas[i]['tracks'], note7(i), q))
                                               for i, q in chunk], a.max_final_tokens, cache)
                for (i, q), txt in zip(chunk, outs):
                    y = N.parse_answer(txt, q['options'])
                    rows.append(row(metas[i], q, y == q['label'], parsed=y is not None))
                    if variant == 'chain' and len(examples) < 4:
                        examples.append(dict(video=i, notes=notes[i], gold_note7=N.format_note(7, metas[i]['names'], gold[i][0][7]),
                                             question=q['question'], output=txt))
            variants[variant] = rows
    return variants, errs, examples


def summarize_rows(rows):
    import m_pairacc
    both = m_pairacc.by_key(rows)
    acc, ci, n = m_pairacc.stats(both)
    out = dict(twin_acc=acc, twin_ci=ci, n_twin_q=n, per_twin_acc=round(100 * float(np.mean([r['correct'] for r in rows])), 1))
    if rows and 'parsed' in rows[0]:
        out['unparsed'] = round(100 * (1 - float(np.mean([r['parsed'] for r in rows]))), 1)
    same = {}
    for r in rows:
        same.setdefault((r['pair'], r['t'], r['qtype']), {})[r['twin']] = r['correct']
    # with differing labels, 'same answer on both twins' <=> exactly one twin correct
    pairs = [v for v in same.values() if len(v) == 2]
    out['same_answer_both_twins'] = round(100 * float(np.mean([v[0] != v[1] for v in pairs])), 1) if pairs else None
    mode_of = {r['pair']: r['mode'] for r in rows if r['twin'] == 0}
    for m in ('stop', 'reloc', 'turn'):
        vals = [v for k, v in both.items() if mode_of.get(k[0]) == m]
        out[f'twin_acc_{m}'] = round(100 * float(np.mean(vals)), 1) if vals else None
    return out


# ------------------------------------------------------------------ main
def summary_table():
    rows = []
    for d in sorted(os.listdir(RUNS)) if os.path.isdir(RUNS) else []:
        for f in sorted(os.listdir(os.path.join(RUNS, d))):
            if f.startswith('eval_') and f.endswith('.json'):
                r = json.load(open(os.path.join(RUNS, d, f)))
                for v, s in r['variants'].items():
                    rows.append((d, r['eval_split'], v, s, r.get('note_errors', {})))
    print(f'{"run":28s} {"split":7s} {"variant":12s} {"twin acc":>9s} {"95% range":>14s} {"same ans":>9s} {"read err":>9s} {"est7 err":>9s} {"unparsed":>9s}')
    for d, sp, v, s, e in rows:
        print(f'{d:28s} {sp:7s} {v:12s} {s["twin_acc"]:9.1f} {str(s["twin_ci"]):>14s} {str(s["same_answer_both_twins"]):>9s} '
              f'{str(e.get("seen_median_m", "")):>9s} {str(e.get("est7_median_m", "")):>9s} {str(s.get("unparsed", "")):>9s}')
    print('random guessing = 25.0; answering from the last frame only = 0.0')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['notebook', 'trace_all', 'answer_only'])
    ap.add_argument('--summary', action='store_true', help='print a table of every finished run and exit')
    ap.add_argument('--train_splits', default='train8,train9')
    ap.add_argument('--n_train_videos', type=int, default=0, help='0 = all (1800)')
    ap.add_argument('--q_per_video', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--batch', type=int, default=16, help='effective batch (examples per optimizer step)')
    ap.add_argument('--micro_batch', type=int, default=0, help='0 = per-arm default')
    ap.add_argument('--warmup', type=int, default=30)
    ap.add_argument('--teacher', default='agent', choices=['agent', 'exact'],
                    help="whose traces to distil: the notebook agent's (estimated positions) or exact ones (ceiling)")
    ap.add_argument('--eval_split', default='eval14', help='eval14 = the sealed test set (never tuned on)')
    ap.add_argument('--n_eval_pairs', type=int, default=300)
    ap.add_argument('--eval_batch', type=int, default=16)
    ap.add_argument('--max_note_tokens', type=int, default=96)
    ap.add_argument('--max_final_tokens', type=int, default=48)
    ap.add_argument('--max_trace_tokens', type=int, default=720)
    ap.add_argument('--mix_direct', type=float, default=0.0,
                    help='notebook / trace_all: chance per question of also training a direct answer (no notes); e.g. 0.5')
    ap.add_argument('--direct_only', action='store_true', help='evaluate only the no-notes (direct) variant (fast)')
    ap.add_argument('--init_lora', default='', help='start from a saved LoRA (sts.py format)')
    ap.add_argument('--eval_only', default='', help='skip training; evaluate this saved LoRA')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--quick', action='store_true', help='smoke test: 24 training videos, 6 eval pairs')
    a = ap.parse_args()
    if a.summary:
        return summary_table()
    if not a.arm:
        ap.error('--arm is required unless --summary')
    if a.quick:
        a.n_train_videos, a.n_eval_pairs, a.tag = a.n_train_videos or 24, min(a.n_eval_pairs, 6), a.tag or '_quick'

    import torch, sts, notebook_data as N
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    rules_file = os.path.join(HERE, 'state_rules_results.json')
    P, P_src = N.ca_params(rules_file, 'est' if a.teacher == 'agent' else 'orc')   # teacher's rule
    P_gold, _ = N.ca_params(rules_file, 'orc')                                         # exact notes for scoring
    print('teacher:', a.teacher, 'harness parameters:', P, 'from', P_src, flush=True)
    teach = '' if a.arm == 'answer_only' else f'_{a.teacher}'
    mix = f'_mix{a.mix_direct:g}' if a.mix_direct > 0 and a.arm != 'answer_only' else ''
    out_dir = os.path.join(RUNS, f'{a.arm}{teach}{mix}_s{a.seed}{a.tag}' + ('_e0' if a.epochs == 0 and not a.eval_only else ''))
    os.makedirs(out_dir, exist_ok=True)

    proc, model, params, _ = sts.build(a.seed, None)   # LoRA (r=16, attention) with B = 0: starts as the base model
    if a.init_lora or a.eval_only:
        sts.swap_lora(params, [v.to('cuda') for v in torch.load(a.eval_only or a.init_lora)])
    log, n_vid, n_ex, sec = [], 0, 0, 0.0
    if not a.eval_only and a.epochs > 0:
        splits = a.train_splits.split(',')
        est = load_teacher(a.teacher, splits) if a.arm != 'answer_only' else None
        ex, n_vid = build_train(a.arm, splits, a.n_train_videos, P, a.seed, a.q_per_video, est, a.mix_direct)
        n_ex = len(ex)
        print(f'{a.arm}: {n_ex} training examples from {n_vid} videos', flush=True)
        sec = train(proc, model, params, ex, a, log)
        torch.save([p.detach().cpu() for p in params], os.path.join(out_dir, 'lora.pt'))
        json.dump(dict(args=vars(a), teacher=a.teacher, harness=P, harness_from=P_src, n_videos=n_vid, n_examples=n_ex, train_sec=round(sec), log=log),
                  open(os.path.join(out_dir, 'train_log.json'), 'w'), indent=1)
    model.eval()
    t0 = time.time()
    variants, errs, examples = evaluate(proc, model, a, P_gold)
    summ = {v: summarize_rows(r) for v, r in variants.items()}
    e = {}
    if errs['seen']:
        e['seen_median_m'] = round(float(np.median(errs['seen'])), 3)
        e['visibility_agree'] = round(100 * float(np.mean(errs['vis'])), 1)
    if errs['est7']:
        est = np.array(errs['est7'])
        e['est7_median_m'] = round(float(np.nanmedian(est)), 3) if np.isfinite(est).any() else None
        e['est7_missing'] = round(100 * float(np.mean(~np.isfinite(est))), 1)
    for v, r in variants.items():
        with open(os.path.join(out_dir, f'rows_{a.eval_split}_{v}.json'), 'w') as fh:
            fh.write(json.dumps(dict(rows=r)) + '\n')
    res = dict(arm=a.arm, teacher=None if a.arm == 'answer_only' else a.teacher, eval_split=a.eval_split, n_eval_pairs=a.n_eval_pairs, harness=P, harness_from=P_src,
               train_videos=n_vid, train_examples=n_ex, train_sec=round(sec), eval_sec=round(time.time() - t0),
               variants=summ, note_errors=e, examples=examples)
    json.dump(res, open(os.path.join(out_dir, f'eval_{a.eval_split}.json'), 'w'), indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k != 'examples'}, indent=1, default=str))


if __name__ == '__main__':
    main()
