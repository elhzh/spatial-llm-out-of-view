"""E6b on video: one LoRA on the 7B helper, trained on the notes that made the 3B student right
(gates: docs/gates/e6b_gates.md, written before this code).

Plain: the 7B writes four notes for each training question about a video; the 3B student tries each; we keep the note
that made the student right (and more sure of the right option) and train a small add-on (LoRA) on the 7B with those
notes. A control add-on is trained on the same questions with a note picked at random. Then the 3B answers the 400
E6a video questions with notes from each add-on.

Technical:
  data   train + dev: Perception Test *valid* MC questions tagged object permanence / occlusion / containment / change
         detection (1,720 on 1,130 videos); dev = 200 questions picked by video (seed 6). test: the 400 E6a d1 items
         (Perception Test *train*); video ids asserted disjoint. Frames as E6a: 16, long side 448, cut-frame mapping.
  sample the untrained 7B, E6a d1 note prompt + 'Facts:' prefill, K = 4, temperature 0.8, top-p 0.95, <= 80 tokens.
  score  frozen 3B: p0 = P(correct option | no note), pk = P(correct | note k), softmax over A/B/C first tokens.
  select keep argmax_k pk if the student's top option is right, pk >= p0 + 0.10 and fmt_ok(note). rand: same questions,
         a random fmt_ok sample.
  train  LoRA r16 alpha 32 dropout 0.05 on q/k/v/o of the language model; lr 1e-4 cosine, 1 epoch, batch 1, 8-step
         accumulation, gradient checkpointing, bf16 base; loss on the note tokens after 'Facts:' (and the end token).
  test   the LoRA merged into the 7B weights (no extra time per token); greedy notes as in E6a.
Commands (outputs in <work>/e6b/):
  python e6b.py items | sample | score | select | train --set sel | train --set rand | dev | test --set sel |
         test --set rand | student | report          [--n N: smoke test on N items per part, tag _nN]
"""
import argparse, io, json, math, os, random, re, sys, time, zipfile
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e6a  # noqa: E402
from e6a import DATA, HERE, fmt_ok, note_prompt, question_text, with_note, PREFILL, VLM, boot  # noqa: E402

OUT = os.path.join(HERE, 'e6b')
SEED, K, N_DEV = 6, 4, 200
TAGS = {'object permanence', 'occlusion', 'containment', 'change detection'}
LORA = dict(r=16, alpha=32, dropout=0.05)
MARGIN = 0.10


def P(name, tag=''):
    os.makedirs(OUT, exist_ok=True)
    b, ext = os.path.splitext(name)
    return os.path.join(OUT, f'{b}{tag}{ext}')


# ------------------------------------------------------------------------------------------------ data
def _ann(split):
    z = zipfile.ZipFile(os.path.join(DATA, 'perception_test', f'mc_question_{split}_annotations.zip'))
    return json.loads(z.read(f'mc_question_{split}.json'))


def cmd_items(a):
    d = _ann('valid')
    qs = [dict(id=f"{vid}:{q['id']}", group=vid, kind='mc', question=q['question'], options=q['options'],
               label=int(q['answer_id']), video=vid, n_frames=d[vid]['metadata']['num_frames'],
               tags=sorted(TAGS & set(q['tag'])))
          for vid in sorted(d) for q in d[vid]['mc_question'] if TAGS & set(q['tag'])]
    vids = sorted({q['video'] for q in qs}); rng = np.random.default_rng(SEED); rng.shuffle(vids)
    dev_v, n = set(), 0
    for v in vids:   # whole videos into dev until 200 questions
        if n >= N_DEV:
            break
        dev_v.add(v); n += sum(q['video'] == v for q in qs)
    for q in qs:
        q['part'] = 'dev' if q['video'] in dev_v else 'train'
    test_v = {it['video'] for it in e6a.load_items('d1')}
    assert not ({q['video'] for q in qs} & test_v), 'video overlap between E6b training pool and the E6a test'
    json.dump(qs, open(P('items.json'), 'w'), indent=0)
    print('items', len(qs), 'train', sum(q['part'] == 'train' for q in qs), 'dev', sum(q['part'] == 'dev' for q in qs),
          'videos', len(vids), 'test videos disjoint: yes', flush=True)


def load(part, n=0):
    its = [q for q in json.load(open(P('items.json'))) if q['part'] == part]
    return its[:n] if n else its


def frames_valid(vid, n_total):
    """Same frame rule as e6a.frames_d1, from the valid split."""
    p = os.path.join(OUT, 'frames', vid + '.npz')
    if os.path.exists(p):
        return list(np.load(p)['f'])
    import av
    cut = json.load(open(os.path.join(DATA, 'perception_test', 'cut_frame_mapping_valid.json'))).get(vid, -1)
    last = (cut if cut and cut > 0 else n_total) - 1
    want = set(np.linspace(0, last, e6a.N_FRAMES).round().astype(int).tolist())
    z = e6a._zip(os.path.join(DATA, 'perception_test', 'valid_videos.zip'))
    cont = av.open(io.BytesIO(z.read(f'videos/{vid}.mp4'))); cont.streams.video[0].thread_type = 'AUTO'
    fr = []
    for k, f in enumerate(cont.decode(video=0)):
        if k in want:
            im = f.to_image(); s = e6a.FRAME_LONG / max(im.size)
            fr.append(np.asarray(im.resize((round(im.width * s / 28) * 28, round(im.height * s / 28) * 28))))
        if k >= last:
            break
    cont.close()
    while len(fr) < e6a.N_FRAMES:
        fr.append(fr[-1])
    os.makedirs(os.path.dirname(p), exist_ok=True); np.savez(p, f=np.stack(fr[:e6a.N_FRAMES]))
    return fr[:e6a.N_FRAMES]


def frames(it):
    return frames_valid(it['video'], it['n_frames']) if it['id'] in VALID_IDS else e6a.frames_d1(it['video'], it['n_frames'])


VALID_IDS = set()


def _resume(path):
    return json.load(open(path)) if os.path.exists(path) else {}


# ------------------------------------------------------------------------------------------------ LoRA
class LoRALinear(nn.Module):
    """Same form as mve_nowrope.LoRALinear (fp32 A, B; B zero-initialised), plus dropout on the LoRA input."""
    def __init__(self, base, r=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features, dtype=torch.float32, device=base.weight.device) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
        self.s = alpha / r; self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + (F.linear(F.linear(self.drop(x.float()), self.A), self.B) * self.s).to(x.dtype)


def attach(model):
    for p in model.parameters():
        p.requires_grad_(False)
    params, mods = [], []
    for layer in model.model.language_model.layers:
        at = layer.self_attn
        for nm in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            lo = LoRALinear(getattr(at, nm), **LORA); setattr(at, nm, lo); params += [lo.A, lo.B]; mods.append((at, nm, lo))
    return params, mods


@torch.no_grad()
def merge(model, path):
    """Load a saved LoRA and fold it into the bf16 weights, then put the plain Linear layers back."""
    params, mods = attach(model)
    vals = torch.load(path)['params']
    for p, v in zip(params, vals):
        p.data.copy_(v.to(p.device))
    for at, nm, lo in mods:
        lo.base.weight.data += (lo.B @ lo.A * lo.s).to(lo.base.weight.dtype)
        setattr(at, nm, lo.base)
    model.eval()


# ------------------------------------------------------------------------------------------------ steps
def cmd_sample(a):
    its = load('train', a.n); path = P('samples.json', a.tag); done = _resume(path)
    VALID_IDS.update(it['id'] for it in its)
    m = VLM('h7b'); t0 = time.time(); k0 = len(done)
    for k, it in enumerate(its):
        if it['id'] in done:
            continue
        vid = frames(it)
        torch.manual_seed(SEED * 100003 + k)
        torch.cuda.synchronize(); t1 = time.perf_counter()
        e = m.enc([], vid, note_prompt('d1', it), PREFILL)
        g = m.model.generate(**e, max_new_tokens=80, do_sample=True, temperature=0.8, top_p=0.95, num_return_sequences=K)
        L = e['input_ids'].shape[1]
        notes = [(PREFILL + m.proc.tokenizer.decode(s[L:], skip_special_tokens=True)).strip() for s in g]
        torch.cuda.synchronize()
        done[it['id']] = dict(notes=notes, ms=round(1000 * (time.perf_counter() - t1), 1))
        if len(done) % 25 == 0 or k == len(its) - 1:
            json.dump(done, open(path, 'w'), indent=0)
            r = (time.time() - t0) / max(1, len(done) - k0)
            print(f'sample {len(done)}/{len(its)} {time.time() - t0:.0f}s eta {r * (len(its) - len(done)) / 60:.0f} min '
                  f'peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)
    json.dump(done, open(path, 'w'), indent=0)
    print('done sample', len(done), flush=True)


@torch.no_grad()
def probs(m, vid, text):
    e = m.enc([], vid, text)
    lg = m.model(**e, logits_to_keep=1).logits[0, -1].float()
    return torch.softmax(lg[[m.ids[c] for c in 'ABC']], 0).tolist()


def cmd_score(a):
    its = load('train', a.n); VALID_IDS.update(it['id'] for it in its)
    S = json.load(open(P('samples.json', a.tag))); path = P('scores.json', a.tag); done = _resume(path)
    m = VLM('s3b'); t0 = time.time(); k0 = len(done)
    for k, it in enumerate(its):
        if it['id'] in done or it['id'] not in S:
            continue
        vid = frames(it); q = question_text('d1', it)
        p0 = probs(m, vid, q)
        pk = [probs(m, vid, with_note(n, 'd1', it)) for n in S[it['id']]['notes']]
        done[it['id']] = dict(p0=p0, pk=pk)
        if len(done) % 50 == 0:
            json.dump(done, open(path, 'w'), indent=0)
            r = (time.time() - t0) / max(1, len(done) - k0)
            print(f'score {len(done)}/{len(its)} {time.time() - t0:.0f}s eta {r * (len(its) - len(done)) / 60:.0f} min', flush=True)
    json.dump(done, open(path, 'w'), indent=0)
    print('done score', len(done), flush=True)


def cmd_select(a):
    its = {it['id']: it for it in load('train', a.n)}
    S = json.load(open(P('samples.json', a.tag))); C = json.load(open(P('scores.json', a.tag)))
    rng = random.Random(SEED); sel, rnd = [], []
    stats = dict(questions=len(C), fmt_ok_samples=0, student_right_no_note=0)
    for i, c in C.items():
        it, notes = its[i], S[i]['notes']; y = it['label']
        ok = [k for k, n in enumerate(notes) if fmt_ok(n)]
        stats['fmt_ok_samples'] += len(ok); stats['student_right_no_note'] += int(np.argmax(c['p0']) == y)
        good = [k for k in ok if np.argmax(c['pk'][k]) == y and c['pk'][k][y] >= c['p0'][y] + MARGIN]
        if good:
            kb = max(good, key=lambda k: c['pk'][k][y])
            sel.append(dict(id=i, note=notes[kb]))
            rnd.append(dict(id=i, note=notes[rng.choice(ok)]))
    if not sel and a.n:   # smoke test only: exercise the training code even when nothing is selected
        sel = [dict(id=i, note=S[i]['notes'][0]) for i in C][:4]; rnd = list(sel); stats['smoke_fallback'] = True
    stats.update(kept=len(sel), T0_pass=len(sel) >= 300)
    json.dump(sel, open(P('train_sel.json', a.tag), 'w'), indent=0)
    json.dump(rnd, open(P('train_rand.json', a.tag), 'w'), indent=0)
    json.dump(stats, open(P('select.json', a.tag), 'w'), indent=1)
    print('select', json.dumps(stats), flush=True)
    if not stats['T0_pass'] and not a.n:
        sys.exit('T0 stop: fewer than 300 notes survive selection')


def cmd_train(a):
    its = {it['id']: it for it in load('train')}; VALID_IDS.update(its)
    ex = json.load(open(P(f'train_{a.set}.json', a.tag)))
    m = VLM('h7b'); model = m.model
    params, _ = attach(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False; model.train()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    order = list(range(len(ex))); random.Random(SEED).shuffle(order)
    if a.steps:
        order = order[:a.steps]
    n_opt = math.ceil(len(order) / 8)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, n_opt) / n_opt)))
    t0 = time.time(); losses, skipped = [], 0
    for k, j in enumerate(order):
        it = its[ex[j]['id']]; vid = frames(it); pr = note_prompt('d1', it)
        comp = ex[j]['note'][len(PREFILL):] + '<|im_end|>'
        ep = m.enc([], vid, pr, PREFILL); ef = m.enc([], vid, pr, PREFILL + comp)
        Lp, Lf = ep['input_ids'].shape[1], ef['input_ids'].shape[1]
        if not torch.equal(ef['input_ids'][0, :Lp], ep['input_ids'][0]):
            skipped += 1; continue
        L = Lf - Lp
        out = model(**ef, logits_to_keep=L + 1)
        loss = F.cross_entropy(out.logits[0, :-1].float(), ef['input_ids'][0, -L:])
        (loss / 8).backward(); losses.append(float(loss))
        if (k + 1) % 8 == 0 or k == len(order) - 1:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if k % 50 == 0:
            print(f'train {a.set} {k}/{len(order)} loss {np.mean(losses[-50:]):.3f} {time.time() - t0:.0f}s '
                  f'peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)
    meta = dict(set=a.set, n=len(order), skipped=skipped, lr=a.lr, lora=LORA, sec=round(time.time() - t0),
                peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                loss_first50=round(float(np.mean(losses[:50])), 4), loss_last50=round(float(np.mean(losses[-50:])), 4))
    torch.save(dict(params=[p.detach().cpu() for p in params], meta=meta), P(f'lora_{a.set}.pt', a.tag))
    print('done train', json.dumps(meta), flush=True)


def _helper(a):
    m = VLM('h7b')
    if a.set != 'none':
        merge(m.model, P(f'lora_{a.set}.pt', a.tag))
    return m


def cmd_dev(a):
    """T1: format of LoRA_sel notes on the dev questions (and their length)."""
    its = load('dev', a.n); VALID_IDS.update(it['id'] for it in its)
    m = _helper(a); rows = []
    for it in its:
        note, ms, ntok, _ = m.write([], frames(it), note_prompt('d1', it), prefill=PREFILL)
        rows.append(dict(id=it['id'], note=note, note_ms=round(ms, 1), note_tokens=ntok))
    ok = float(np.mean([fmt_ok(r['note']) for r in rows]))
    res = dict(set=a.set, n=len(rows), T1_format_ok=round(100 * ok, 1), T1_pass=ok >= 0.95,
               median_tokens=float(np.median([r['note_tokens'] for r in rows])), rows=rows)
    json.dump(res, open(P(f'dev_{a.set}.json', a.tag), 'w'), indent=0)
    print('dev', a.set, res['T1_format_ok'], 'median tokens', res['median_tokens'], flush=True)


def cmd_test(a):
    """Notes (greedy, as E6a) and the helper's own answer, on the 400 E6a d1 items, with the merged LoRA."""
    its = e6a.load_items('d1', a.n)
    m = _helper(a); e6a.warm(m, 'd1', its[0]); t0 = time.time(); rows = []
    for k, it in enumerate(its):
        ims, vid = e6a.media('d1', it)
        note, nms, ntok, intok = m.write(ims, vid, note_prompt('d1', it), prefill=PREFILL)
        p, c, ams = m.answer('mc', ims, vid, question_text('d1', it))
        rows.append(dict(id=it['id'], note=note, note_ms=round(nms, 1), note_tokens=ntok, alone=p, alone_conf=round(c, 4), alone_ms=round(ams, 1)))
        if k % 50 == 0:
            print(f'test {a.set} {k}/{len(its)} {time.time() - t0:.0f}s', flush=True)
    res = dict(set=a.set, n=len(rows), sec=round(time.time() - t0), peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), rows=rows)
    json.dump(res, open(P(f'notes_{a.set}.json', a.tag), 'w'), indent=0)
    print('done test', a.set, res['sec'], 's', flush=True)


def strip_answer(note):
    return re.split(r'answer\s*:', note, flags=re.I)[0].strip()


def cmd_student(a):
    its = e6a.load_items('d1', a.n)
    N = {s: {r['id']: r for r in json.load(open(P(f'notes_{s}.json', a.tag)))['rows']} for s in ('sel', 'rand')}
    m = VLM('s3b'); e6a.warm(m, 'd1', its[0]); rows = []; t0 = time.time()
    for k, it in enumerate(its):
        ims, vid = e6a.media('d1', it); row = dict(id=it['id'])
        arms = {'S': question_text('d1', it), 'S+sel': with_note(N['sel'][it['id']]['note'], 'd1', it),
                'S+rand': with_note(N['rand'][it['id']]['note'], 'd1', it),
                'S+sel_noanswer': with_note(strip_answer(N['sel'][it['id']]['note']), 'd1', it)}
        for arm, txt in arms.items():
            p, c, ms = m.answer('mc', ims, vid, txt)
            row[arm] = dict(pred=p, conf=round(c, 4), ms=round(ms, 1))
        rows.append(row)
        if k % 50 == 0:
            print(f'student {k}/{len(its)} {time.time() - t0:.0f}s', flush=True)
    json.dump(dict(n=len(rows), sec=round(time.time() - t0), rows=rows), open(P('student.json', a.tag), 'w'), indent=0)
    print('done student', round(time.time() - t0), 's', flush=True)


def cmd_report(a):
    its = {it['id']: it for it in e6a.load_items('d1', a.n)}
    ann = _ann('train'); tags = {f"{v}:{q['id']}": sorted(TAGS & set(q['tag'])) for v in ann for q in ann[v]['mc_question']}
    st = {r['id']: r for r in json.load(open(P('student.json', a.tag)))['rows']}
    N = {s: {r['id']: r for r in json.load(open(P(f'notes_{s}.json', a.tag)))['rows']} for s in ('sel', 'rand')}
    e6_n = {r['id']: r for r in json.load(open(os.path.join(e6a.OUT, 'd1', 'notes_h7b.json')))['rows']}
    e6_s = {r['id']: r for r in json.load(open(os.path.join(e6a.OUT, 'd1', 'student.json')))['rows']}
    ok = lambda i, p: int(p == its[i]['label'])
    A = {}
    for i in st:
        r = st[i]
        A.setdefault('S', []).append((i, ok(i, r['S']['pred']), r['S']['ms']))
        A.setdefault('7B alone', []).append((i, ok(i, e6_n[i]['alone']), e6_n[i]['alone_ms']))
        A.setdefault('S+7B note (untrained, E6a)', []).append((i, ok(i, e6_s[i]['S+h7b']['pred']), e6_n[i]['note_ms'] + e6_s[i]['S+h7b']['ms']))
        for s in ('sel', 'rand'):
            A.setdefault(f'S+LoRA_{s} note', []).append((i, ok(i, r[f'S+{s}']['pred']), N[s][i]['note_ms'] + r[f'S+{s}']['ms']))
        A.setdefault('S+LoRA_sel note, Answer line removed', []).append((i, ok(i, r['S+sel_noanswer']['pred']), N['sel'][i]['note_ms'] + r['S+sel_noanswer']['ms']))
        A.setdefault('7B+LoRA_sel alone', []).append((i, ok(i, N['sel'][i]['alone']), N['sel'][i]['alone_ms']))
        na = e6a.note_answer('d1', its[i], N['sel'][i]['note'])
        A.setdefault('LoRA_sel note Answer line', []).append((i, int(na is not None and ok(i, na)), None))
    same_S = float(np.mean([st[i]['S']['pred'] == e6_s[i]['S']['pred'] for i in st]))

    def diff(u, b, ids):
        cb = {x[0]: x[1] for x in A[b]}; dd = {}
        for x in A[u]:
            if x[0] in ids:
                dd.setdefault(its[x[0]]['group'], []).append(x[1] - cb[x[0]])
        return boot(dd)

    L = ['# E6b on video: results (gates docs/gates/e6b_gates.md)', '',
         f'Student "alone" answers identical to the E6a run on {100 * same_S:.1f}% of items.', '']
    summ = {}
    for label, ids in (('all 400 test items (primary)', set(st)), ('E6a scoring slice, 300', {i for i in st if its[i]['part'] == 'score'})):
        L += [f'## {label}', '', '| arm | accuracy % | s per question |', '|---|---|---|']
        for k, v in A.items():
            vv = [x for x in v if x[0] in ids]
            c = '' if vv[0][2] is None else f'{np.mean([x[2] for x in vv]) / 1000:.2f}'
            L.append(f'| {k} | {100 * np.mean([x[1] for x in vv]):.1f} | {c} |')
        rows = [('S+LoRA_sel note', 'S'), ('S+LoRA_sel note', '7B alone'), ('S+LoRA_sel note', 'S+LoRA_rand note'),
                ('S+LoRA_sel note', 'S+7B note (untrained, E6a)'), ('S+LoRA_rand note', 'S'), ('S+LoRA_sel note, Answer line removed', 'S'),
                ('7B+LoRA_sel alone', '7B alone')]
        L += ['', '| U | B | U - B [95% CI, bootstrap over videos] |', '|---|---|---|']
        res = {}
        for u, b in rows:
            mm, ci = diff(u, b, ids); res[(u, b)] = (mm, ci); L.append(f'| {u} | {b} | {mm} [{ci[0]}, {ci[1]}] |')
        g_v = res[('S+LoRA_sel note', 'S')][1][0] > 0 and res[('S+LoRA_sel note', '7B alone')][1][0] > 0
        g_s = res[('S+LoRA_sel note', 'S+LoRA_rand note')][1][0] > 0
        Sd = {x[0]: x[1] for x in A['S']}
        fb = {u: (sum(1 for x in A[u] if x[0] in ids and x[1] and not Sd[x[0]]), sum(1 for x in A[u] if x[0] in ids and not x[1] and Sd[x[0]]))
              for u in ('S+7B note (untrained, E6a)', 'S+LoRA_sel note', 'S+LoRA_rand note')}
        L += ['', f'**G6b-v: {"PASS" if g_v else "MISS"}**; **G6b-sel: {"PASS" if g_s else "MISS"}**', '',
              'Answers fixed / broken vs S: ' + '; '.join(f'{u} {f} / {b}' for u, (f, b) in fb.items()), '']
        summ[label] = dict(G6b_v=g_v, G6b_sel=g_s, fixed_broken=fb, diffs={f'{u} - {b}': v for (u, b), v in res.items()})
    L += ['## Per tag (all 400; an item can carry several tags)', '', '| tag | n | S | S+7B untrained | S+LoRA_sel | S+LoRA_rand |', '|---|---|---|---|---|---|']
    for t in sorted(TAGS):
        ids = [i for i in st if t in tags.get(i, [])]
        acc = lambda k: 100 * np.mean([x[1] for x in A[k] if x[0] in set(ids)])
        L.append(f"| {t} | {len(ids)} | {acc('S'):.1f} | {acc('S+7B note (untrained, E6a)'):.1f} | {acc('S+LoRA_sel note'):.1f} | {acc('S+LoRA_rand note'):.1f} |")
    med = {s: float(np.median([r['note_tokens'] for r in N[s].values()])) for s in N}
    med0 = float(np.median([e6_n[i]['note_tokens'] for i in st]))
    L += ['', f'Median note tokens: untrained {med0}, LoRA_sel {med["sel"]}, LoRA_rand {med["rand"]}; '
          f'T3 length check (LoRA_sel <= 1.25x untrained): {"pass" if med["sel"] <= 1.25 * med0 else "exceeded (reported)"}.']
    summ.update(same_S=same_S, median_tokens=dict(untrained=med0, **med))
    open(P('E6B_table.md', a.tag), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    json.dump(summ, open(P('e6b_summary.json', a.tag), 'w'), indent=1, default=str)
    print('\n'.join(L))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['items', 'sample', 'score', 'select', 'train', 'dev', 'test', 'student', 'report'])
    ap.add_argument('--set', default='sel', choices=['sel', 'rand', 'none'])
    ap.add_argument('--n', type=int, default=0); ap.add_argument('--tag', default='')
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--steps', type=int, default=0)
    a = ap.parse_args()
    if a.n and not a.tag:
        a.tag = f'_n{a.n}'
    VALID_IDS.update(q['id'] for q in json.load(open(P('items.json')))) if a.cmd != 'items' and os.path.exists(P('items.json')) else None
    {'items': cmd_items, 'sample': cmd_sample, 'score': cmd_score, 'select': cmd_select, 'train': cmd_train,
     'dev': cmd_dev, 'test': cmd_test, 'student': cmd_student, 'report': cmd_report}[a.cmd](a)
