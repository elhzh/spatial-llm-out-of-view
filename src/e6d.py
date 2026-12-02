"""E6d: a helper note written for the student's doubt (student-directed note) vs a general note.

Pass rules: docs/gates/e6d_gates.md (written before this code). Reuses the E6a items, prompts and models.

    python e6d.py draft   --domain d1      # 3B option probabilities (multiple choice only; others reuse E6a)
    python e6d.py notes   --domain d     # 7B writes the directed and the focused note
    python e6d.py check   --domain d     # S0 on the calibration slice
    python e6d.py student --domain d     # 3B answers with directed / focused / general-facts notes
    python e6d.py report
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e6a import (DOMAINS, HERE, LET, MEDIA, OUT as E6A, VLM, boot, correct, load_items, media,   # noqa: E402
                 question_text, with_note)

OUT = os.path.join(HERE, 'e6d')
PREFILL = 'Fact:'
MAX_NEW = 48
NAME = {'d1': 'd1 video', 'd2': 'd2 photo', 'd3': 'd3 chart', 'd4': 'd4 small detail'}


def ddir(d):
    p = os.path.join(OUT, d); os.makedirs(p, exist_ok=True); return p


def e6a_json(d, name):
    return json.load(open(os.path.join(E6A, d, name)))


def items(d, n):
    its = load_items(d, n)
    return its


# ------------------------------------------------------------------------------------------------ prompts
def head(d):
    return f"A smaller model is answering this question about the {MEDIA[d]}.\n"


def directed_prompt(d, it, dr):
    q = question_text(d, it)
    if it['kind'] == 'mc':
        x, y = dr['top2']
        ask = (f"It is unsure between ({LET[x]}) {it['options'][x]} and ({LET[y]}) {it['options'][y]}. In at most 25 words "
               f"of plain statements, state only the fact in the {MEDIA[d]} that decides between these two options.")
    elif it['kind'] == 'yn':
        tf = 'true' if dr['pred'] == 1 else 'false'
        ask = (f"It thinks the statement is {tf} ({round(100 * dr['conf'])}% sure). In at most 25 words of plain statements, "
               f"state only the fact in the {MEDIA[d]} that shows whether the statement is true.")
    else:
        ask = (f"It answered '{dr['pred']}' ({round(100 * dr['conf'])}% sure). In at most 25 words of plain statements, state "
               f"only the fact in the {MEDIA[d]} that shows whether this answer is right, and if it is not, what the right "
               f"answer is.")
    return head(d) + f"The question:\n{q}\n\n" + ask


def focused_prompt(d, it):
    return (head(d) + f"The question:\n{question_text(d, it)}\n\nIn at most 25 words of plain statements, state only the fact "
            f"in the {MEDIA[d]} that decides the answer to this question.")


def strip_answer(note):
    return re.split(r'\n?\s*answer\s*:', note, flags=re.I)[0].strip()


def fmt_ok(note):
    body = note.strip()[len(PREFILL):].strip() if note.strip().startswith(PREFILL) else ''
    return bool(body) and len(note.split()) <= 40


# ------------------------------------------------------------------------------------------------ steps
def drafts(d, its):
    """Student first pass: E6a S (pred, conf, ms); for multiple choice, top-2 options from cmd_draft."""
    st = {r['id']: r['S'] for r in e6a_json(d, 'student.json')['rows']}
    out = {it['id']: dict(pred=st[it['id']]['pred'], conf=st[it['id']]['conf'], ms=st[it['id']]['ms']) for it in its}
    p = os.path.join(OUT, d, 'draft.json')
    if os.path.exists(p):
        for r in json.load(open(p))['rows']:
            if r['id'] in out:
                out[r['id']].update(top2=r['top2'], probs=r['probs'])
    return out


@torch.no_grad()
def cmd_draft(a):
    d = a.domain; its = items(d, a.n); m = VLM('s3b'); rows = []; same = 0
    st = {r['id']: r['S'] for r in e6a_json(d, 'student.json')['rows']}
    t0 = time.time()
    for k, it in enumerate(its):
        assert it['kind'] == 'mc'
        ims, vid = media(d, it)
        e = m.enc(ims, vid, question_text(d, it))
        lg = m.model(**e, logits_to_keep=1).logits[0, -1].float()
        p = torch.softmax(lg[[m.ids[x] for x in 'ABC']], 0).tolist()
        order = list(np.argsort(p)[::-1])
        rows.append(dict(id=it['id'], probs=[round(x, 4) for x in p], top2=[int(order[0]), int(order[1])]))
        same += int(order[0] == st[it['id']]['pred'])
        if k % 50 == 0:
            print(f'draft {d} {k}/{len(its)} {time.time() - t0:.0f}s', flush=True)
    res = dict(domain=d, n=len(rows), same_top_as_e6a=round(100 * same / len(rows), 1), rows=rows)
    json.dump(res, open(os.path.join(ddir(d), 'draft.json'), 'w'), indent=0)
    print('done draft', d, 'same top option as E6a %', res['same_top_as_e6a'], flush=True)


def cmd_notes(a):
    d = a.domain; its = items(d, a.n); dr = drafts(d, its); m = VLM('h7b'); rows = []
    ims, vid = media(d, its[0]); m.write(ims, vid, focused_prompt(d, its[0]), max_new=8)   # warm-up
    t0 = time.time()
    for k, it in enumerate(its):
        ims, vid = media(d, it)
        dn, dms, dtok, _ = m.write(ims, vid, directed_prompt(d, it, dr[it['id']]), max_new=MAX_NEW, prefill=PREFILL)
        fn, fms, ftok, _ = m.write(ims, vid, focused_prompt(d, it), max_new=MAX_NEW, prefill=PREFILL)
        rows.append(dict(id=it['id'], part=it['part'], directed=dn, d_ms=round(dms, 1), d_tok=dtok,
                         focused=fn, f_ms=round(fms, 1), f_tok=ftok))
        if k % 25 == 0:
            el = time.time() - t0
            print(f'notes {d} {k}/{len(its)} {el:.0f}s eta {el / (k + 1) * (len(its) - k - 1) / 60:.1f} min '
                  f'peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)
    res = dict(domain=d, n=len(rows), sec=round(time.time() - t0),
               peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), rows=rows)
    json.dump(res, open(os.path.join(ddir(d), f'notes{a.tag}.json'), 'w'), indent=0)
    print('done notes', d, res['sec'], 's', flush=True)


def cmd_check(a):
    d = a.domain; v = json.load(open(os.path.join(OUT, d, f'notes{a.tag}.json')))
    cal = [r for r in v['rows'] if r['part'] == 'cal'] or v['rows']
    out = {k: round(100 * float(np.mean([fmt_ok(r[k]) for r in cal])), 1) for k in ('directed', 'focused')}
    out['S0_pass'] = bool(min(out['directed'], out['focused']) >= 95)
    out['cap_hits'] = {k: int(sum(r[t] >= MAX_NEW for r in v['rows'])) for k, t in (('directed', 'd_tok'), ('focused', 'f_tok'))}
    print('check', d, json.dumps(out), flush=True)
    json.dump(out, open(os.path.join(ddir(d), f'check{a.tag}.json'), 'w'), indent=1)
    if not out['S0_pass']:
        sys.exit(2)


def cmd_student(a):
    d = a.domain; its = items(d, a.n); m = VLM('s3b')
    nt = {r['id']: r for r in json.load(open(os.path.join(OUT, d, f'notes{a.tag}.json')))['rows']}
    gen = {r['id']: r for r in e6a_json(d, 'notes_h7b.json')['rows']}
    ims, vid = media(d, its[0]); m.answer(its[0]['kind'], ims, vid, question_text(d, its[0]))   # warm-up
    rows = []; t0 = time.time()
    for k, it in enumerate(its):
        ims, vid = media(d, it); n = nt[it['id']]
        arms = {'S+directed': n['directed'], 'S+focused': n['focused'], 'S+general_facts': strip_answer(gen[it['id']]['note'])}
        row = dict(id=it['id'])
        for arm, note in arms.items():
            p, c, ms = m.answer(it['kind'], ims, vid, with_note(note, d, it))
            row[arm] = dict(pred=p, conf=round(c, 4), ms=round(ms, 1))
        rows.append(row)
        if k % 50 == 0:
            print(f'student {d} {k}/{len(its)} {time.time() - t0:.0f}s', flush=True)
    res = dict(domain=d, n=len(rows), sec=round(time.time() - t0), rows=rows)
    json.dump(res, open(os.path.join(ddir(d), f'student{a.tag}.json'), 'w'), indent=0)
    print('done student', d, res['sec'], 's', flush=True)


# ------------------------------------------------------------------------------------------------ report
def domain_arms(d, tag):
    its = {it['id']: it for it in load_items(d)}
    st = {r['id']: r for r in e6a_json(d, 'student.json')['rows']}
    gen = {r['id']: r for r in e6a_json(d, 'notes_h7b.json')['rows']}
    nt = {r['id']: r for r in json.load(open(os.path.join(OUT, d, f'notes{tag}.json')))['rows']}
    sd = {r['id']: r for r in json.load(open(os.path.join(OUT, d, f'student{tag}.json')))['rows']}
    A = {}
    for i in sd:
        it, s, g, n, x = its[i], st[i], gen[i], nt[i], sd[i]
        add = lambda arm, pred, ms, tok: A.setdefault(arm, []).append((i, it['group'], correct(d, it, pred), ms, tok))  # noqa: E731
        add('S', s['S']['pred'], s['S']['ms'], 0)
        add('7B alone', g['alone'], g['alone_ms'], 0)
        add('S + general note', s['S+h7b']['pred'], g['note_ms'] + s['S+h7b']['ms'], g['note_tokens'])
        add('S + general facts', x['S+general_facts']['pred'], g['note_ms'] + x['S+general_facts']['ms'], g['note_tokens'])
        add('S + directed note', x['S+directed']['pred'], s['S']['ms'] + n['d_ms'] + x['S+directed']['ms'], n['d_tok'])
        add('S + focused note', x['S+focused']['pred'], n['f_ms'] + x['S+focused']['ms'], n['f_tok'])
    return A


def diff(A, u, b):
    bm = {r[0]: r[2] for r in A[b]}; dg = {}
    for i, g, c, _, _ in A[u]:
        dg.setdefault(g, []).append(c - bm[i])
    return boot(dg)


def cmd_report(a):
    ARMS = ['S', '7B alone', 'S + general note', 'S + general facts', 'S + directed note', 'S + focused note']
    summ, L = {}, ['# E6d: a note written for the student\'s doubt (gates docs/gates/e6d_gates.md)', '',
                   'All 400 items per domain; % right / s per question / median helper-written tokens.', '',
                   '| arm | ' + ' | '.join(NAME[d] for d in DOMAINS) + ' |', '|---|' + '---|' * len(DOMAINS)]
    doms = [d for d in DOMAINS if os.path.exists(os.path.join(OUT, d, f'student{a.tag}.json'))]
    arms = {d: domain_arms(d, a.tag) for d in doms}
    for arm in ARMS:
        cells = []
        for d in DOMAINS:
            if d not in arms:
                cells.append('-'); continue
            r = arms[d][arm]
            acc = 100 * np.mean([x[2] for x in r]); t = np.mean([x[3] for x in r]) / 1000; tk = np.median([x[4] for x in r])
            summ.setdefault(d, {})[arm] = dict(acc=round(float(acc), 1), sec=round(float(t), 2), med_tok=float(tk))
            cells.append(f'{acc:.1f} / {t:.2f} / {tk:.0f}')
        L.append(f'| {arm} | ' + ' | '.join(cells) + ' |')
    comps = [('S + directed note', 'S + general note'), ('S + directed note', 'S + focused note'),
             ('S + directed note', 'S + general facts'), ('S + directed note', 'S'), ('S + directed note', '7B alone'),
             ('S + focused note', 'S + general note'), ('S + general note', 'S')]
    L += ['', '| U - B, points [95% CI] | ' + ' | '.join(NAME[d] for d in doms) + ' |', '|---|' + '---|' * len(doms)]
    D = {}
    for u, b in comps:
        cells = []
        for d in doms:
            m, ci = diff(arms[d], u, b); D.setdefault(d, {})[f'{u} - {b}'] = [m, ci]
            cells.append(f'{m} [{ci[0]}, {ci[1]}]')
        L.append(f'| {u} - {b} | ' + ' | '.join(cells) + ' |')
    g_main = {d: bool(D[d]['S + directed note - S + general note'][1][0] > 0 and
                      summ[d]['S + directed note']['med_tok'] <= summ[d]['S + general note']['med_tok']) for d in doms}
    g_s = {d: bool(D[d]['S + directed note - S + focused note'][1][0] > 0) for d in doms}
    gates = dict(G6d=dict(per_domain=g_main, n_pass=sum(g_main.values()), pass_=sum(g_main.values()) >= 2),
                 G6d_s=dict(per_domain=g_s, n_pass=sum(g_s.values()), pass_=sum(g_s.values()) >= 2))
    fb = {}
    for d in doms:
        S = {r[0]: r[2] for r in arms[d]['S']}
        for arm in ('S + general note', 'S + directed note', 'S + focused note'):
            fx = sum(1 for r in arms[d][arm] if r[2] and not S[r[0]]); br = sum(1 for r in arms[d][arm] if not r[2] and S[r[0]])
            fb.setdefault(d, {})[arm] = [fx, br]
    L += ['', f"**G6d: {'PASS' if gates['G6d']['pass_'] else 'MISS'}** ({gates['G6d']['n_pass']} of {len(doms)} domains: "
          + ', '.join(f'{NAME[d]} {"pass" if v else "miss"}' for d, v in g_main.items()) + ')',
          f"**G6d-s: {'PASS' if gates['G6d_s']['pass_'] else 'MISS'}** ({gates['G6d_s']['n_pass']} of {len(doms)}: "
          + ', '.join(f'{NAME[d]} {"pass" if v else "miss"}' for d, v in g_s.items()) + ')', '',
          'Answers fixed / broken vs S: ' + '; '.join(f'{NAME[d]}: ' + ', '.join(f'{k[4:]} {v[0]}/{v[1]}' for k, v in fb[d].items())
                                                    for d in doms)]
    checks = {d: json.load(open(os.path.join(OUT, d, f'check{a.tag}.json'))) for d in doms
              if os.path.exists(os.path.join(OUT, d, f'check{a.tag}.json'))}
    L.append('S0 format (calibration slice): ' + '; '.join(f"{NAME[d]} directed {c['directed']}%, focused {c['focused']}%, "
                                                         f"cap hits {c['cap_hits']}" for d, c in checks.items()))
    md = '\n'.join(L) + '\n'
    open(os.path.join(OUT, f'E6D_table{a.tag}.md'), 'w', encoding='utf-8').write(md)
    json.dump(dict(table=summ, diffs=D, gates=gates, fixed_broken=fb, checks=checks),
              open(os.path.join(OUT, f'e6d_summary{a.tag}.json'), 'w'), indent=1)
    print(md)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['draft', 'notes', 'check', 'student', 'report'])
    ap.add_argument('--domain', choices=DOMAINS)
    ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    if a.n and not a.tag:
        a.tag = f'_n{a.n}'
    {'draft': cmd_draft, 'notes': cmd_notes, 'check': cmd_check, 'student': cmd_student, 'report': cmd_report}[a.cmd](a)
