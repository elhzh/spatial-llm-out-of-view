"""E6e: help only the step the student is stuck on (student-located, helper-blind sub-question help).

Pass rules: docs/gates/e6e_gates.md (written before this code). Reuses the E6a items, prompts, models and scoring,
and the E6d focused note (control and parse-failure fallback).

    python e6e.py helper  --domain d [--part cal|score] [--n N]  # 7B: split into sub-questions, then answer every step blind
    python e6e.py check   --domain d                             # S0 split format on the calibration slice + S0b audit file
    python e6e.py student --domain d [--part cal|score] [--n N]  # 3B: answer each step (confidence), then the note arms
    python e6e.py report  [--n N]

Plain: the 7B writes 2-4 small questions; the 3B answers each and we record how sure it is; the 7B answers every small
question in a fresh session that holds only the picture and that small question (it never sees the 3B's answers); the
3B then answers the main question with a note about one step (the method: the step it was least sure of) or the
controls (random step, surest step, all steps, wrong or irrelevant note).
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
                 question_text, with_note, _norm)

OUT = os.path.join(HERE, 'e6e')
E6D = os.path.join(HERE, 'e6d')
NAME = {'d1': 'd1 video', 'd2': 'd2 photo', 'd3': 'd3 chart', 'd4': 'd4 small detail'}
SPLIT_MAX, STEP_MAX, SEED, FOLDS = 80, 24, 7, 5
TAUS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]   # 1.01 = always split
N_SAMPLES, TEMP = 3, 0.7

# Fixed examples per domain, written from the question types only (never from item answers), 2026-11-29.
# Revised after the smoke test (before any real run): no example step restates the main question, because the 7B's
# answer to such a step is its answer to the main question, which the note must not carry (plan E6e.3).
EXAMPLES = {
    'd1': [("Where is the ball at the end of the video?",
            ["Which container is the ball in at the start?", "Which containers are moved or swapped, and in what order?"]),
           ("Which cup hides the ball after the cups are shuffled?",
            ["Which cup is the ball put under?", "Which two cups are swapped first?", "Which two cups are swapped after that?"]),
           ("Is the toy still on the table at the end?",
            ["Where is the toy at the start?", "Does anyone pick up, cover or move the toy?"])],
    'd2': [("Statement: The cat is to the left of the dog.",
            ["Where is the cat in the photo?", "Where is the dog in the photo?"]),
           ("Statement: The car is behind the bench.",
            ["Where is the car in the photo?", "Where is the bench in the photo?", "Which of the two is closer to the camera?"]),
           ("Statement: The cup is inside the bag.",
            ["Where is the cup?", "Where is the bag, and is it open?"])],
    'd3': [("What is the difference between the highest and the lowest value of the blue bars?",
            ["What is the highest value among the blue bars?", "What is the lowest value among the blue bars?"]),
           ("What is the average of the values for 2018, 2019 and 2020?",
            ["What is the value for 2018?", "What is the value for 2019?", "What is the value for 2020?"]),
           ("In which year was the share of exports the largest?",
            ["Which line or bar shows the share of exports?", "What are its values in each year?"])],
    'd4': [("What color is the sign on the left?",
            ["Where is the sign on the left side of the photo?", "What is on or around that sign?"]),
           ("What brand is the laptop on the desk?",
            ["Where is the desk in the photo?", "Where is the laptop on it?", "What logo or text is on the laptop's lid?"]),
           ("What is written on the man's shirt?",
            ["Where is the man in the photo?", "Where on his shirt is there text or a logo?"])],
}


def ddir(d):
    p = os.path.join(OUT, d); os.makedirs(p, exist_ok=True); return p


def part_tag(a):
    return a.tag if a.n else f'_{a.part}'


# ------------------------------------------------------------------------------------------------ prompts
def split_prompt(d, it):
    ex = '\n\n'.join(f"Question: {q}\n" + '\n'.join(f'{k + 1}. {s}' for k, s in enumerate(ss)) for q, ss in EXAMPLES[d])
    q = it['question'] if it['kind'] != 'yn' else f"Statement: {it['question']}"
    if it['kind'] == 'mc':
        q += '\nOptions: ' + '; '.join(f'({LET[k]}) {o}' for k, o in enumerate(it['options']))
    return (f"Break a question about this {MEDIA[d]} into small steps. Write 2 to 4 short questions, one per line, that "
            f"are needed before the final answer. The last question must not ask for the final answer itself, and no question may "
            f"repeat or reword the question. Do not answer them.\n\nExamples:\n{ex}\n\nNow this {MEDIA[d]}.\n"
            f"Question: {q}")


def restates(s, question):
    """A step that copies or restates the main question (>= 90% of its content words; S0 prompt fix 2026-11-29, was 75%): its answer would be the 7B's
    answer to the main question, which the note must not carry (plan E6e.3), so it is dropped."""
    qw, sw = _words(question), _words(s)
    return _norm(question) in _norm(s) or bool(qw and len(sw & qw) >= 0.9 * len(qw))


def parse_split(raw, question):
    subs, dropped = [], 0
    for line in raw.splitlines():
        m = re.match(r'\s*\d+[.)]\s*(.+?\?)\s*$', line)
        if m:
            if restates(m.group(1), question):
                dropped += 1
            else:
                subs.append(m.group(1).strip())
    subs = subs[:4]
    return subs, 2 <= len(subs) <= 4, dropped


def step_prompt(d, q):
    """The 7B's blind context: the picture and the sub-question only (S3)."""
    return f"Look at the {MEDIA[d]}.\nQuestion: {q}\nAnswer in at most 15 words."


def blind_violations(prompt, d, q, it, student=None):
    """S3 as a structured check (audit 2026-11-29, 4.13): the step prompt may contain only the fixed instruction and
    the sub-question q. Returns a list of violations (empty = blind). Forbidden: the main question when q does not
    restate it, any option text not already in q, and any student output (draft answers, step answers)."""
    v = []
    if prompt != step_prompt(d, q):
        v.append('prompt differs from the fixed template')
    body = prompt.replace(step_prompt(d, ''), '')   # the template with an empty q leaves only fixed text
    if restates(q, it['question']):
        v.append('sub-question restates the main question')
    for o in it.get('options') or []:
        if _norm(o) and _norm(o) in _norm(prompt) and _norm(o) not in _norm(q):
            v.append(f'option text outside q: {o}')
    for s in (student or []):
        if s and _norm(str(s)) and f' {_norm(str(s))} ' in f' {_norm(prompt)} ' and _norm(str(s)) not in _norm(q):
            v.append(f'student output in prompt: {s}')
    if 'smaller model' in body or 'student' in body.lower():
        v.append('mentions the student')
    return v


def locate_prompt(d, q):
    return f"Look at the {MEDIA[d]}.\nQuestion: {q}\nAnswer in a few words."


def strip_ans(s):
    return re.sub(r'^\s*answer\s*:\s*', '', s, flags=re.I).strip()


def note_text(form, k, subs, A, a, c):
    """Code-filled note forms (gates): N1, N1b, N2, N3."""
    if form == 'N1':
        return f'Fact: {A}'
    base = f'You were unsure about: {subs[k]} A larger model answered: {A}.'
    if form == 'N1b':
        return base
    others = [i for i in range(len(subs)) if i != k]
    if not others:
        return base
    lst = '; '.join(f'{subs[i]} {a[i]}' + (f' ({round(100 * c[i])}% sure)' if form == 'N3' else '') for i in others)
    return (base + f' Your answers to the other steps: {lst}. Use the larger model\'s answer for that step; your other '
            f'answers may need updating if they depend on it.')


def all_steps_text(form, subs, A, a):
    s = ' '.join(f'{q} A larger model answered: {x}.' for q, x in zip(subs, A))
    return s if form == 'N1b' else s + ' Use these answers for the steps; your own answers may need updating.'


# ------------------------------------------------------------------------------------------------ model calls
@torch.no_grad()
def ask(m, d, it, ims, vid, text, plabel=False):
    """3B answer of the main question: pred, conf, ms, and (if asked) the probability of the right answer."""
    torch.cuda.synchronize(); t0 = time.perf_counter()
    e = m.enc(ims, vid, text)
    pl = None
    if it['kind'] in ('yn', 'mc'):
        lg = m.model(**e, logits_to_keep=1).logits[0, -1].float()
        keys = ['No', 'Yes'] if it['kind'] == 'yn' else ['A', 'B', 'C']
        p = torch.softmax(lg[[m.ids[k] for k in keys]], 0)
        pred, conf, pl = int(p.argmax()), float(p.max()), float(p[it['label']])
        torch.cuda.synchronize(); ms = 1000 * (time.perf_counter() - t0)
    else:
        g = m.model.generate(**e, max_new_tokens=16, do_sample=False, output_scores=True, return_dict_in_generate=True)
        new = g.sequences[0, e['input_ids'].shape[1]:]
        lp = [float(torch.log_softmax(s[0].float(), -1)[t]) for s, t in zip(g.scores, new)]
        pred = m.proc.tokenizer.decode(new, skip_special_tokens=True).strip()
        conf = float(np.exp(np.mean(lp))) if lp else 0.0
        torch.cuda.synchronize(); ms = 1000 * (time.perf_counter() - t0)
        if plabel:   # not timed: diagnostic only
            pl = forced_prob(m, ims, vid, text, str(it['label']))
    # full precision in raw files (audit 4.13); round only in reports
    return dict(pred=pred, conf=conf, ms=ms, pl=pl)


@torch.no_grad()
def forced_prob(m, ims, vid, text, target):
    L = len(m.proc.tokenizer.encode(target, add_special_tokens=False))
    e = m.enc(ims, vid, text, prefill=target)
    lg = m.model(**e).logits[0, -L - 1:-1].float()
    tg = e['input_ids'][0, -L:]
    return float(np.exp(torch.log_softmax(lg, -1).gather(1, tg[:, None]).mean().item()))


@torch.no_grad()
def short_answer(m, ims, vid, text, sample=False, max_new=12):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    e = m.enc(ims, vid, text)
    kw = dict(do_sample=True, temperature=TEMP, top_p=1.0) if sample else dict(do_sample=False)
    g = m.model.generate(**e, max_new_tokens=max_new, output_scores=True, return_dict_in_generate=True, **kw)
    new = g.sequences[0, e['input_ids'].shape[1]:]
    lp = [float(torch.log_softmax(s[0].float(), -1)[t]) for s, t in zip(g.scores, new)]
    out = m.proc.tokenizer.decode(new, skip_special_tokens=True).strip()
    torch.cuda.synchronize()
    return out, (float(np.exp(np.mean(lp))) if lp else 0.0), 1000 * (time.perf_counter() - t0)


# ------------------------------------------------------------------------------------------------ steps
def items(a):
    return load_items(a.domain, a.n, 'all' if a.n else a.part) if a.n or a.part == 'cal' else \
        [it for it in load_items(a.domain) if it['part'] == 'score']


def cmd_helper(a):
    d = a.domain; its = items(a)
    if a.limit:
        its = its[:a.limit]
    m = VLM('h7b'); rows = []
    ims, vid = media(d, its[0]); m.write(ims, vid, split_prompt(d, its[0]), max_new=8)   # warm-up
    t0 = time.time()
    for k, it in enumerate(its):
        ims, vid = media(d, it)
        raw, sms, stok, _ = m.write(ims, vid, split_prompt(d, it), max_new=SPLIT_MAX, prefill='1.')
        subs, ok, ndrop = parse_split(raw, it['question'])
        A, ams, atok = [], [], []
        for q in subs:
            p = step_prompt(d, q)
            bad = blind_violations(p, d, q, it)   # S3 (the helper pass runs before any student output exists)
            assert not bad, (it['id'], bad)
            x, xms, xtok, _ = m.write(ims, vid, p, max_new=STEP_MAX, prefill='Answer:')
            A.append(strip_ans(x)); ams.append(round(xms, 1)); atok.append(xtok)
        rows.append(dict(id=it['id'], part=it['part'], raw=raw, subs=subs, parse_ok=ok, dropped=ndrop, split_ms=round(sms, 1),
                         split_tok=stok, A=A, A_ms=ams, A_tok=atok))
        if k % 25 == 0:
            el = time.time() - t0
            print(f'helper {d} {k}/{len(its)} {el:.0f}s eta {el / (k + 1) * (len(its) - k - 1) / 60:.1f} min '
                  f'peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)
    res = dict(domain=d, n=len(rows), sec=round(time.time() - t0),
               peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), rows=rows)
    json.dump(res, open(os.path.join(ddir(d), f'helper{part_tag(a)}.json'), 'w'), indent=0)
    print('done helper', d, res['sec'], 's', flush=True)


def _words(s):
    s = re.sub(r"(\w)'s\b", r"\1 is", str(s).lower())   # what's -> what is
    return {w for w in _norm(s).split() if len(w) > 2}


def cmd_check(a):
    """S0: >= 90% of calibration splits parse into 2-4 sub-questions. S0b: audit file of 50 splits for reading."""
    d = a.domain; tag = a.tag if a.n else '_cal'
    v = json.load(open(os.path.join(OUT, d, f'helper{tag}.json')))
    its = {it['id']: it for it in load_items(d)}
    cal = [r for r in v['rows'] if r['part'] == 'cal'] or v['rows']
    ok = 100 * float(np.mean([r['parse_ok'] for r in cal]))
    aud, flags = [], dict(copy=0, restates=0, states_answer=0, no_overlap=0, long_answer=0)
    for r in cal[:50]:
        it = its[r['id']]; qw = _words(it['question']); lab = _norm(str(it['label'])) if it['kind'] == 'open' else None
        f = []
        for s, x in zip(r['subs'], r['A']):
            sw = _words(s)
            if _norm(s) == _norm(it['question']):
                f.append('copy')
            if qw and len(sw & qw) >= 0.9 * len(qw):
                f.append('restates')
            if lab and len(lab) > 1 and re.search(r'\b' + re.escape(lab) + r'\b', _norm(s)):
                f.append('states_answer')
            if not (sw & qw):
                f.append('no_overlap')
            if len(x.split()) > 15:
                f.append('long_answer')
        for x in set(f):
            flags[x] += 1
        aud.append(dict(id=r['id'], question=it['question'], options=it.get('options'), label=it['label'],
                        subs=r['subs'], A=r['A'], parse_ok=r['parse_ok'], auto_flags=sorted(set(f))))
    gen = {r['id']: r for r in json.load(open(os.path.join(E6A, d, 'notes_h7b.json')))['rows']}
    lk = [any(leak(d, its[r['id']], x, gen[r['id']]['alone']) for x in r['A']) for r in cal if r['parse_ok']]
    out = dict(leak_any_step_pct=round(100 * float(np.mean(lk)), 1) if lk else None, dropped_restating_steps=int(sum(r.get('dropped', 0) for r in cal)), S0_parse_pct=round(ok, 1), S0_pass=bool(ok >= 90), n_cal=len(cal),
               n_subs=dict(zip(*np.unique([len(r['subs']) for r in cal], return_counts=True))) if cal else {},
               audit_auto_flags_items=flags, sec_per_item=round(v['sec'] / max(1, v['n']), 2), peak_mem_gb=v['peak_mem_gb'])
    out['n_subs'] = {int(k): int(c) for k, c in out['n_subs'].items()}
    json.dump(out, open(os.path.join(ddir(d), f'check{tag}.json'), 'w'), indent=1)
    json.dump(aud, open(os.path.join(ddir(d), f'audit{tag}.json'), 'w'), indent=1)
    print('check', d, json.dumps(out), flush=True)
    if not out['S0_pass']:
        sys.exit(2)


def leak(d, it, A, alone):
    """Does a step answer carry the 7B's answer to the main question? (reported, S0 prompt fix 2026-11-29)"""
    s = _norm(A)
    if it['kind'] == 'yn':
        return s.split()[:1] in (['yes'], ['no'])
    if it['kind'] == 'mc':
        o = _norm(it['options'][alone]) if isinstance(alone, int) else ''
        return bool(o) and o in s
    a = _norm(alone)
    return bool(a) and a in s.split() or (len(a.split()) > 1 and f' {a} ' in f' {s} ')


def focused_notes(d):
    p = os.path.join(E6D, d, 'notes.json')
    return {r['id']: r['focused'] for r in json.load(open(p))['rows']} if os.path.exists(p) else {}


def cmd_student(a):
    d = a.domain; its = items(a); tag = part_tag(a)
    H = {r['id']: r for r in json.load(open(os.path.join(OUT, d, f'helper{tag}.json')))['rows']}
    its = [it for it in its if it['id'] in H]
    pool = [H[it['id']] for it in its if H[it['id']]['parse_ok']]
    foc = focused_notes(d)
    gen = {r['id']: r for r in json.load(open(os.path.join(E6A, d, 'notes_h7b.json')))['rows']}
    m = VLM('s3b')
    ims, vid = media(d, its[0]); m.answer(its[0]['kind'], ims, vid, question_text(d, its[0]))   # warm-up
    rows = []; t0 = time.time()
    for n_it, it in enumerate(its):
        h = H[it['id']]; ims, vid = media(d, it); qt = question_text(d, it)
        rng = np.random.default_rng([SEED, n_it])
        row = dict(id=it['id'], part=it['part'], K=len(h['subs']), parse_ok=h['parse_ok'])
        row['none'] = ask(m, d, it, ims, vid, qt, plabel=True)
        # leak rule (your choice 2026-11-29): a step whose 7B answer carries the 7B-alone answer to the main question
        # is never used for the note; weakest / surest / random / all are taken over the non-leaking steps only.
        # audit 2026-11-29 (4.2): the rule can drop a useful atomic fact, so it is a switch, reported as a condition;
        # --leak-rule on reproduces the 2026-11-29 run
        lk = (lambda x: leak(d, it, x, gen[it['id']]['alone'])) if a.leak_rule == 'on' else (lambda x: False)  # noqa: E731
        allowed = [k for k, x in enumerate(h['A']) if not lk(x)] if h['parse_ok'] else []
        row['leak'] = [bool(leak(d, it, x, gen[it['id']]['alone'])) for x in h['A']] if h['parse_ok'] else []
        row['allowed'] = allowed
        if h['parse_ok'] and not allowed:
            row['all_leak'] = True
        if not h['parse_ok'] or not allowed:   # fallback: E6d focused note for every method arm (counted)
            row['fallback'] = ask(m, d, it, ims, vid, with_note(foc.get(it['id'], ''), d, it))
            rows.append(row); continue
        subs, A = h['subs'], h['A']; K = len(subs)
        a_, c_, lms = [], [], []
        for q in subs:   # locate: the 3B answers each step
            x, c, ms = short_answer(m, ims, vid, locate_prompt(d, q))
            a_.append(x); c_.append(c); lms.append(ms)   # full precision (audit 4.13)
        row.update(a=a_, c=c_, loc_ms=lms)
        if it['part'] == 'cal':   # SSR-style agreement confidence, calibration only
            agree = []
            for q, g in zip(subs, a_):
                ss = []
                for s in range(N_SAMPLES):
                    torch.manual_seed(1000 * n_it + s)
                    ss.append(short_answer(m, ims, vid, locate_prompt(d, q), sample=True)[0])
                agree.append(round(float(np.mean([_norm(x) == _norm(g) for x in ss])), 3))
            row['agree'] = agree
        kw = min(allowed, key=lambda k: c_[k]); kb = max(allowed, key=lambda k: c_[k])
        kr = allowed[int(rng.integers(len(allowed)))]
        row.update(k_weak=kw, k_sure=kb, k_rand=kr)
        nt = lambda form, k, AA=None: with_note(note_text(form, k, subs, A[k] if AA is None else AA, a_, c_), d, it)  # noqa: E731
        row['N1b_step'] = [ask(m, d, it, ims, vid, nt('N1b', k), plabel=True) for k in range(K)]   # diagnostic + loc arms
        for form in ('N1', 'N2', 'N3'):
            row[f'{form}_weak'] = ask(m, d, it, ims, vid, nt(form, kw))
        row['N2_rand'] = row['N2_weak'] if kr == kw else ask(m, d, it, ims, vid, nt('N2', kr))
        row['N2_sure'] = row['N2_weak'] if kb == kw else ask(m, d, it, ims, vid, nt('N2', kb))
        for form in ('N1b', 'N2'):
            row[f'{form}_all'] = ask(m, d, it, ims, vid, with_note(all_steps_text(
                form, [subs[k] for k in allowed], [A[k] for k in allowed], a_), d, it))
        others = [p for p in pool if p['id'] != it['id']]
        j = others[int(rng.integers(len(others)))] if others else None
        jj = others[int(rng.integers(len(others)))] if others else None
        if j is not None:
            wrongA = j['A'][min(kw, len(j['A']) - 1)]
            ri = int(rng.integers(len(jj['subs'])))
            row['wrong_src'] = j['id']; row['irr_src'] = [jj['id'], ri]
            for form in ('N1b', 'N2'):
                # forced probability stored on every control arm, open answers included (audit 3.6 / 4.13)
                row[f'{form}_wrong'] = ask(m, d, it, ims, vid, nt(form, kw, wrongA), plabel=True)
                irr = note_text(form, 0, [jj['subs'][ri]] + [s for i, s in enumerate(subs) if i != kw],
                                jj['A'][ri], [None] + [x for i, x in enumerate(a_) if i != kw],
                                [None] + [x for i, x in enumerate(c_) if i != kw])
                row[f'{form}_irr'] = ask(m, d, it, ims, vid, with_note(irr, d, it), plabel=True)
        rows.append(row)
        if n_it % 25 == 0:
            el = time.time() - t0
            print(f'student {d} {n_it}/{len(its)} {el:.0f}s eta {el / (n_it + 1) * (len(its) - n_it - 1) / 60:.1f} min', flush=True)
    res = dict(domain=d, n=len(rows), sec=round(time.time() - t0),
               peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2), rows=rows)
    json.dump(res, open(os.path.join(ddir(d), f'student{tag}.json'), 'w'), indent=0)
    print('done student', d, res['sec'], 's', flush=True)


# ------------------------------------------------------------------------------------------------ report
def load_parts(d, name, n):
    tags = [f'_n{n}'] if n else ['_cal', '_score']
    rows = []
    for t in tags:
        p = os.path.join(OUT, d, f'{name}{t}.json')
        if os.path.exists(p):
            rows += json.load(open(p))['rows']
    return {r['id']: r for r in rows}


def e6x(d, name):
    return {r['id']: r for r in json.load(open(os.path.join(E6A if name != 'notes' else E6D, d,
                                                            name + '.json')))['rows']}


def fold_of(ids, its):
    groups = sorted({its[i]['group'] for i in ids})
    perm = np.random.default_rng(SEED).permutation(len(groups))
    f = {groups[j]: k % FOLDS for k, j in enumerate(perm)}
    return {i: f[its[i]['group']] for i in ids}


def domain_rows(d, n):
    """Per item: correctness and time of every arm (None when the arm does not exist for that item)."""
    its = {it['id']: it for it in load_items(d)}
    H, SD = load_parts(d, 'helper', n), load_parts(d, 'student', n)
    st, gen, foc = e6x(d, 'student'), e6x(d, 'notes_h7b'), e6x(d, 'notes')
    R = {}
    for i, x in SD.items():
        it, h, s = its[i], H[i], st[i]['S']
        S_ms, S_ok = s['ms'], correct(d, it, s['pred'])
        used = 'fallback' not in x   # parsed and at least one non-leaking step
        r = dict(group=it['group'], S=(S_ok, S_ms), conf=s['conf'], parse_ok=x['parse_ok'], used=used, K=x['K'],
                 all_leak=bool(x.get('all_leak')), n_leak=x['K'] - len(x.get('allowed', [])) if x['parse_ok'] else 0)
        r['7B alone'] = (correct(d, it, gen[i]['alone']), gen[i]['alone_ms'])
        r['focused'] = None   # filled below from the E6d student file
        split_ms = h['split_ms']
        if used:
            loc = sum(x['loc_ms']); kw, kb, kr = x['k_weak'], x['k_sure'], x['k_rand']
            base = S_ms + split_ms + loc   # the 3B's first pass + split + locate
            one = lambda arm, k: (correct(d, it, x[arm]['pred']), base + h['A_ms'][k] + x[arm]['ms'])  # noqa: E731
            for f in ('N1', 'N2', 'N3'):
                r[f'{f} weak'] = one(f'{f}_weak', kw)
            r['N1b weak'] = (correct(d, it, x['N1b_step'][kw]['pred']), base + h['A_ms'][kw] + x['N1b_step'][kw]['ms'])
            r['N1b rand'] = (correct(d, it, x['N1b_step'][kr]['pred']), base + h['A_ms'][kr] + x['N1b_step'][kr]['ms'])
            r['N1b sure'] = (correct(d, it, x['N1b_step'][kb]['pred']), base + h['A_ms'][kb] + x['N1b_step'][kb]['ms'])
            r['N2 rand'] = one('N2_rand', kr); r['N2 sure'] = one('N2_sure', kb)
            for f in ('N1b', 'N2'):
                r[f'{f} all'] = (correct(d, it, x[f'{f}_all']['pred']), base + sum(h['A_ms']) + x[f'{f}_all']['ms'])
                if f'{f}_wrong' in x:
                    r[f'{f} wrong'] = (correct(d, it, x[f'{f}_wrong']['pred']), None)
                    r[f'{f} irrelevant'] = (correct(d, it, x[f'{f}_irr']['pred']), None)
            p0 = x['none']['pl']
            al = x['allowed']   # diagnostic over the non-leaking steps only (the steps the method may use)
            r['delta'] = [x['N1b_step'][k]['pl'] - p0 for k in al] if p0 is not None else None
            r['c'] = [x['c'][k] for k in al]; r['k_weak'] = al.index(kw); r['Ka'] = len(al); r['agree'] = x.get('agree')
            r['tok'] = h['split_tok'] + h['A_tok'][kw]
        else:   # fallback arm: E6d focused note
            fb = (correct(d, it, x['fallback']['pred']), S_ms + split_ms + x['fallback']['ms'])
            for k in ('N1 weak', 'N1b weak', 'N2 weak', 'N3 weak', 'N1b rand', 'N2 rand', 'N1b sure', 'N2 sure', 'N1b all', 'N2 all'):
                r[k] = fb
            r['tok'] = h['split_tok']
        R[i] = r
    fs = json.load(open(os.path.join(E6D, d, 'student.json')))['rows'] if os.path.exists(os.path.join(E6D, d, 'student.json')) else []
    fmap = {z['id']: z for z in fs}
    for i, r in R.items():
        if i in fmap:
            r['focused'] = (correct(d, its[i], fmap[i]['S+focused']['pred']), foc[i]['f_ms'] + fmap[i]['S+focused']['ms'])
    # trigger by 5-fold cross-fitting: tau chosen on 4 folds for the N2 weak arm, applied to the 5th
    fo = fold_of(list(R), its); taus = {}
    for f in range(FOLDS):
        tr = [i for i in R if fo[i] != f]
        best = max(TAUS, key=lambda t: (np.mean([R[i]['N2 weak'][0] if R[i]['conf'] < t else R[i]['S'][0] for i in tr]), -t))
        taus[f] = best
        for i in R:
            if fo[i] == f:
                r = R[i]; call = r['conf'] < best
                for arm in ('N1', 'N1b', 'N2', 'N3'):
                    r[f'{arm} weak trig'] = r[f'{arm} weak'] if call else r['S']
                r['called'] = call
    return R, taus


ARMS = ['S', '7B alone', 'focused', 'N2 weak trig', 'N1 weak trig', 'N1b weak trig', 'N3 weak trig', 'N2 weak',
        'N1b weak', 'N1b rand', 'N1b sure', 'N2 rand', 'N2 sure', 'N1b all', 'N2 all', 'N1b wrong', 'N2 wrong',
        'N1b irrelevant', 'N2 irrelevant']


def dif(R, u, b):
    dg = {}
    for r in R.values():
        if r.get(u) and r.get(b) and r[u][0] is not None and r[b][0] is not None:
            dg.setdefault(r['group'], []).append(r[u][0] - r[b][0])
    return boot(dg) if dg else (None, [None, None])


def diag(R):
    """G6e-diag: share of items where argmin confidence = argmax Delta, vs chance mean(1/K)."""
    rows = [r for r in R.values() if r['used'] and r['Ka'] >= 2 and r.get('delta') and max(r['delta']) > 0]
    if not rows:
        return dict(n=0)
    hit = {r['group']: [] for r in rows}; ch = {r['group']: [] for r in rows}
    for r in rows:
        hit[r['group']].append(int(r['k_weak'] == int(np.argmax(r['delta'])))); ch[r['group']].append(1 / r['Ka'])
    keys = sorted(hit); rng = np.random.default_rng(1)
    hs = np.array([sum(hit[k]) for k in keys]); cs = np.array([sum(ch[k]) for k in keys]); ns = np.array([len(hit[k]) for k in keys])
    idx = rng.integers(0, len(keys), size=(10000, len(keys)))
    bd = 100 * (hs[idx].sum(1) - cs[idx].sum(1)) / ns[idx].sum(1)
    hit_pct = 100 * hs.sum() / ns.sum(); chance = 100 * cs.sum() / ns.sum()
    # AUC of step confidence for Delta_k > 0 (lower confidence should mean more help)
    xs, ys = [], []
    for r in R.values():
        if r['used'] and r.get('delta'):
            xs += [-c for c in r['c']]; ys += [int(v > 0) for v in r['delta']]
    auc = None
    if 0 < sum(ys) < len(ys):
        from sklearn.metrics import roc_auc_score
        auc = round(float(roc_auc_score(ys, xs)), 3)
    return dict(n=len(rows), hit_pct=round(float(hit_pct), 1), chance_pct=round(float(chance), 1),
                diff=[round(float(hit_pct - chance), 1), [round(float(np.percentile(bd, 2.5)), 1), round(float(np.percentile(bd, 97.5)), 1)]],
                auc_conf_for_help=auc)


def cmd_report(a):
    tag = f'_n{a.n}' if a.n else ''
    doms = [d for d in DOMAINS if load_parts(d, 'student', a.n)]
    L = ['# E6e: help only the step the student is stuck on (gates docs/gates/e6e_gates.md)', '',
         '% right / mean s per question. "trig" = triggered (tau by 5-fold cross-fitting).', '',
         '| arm | ' + ' | '.join(NAME[d] for d in doms) + ' |', '|---|' + '---|' * len(doms)]
    RR = {d: domain_rows(d, a.n) for d in doms}; summ = {}
    for arm in ARMS:
        cells = []
        for d in doms:
            v = [r[arm] for r in RR[d][0].values() if r.get(arm) and r[arm][0] is not None]
            if not v:
                cells.append('-'); continue
            acc = 100 * np.mean([x[0] for x in v]); tt = [x[1] for x in v if x[1] is not None]
            t = np.mean(tt) / 1000 if tt else None
            summ.setdefault(d, {})[arm] = dict(acc=round(float(acc), 1), sec=None if t is None else round(float(t), 2), n=len(v))
            cells.append(f'{acc:.1f}' + ('' if t is None else f' / {t:.2f}'))
        L.append(f'| {arm} | ' + ' | '.join(cells) + ' |')
    comps = [('N2 weak trig', 'focused'), ('N1b weak', 'N1b rand'), ('N2 weak trig', '7B alone'), ('N2 weak trig', 'S'),
             ('N2 weak', 'N2 rand'), ('N2 weak', 'N2 sure'), ('N2 weak', 'N2 all'), ('N2 weak trig', 'N2 weak'),
             ('N1b weak trig', 'focused'), ('N2 wrong', 'S')]
    L += ['', '| U - B, points [95% CI] | ' + ' | '.join(NAME[d] for d in doms) + ' |', '|---|' + '---|' * len(doms)]
    D = {}
    for u, b in comps:
        cells = []
        for d in doms:
            mm, ci = dif(RR[d][0], u, b); D.setdefault(d, {})[f'{u} - {b}'] = [mm, ci]
            cells.append('-' if mm is None else f'{mm} [{ci[0]}, {ci[1]}]')
        L.append(f'| {u} - {b} | ' + ' | '.join(cells) + ' |')
    DG = {d: diag(RR[d][0]) for d in doms}
    lb = lambda d, k: D[d][k][1][0] is not None and D[d][k][1][0] > 0  # noqa: E731
    g = {'G6e': {d: lb(d, 'N2 weak trig - focused') for d in doms},
         'G6e-loc': {d: lb(d, 'N1b weak - N1b rand') for d in doms},
         'G6e-diag': {d: bool(DG[d].get('n') and DG[d]['diff'][1][0] > 0) for d in doms},
         'G6e-7B': {d: lb(d, 'N2 weak trig - 7B alone') for d in doms}}
    gates = {k: dict(per_domain=v, n_pass=int(sum(v.values())), pass_=bool(sum(v.values()) >= 2)) for k, v in g.items()}
    L += ['', 'Diagnostic (items with >= 2 steps where some step helps): ' + '; '.join(
        f"{NAME[d]}: n {x.get('n')}, weakest = most helpful {x.get('hit_pct')}% vs chance {x.get('chance_pct')}%, "
        f"diff {x.get('diff')}, AUC {x.get('auc_conf_for_help')}" for d, x in DG.items()), '']
    for k, v in gates.items():
        L.append(f"**{k}: {'PASS' if v['pass_'] else 'MISS'}** ({v['n_pass']} of {len(doms)}: "
                 + ', '.join(f'{NAME[d]} {"pass" if p else "miss"}' for d, p in v['per_domain'].items()) + ')')
    fb = {}
    for d in doms:
        for arm in ('N2 weak trig', 'N2 weak', 'N1b weak', 'N2 wrong', 'N2 irrelevant', 'focused'):
            v = [(r[arm][0], r['S'][0]) for r in RR[d][0].values() if r.get(arm) and r[arm][0] is not None]
            fb.setdefault(d, {})[arm] = [sum(1 for c, s in v if c and not s), sum(1 for c, s in v if not c and s)]
    L += ['', 'Wrong->right / right->wrong vs S: ' + '; '.join(f'{NAME[d]}: ' + ', '.join(f'{k} {v[0]}/{v[1]}' for k, v in fb[d].items())
                                                         for d in doms)]
    extra = {}
    for d in doms:
        R, taus = RR[d]
        ok = [r for r in R.values() if r['used']]
        extra[d] = dict(taus=taus, call_rate=round(100 * float(np.mean([r['called'] for r in R.values()])), 1),
                        parse_ok=round(100 * len(ok) / len(R), 1),
                        by_K={int(k): round(100 * float(np.mean([r['N2 weak'][0] for r in ok if r['K'] == k])), 1)
                              for k in sorted({r['K'] for r in ok})},
                        median_helper_tokens=float(np.median([r['tok'] for r in R.values()])),
                        used_pct=round(100 * len(ok) / len(R), 1),
                        all_steps_leak_pct=round(100 * float(np.mean([r['all_leak'] for r in R.values()])), 1),
                        leaking_steps_per_item=round(float(np.mean([r['n_leak'] for r in R.values()])), 2))
    L.append('Per domain: ' + json.dumps(extra))
    md = '\n'.join(L) + '\n'
    open(os.path.join(OUT, f'E6E_table{tag}.md'), 'w', encoding='utf-8').write(md)
    json.dump(dict(table=summ, diffs=D, gates=gates, diag=DG, fixed_broken=fb, extra=extra),
              open(os.path.join(OUT, f'e6e_summary{tag}.json'), 'w'), indent=1, default=str)
    print(md)


# ------------------------------------------------------------------------------------------------ audit (v2, offline)
def full_cost_ms(r, x, h, gen_i, foc_i, leak_rule=True):
    """Time of the triggered method for one item, charging every call its decision needs (audit 4.1): the 3B first
    pass; if called, the split, every locate pass, the 7B answer to EVERY step (the leak screen reads them all) and the
    7B-alone answer (the screen compares with it); the fallback also pays for writing the E6d focused note."""
    t = r['S'][1]
    if not r.get('called'):
        return t
    t += h['split_ms']
    if x.get('parse_ok'):
        t += sum(h['A_ms']) + (gen_i['alone_ms'] if leak_rule else 0.0)
    if 'fallback' in x:
        return t + foc_i['f_ms'] + x['fallback']['ms']
    return t + sum(x['loc_ms']) + x['N2_weak']['ms']


def tie_hit(delta, k):
    """Tie-aware top-1 credit (audit 4.13): 1/|argmax set| if k is in it."""
    mx = max(delta); best = [j for j, v in enumerate(delta) if v == mx]
    return (1.0 / len(best)) if k in best else 0.0


def cmd_audit(a):
    """Offline corrections from the 2026-11-29 audit, on the saved E6e outputs. Writes E6E_audit_v2.md and
    e6e_audit_v2.json; the original E6E_table.md / e6e_summary.json are not touched."""
    doms = [d for d in DOMAINS if load_parts(d, 'student', None)]
    L = ['# E6e audit v2 (offline recomputation; originals unchanged)', '',
         'Source: `doc/2026_11_29/PROJECT_AUDIT_RESULTS_AND_RECOVERY_PLAN_2026-11-29.md`, sections 3-4. No model calls.', '']
    J = {}
    for d in doms:
        its = {it['id']: it for it in load_items(d)}
        R, _ = domain_rows(d, None)
        H, SD = load_parts(d, 'helper', None), load_parts(d, 'student', None)
        gen, foc = e6x(d, 'notes_h7b'), e6x(d, 'notes')
        o = {}
        # 1. full cost of the triggered method
        old = [R[i]['N2 weak trig'][1] for i in R]
        new = [full_cost_ms(R[i], SD[i], H[i], gen[i], foc[i]) for i in R]
        o['sec_triggered'] = dict(reported=float(np.mean(old)) / 1000, full=float(np.mean(new)) / 1000,
                                  seven_b_alone=float(np.mean([R[i]['7B alone'][1] for i in R])) / 1000)
        # 2. matched real vs irrelevant note on covered items (same items, same trigger)
        for i, r in R.items():
            if r['used'] and r.get('N2 irrelevant'):
                r['N2 irr trig'] = r['N2 irrelevant'] if r['called'] else r['S']
                r['N2 weak trig (covered)'] = r['N2 weak trig']
        o['real_minus_irrelevant'] = {f'{u} - {b}': dif(R, u, b) for u, b in (
            ('N1b weak', 'N1b irrelevant'), ('N2 weak', 'N2 irrelevant'), ('N2 weak trig (covered)', 'N2 irr trig'))}
        # 3. tie-aware diagnostic
        rows = [r for r in R.values() if r['used'] and r['Ka'] >= 2 and r.get('delta') and max(r['delta']) > 0]
        hg, cg = {}, {}
        for r in rows:
            hg.setdefault(r['group'], []).append(tie_hit(r['delta'], r['k_weak']))
            cg.setdefault(r['group'], []).append(1 / r['Ka'])
        hit = 100 * sum(map(sum, hg.values())) / len(rows); ch = 100 * sum(map(sum, cg.values())) / len(rows)
        o['diag_tie_aware'] = dict(n=len(rows), hit_pct=hit, chance_pct=ch,
                                   ties_pct=100 * float(np.mean([sum(v == max(r['delta']) for v in r['delta']) > 1 for r in rows])))
        # 4. oracles, with candidate counts and NO_HELP (descriptive upper bounds, label-selected)
        cov = [i for i in R if R[i]['used']]
        okk = {i: [int(correct(d, its[i], s['pred'])) for s in SD[i]['N1b_step']] for i in cov}
        nohelp = {i: int(correct(d, its[i], SD[i]['none']['pred'])) for i in cov}
        al = {i: SD[i]['allowed'] for i in cov}
        o['oracle'] = dict(
            n_items=len(cov), mean_candidates_allowed=float(np.mean([len(al[i]) for i in cov])),
            mean_candidates_all=float(np.mean([len(okk[i]) for i in cov])),
            any_correct_allowed=100 * float(np.mean([max(okk[i][k] for k in al[i]) for i in cov])),
            any_correct_allowed_or_nohelp=100 * float(np.mean([max([okk[i][k] for k in al[i]] + [nohelp[i]]) for i in cov])),
            any_correct_all_steps=100 * float(np.mean([max(okk[i]) for i in cov])),
            likelihood_selected=100 * float(np.mean([okk[i][max(al[i], key=lambda k: SD[i]['N1b_step'][k]['pl'] or 0)] for i in cov])),
            no_help=100 * float(np.mean([nohelp[i] for i in cov])))
        # 5. leak rule off (sensitivity): weakest / random over ALL steps, N1b (the only form run on every step)
        rng = np.random.default_rng(SEED)
        w_all = {i: okk[i][int(np.argmin(SD[i]['c']))] for i in cov if len(SD[i].get('c', [])) == len(okk[i])}
        r_all = {i: okk[i][int(rng.integers(len(okk[i])))] for i in w_all}
        w_on = {i: int(R[i]['N1b weak'][0]) for i in w_all}
        g = lambda dct: {its[i]['group']: [] for i in dct}  # noqa: E731
        def pair(U, B):
            dg = g(U)
            for i in U:
                dg[its[i]['group']].append(U[i] - B[i])
            return boot(dg)
        o['leak_off'] = dict(n=len(w_all), weakest_all=100 * float(np.mean(list(w_all.values()))),
                             random_all=100 * float(np.mean(list(r_all.values()))),
                             weakest_rule_on=100 * float(np.mean(list(w_on.values()))),
                             weakest_all_minus_random_all=pair(w_all, r_all),
                             weakest_all_minus_rule_on=pair(w_all, w_on))
        # 6. calibration / scoring group overlap; focused note on scoring items without shared groups
        cg_ = {it['group'] for it in its.values() if it['part'] == 'cal'}
        sc = [i for i in R if its[i]['part'] == 'score' and R[i].get('focused')]
        sc_dis = [i for i in sc if its[i]['group'] not in cg_]
        def fd(ids):
            dg = {}
            for i in ids:
                dg.setdefault(its[i]['group'], []).append(int(R[i]['focused'][0]) - int(R[i]['S'][0]))
            return boot(dg) if dg else None
        o['overlap'] = dict(shared_groups=len(cg_ & {its[i]['group'] for i in R if its[i]['part'] == 'score'}),
                            focused_minus_S_scoring=fd(sc), n_scoring=len(sc),
                            focused_minus_S_scoring_group_disjoint=fd(sc_dis), n_disjoint=len(sc_dis))
        J[d] = o
    f1 = lambda v: '-' if v is None else f'{v:.1f}'  # noqa: E731
    ci = lambda x: '-' if not x or x[0] is None else f'{x[0]} [{x[1][0]}, {x[1][1]}]'  # noqa: E731
    hd = '| | ' + ' | '.join(NAME[d] for d in doms) + ' |'; sep = '|---|' + '---|' * len(doms)
    L += ['## Time per question, triggered method (s): reported vs every needed call charged', '', hd, sep]
    for k in ('reported', 'full', 'seven_b_alone'):
        L.append(f'| {k} | ' + ' | '.join(f"{J[d]['sec_triggered'][k]:.2f}" for d in doms) + ' |')
    L += ['', '## Real note minus irrelevant note, same covered items (points [95% CI])', '', hd, sep]
    for k in J[doms[0]]['real_minus_irrelevant']:
        L.append(f'| {k} | ' + ' | '.join(ci(J[d]['real_minus_irrelevant'][k]) for d in doms) + ' |')
    L += ['', '## Diagnostic, tie-aware (least-sure step = most helpful step, %)', '', hd, sep]
    for k in ('n', 'hit_pct', 'chance_pct', 'ties_pct'):
        L.append(f'| {k} | ' + ' | '.join(f1(J[d]['diag_tie_aware'][k]) for d in doms) + ' |')
    L += ['', '## Oracles on covered items (% right; label-selected upper bounds, not policies)', '', hd, sep]
    for k in J[doms[0]]['oracle']:
        L.append(f'| {k} | ' + ' | '.join(f1(J[d]['oracle'][k]) for d in doms) + ' |')
    L += ['', '## Leak rule off (N1b, all steps; sensitivity)', '', hd, sep]
    for k in J[doms[0]]['leak_off']:
        v = [J[d]['leak_off'][k] for d in doms]
        L.append(f'| {k} | ' + ' | '.join(ci(x) if isinstance(x, tuple) else f1(x) for x in v) + ' |')
    L += ['', '## Calibration / scoring overlap and the E6d focused note on scoring items', '', hd, sep]
    for k in J[doms[0]]['overlap']:
        v = [J[d]['overlap'][k] for d in doms]
        L.append(f'| {k} | ' + ' | '.join(ci(x) if isinstance(x, tuple) else str(x) for x in v) + ' |')
    open(os.path.join(OUT, 'E6E_audit_v2.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    json.dump(J, open(os.path.join(OUT, 'e6e_audit_v2.json'), 'w'), indent=1, default=str)
    print('\n'.join(L))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['helper', 'check', 'student', 'report', 'audit'])
    ap.add_argument('--domain', choices=DOMAINS)
    ap.add_argument('--part', default='score', choices=['cal', 'score'])
    ap.add_argument('--n', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--leak-rule', dest='leak_rule', default='on', choices=['on', 'off'],
                    help='on reproduces the 2026-11-29 run; off keeps answer-carrying steps (audit 4.2)')
    a = ap.parse_args()
    if a.n and not a.tag:
        a.tag = f'_n{a.n}'
    {'helper': cmd_helper, 'check': cmd_check, 'student': cmd_student, 'report': cmd_report,
     'audit': cmd_audit}[a.cmd](a)
