"""E4-lite: a router for today's (untrained) 3B student, learned from the E6a run records.

Pass rules: docs/gates/e4lite_gates.md (written before this code). CPU only, seconds.
Every action (3B alone, 3B + 7B note, 7B alone, 3B + tools note on photos) was already executed on every E6a item,
so policies are scored offline on held-out folds (5 folds by video/image).

    python e4lite.py run        # reads <workspace>/e6a/, writes <workspace>/e4lite/
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e6a import HERE, OUT as E6A, boot, correct   # noqa: E402

OUT = os.path.join(HERE, 'e4lite')
DOM = ['d1', 'd2', 'd3', 'd4']
NAME = {'d1': 'd1 video', 'd2': 'd2 photo', 'd3': 'd3 chart', 'd4': 'd4 small detail'}
ACT = ['ANSWER', 'NOTE', 'HANDOFF', 'TOOLS']
TOOL_MS = 1990.0 / 7680 * 1000   # E1 domain 2: detector + depth time per image
FOLDS, SEED = 5, 7
LAMS = [0.0] + list(np.logspace(np.log10(0.01), np.log10(3.0), 30))   # accuracy points per second
KINDS = ['yn', 'mc', 'open']


# ------------------------------------------------------------------------------------------------ data
def load():
    rows, missing = [], 0
    for d in DOM:
        its = json.load(open(os.path.join(E6A, d, f'items_{d}.json')))
        st = {r['id']: r for r in json.load(open(os.path.join(E6A, d, 'student.json')))['rows']}
        nt = {r['id']: r for r in json.load(open(os.path.join(E6A, d, 'notes_h7b.json')))['rows']}
        for it in its:
            i = it['id']
            try:
                r, n = st[i], nt[i]
                ok = {'ANSWER': correct(d, it, r['S']['pred']), 'NOTE': correct(d, it, r['S+h7b']['pred']),
                      'HANDOFF': correct(d, it, n['alone'])}
                ms = {'ANSWER': r['S']['ms'], 'NOTE': n['note_ms'] + r['S+h7b']['ms'], 'HANDOFF': n['alone_ms']}
                tok = {'ANSWER': 0, 'NOTE': n['note_tokens'], 'HANDOFF': 0}
                if d == 'd2':
                    ok['TOOLS'] = correct(d, it, r['S+tools']['pred'])
                    ms['TOOLS'] = TOOL_MS + r['S+tools']['ms']; tok['TOOLS'] = 0
                rows.append(dict(id=i, d=d, g=d + ':' + str(it['group']), q=it['question'], kind=it['kind'],
                                 conf=r['S']['conf'], s_ms=r['S']['ms'], ok=ok, ms=ms, tok=tok))
            except KeyError:
                missing += 1
    if missing:
        sys.exit(f'stop: {missing} items miss a field in the E6a records')
    return rows


def folds(rows):
    groups = sorted({r['g'] for r in rows})
    perm = np.random.default_rng(SEED).permutation(len(groups))
    f = {groups[j]: k % FOLDS for k, j in enumerate(perm)}
    return np.array([f[r['g']] for r in rows])


_HV = HashingVectorizer(n_features=2 ** 10, alternate_sign=False, norm='l2', ngram_range=(1, 2))


def features(rows, student_aware):
    dom = np.array([[r['d'] == d for d in DOM] for r in rows], float)
    kind = np.array([[r['kind'] == k for k in KINDS] for r in rows], float)
    nw = np.array([[len(r['q'].split()) / 20.0] for r in rows])
    parts = [csr_matrix(dom), csr_matrix(kind), csr_matrix(nw), _HV.transform([r['q'] for r in rows])]
    if student_aware:
        c = np.array([[r['conf']] for r in rows])
        parts.append(csr_matrix(np.hstack([c, c ** 2, dom * c])))   # confidence means different things per domain
    return hstack(parts).tocsr()


# ------------------------------------------------------------------------------------------------ policies
def avail(r):
    return [a for a in ACT if a in r['ok']]


def realised(r, a, student_aware):
    t = r['ms'][a] + (r['s_ms'] if student_aware and a != 'ANSWER' else 0.0)
    return r['ok'][a], t, r['tok'][a]


def domain_stats(rows):
    """Per domain and action: training accuracy and mean time."""
    out = {}
    for d in DOM:
        rr = [r for r in rows if r['d'] == d]
        for a in avail(rr[0]):
            out[(d, a)] = (float(np.mean([r['ok'][a] for r in rr])), float(np.mean([r['ms'][a] for r in rr])))
    return out


def best_action(stats, d, exclude=()):
    cand = [(acc, -t, a) for (dd, a), (acc, t) in stats.items() if dd == d and a not in exclude]
    return max(cand)[2]


class Router:
    def __init__(self, student_aware):
        self.sa = student_aware

    def fit(self, rows):
        X = features(rows, self.sa); self.stats = domain_stats(rows)
        self.s_ms = {d: float(np.mean([r['s_ms'] for r in rows if r['d'] == d])) for d in DOM}
        self.m = {}
        for a in ACT:
            idx = [k for k, r in enumerate(rows) if a in r['ok']]
            y = np.array([rows[k]['ok'][a] for k in idx])
            if len(set(y)) < 2:
                self.m[a] = float(y.mean()); continue
            self.m[a] = LogisticRegression(C=1.0, max_iter=3000).fit(X[idx], y)
        return self

    def proba(self, rows):
        X = features(rows, self.sa); P = {}
        for a in ACT:
            m = self.m[a]
            P[a] = np.full(len(rows), m) if isinstance(m, float) else m.predict_proba(X)[:, 1]
        return P

    def choose(self, rows, P, lam):
        out = []
        for k, r in enumerate(rows):
            best = None
            for a in avail(r):
                t = self.stats[(r['d'], a)][1] + (self.s_ms[r['d']] if self.sa and a != 'ANSWER' else 0.0)
                s = P[a][k] - lam * t / 1000.0
                if best is None or s > best[0]:
                    best = (s, a)
            out.append(best[1])
        return out


def score(rows, acts, student_aware):
    res = [realised(r, a, student_aware) for r, a in zip(rows, acts)]
    return [x[0] for x in res], [x[1] for x in res], [x[2] for x in res]


# ------------------------------------------------------------------------------------------------ run
def cmd_run(a):
    os.makedirs(OUT, exist_ok=True)
    rows = load(); fold = folds(rows); n = len(rows)
    pol = {}   # name -> per-row (ok, ms, tok, action)

    def put(name, idx, ok, ms, tok, acts):
        P = pol.setdefault(name, [None] * n)
        for k, i in enumerate(idx):
            P[i] = (ok[k], ms[k], tok[k], acts[k])

    frontier = {'QO': {lam: [None] * n for lam in range(len(LAMS))}, 'SA': {lam: [None] * n for lam in range(len(LAMS))}}
    picks = {'QO': [], 'SA': []}
    for f in range(FOLDS):
        tr = [r for r, k in zip(rows, fold) if k != f]; te_idx = [i for i in range(n) if fold[i] == f]
        te = [rows[i] for i in te_idx]
        stats = domain_stats(tr)
        # fixed and oracle
        for act in ACT:
            sel = [k for k, r in enumerate(te) if act in r['ok']]
            ok, ms, tok = score([te[k] for k in sel], [act] * len(sel), False)
            put(f'always {act}', [te_idx[k] for k in sel], ok, ms, tok, [act] * len(sel))
        bst = [best_action(stats, r['d']) for r in te]
        ok, ms, tok = score(te, bst, False); put('B* domain rule', te_idx, ok, ms, tok, bst)
        b_train = float(np.mean([r['ok'][best_action(stats, r['d'])] for r in tr]))
        orc = []
        for r in te:
            right = [x for x in avail(r) if r['ok'][x]]
            orc.append(min(right, key=lambda x: r['ms'][x]) if right else 'ANSWER')
        ok, ms, tok = score(te, orc, False); put('oracle', te_idx, ok, ms, tok, orc)
        # confidence threshold (E6a style), tau per domain on training folds
        th_acts = []
        for d in DOM:
            alt = best_action(stats, d, exclude=('ANSWER',))
            trd = [r for r in tr if r['d'] == d]
            best = (-1, 0.0)
            for t in sorted({r['conf'] for r in trd}) + [1.01]:
                acc = np.mean([r['ok']['ANSWER'] if r['conf'] >= t else r['ok'][alt] for r in trd])
                if acc > best[0] + 1e-12:
                    best = (acc, t)
            for r in te:
                if r['d'] == d:
                    th_acts.append((r, 'ANSWER' if r['conf'] >= best[1] else alt))
        tt = {id(r): x for r, x in th_acts}
        acts = [tt[id(r)] for r in te]
        res = [(r['ok'][x], r['s_ms'] + (r['ms'][x] if x != 'ANSWER' else 0.0), r['tok'][x]) for r, x in zip(te, acts)]
        put('confidence threshold', te_idx, [x[0] for x in res], [x[1] for x in res], [x[2] for x in res], acts)
        # learned routers
        for name, sa in (('QO', False), ('SA', True)):
            R = Router(sa).fit(tr); Ptr, Pte = R.proba(tr), R.proba(te)
            tr_acc = []
            for li, lam in enumerate(LAMS):
                acts = R.choose(te, Pte, lam); ok, ms, tok = score(te, acts, sa)
                for k, i in enumerate(te_idx):
                    frontier[name][li][i] = (ok[k], ms[k], tok[k], acts[k])
                tr_acc.append(float(np.mean(score(tr, R.choose(tr, Ptr, lam), sa)[0])))
            matched = max([li for li in range(len(LAMS)) if tr_acc[li] >= b_train - 0.01], default=0)
            picks[name].append(dict(fold=f, matched_lambda=LAMS[matched], train_acc_matched=round(100 * tr_acc[matched], 1),
                                    train_acc_B=round(100 * b_train, 1)))
            for li, tag in ((0, 'max-accuracy'), (matched, 'matched')):
                put(f'{name} router ({tag})', te_idx, *[[frontier[name][li][i][j] for i in te_idx] for j in range(4)])
            if a.inner:   # audit 2026-11-29 (4.10): choose the cost setting on inner group folds, not in-sample
                fi = folds(tr); va_acc = np.zeros(len(LAMS)); b_va = 0.0
                for g in range(FOLDS):
                    itr = [r for r, k in zip(tr, fi) if k != g]; iva = [r for r, k in zip(tr, fi) if k == g]
                    if not iva:
                        continue
                    Ri = Router(sa).fit(itr); Pv = Ri.proba(iva); st_i = domain_stats(itr)
                    b_va += len(iva) * float(np.mean([r['ok'][best_action(st_i, r['d'])] for r in iva]))
                    for li, lam in enumerate(LAMS):
                        va_acc[li] += len(iva) * float(np.mean(score(iva, Ri.choose(iva, Pv, lam), sa)[0]))
                va_acc /= len(tr); b_va /= len(tr)
                mi = max([li for li in range(len(LAMS)) if va_acc[li] >= b_va - 0.01], default=0)
                picks[name][-1].update(inner_lambda=LAMS[mi], inner_val_acc=round(100 * va_acc[mi], 1),
                                       inner_val_acc_B=round(100 * b_va, 1))
                put(f'{name} router (matched, inner CV)', te_idx,
                    *[[frontier[name][mi][i][j] for i in te_idx] for j in range(4)])

    # ---------------- summary
    def summ(P, d=None):
        idx = [i for i in range(n) if P[i] is not None and (d is None or rows[i]['d'] == d)]
        if not idx:
            return None
        acts = [P[i][3] for i in idx]
        return dict(n=len(idx), acc=round(100 * float(np.mean([P[i][0] for i in idx])), 1),
                    sec=round(float(np.mean([P[i][1] for i in idx])) / 1000, 3),
                    tok=round(float(np.mean([P[i][2] for i in idx])), 1),
                    share={x: round(100 * acts.count(x) / len(acts)) for x in ACT if acts.count(x)})

    def diff(U, B):
        dg = {}
        for i in range(n):
            if pol[U][i] is not None and pol[B][i] is not None:
                dg.setdefault(rows[i]['g'], []).append(pol[U][i][0] - pol[B][i][0])
        return boot(dg)

    table = {name: {'all': summ(P), **{d: summ(P, d) for d in DOM}} for name, P in pol.items()}
    SAmax, SAm, QOmax, B = 'SA router (max-accuracy)', 'SA router (matched)', 'QO router (max-accuracy)', 'B* domain rule'
    g_acc = diff(SAmax, B); g_sa = diff(SAmax, QOmax); g_m = diff(SAm, B)
    tB, tM = table[B]['all']['sec'], table[SAm]['all']['sec']
    gates = {
        'G4L-acc': dict(diff=g_acc, pass_=bool(g_acc[1][0] > 0)),
        'G4L-cost': dict(acc_diff=g_m, time_ratio=round(tM / tB, 3),
                         pass_=bool(g_m[0] >= -1.0 and tM <= 0.75 * tB)),
        'G4L-sa': dict(diff=g_sa, pass_=bool(g_sa[1][0] > 0)),
    }
    auc = {}
    for d in DOM:
        rr = [r for r in rows if r['d'] == d]
        y = [int((not r['ok']['ANSWER']) and (r['ok']['NOTE'] or r['ok']['HANDOFF'])) for r in rr]
        auc[d] = round(float(roc_auc_score(y, [-r['conf'] for r in rr])), 3) if 0 < sum(y) < len(y) else None
    other = {f'{U} vs {B2}': diff(U, B2) for U, B2 in [
        ('SA router (max-accuracy)', 'always HANDOFF'), ('SA router (max-accuracy)', 'always NOTE'),
        ('QO router (max-accuracy)', B), ('confidence threshold', B), ('oracle', B)]}
    fr = {name: [dict(lam=round(LAMS[li], 4), **summ(frontier[name][li])) for li in range(len(LAMS))] for name in frontier}
    summary = dict(n=n, folds=FOLDS, tool_ms=round(TOOL_MS, 1), gates=gates, E4a_auc=auc, other_diffs=other,
                   matched_picks=picks, table=table)
    sfx = '_v2' if a.inner else ''   # v2 = audit 2026-11-29 run with the inner-CV row; originals are kept
    if a.inner:
        summary['inner_cv'] = {f'{k} (matched, inner CV) vs B*': diff(f'{k} router (matched, inner CV)', B) for k in ('QO', 'SA')}
    json.dump(summary, open(os.path.join(OUT, f'e4lite_summary{sfx}.json'), 'w'), indent=1)
    json.dump(fr, open(os.path.join(OUT, f'frontier{sfx}.json'), 'w'), indent=1)

    # ---------------- markdown
    order = ['always ANSWER', 'always NOTE', 'always HANDOFF', 'always TOOLS', B, 'confidence threshold',
             'QO router (max-accuracy)', 'QO router (matched)', SAmax, SAm, 'oracle']
    if a.inner:
        order[-1:-1] = ['QO router (matched, inner CV)', 'SA router (matched, inner CV)']
    L = ['# E4-lite: router for today\'s 3B student, from the E6a records (gates docs/gates/e4lite_gates.md)', '',
         f'{n} items (4 domains x 400), {FOLDS}-fold cross-validation by video/image; all numbers on held-out folds. '
         'Cells: % right / seconds per question.', '',
         '| policy | all | ' + ' | '.join(NAME[d] for d in DOM) + ' | action shares (all) |',
         '|---|---|' + '---|' * len(DOM) + '---|']
    for name in order:
        t = table[name]

        def c(x):
            return '-' if x is None else f"{x['acc']} / {x['sec']:.2f}"
        allc = '-' if name == 'always TOOLS' else c(t['all'])
        sh = '' if name == 'always TOOLS' else ', '.join(f'{k} {v}%' for k, v in t['all']['share'].items())
        L.append(f'| {name} | {allc} | ' + ' | '.join(c(t[d]) for d in DOM) + f' | {sh} |')
    L += ['', '| comparison | difference, points [95% CI, bootstrap over videos/images] |', '|---|---|',
          f'| SA (max-accuracy) - B* (G4L-acc) | {g_acc[0]} [{g_acc[1][0]}, {g_acc[1][1]}] |',
          f'| SA (matched) - B* (G4L-cost accuracy) | {g_m[0]} [{g_m[1][0]}, {g_m[1][1]}]; time ratio {gates["G4L-cost"]["time_ratio"]} |',
          f'| SA - QO, max-accuracy (G4L-sa) | {g_sa[0]} [{g_sa[1][0]}, {g_sa[1][1]}] |']
    for k, v in list(other.items()) + list(summary.get('inner_cv', {}).items()):
        L.append(f'| {k} | {v[0]} [{v[1][0]}, {v[1][1]}] |')
    L += ['', '**' + '; '.join(f"{k}: {'PASS' if v['pass_'] else 'MISS'}" for k, v in gates.items()) + '**', '',
          'E4a, AUC of low 3B confidence for "note or 7B right while 3B alone is wrong": ' +
          ', '.join(f'{NAME[d]} {auc[d]}' for d in DOM) + ' (signal if >= 0.65).', '',
          'Matched lambda per fold (SA): ' + ', '.join(str(round(p['matched_lambda'], 3)) for p in picks['SA']) + '.',
          f'Tools time on d2: {TOOL_MS:.0f} ms per image (E1 domain 2). Tokens: helper-written note tokens per question '
          '(see e4lite_summary.json).']
    md = '\n'.join(L) + '\n'
    open(os.path.join(OUT, f'E4LITE_table{sfx}.md'), 'w', encoding='utf-8').write(md)
    print(md)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['run'])
    ap.add_argument('--inner', action='store_true',
                    help='also pick the matched cost setting by inner group CV (audit 4.10); writes *_v2 files')
    a = ap.parse_args(); cmd_run(a)
