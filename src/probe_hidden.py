"""Inside-the-model analysis: can the HIDDEN ball's motion be read out of the model's internal states?

Motion-mode twins share an identical last frame, and the exited ball is hidden at the end. Anything a probe reads
about where that ball is now, or whether its motion changed, must come from the earlier frames. We fit linear probes
(ridge, 5-fold cross-validation grouped by twin pair) on hidden states and compare them with simple references.

Targets (true values from the simulator, in the last frame's camera axes):
  changed     twin 0 (stop / moved / turned) vs twin 1 (constant velocity); pairwise test: which twin changed? (chance 50%)
  hidden_p7   the hidden ball's position at t=7 (m)     reference: its last-seen position (= anchoring, hypothesis 1)
  hidden_v    the hidden ball's final velocity (m/s)
  visible_p7  the other ball's position at t=7, when visible (positive control: the model should see this)
  twin_diff   correlation of predicted vs true hidden_p7 DIFFERENCE between the twins (0 = cannot tell twins apart)

Features per layer: the last prompt token, the mean of the last frame's 64 image tokens, the mean of all image tokens.
Control: --input lastframe (the last frame repeated 8x) gives both twins identical inputs, so twin tests must be at chance.

Usage (SPATIAL_LLM_WORK=<workspace> PYTHONPATH=src; extraction runs on CUDA, a Mac (--device mps), or CPU):
  python probe_hidden.py extract --name base3b                          # untrained 3B on train9 (300 pairs)
  python probe_hidden.py extract --name base3b_lastframe --input lastframe
  python probe_hidden.py extract --name model_w --lora w1k_s0.pt        # any existing 3B checkpoint
  python probe_hidden.py extract --name base7b_4bit --model 7b --quant 4bit   # 7B on a free 16 GB T4
  python probe_hidden.py extract --name base7b --model 7b --multi_gpu        # 7B unquantized on 2 GPUs (Kaggle 2x T4)
  python probe_hidden.py fit --name base3b                              # CPU, seconds
  python probe_hidden.py table                                          # best layer per target, every extracted model
  python probe_hidden.py perm --name base3b --n_perm 200                # is the best layer better than chance? (CPU)
Outputs: <workspace>/probe_runs/<name>/{feats.npz, meta.json, fit.json}. Feature files can be copied between machines.
"""
import argparse, json, os, time
import numpy as np

HERE = os.environ.get('SPATIAL_LLM_WORK') or os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, 'probe_runs')
POOLS = ('last_token', 'lastframe_mean', 'allframes_mean')
ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


# ------------------------------------------------------------------ extraction (GPU / MPS / CPU)
def extract(a):
    import torch, vlm_common as V
    proc, model, dev = V.load(a.model, a.device, a.dtype, a.lora, a.quant, a.multi_gpu)
    pad = proc.tokenizer.convert_tokens_to_ids('<|image_pad|>')
    n_layers = model.config.text_config.num_hidden_layers if hasattr(model.config, 'text_config') else model.config.num_hidden_layers
    layers = list(range(0, n_layers + 1, a.layer_step))
    if layers[-1] != n_layers:
        layers.append(n_layers)
    feats, meta = [], []
    t0 = time.time()
    for p in range(a.n_pairs):
        for tw in (0, 1):
            sc = V.load_scene(a.split, 2 * p + tw)
            if 'exit_slot' not in sc:
                raise SystemExit(f'{a.split} is not a motion-mode twin split (needs exit_slot); use train9 or eval9-14')
            fr = list(sc['frames']) if a.input == 'video' else [sc['frames'][-1]] * len(sc['frames'])
            enc = V.encode(proc, [fr], [sc['questions'][0]['question']], dev)
            with torch.no_grad():
                hs = model(**enc, output_hidden_states=True, logits_to_keep=1).hidden_states
            img = (enc['input_ids'][0] == pad).nonzero().flatten().cpu()
            k = len(img) // len(fr)
            f = np.zeros((len(layers), len(POOLS), hs[0].shape[-1]), np.float16)
            for li, l in enumerate(layers):
                h = hs[l][0].float().cpu()     # layers may sit on different GPUs (--multi_gpu)
                f[li, 0] = h[-1].numpy()
                f[li, 1] = h[img[-k:]].mean(0).numpy()
                f[li, 2] = h[img].mean(0).numpy()
            feats.append(f)
            meta.append(dict(pair=sc['pair'], twin=sc['twin'], mode=sc['mode'], exit_slot=sc['exit_slot'], k_last=sc['k_last'],
                             names=sc['names'], tracks=sc['tracks']))
        if p % 10 == 0:
            print(f'{a.name}: pair {p}/{a.n_pairs} {time.time() - t0:.0f}s', flush=True)
    d = os.path.join(RUNS, a.name); os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, 'feats.npz'), feats=np.stack(feats))
    json.dump(dict(model=a.model, lora=a.lora, quant=a.quant, split=a.split, input=a.input, layers=layers, pools=POOLS, device=dev,
                   sec=round(time.time() - t0), videos=meta), open(os.path.join(d, 'meta.json'), 'w'))
    print('saved', d)


# ------------------------------------------------------------------ probes (numpy, CPU)
def targets(videos):
    T = dict(changed=[], hidden_p7=[], hidden_v=[], lastseen=[], visible_p7=[], visible_ok=[])
    for v in videos:
        pos = np.array(v['tracks']['pos'], float); vis = np.array(v['tracks']['vis'], bool)
        h, o = v['exit_slot'], 1 - v['exit_slot']
        T['changed'].append(float(v['mode'] != 'cv'))
        T['hidden_p7'].append(pos[7, h]); T['hidden_v'].append(pos[7, h] - pos[6, h])
        T['lastseen'].append(pos[v['k_last'], h])
        T['visible_p7'].append(pos[7, o]); T['visible_ok'].append(bool(vis[7, o]))
    return {k: np.array(x) for k, x in T.items()}


def folds_by_pair(pairs, k=5, seed=0):
    u = np.unique(pairs); rng = np.random.default_rng(seed); rng.shuffle(u)
    f = {p: i % k for i, p in enumerate(u)}
    return np.array([f[p] for p in pairs])


def ridge_fit_predict(Xtr, Ytr, Xte, alpha):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    d = A.shape[1]
    ym = Ytr.mean(0)
    K = A @ A.T / d
    W = np.linalg.solve(K + alpha * np.eye(len(K)), Ytr - ym)
    return (B @ A.T / d) @ W + ym


def cv_predict(X, Y, pairs, k=5):
    """Grouped k-fold predictions; alpha picked per outer fold by an inner grouped CV on the training part."""
    f = folds_by_pair(pairs, k)
    pred = np.zeros_like(Y, dtype=float)
    for i in range(k):
        tr, te = f != i, f == i
        fi = folds_by_pair(pairs[tr], 4, seed=i + 1)
        best = None
        for al in ALPHAS:
            err = 0.0
            for j in range(4):
                a_, b_ = fi != j, fi == j
                P = ridge_fit_predict(X[tr][a_], Y[tr][a_], X[tr][b_], al)
                err += float(((P - Y[tr][b_]) ** 2).sum())
            if best is None or err < best[0]:
                best = (err, al)
        pred[te] = ridge_fit_predict(X[tr], Y[tr], X[te], best[1])
    return pred


def twin_index(videos):
    idx = {}
    for i, v in enumerate(videos):
        idx.setdefault(v['pair'], {})[v['twin']] = i
    return [(d[0], d[1]) for d in idx.values() if len(d) == 2]


def score(X, T, videos):
    pairs = np.array([v['pair'] for v in videos]); tw = twin_index(videos)
    out = {}
    s = cv_predict(X, T['changed'][:, None] * 2 - 1, pairs)[:, 0]
    out['changed_acc'] = round(100 * float(np.mean((s > 0) == (T['changed'] > 0.5))), 1)
    # twin 0 is the changed one; a tie (identical inputs, e.g. the lastframe control) counts as a coin flip
    out['changed_pairwise'] = round(100 * float(np.mean([0.5 if abs(s[a] - s[b]) < 1e-6 else float(s[a] > s[b]) for a, b in tw])), 1)
    P = cv_predict(X, T['hidden_p7'], pairs)
    out['hidden_p7_err_m'] = round(float(np.median(np.linalg.norm(P - T['hidden_p7'], axis=1))), 3)
    dp = np.array([P[a] - P[b] for a, b in tw]).ravel(); dt = np.array([T['hidden_p7'][a] - T['hidden_p7'][b] for a, b in tw]).ravel()
    out['twin_diff_corr'] = round(float(np.corrcoef(dp, dt)[0, 1]), 3) if dp.std() > 1e-9 else 0.0
    V = cv_predict(X, T['hidden_v'], pairs)
    out['hidden_v_r2'] = round(float(1 - ((V - T['hidden_v']) ** 2).sum() / ((T['hidden_v'] - T['hidden_v'].mean(0)) ** 2).sum()), 3)
    m = T['visible_ok']
    if m.sum() > 50:
        Q = cv_predict(X[m], T['visible_p7'][m], pairs[m])
        out['visible_p7_err_m'] = round(float(np.median(np.linalg.norm(Q - T['visible_p7'][m], axis=1))), 3)
    return out


def references(T, videos):
    """What simple guesses score, for comparison."""
    tw = twin_index(videos)
    mean_err = np.median(np.linalg.norm(T['hidden_p7'] - T['hidden_p7'].mean(0), axis=1))
    anchor_err = np.median(np.linalg.norm(T['lastseen'] - T['hidden_p7'], axis=1))
    return dict(changed_acc=50.0, changed_pairwise=50.0, hidden_p7_err_m_mean_guess=round(float(mean_err), 3),
                hidden_p7_err_m_last_seen=round(float(anchor_err), 3), twin_diff_corr=0.0, hidden_v_r2=0.0,
                n_videos=len(videos), n_pairs=len(tw))


def fit(a):
    d = os.path.join(RUNS, a.name)
    meta = json.load(open(os.path.join(d, 'meta.json')))
    F = np.load(os.path.join(d, 'feats.npz'))['feats'].astype(np.float32)   # videos x layers x pools x dim
    videos = meta['videos']; T = targets(videos)
    res = dict(name=a.name, model=meta['model'], lora=meta['lora'], input=meta['input'], split=meta['split'],
               references=references(T, videos), layers={})
    for li, l in enumerate(meta['layers']):
        for pi, pool in enumerate(meta['pools']):
            res['layers'][f'{l}/{pool}'] = score(F[:, li, pi], T, videos)
        print(l, {p: res['layers'][f'{l}/{p}'] for p in meta['pools']}, flush=True)
    json.dump(res, open(os.path.join(d, 'fit.json'), 'w'), indent=1)
    print('references:', res['references'])


def table(a):
    keys = [('changed_pairwise', max), ('hidden_p7_err_m', min), ('twin_diff_corr', max), ('hidden_v_r2', max), ('visible_p7_err_m', min)]
    print(f'{"model":24s} ' + ' '.join(f'{k:>22s}' for k, _ in keys))
    for name in sorted(os.listdir(RUNS)) if os.path.isdir(RUNS) else []:
        f = os.path.join(RUNS, name, 'fit.json')
        if not os.path.exists(f):
            continue
        r = json.load(open(f))
        cells = []
        for k, best in keys:
            vals = [(v[k], lp) for lp, v in r['layers'].items() if k in v]
            if not vals:
                cells.append(f'{"-":>22s}'); continue
            v, lp = best(vals)
            cells.append(f'{v:>9} @{lp:>12s}')
        print(f'{name:24s} ' + ' '.join(cells))
    if os.path.isdir(RUNS):
        any_fit = next((json.load(open(os.path.join(RUNS, n, 'fit.json'))) for n in sorted(os.listdir(RUNS))
                        if os.path.exists(os.path.join(RUNS, n, 'fit.json'))), None)
        if any_fit:
            print('references (simple guesses):', any_fit['references'])
    print('best layer/pool per column; chance: changed_pairwise 50, twin_diff_corr 0, hidden_v_r2 0')
    perms = [(n, json.load(open(os.path.join(RUNS, n, 'perm.json')))) for n in (sorted(os.listdir(RUNS)) if os.path.isdir(RUNS) else [])
             if os.path.exists(os.path.join(RUNS, n, 'perm.json'))]
    if not perms:
        print('no permutation tests yet (probe_hidden.py perm --name <run>)')
        return
    print(f'\npermutation test (best of all layer/pool settings vs. the same search with twins swapped at random)')
    print(f'{"model":24s} {"measure":18s} {"best":>7s} {"null mean":>10s} {"null 95%":>9s} {"p":>7s}  n_perm')
    for n, r in perms:
        for k in ('changed_pairwise', 'twin_diff_corr'):
            s = r[k]
            print(f'{n:24s} {k:18s} {s["best"]:>7} {s["null_mean"]:>10} {s["null_95"]:>9} {s["p"]:>7}  {r["n_perm"]}')


# ------------------------------------------------------------------ permutation test (CPU)
class FoldKernel:
    """Ridge (dual) predictions for one feature set under the grouped CV of cv_predict, with every kernel
    eigendecomposition done once, so that many label permutations cost only matrix-vector products.
    Features are standardized once on all videos (label-free preprocessing)."""

    def __init__(self, X, pairs, k=5):
        Xs = (X - X.mean(0)) / (X.std(0) + 1e-6)
        K = Xs @ Xs.T / X.shape[1]
        f = folds_by_pair(pairs, k)
        self.outer = []
        for i in range(k):
            tr, te = np.nonzero(f != i)[0], np.nonzero(f == i)[0]
            fi = folds_by_pair(pairs[tr], 4, seed=i + 1)
            inner = [self._split(K, tr[fi != j], tr[fi == j]) for j in range(4)]
            self.outer.append((self._split(K, tr, te), inner))
        self.n = len(X)

    @staticmethod
    def _split(K, tr, te):
        lam, U = np.linalg.eigh(K[np.ix_(tr, tr)])
        return tr, te, lam, U, K[np.ix_(te, tr)]

    @staticmethod
    def _pred(split, Y, alpha):
        tr, te, lam, U, Kte = split
        ym = Y[tr].mean(0)
        return Kte @ (U @ ((U.T @ (Y[tr] - ym)) / (lam + alpha)[:, None])) + ym

    def predict(self, Y):
        P = np.zeros_like(Y, dtype=float)
        for split, inner in self.outer:
            err = [sum(float(((self._pred(s, Y, al) - Y[s[1]]) ** 2).sum()) for s in inner) for al in ALPHAS]
            P[split[1]] = self._pred(split, Y, ALPHAS[int(np.argmin(err))])
        return P


def pair_stats(fk, labels, P7, tw):
    """changed_pairwise and twin_diff_corr for given (possibly permuted) targets."""
    s = fk.predict((labels * 2 - 1)[:, None])[:, 0]
    pw = np.mean([0.5 if abs(s[a] - s[b]) < 1e-6 else float((s[a] > s[b]) == (labels[a] > labels[b])) for a, b in tw])
    P = fk.predict(P7)
    dp = np.array([P[a] - P[b] for a, b in tw]).ravel(); dt = np.array([P7[a] - P7[b] for a, b in tw]).ravel()
    corr = float(np.corrcoef(dp, dt)[0, 1]) if dp.std() > 1e-9 else 0.0
    return 100 * float(pw), corr


def perm(a):
    """Family-wise permutation test: is the BEST layer/pool better than the best one gets by chance?
    Null: within every twin pair, which twin carries which target is swapped at random (the pairing is kept).
    The same best-of-all-layers/pools search is repeated on every permuted set."""
    d = os.path.join(RUNS, a.name)
    meta = json.load(open(os.path.join(d, 'meta.json')))
    F = np.load(os.path.join(d, 'feats.npz'))['feats'].astype(np.float32)
    videos = meta['videos']; T = targets(videos)
    pairs = np.array([v['pair'] for v in videos]); tw = twin_index(videos)
    configs = [(li, pi) for li in range(len(meta['layers'])) for pi in range(len(meta['pools']))]
    t0 = time.time()
    fks = [FoldKernel(F[:, li, pi], pairs) for li, pi in configs]
    print(f'{a.name}: kernels for {len(configs)} layer/pool settings in {time.time() - t0:.0f}s', flush=True)
    obs = [pair_stats(fk, T['changed'], T['hidden_p7'], tw) for fk in fks]
    rng = np.random.default_rng(a.seed)
    null_pw, null_corr = [], []
    for p in range(a.n_perm):
        lab, P7 = T['changed'].copy(), T['hidden_p7'].copy()
        for x, y in tw:
            if rng.random() < 0.5:
                lab[[x, y]] = lab[[y, x]]; P7[[x, y]] = P7[[y, x]]
        st = [pair_stats(fk, lab, P7, tw) for fk in fks]
        null_pw.append(max(s[0] for s in st)); null_corr.append(max(s[1] for s in st))
        if (p + 1) % 20 == 0:
            print(f'  permutation {p + 1}/{a.n_perm} {time.time() - t0:.0f}s', flush=True)
    name = lambda i: f'{meta["layers"][configs[i][0]]}/{meta["pools"][configs[i][1]]}'
    i_pw = int(np.argmax([o[0] for o in obs])); i_c = int(np.argmax([o[1] for o in obs]))
    res = dict(name=a.name, n_perm=a.n_perm, n_settings=len(configs),
               changed_pairwise=dict(best=round(obs[i_pw][0], 1), at=name(i_pw),
                                     null_95=round(float(np.percentile(null_pw, 95)), 1),
                                     null_mean=round(float(np.mean(null_pw)), 1),
                                     p=round((1 + sum(x >= obs[i_pw][0] for x in null_pw)) / (1 + a.n_perm), 4)),
               twin_diff_corr=dict(best=round(obs[i_c][1], 3), at=name(i_c),
                                   null_95=round(float(np.percentile(null_corr, 95)), 3),
                                   null_mean=round(float(np.mean(null_corr)), 3),
                                   p=round((1 + sum(x >= obs[i_c][1] for x in null_corr)) / (1 + a.n_perm), 4)),
               per_setting={name(i): dict(changed_pairwise=round(o[0], 1), twin_diff_corr=round(o[1], 3)) for i, o in enumerate(obs)})
    json.dump(res, open(os.path.join(d, 'perm.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'per_setting'}, indent=1))
    print('p = chance of a best-of-all-settings result at least this good if the hidden states carried no twin information')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['extract', 'fit', 'table', 'perm'])
    ap.add_argument('--n_perm', type=int, default=200); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--quant', default='none', choices=['none', '8bit', '4bit'],
                    help='load the model quantized (bitsandbytes): fits the 7B on a 16 GB T4')
    ap.add_argument('--multi_gpu', action='store_true', help='split the model over all visible GPUs (e.g. Kaggle 2x T4)')
    ap.add_argument('--name', default='base3b')
    ap.add_argument('--model', default='3b'); ap.add_argument('--lora', default='')
    ap.add_argument('--split', default='train9', help='a motion-mode twin split; train9 keeps the sealed test set untouched')
    ap.add_argument('--n_pairs', type=int, default=300)
    ap.add_argument('--input', default='video', choices=['video', 'lastframe'])
    ap.add_argument('--layer_step', type=int, default=4)
    ap.add_argument('--device', default='auto'); ap.add_argument('--dtype', default='auto')
    a = ap.parse_args()
    {'extract': extract, 'fit': fit, 'table': table, 'perm': perm}[a.cmd](a)


if __name__ == '__main__':
    main()
