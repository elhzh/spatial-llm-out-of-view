"""Baselines on the twin test, on any device: plain 3B, plain 7B, any saved 3B LoRA (e.g. model W), and the calculator.

Model rows: 8 frames + question -> the more likely of the two option tokens (the repo's usual scoring). A 'lastframe'
control repeats the last frame 8x (zero motion information; both twins then get identical inputs).
Calculator rows (no model, CPU): the notebook agent's calculator (change-aware rule) answering directly from
  - estimated positions (<split>_est_tracks.json from `run.py estimator` + est_infer.py on that split): the agent
  - exact positions: the ceiling of the calculator itself
Results go to <workspace>/notebook_runs/<name>/eval_<split>.json, so `self_notebook.py --summary` lists them too.

Usage (workspace prepared; SPATIAL_LLM_WORK=<workspace> PYTHONPATH=src):
  python baselines.py model --model 3b                       # plain 3B (runs on a Mac with >= 16 GB: --device mps)
  python baselines.py model --model 7b                       # plain 7B (needs a ~24 GB GPU)
  python baselines.py model --model 7b --quant 4bit          # 7B on a free 16 GB T4 (4-bit; run 3b --quant 4bit as its check)
  python baselines.py model --model 7b --multi_gpu           # 7B unquantized over 2 GPUs (Kaggle 2x T4)
  python baselines.py model --model 32b                      # bigger models (cluster): 32b on an 80 GB A100, 72b with --quant 4bit
  python baselines.py model --model 3b --lora w1k_s0.pt --name model_w
  python baselines.py calc --src exact
  python baselines.py calc --src est                         # needs <split>_est_tracks.json
  python baselines.py from_sts --file res_agent_eval14.jsonl --name agent_notebook   # import an sts.py run (agent + model)
"""
import argparse, json, os, time
import numpy as np

HERE = os.environ.get('SPATIAL_LLM_WORK') or os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, 'notebook_runs')


def save(name, split, variants_rows, extra=None):
    from self_notebook import summarize_rows
    d = os.path.join(RUNS, name); os.makedirs(d, exist_ok=True)
    summ = {v: summarize_rows(r) for v, r in variants_rows.items()}
    for v, r in variants_rows.items():
        with open(os.path.join(d, f'rows_{split}_{v}.json'), 'w') as fh:
            fh.write(json.dumps(dict(rows=r)) + '\n')
    res = dict(arm=name, eval_split=split, variants=summ, note_errors={}, **(extra or {}))
    json.dump(res, open(os.path.join(d, f'eval_{split}.json'), 'w'), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))


def row(sc, q, ok, **kw):
    return dict(pair=sc['pair'], twin=sc['twin'], mode=sc.get('mode'), t=q['t'], qtype=q['qtype'], label=q['label'],
                differs=bool(q.get('differs')), correct=int(ok), **kw)


def run_model(a):
    import torch, vlm_common as V
    proc, model, dev = V.load(a.model, a.device, a.dtype, a.lora, a.quant, a.multi_gpu)
    variants = {'video': [], 'lastframe': []} if a.lastframe else {'video': []}
    t0 = time.time()
    for p in range(a.n_pairs):
        for tw in (0, 1):
            sc = V.load_scene(a.split, 2 * p + tw)
            qs = [q for q in sc['questions'] if q.get('differs')]
            if not qs:
                continue
            for v in variants:
                fr = list(sc['frames']) if v == 'video' else [sc['frames'][-1]] * len(sc['frames'])
                enc = V.encode(proc, [fr] * len(qs), [q['question'] for q in qs], dev)
                with torch.no_grad():
                    lg = model(**enc, logits_to_keep=1).logits[:, -1].float()
                for k, q in enumerate(qs):
                    o = V.option_ids(proc, q['options'])
                    p1 = float(torch.softmax(lg[k, o], -1)[1])
                    variants[v].append(row(sc, q, (p1 > 0.5) == (q['label'] == 1), p_opt1=p1))
        if p % 25 == 0:
            print(f'{a.split} pair {p}/{a.n_pairs} {time.time() - t0:.0f}s', flush=True)
    name = a.name or f'baseline_{a.model}' + ('' if a.quant == 'none' else f'_{a.quant}')
    save(name, a.split, variants, dict(model=a.model, lora=a.lora, quant=a.quant, device=dev, n_pairs=a.n_pairs, sec=round(time.time() - t0)))


def run_calc(a):
    import state_rules as SR, notebook_data as N
    P, src = N.ca_params(os.path.join(HERE, 'state_rules_results.json'), 'orc' if a.src == 'exact' else 'est')
    est = json.load(open(os.path.join(HERE, f'{a.split}_est_tracks.json'))) if a.src == 'est' else None
    rows = []
    for p in range(a.n_pairs):
        for tw in (0, 1):
            i = 2 * p + tw
            z = np.load(os.path.join(HERE, 'sts_data', a.split, f'{i:05d}.npz'))
            sc = json.loads(str(z['meta']))
            tr = est[i] if est is not None else sc['tracks']
            p7, v, _ = SR.scene_state('ca', P, tr)
            for q in sc['questions']:
                if q.get('differs'):
                    y, _ = SR.answer(p7, v, tr, q)
                    rows.append(row(sc, q, y == q['label']))
    save(a.name or f'calc_{a.src}', a.split, {'calculator': rows}, dict(params=P, params_from=src))


def run_from_sts(a):
    """Import an sts.py result file (e.g. the agent: record LoRA reading the notebook's sentence) into the table."""
    res = json.loads(open(a.file).readline())
    rows = [dict(r, mode=None) for r in res['rows'] if r.get('mode', 'video') == 'video']
    split = res.get('split', a.split)
    # sts.py rows carry scene indices; recover each video's motion mode for the per-mode columns
    for r in rows:
        z = np.load(os.path.join(HERE, 'sts_data', split, f'{r["scene"]:05d}.npz'))
        r['mode'] = json.loads(str(z['meta'])).get('mode')
    save(a.name, split, {'agent': [r for r in rows if r['differs']]}, dict(source=a.file))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['model', 'calc', 'from_sts'])
    ap.add_argument('--model', default='3b', help="'3b', '7b', '32b', '72b' or a Hugging Face model id")
    ap.add_argument('--lora', default='')
    ap.add_argument('--device', default='auto'); ap.add_argument('--dtype', default='auto')
    ap.add_argument('--quant', default='none', choices=['none', '8bit', '4bit'],
                    help='load the model quantized (bitsandbytes): fits the 7B on a 16 GB T4')
    ap.add_argument('--multi_gpu', action='store_true', help='split the model over all visible GPUs (e.g. Kaggle 2x T4)')
    ap.add_argument('--split', default='eval14'); ap.add_argument('--n_pairs', type=int, default=300)
    ap.add_argument('--no_lastframe', dest='lastframe', action='store_false')
    ap.add_argument('--src', default='exact', choices=['exact', 'est'])
    ap.add_argument('--file', default=''); ap.add_argument('--name', default='')
    a = ap.parse_args()
    {'model': run_model, 'calc': run_calc, 'from_sts': run_from_sts}[a.cmd](a)


if __name__ == '__main__':
    main()
