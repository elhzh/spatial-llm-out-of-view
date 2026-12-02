"""Export the distillation training examples (the same ones self_notebook.py trains on) to JSONL, so other training
code can use them.

  python export_traces.py --teacher exact --arm trace_all
  python export_traces.py --teacher agent --arm notebook --splits train9

One line per example:
  split, idx, video     -> the video: sts_data/<split>/<idx:05d>.npz, key 'frames' = uint8 (8, 224, 224, 3)
  frames                -> which of the 8 frames go in the prompt (as images, before the text)
  prompt, target        -> user text and the assistant reply to train on (loss on the target only)
  kind                  -> 'note' (notebook: one frame -> that frame's note), 'final' (notebook: last frame + notes ->
                           answer), 'trace' (trace_all: 8 frames -> all notes + answer), 'direct' (8 frames -> answer)
  teacher_answer, true_answer, teacher_correct (answer examples only) -> the agent teacher is wrong ~26% of the time
Writes <out>/<arm>_<teacher>.jsonl and <out>/manifest.json (parameters, counts, teacher accuracy)."""
import argparse, json, os
import numpy as np

import notebook_data as N
from self_notebook import HERE, N_VIDEOS, load_meta, load_teacher

ap = argparse.ArgumentParser()
ap.add_argument('--arm', default='all', help="notebook, trace_all, answer_only, or 'all'")
ap.add_argument('--teacher', default='exact', choices=['exact', 'agent'])
ap.add_argument('--splits', default='train8,train9')
ap.add_argument('--q_per_video', type=int, default=2)
ap.add_argument('--mix_direct', type=float, default=0.0)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--params', default='', help='JSON rule parameters; default = state_rules_results.json (ca/est for agent, ca/orc for exact)')
ap.add_argument('--out', default=os.path.join(HERE, 'exported_traces'))
a = ap.parse_args()

if a.params:
    P, P_src = json.loads(a.params), '--params'
else:
    P, P_src = N.ca_params(os.path.join(HERE, 'state_rules_results.json'), 'est' if a.teacher == 'agent' else 'orc')
splits = a.splits.split(',')
os.makedirs(a.out, exist_ok=True)
mf = os.path.join(a.out, 'manifest.json')
manifest = json.load(open(mf)) if os.path.exists(mf) else {}
arms = ['notebook', 'trace_all', 'answer_only'] if a.arm == 'all' else a.arm.split(',')
for arm in arms:
    teacher = 'true_labels' if arm == 'answer_only' else a.teacher   # answers-only trains on the true answers
    est = load_teacher(a.teacher, splits) if arm != 'answer_only' else None
    rng = np.random.default_rng(a.seed)
    vids = [(sp, i) for sp in splits for i in range(N_VIDEOS[sp])]
    rng.shuffle(vids)
    name = f'{arm}_{teacher}'
    n, kinds, ans, skipped = 0, {}, [], 0
    with open(os.path.join(a.out, name + '.jsonl'), 'w') as f:
        for sp, i in vids:
            exs = N.video_examples(load_meta(sp, i), P, arm, rng, q_per_video=a.q_per_video,
                                   teacher_tracks=est[sp][i] if est is not None else None, mix_direct=a.mix_direct)
            skipped += not exs
            for e in exs:
                f.write(json.dumps(dict(split=sp, idx=i, video=f'sts_data/{sp}/{i:05d}.npz', **e)) + '\n')
                n += 1; kinds[e['kind']] = kinds.get(e['kind'], 0) + 1
                if 'teacher_correct' in e:
                    ans.append(e['teacher_correct'])
    manifest[name] = dict(file=name + '.jsonl', arm=arm, teacher=teacher, splits=splits, n_examples=n, by_kind=kinds,
                          n_videos=len(vids) - skipped, videos_skipped=skipped, q_per_video=a.q_per_video,
                          mix_direct=a.mix_direct, seed=a.seed, rule_params=None if arm == 'answer_only' else P,
                          params_from=None if arm == 'answer_only' else P_src,
                          teacher_answer_acc=round(100 * float(np.mean(ans)), 1) if ans else None)
    print(name, json.dumps(manifest[name]), flush=True)
json.dump(manifest, open(mf, 'w'), indent=1)
