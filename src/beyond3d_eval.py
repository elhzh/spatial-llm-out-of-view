"""BEYOND3D (real egocentric kitchen video) evaluation for Qwen2.5-VL-3B / 7B, following the benchmark's own protocol.

BEYOND3D (Ma et al. 2026, arXiv 2609.34630) asks about kitchen objects that have left the view of a head-mounted camera.
Unlike our twin task, the objects stay still while out of view; they leave it because the wearer moves. So this tests
anchoring under camera motion on real video, not carrying an object's own motion forward.

Protocol reproduced from github.com/Beyond3D-bench/vlm-evaluation (lmms_eval/tasks/oos_videoqa):
  - every question is asked independently (no earlier answers in context);
  - visual input: the processed 1 fps video (448x448, timestamps burned in, fisheye mask) from 0 s to the query time;
  - prompt: their system prompt; "Question: ...\\nOptions:\\nA. ...\\nSelect the best option and output only its letter.";
  - greedy decoding, 4 new tokens; letter parsing as theirs; unparsed = wrong;
  - score: accuracy per question type, macro average over the 8 types (their headline), plus micro average.
Deliberate difference: Qwen2.5-VL cannot take hundreds of frames, so the prefix is subsampled to --max_frames
(uniform, always keeping the query frame); the frame count is recorded with every result.
Conditions (as in the paper): video (prefix), last_frame (the query-time frame only), text_only (no visual input).
Object-object questions refer to a reference object "marked in red"; the official harness draws that marker from a
field that may not be in your JSONL. If it is missing those rows are flagged (marker_missing) and also reported apart.

Data: their setup (`bash setup.sh --data-only` in vlm-evaluation, ~115 GiB of HD-EPIC video) gives
  $OOS_STORAGE_ROOT/data/BEYOND3D/videos/<video_id>.mp4  and  $OOS_STORAGE_ROOT/data/BEYOND3D/vqa_baseline.jsonl
To limit the download, evaluate a subset of videos (--n_videos / --videos); `list-videos` prints the ids a subset needs.

Usage:
  python beyond3d_eval.py list-videos --jsonl vqa_baseline.jsonl --n_videos 30
  python beyond3d_eval.py run --model 3b --condition video --jsonl .../vqa_baseline.jsonl --video_dir .../videos --n_videos 30
  python beyond3d_eval.py run --model 3b --condition last_frame ...      (and text_only; then --model 7b)
  python beyond3d_eval.py table                                        # every finished run
Outputs: <workspace>/beyond3d_runs/<model>_<condition>[_tag]/{rows.jsonl, summary.json}. Runs resume where they stopped.
"""
import argparse, json, os, re, time
from collections import defaultdict
import numpy as np

HERE = os.environ.get('SPATIAL_LLM_WORK') or os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, 'beyond3d_runs')
LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
SYSTEM = ("You are a helpful assistant trained to answer spatial and visual questions based on egocentric videos. "
          "The videos are captured from a first-person perspective and may contain various objects and interactions. "
          "Use the video to answer the question. The video is sampled at 1 frame per second.")
TYPES = ['oos_step1_visibility', 'oos_step2_last_visible', 'oos_step3_last_placement', 'oos_step4_fixture',
         'oos_branch_object_camera_relative_position', 'oos_branch_object_camera_distance',
         'oos_branch_object_object_relation', 'oos_branch_object_object_distance']
SHORT = dict(zip(TYPES, ['visible', 'last_visible', 'last_placed', 'fixture', 'obj_cam_dir', 'obj_cam_dist', 'obj_obj_dir', 'obj_obj_dist']))
MARKER_KEYS = ('object_y_normalized_projected_pixel', 'anchor_object_pixel', 'reference_object_pixel')


# ------------------------------------------------------------------ data
def load_questions(path):
    """Flat rows (the Hugging Face viewer layout) or nested trajectories with a 'steps' list (the harness layout)."""
    out = []
    for line in open(path):
        if not line.strip():
            continue
        d = json.loads(line)
        steps = d.get('steps')
        for s in (steps if isinstance(steps, list) else [d]):
            r = dict(d, **s) if steps else d
            qt = r.get('question_type') or r.get('step_question_class') or r.get('question_class')
            gold = r.get('answer_index', r.get('correct_idx'))
            if isinstance(gold, list):
                gold = gold[0]
            vid = r.get('video_id') or os.path.splitext(os.path.basename(r.get('video_path', '')))[0]
            out.append(dict(id=r.get('example_id') or f"{r.get('trajectory_id', r.get('doc_id', vid))}__{r.get('step', len(out))}",
                            trajectory=r.get('trajectory_id') or r.get('doc_id'), video_id=vid, video_path=r.get('video_path'),
                            t=float(r['query_time_sec']), qtype=qt, step=str(r.get('step', '')), question=r['question'],
                            choices=list(r['choices']), gold=int(gold),
                            marker=next((r[k] for k in MARKER_KEYS if r.get(k) is not None), None)))
    return out


def select_videos(qs, n_videos=0, videos=''):
    ids = sorted({q['video_id'] for q in qs})
    if videos:
        keep = set(videos.split(','))
    elif n_videos:
        keep = set(np.random.default_rng(0).permutation(ids)[:n_videos].tolist())   # fixed, reproducible subset
    else:
        keep = set(ids)
    return [q for q in qs if q['video_id'] in keep], sorted(keep)


def prompt_text(q):
    opts = '\n'.join(f'{LETTERS[i]}. {c}' for i, c in enumerate(q['choices']))
    return f"Question: {q['question']}\nOptions:\n{opts}\nSelect the best option and output only its letter."


def frame_indices(t, max_frames):
    """1 fps prefix 0..t (inclusive), uniformly subsampled to at most max_frames, always ending at the query frame.
    Even count (Qwen2.5-VL merges frames in pairs)."""
    last = int(np.floor(t + 1e-6))
    n = min(last + 1, max_frames)
    idx = np.unique(np.round(np.linspace(0, last, n)).astype(int)).tolist() if n > 1 else [last]
    if len(idx) % 2:
        idx = idx[1:] if len(idx) > 1 else idx * 2
    return idx


def read_frames(path, idx, size):
    """Frames at the given 1 fps indices from a processed BEYOND3D video (frame i = second i)."""
    import cv2
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 1.0
    out = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(i * fps)))   # processed videos are 1 fps; this also handles others
        ok, f = cap.read()
        if not ok:
            cap.release()
            raise IOError(f'cannot read second {i} of {path}')
        f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        if size and f.shape[0] != size:
            f = cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA)
        out.append(f)
    cap.release()
    return out


def draw_marker(frame, marker):
    """Red square at a normalized (x, y) pixel position, as the official harness does for object-object questions."""
    try:
        x, y = (marker['x'], marker['y']) if isinstance(marker, dict) else marker[:2]
    except Exception:
        return frame, False
    f = frame.copy(); h, w = f.shape[:2]
    cx, cy, r = int(float(x) * w), int(float(y) * h), max(4, w // 40)
    f[max(0, cy - r):cy + r, max(0, cx - r):max(0, cx - r) + 2] = (255, 0, 0)
    f[max(0, cy - r):cy + r, max(0, cx + r - 2):cx + r] = (255, 0, 0)
    f[max(0, cy - r):max(0, cy - r) + 2, max(0, cx - r):cx + r] = (255, 0, 0)
    f[max(0, cy + r - 2):cy + r, max(0, cx - r):cx + r] = (255, 0, 0)
    return f, True


# ------------------------------------------------------------------ parsing and scoring (CPU-tested)
def parse_choice(text, choices):
    """-> option index or -1. Same order as the official parser: 'answer is X' / 'option X', first line, leading letter,
    then exact / yes-no / contained choice text."""
    t = re.sub(r'\x1b\[[0-9;]*m', '', text or '').split('</think>')[-1].strip()
    n = len(choices)
    m = re.search(r'(?:answer is|option)\s*\(?([A-Z])\)?\b', t, flags=re.I)
    cand = [m.group(1)] if m else []
    first = next((l.strip() for l in t.splitlines() if l.strip()), '')
    cand += [first, t]
    for c in cand:
        mm = re.match(r'^\(?([A-Za-z])\)?(?:[.):\s]|$)', c)
        if mm and mm.group(1).upper() in LETTERS[:n]:
            return LETTERS.index(mm.group(1).upper())
    low = [c.lower() for c in choices]
    for c in cand:
        cl = c.lower().strip(' .')
        if cl in low:
            return low.index(cl)
        hits = [i for i, ch in enumerate(low) if re.search(rf'\b{re.escape(ch)}\b', cl)]
        if len(hits) == 1:
            return hits[0]
    return -1


def summarize(rows, n_boot=1000):
    by = defaultdict(list)
    for r in rows:
        by[r['qtype']].append(r['correct'])
    per = {SHORT.get(k, k): round(100 * float(np.mean(v)), 1) for k, v in by.items()}
    chance = {SHORT.get(k, k): round(100 * float(np.mean([1 / r['n_choices'] for r in rows if r['qtype'] == k])), 1) for k in by}
    types = [k for k in TYPES if k in by] or list(by)
    macro = float(np.mean([np.mean(by[k]) for k in types]))
    vids = sorted({r['video_id'] for r in rows}); rng = np.random.default_rng(0)
    byv = defaultdict(list)
    for r in rows:
        byv[r['video_id']].append(r)
    boots = []
    for _ in range(n_boot if len(vids) > 1 else 0):
        sample = [x for v in rng.choice(vids, len(vids)) for x in byv[v]]
        b = defaultdict(list)
        for r in sample:
            b[r['qtype']].append(r['correct'])
        boots.append(np.mean([np.mean(b[k]) for k in types if b[k]]))
    out = dict(n_questions=len(rows), n_videos=len(vids),
               macro_avg=round(100 * macro, 1),
               macro_ci=[round(100 * float(np.percentile(boots, q)), 1) for q in (2.5, 97.5)] if boots else None,
               micro_avg=round(100 * float(np.mean([r['correct'] for r in rows])), 1),
               chance_macro=round(float(np.mean([chance[SHORT.get(k, k)] for k in types])), 1),
               parse_rate=round(100 * float(np.mean([r['pred'] >= 0 for r in rows])), 1),
               per_type=per, chance_per_type=chance,
               mean_frames=round(float(np.mean([r['n_frames'] for r in rows])), 1))
    mk = [r for r in rows if r.get('marker_missing')]
    if mk:
        out['marker_missing_questions'] = len(mk)
        out['macro_avg_without_marker_rows'] = round(100 * float(np.mean(
            [np.mean([r['correct'] for r in rows if r['qtype'] == k and not r.get('marker_missing')])
             for k in types if any(r['qtype'] == k and not r.get('marker_missing') for r in rows)])), 1)
    return out


# ------------------------------------------------------------------ model run (GPU / MPS / CPU)
def video_file(q, video_dir):
    for p in ([os.path.join(video_dir, f"{q['video_id']}.mp4")] +
              ([q['video_path'], os.path.join(video_dir, os.path.basename(q['video_path']))] if q.get('video_path') else [])):
        if p and os.path.exists(p):
            return p
    return None


def run(a):
    import torch, vlm_common as V
    from PIL import Image
    qs, vids = select_videos(load_questions(a.jsonl), a.n_videos, a.videos)
    if a.limit:
        qs = qs[:a.limit]
    name = f"{a.model}_{a.condition}" + (f'_{a.tag}' if a.tag else '')
    d = os.path.join(RUNS, name); os.makedirs(d, exist_ok=True)
    rows_path = os.path.join(d, 'rows.jsonl')
    done = {json.loads(l)['id'] for l in open(rows_path)} if os.path.exists(rows_path) else set()
    todo = [q for q in qs if q['id'] not in done]
    missing = sorted({q['video_id'] for q in todo if a.condition != 'text_only' and video_file(q, a.video_dir) is None})
    if missing:
        print(f'skipping {len(missing)} videos not found in {a.video_dir}: {missing[:5]}...', flush=True)
        todo = [q for q in todo if q['video_id'] not in missing]
    print(f'{name}: {len(qs)} questions from {len(vids)} videos; {len(done)} done, {len(todo)} to run', flush=True)
    proc, model, dev = V.load(a.model, a.device, a.dtype)
    # questions sharing a video and a query time share one visual input: one batched generate call per group
    groups = defaultdict(list)
    for q in todo:
        groups[(q['video_id'], q['t'], q['qtype'] in ('oos_branch_object_object_relation', 'oos_branch_object_object_distance') and q['marker'] is not None and str(q['marker']))].append(q)
    t0, k = time.time(), 0
    with open(rows_path, 'a') as fh:
        for (vid, t, _), group in groups.items():
            frames, n_fr, marked = [], 0, None
            if a.condition != 'text_only':
                idx = frame_indices(t, a.max_frames) if a.condition == 'video' else [int(np.floor(t + 1e-6))]
                frames = read_frames(video_file(group[0], a.video_dir), idx, a.size)
                n_fr = len(idx)
                if group[0]['marker'] is not None and group[0]['qtype'] in ('oos_branch_object_object_relation', 'oos_branch_object_object_distance'):
                    frames[-1], marked = draw_marker(frames[-1], group[0]['marker'])
            for b0 in range(0, len(group), a.batch):
                chunk = group[b0:b0 + a.batch]
                texts = []
                for q in chunk:
                    vis = [] if a.condition == 'text_only' else ([{'type': 'video'}] if a.condition == 'video' else [{'type': 'image'}])
                    msgs = [{'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM}]},
                            {'role': 'user', 'content': vis + [{'type': 'text', 'text': prompt_text(q)}]}]
                    texts.append(proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False))
                kw = dict(text=texts, return_tensors='pt', padding=True)
                if a.condition == 'video':
                    fps = (len(frames) - 1) / max(1e-6, (idx[-1] - idx[0])) if len(frames) > 1 and idx[-1] > idx[0] else 1.0
                    kw.update(videos=[np.stack(frames)] * len(chunk), do_sample_frames=False, fps=fps)
                elif a.condition == 'last_frame':
                    kw.update(images=[Image.fromarray(frames[0])] * len(chunk))
                enc = {kk: v.to(dev) for kk, v in proc(**kw).items()}
                with torch.no_grad():
                    out = model.generate(**enc, do_sample=False, max_new_tokens=4, pad_token_id=proc.tokenizer.pad_token_id)
                outs = proc.tokenizer.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
                for q, o in zip(chunk, outs):
                    p = parse_choice(o, q['choices'])
                    is_oo = q['qtype'] in ('oos_branch_object_object_relation', 'oos_branch_object_object_distance')
                    fh.write(json.dumps(dict(id=q['id'], video_id=vid, t=t, qtype=q['qtype'], step=q['step'], gold=q['gold'],
                                             pred=p, correct=int(p == q['gold']), n_choices=len(q['choices']), n_frames=n_fr,
                                             output=o, marker_missing=bool(is_oo and a.condition != 'text_only' and not marked))) + '\n')
                fh.flush()
            k += 1
            if k % 20 == 0:
                print(f'{name}: group {k}/{len(groups)} {time.time() - t0:.0f}s', flush=True)
    rows = [json.loads(l) for l in open(rows_path)]
    rows = [r for r in rows if r['id'] in {q['id'] for q in qs}]
    s = dict(model=a.model, condition=a.condition, max_frames=a.max_frames, size=a.size, videos=vids, **summarize(rows))
    json.dump(s, open(os.path.join(d, 'summary.json'), 'w'), indent=1)
    print(json.dumps({k_: v for k_, v in s.items() if k_ != 'videos'}, indent=1))


def table(a):
    print(f'{"run":28s} {"macro":>6s} {"95% range":>14s} {"chance":>7s} {"parse":>6s} {"frames":>6s} ' + ' '.join(f'{s:>12s}' for s in SHORT.values()))
    for name in sorted(os.listdir(RUNS)) if os.path.isdir(RUNS) else []:
        f = os.path.join(RUNS, name, 'summary.json')
        if os.path.exists(f):
            s = json.load(open(f))
            print(f'{name:28s} {s["macro_avg"]:6.1f} {str(s["macro_ci"]):>14s} {s["chance_macro"]:7.1f} {s["parse_rate"]:6.1f} {s["mean_frames"]:6.1f} '
                  + ' '.join(f'{str(s["per_type"].get(t, "-")):>12s}' for t in SHORT.values()))
    print('paper (Table 2, full video, macro): best Qwen-3.6 27B 42.2 (last frame only 35.2, text only 31.7); random 29.7')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'list-videos', 'table'])
    ap.add_argument('--jsonl', default=os.path.join(os.environ.get('OOS_STORAGE_ROOT', ''), 'data', 'BEYOND3D', 'vqa_baseline.jsonl'))
    ap.add_argument('--video_dir', default=os.path.join(os.environ.get('OOS_STORAGE_ROOT', ''), 'data', 'BEYOND3D', 'videos'))
    ap.add_argument('--model', default='3b'); ap.add_argument('--device', default='auto'); ap.add_argument('--dtype', default='auto')
    ap.add_argument('--condition', default='video', choices=['video', 'last_frame', 'text_only'])
    ap.add_argument('--max_frames', type=int, default=64, help='cap on prefix frames (official harness: no cap)')
    ap.add_argument('--size', type=int, default=448, help='frame side in pixels (processed videos are 448)')
    ap.add_argument('--n_videos', type=int, default=0, help='fixed random subset of videos (0 = all)')
    ap.add_argument('--videos', default='', help='comma-separated video ids instead of --n_videos')
    ap.add_argument('--limit', type=int, default=0, help='first N questions only (smoke test)')
    ap.add_argument('--batch', type=int, default=8); ap.add_argument('--tag', default='')
    a = ap.parse_args()
    if a.cmd == 'list-videos':
        qs, vids = select_videos(load_questions(a.jsonl), a.n_videos, a.videos)
        print(f'{len(vids)} videos, {len(qs)} questions'); print(','.join(vids))
    elif a.cmd == 'table':
        table(a)
    else:
        run(a)


if __name__ == '__main__':
    main()
