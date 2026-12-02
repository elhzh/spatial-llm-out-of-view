"""Self-notebook data: the harness's per-frame notes, written as text the VLM learns to produce itself.

Pure numpy (no GPU); used by self_notebook.py and tested on CPU in tests/test_smoke.py.

The note the model keeps (one per frame t = 0..7, in the camera's axes AT THAT FRAME, x = metres right, z = forward):
  t=3. red: seen (+0.42, +2.81); est (+0.42, +2.81) moving (+0.10, -0.25). blue: not seen; est (-1.10, +3.40) still.
  - 'seen (x, z)' / 'not seen' : what frame t shows (perception)
  - 'est (x, z)'               : where the ball is NOW, extrapolated while it is hidden (carrying motion forward)
  - 'moving (vx, vz)' / 'still' / 'speed unknown' / 'never seen'
Targets come from the harness: the change-aware rule (state_rules.CAState) run causally on the exact positions, i.e.
the same calculator that gets 97.8% on eval9 with exact positions. The final step turns the t=7 note into positions at
the asked time (the same propagation as state_rules.answer) and an answer.
"""
import math, re
import numpy as np

import scenes
from state_rules import CAState, line, transition_np

DEFAULT_CA = dict(sigma=0.05, kappa=9, v_rest=0.03)   # used only if state_rules_results.json is missing

STEP_PROMPT = ("You are tracking two balls, the {a} ball and the {b} ball, through a video, one frame at a time. "
               "Frames are 1 s apart. The camera moves forward at {s:.2f} m/s with yaw rate {w:+.3f} rad/s. "
               "Positions are in metres in the camera's own axes at the current frame (x = right, z = forward). "
               "Your note after the previous frame: {prev} "
               "This image is frame t={t}. Write your updated note.")
FINAL_PROMPT = ("You tracked the {a} ball and the {b} ball through a video (frames 1 s apart, camera moving forward at "
                "{s:.2f} m/s with yaw rate {w:+.3f} rad/s). This image is the last frame, t=7. Your note after it: {note} "
                "{question} First write both balls' positions at the asked time, in the camera's axes then, and end "
                "with 'Answer: <word>', where <word> is {o0} or {o1}.")
TRACE_PROMPT = ("Frames are 1 s apart. The camera moves forward at {s:.2f} m/s with yaw rate {w:+.3f} rad/s. "
                "{question} Go through the frames in order and, for each frame t, write a note on the {a} and {b} "
                "balls (positions in metres in the camera's axes at that frame, x = right, z = forward). Then write "
                "both balls' positions at the asked time and end with 'Answer: <word>', where <word> is {o0} or {o1}.")


def ca_params(path=None, src='orc'):
    """Change-aware rule parameters tuned on exact ('orc') or estimated ('est') positions, if the tuning file exists."""
    import json, os
    if path and os.path.exists(path):
        return dict(json.load(open(path))[f'ca/{src}']['params']), f'state_rules_results.json (ca/{src})'
    return dict(DEFAULT_CA), 'default (state_rules_results.json not found)'


# ------------------------------------------------------------------ geometry
def last_to_frame(p_last, t, s, w):
    """Point(s) in the last-frame (t=7) camera axes -> camera axes at frame t. Rebuilds world coordinates from the
    camera path (start at the origin, yaw 0, constant speed s and yaw rate w), exactly as scenes.render places it."""
    cam = dict(yaw0=0.0, yaw_rate=w, cam_speed=s)
    c7, y7 = scenes.cam_pose(cam, 7.0)
    ct, yt = scenes.cam_pose(cam, float(t))
    p = np.asarray(p_last, float)
    r7, f7 = np.array([math.cos(y7), -math.sin(y7)]), np.array([math.sin(y7), math.cos(y7)])
    world = c7 + p[..., :1] * r7 + p[..., 1:] * f7
    return scenes.to_cam(world, ct, yt)


def rot_last_to_frame(v_last, t, w):
    """Velocity (direction only) in the last-frame axes -> axes at frame t (rotation by w * (t - 7), as transition_np)."""
    a = w * (t - 7.0)
    v = np.asarray(v_last, float)
    return np.stack([v[..., 0] * math.cos(a) - v[..., 1] * math.sin(a), v[..., 0] * math.sin(a) + v[..., 1] * math.cos(a)], -1)


# ------------------------------------------------------------------ harness states, frame by frame
def readout_at(st, t):
    """CAState read out at time t (state_rules reads out at t=7): position now, velocity, mode."""
    n = st.L[0]
    if n == 0:
        return None, None, 'never'
    if n < 2:
        return st.buf[-1][1], np.zeros(2), 'unknown'
    m, a = line(st.L)
    if np.linalg.norm(m) < st.P['v_rest']:
        return st.L[3:5] / n, np.zeros(2), 'still'
    return a + t * m, m, 'moving'


def harness_notes(tr, P):
    """tr: scene tracks (pos 8x2x2 in last-frame axes, vis 8x2, cam_speed, yaw_rate).
    Returns 8 per-frame note states [[ball0, ball1], ...] in each frame's axes, and the t=7 state (p7, v) for forecasting."""
    pos = np.array(tr['pos'], float); vis = np.array(tr['vis'], bool)
    s, w = float(tr['cam_speed']), float(tr['yaw_rate'])
    sts_ = [CAState(P), CAState(P)]
    notes = []
    for t in range(8):
        balls = []
        for j in range(2):
            sts_[j].update(t, vis[t, j], pos[t, j])
            p, v, mode = readout_at(sts_[j], t)
            balls.append(dict(
                seen=last_to_frame(pos[t, j], t, s, w) if vis[t, j] else None,
                est=None if p is None else last_to_frame(p, t, s, w),
                vel=None if v is None else rot_last_to_frame(v, t, w),
                mode=mode))
        notes.append(balls)
    p7 = np.array([b['est'] if b['est'] is not None else np.zeros(2) for b in notes[7]])
    v7 = np.array([b['vel'] if b['vel'] is not None else np.zeros(2) for b in notes[7]])
    return notes, p7, v7


def noisy(balls, rng, sd_p=0.10, sd_v=0.05):
    """Perturbed copy of a note state: training on imperfect previous notes, as the model will see its own at test."""
    out = []
    for b in balls:
        c = dict(b)
        dp = rng.normal(0, sd_p, 2)             # one position error per ball, so 'seen' and 'est' stay consistent
        for k in ('seen', 'est'):
            if c[k] is not None:
                c[k] = np.asarray(c[k]) + dp
        if c['vel'] is not None and c['mode'] == 'moving':
            c['vel'] = np.asarray(c['vel']) + rng.normal(0, sd_v, 2)
        out.append(c)
    return out


# ------------------------------------------------------------------ text
def _xy(p):
    return f'({p[0]:+.2f}, {p[1]:+.2f})'


def format_note(t, names, balls):
    parts = []
    for n, b in zip(names, balls):
        seen = f'seen {_xy(b["seen"])}' if b['seen'] is not None else 'not seen'
        if b['mode'] == 'never':
            st = 'never seen'
        elif b['mode'] == 'moving':
            st = f'est {_xy(b["est"])} moving {_xy(b["vel"])}'
        elif b['mode'] == 'still':
            st = f'est {_xy(b["est"])} still'
        else:
            st = f'est {_xy(b["est"])} speed unknown'
        parts.append(f'{n}: {seen}; {st}.')
    return f't={t}. ' + ' '.join(parts)


_NUM = r'\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\)'


def parse_note(text, names):
    """Best effort: the model's note -> [ball0, ball1] dicts (fields None when missing or unreadable)."""
    out = []
    for i, n in enumerate(names):
        other = names[1 - i]
        m = re.search(rf'{re.escape(n)}\s*:(.*?)(?:\b{re.escape(other)}\s*:|$)', text, flags=re.S | re.I)
        seg = m.group(1) if m else ''
        b = dict(seen=None, est=None, vel=None, mode=None)
        ms = re.search(r'seen\s*' + _NUM, seg)
        if ms and not re.search(r'not\s+seen', seg[:ms.start() + 4]):
            b['seen'] = np.array([float(ms.group(1)), float(ms.group(2))])
        me = re.search(r'est\s*' + _NUM, seg)
        if me:
            b['est'] = np.array([float(me.group(1)), float(me.group(2))])
        mv = re.search(r'moving\s*' + _NUM, seg)
        if mv:
            b['vel'], b['mode'] = np.array([float(mv.group(1)), float(mv.group(2))]), 'moving'
        elif 'still' in seg:
            b['vel'], b['mode'] = np.zeros(2), 'still'
        elif 'unknown' in seg:
            b['vel'], b['mode'] = np.zeros(2), 'unknown'
        elif 'never' in seg:
            b['mode'] = 'never'
        out.append(b)
    return out


def strip_question(q, keep_head=True):
    """Question without its one-word instruction; keep_head=False also drops the 'These 8 frames ...' preamble
    (the final notebook step shows one frame only)."""
    s = re.sub(r'\s*Answer with one word:.*$', '', q['question']).rstrip()
    if not keep_head and 'Think about' in s:
        s = s[s.index('Think about'):]
    return s


def forecast(p7, v7, tr, q):
    """Harness propagation (state_rules.answer) -> positions at the asked time and the answer index."""
    r = transition_np(np.asarray(p7, float), np.asarray(v7, float), float(tr['cam_speed']), float(tr['yaw_rate']), q['t'] - 7.0)
    y = int(r[0, 0] > r[1, 0]) if q['qtype'] == 'leftright' else int(np.linalg.norm(r[1]) < np.linalg.norm(r[0]))
    return r, y


def forecast_text(names, r, q, y):
    return (f'At t={q["t"]:g} s: {names[0]} {_xy(r[0])}, {names[1]} {_xy(r[1])}. Answer: {q["options"][y]}')


def parse_answer(text, options):
    pat = r'answer\s*[:\-]?\s*\**\s*(' + '|'.join(re.escape(o) for o in options) + r')\b'
    m = re.findall(pat, text, flags=re.IGNORECASE)
    return None if not m else [o.lower() for o in options].index(m[-1].lower())


# ------------------------------------------------------------------ examples
def cam(tr):
    return float(tr['cam_speed']), float(tr['yaw_rate'])


def step_prompt(names, tr, t, prev):
    s, w = cam(tr)
    return STEP_PROMPT.format(a=names[0], b=names[1], s=s, w=w, prev=prev, t=t)


def final_prompt(names, tr, note7, q):
    s, w = cam(tr)
    return FINAL_PROMPT.format(a=names[0], b=names[1], s=s, w=w, note=note7, question=strip_question(q, keep_head=False),
                               o0=q['options'][0], o1=q['options'][1])


def trace_prompt(names, tr, q):
    s, w = cam(tr)
    return TRACE_PROMPT.format(a=names[0], b=names[1], s=s, w=w, question=strip_question(q),
                               o0=q['options'][0], o1=q['options'][1])


def qinfo(q, y, kind):
    """Bookkeeping for exported examples (ignored by training): the teacher's answer and the true one."""
    return dict(kind=kind, qtype=q['qtype'], q_t=float(q['t']), differs=bool(q.get('differs', False)),
                teacher_answer=q['options'][y], true_answer=q['options'][q['label']], teacher_correct=bool(y == q['label']))


def video_examples(meta, P, arm, rng, q_per_video=2, p_noise=0.5, teacher_tracks=None, mix_direct=0.0):
    """Training examples for one video. Each: dict(frames=[frame indices], prompt=str, target=str).
    meta: sts.load() output without frames (needs tracks, names, questions).
    teacher_tracks: positions the harness runs on. None = exact positions (the ceiling teacher); the agent's
    estimated tracks (<split>_est_tracks.json) = the agent's own, imperfect notes and answers.
    mix_direct: for the notebook / trace_all arms, the chance that each question ALSO gets a direct-answer example
    (all 8 frames + the plain question -> the teacher's option, no notes), so the model learns to answer without
    writing notes (multi-task distillation). 0 = traces only."""
    tr, names = meta['tracks'], meta['names']
    notes, p7, v7 = harness_notes(teacher_tracks if teacher_tracks is not None else tr, P)
    if any(b['mode'] == 'never' for b in notes[7]):
        return []
    qs = list(meta['questions'])
    rng.shuffle(qs)
    qs = sorted(qs, key=lambda q: not q.get('differs', False))[:q_per_video]   # prefer questions that tell twins apart
    texts = [format_note(t, names, notes[t]) for t in range(8)]
    ex = []
    if arm == 'notebook':
        for t in range(8):
            if t == 0:
                prev = 'none yet.'
            else:
                prev = format_note(t - 1, names, noisy(notes[t - 1], rng)) if rng.random() < p_noise else texts[t - 1]
            ex.append(dict(frames=[t], prompt=step_prompt(names, tr, t, prev), target=texts[t], kind='note', t=t))
        for q in qs:
            r, y = forecast(p7, v7, tr, q)
            ex.append(dict(frames=[7], prompt=final_prompt(names, tr, texts[7], q), target=forecast_text(names, r, q, y), **qinfo(q, y, 'final')))
    elif arm == 'trace_all':
        for q in qs:
            r, y = forecast(p7, v7, tr, q)
            ex.append(dict(frames=list(range(8)), prompt=trace_prompt(names, tr, q),
                           target='\n'.join(texts) + '\n' + forecast_text(names, r, q, y), **qinfo(q, y, 'trace')))
    elif arm == 'answer_only':
        for q in qs:
            ex.append(dict(frames=list(range(8)), prompt=q['question'], target=q['options'][q['label']], **qinfo(q, q['label'], 'direct')))
    else:
        raise ValueError(arm)
    if arm != 'answer_only' and mix_direct > 0:
        for q in qs:
            if rng.random() < mix_direct:
                _, y = forecast(p7, v7, tr, q)
                ex.append(dict(frames=list(range(8)), prompt=q['question'], target=q['options'][y], **qinfo(q, y, 'direct')))
    return ex
