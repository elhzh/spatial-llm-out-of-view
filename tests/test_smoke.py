"""Fast CPU checks (about 30 s): python -m pytest tests -q
They check the wiring, not the science: every stage builds, every script it calls exists, the report reader works,
and two data splits regenerate bit-identically to ours."""
import hashlib, json, os, subprocess, sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from pipeline import config, report, stages  # noqa: E402


@pytest.mark.parametrize('quick', [False, True])
def test_every_stage_builds_and_scripts_exist(quick):
    for name, make in stages.STAGES.items():
        for s in make(quick):
            assert s.name and s.what
            if isinstance(s.cmd, list) and s.cmd[0].endswith('.py'):
                assert (config.SRC / s.cmd[0]).exists(), f'{name}/{s.name}: missing src/{s.cmd[0]}'


def test_reference_files_are_complete():
    ref = json.load(open(config.REFERENCE / 'expected_results.json'))['values']
    assert set(ref) == {k for k, *_ in report.ITEMS}
    fp = json.load(open(config.REFERENCE / 'data_fingerprints.json'))
    assert set(fp) == set(config.SPLITS)


def test_report_reader_and_verdict(tmp_path):
    f = tmp_path / 'x.json'
    json.dump({'diff': {'eval10/ca/crop-global': [3.12, [-0.31, 6.45]]}, 'acc': {'eval12/none': [61.8, [56.6, 67.3]]}}, open(f, 'w'))
    assert report._json(f, 'diff/eval10/ca/crop-global')[0] == 3.12
    assert report._json(f, 'acc/eval12/none')[1] == [56.6, 67.3]
    assert report.verdict([62.0, None], [61.8, [56.6, 67.3]]) == 'match'
    assert report.verdict([50.0, None], [61.8, [56.6, 67.3]]) == 'CHECK'


def _fingerprint(data, split):
    h = hashlib.sha256()
    for i in range(4):
        z = np.load(data / split / f'{i:05d}.npz')
        h.update(z['frames'].tobytes()); h.update(str(z['meta']).encode())
    return h.hexdigest()[:16]


def test_videos_regenerate_bit_identically(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(config.SRC), SPATIAL_LLM_WORK=str(tmp_path))
    subprocess.run([sys.executable, '-c', "import sts; sts.gen('eval3', 4, workers=2)"], cwd=tmp_path, env=env, check=True)
    subprocess.run([sys.executable, str(config.SRC / 'scenes_modes.py'), 'eval13', '2'], cwd=tmp_path, env=env, check=True)
    ref = json.load(open(config.REFERENCE / 'data_fingerprints.json'))
    for sp in ('eval3', 'eval13'):
        assert _fingerprint(tmp_path / 'sts_data', sp) == ref[sp], sp


def test_passk_probe_scoring():
    """passk_probe's pair scoring: a twin-blind model scores <= chance with zero sensitivity; a perfect one scores 1."""
    sys.path.insert(0, str(config.SRC))
    import passk_probe as P

    def rows(p1_twin0, p1_twin1, n_pairs=20):
        out = []
        for i in range(n_pairs):
            for tw, p1 in ((0, p1_twin0), (1, p1_twin1)):
                lab = tw          # labels differ between twins
                out.append(dict(pair=i, twin=tw, t=8.0, qtype='leftright', differs=True, mode='stop',
                                p_opt1=p1, p_correct=p1 if lab == 1 else 1 - p1))
        return out

    blind = P.summarize(P.pair_items(rows(0.5, 0.5)), n_boot=50)
    assert blind['pair_reward'] == 0.25 and blind['twin_sensitivity'] == 0 and blind['verdict'].startswith('no signal')
    assert blind['pass_at_k'][16] == blind['pass_at_k_random'][16]
    perfect = P.summarize(P.pair_items(rows(0.0, 1.0)), n_boot=50)
    assert perfect['pair_reward'] == 1 and perfect['twin_sensitivity'] == 1 and perfect['verdict'].startswith('RL has signal')
    assert perfect['frac_groups_with_signal_G8'] == 0          # always right -> no GRPO gradient either
    biased = P.summarize(P.pair_items(rows(0.9, 0.9)), n_boot=50)
    assert biased['pair_reward'] < 0.25 and biased['twin_sensitivity'] == 0
    assert P.parse_answer('...so the red one. Answer: Right', ['left', 'right']) == 1
    assert P.parse_answer('no final line', ['left', 'right']) is None
    q = dict(question='Is the red ball to the left or to the right of the blue ball? Answer with one word: left or right.',
             options=['left', 'right'])
    assert 'Answer with one word' not in P.reason_question(q) and "'Answer: <word>'" in P.reason_question(q)


def test_self_notebook_data():
    """notebook_data: frame-axes geometry matches the renderer, notes round-trip, harness forecast = state_rules."""
    import math
    sys.path.insert(0, str(config.SRC))
    import scenes, state_rules as SR, notebook_data as N
    cam = dict(yaw0=0.0, yaw_rate=0.09, cam_speed=0.37)
    Pw = np.array([[0.7, 3.1], [-1.2, 4.4]]); v = np.array([0.3, -0.2])
    c7, y7 = scenes.cam_pose(cam, 7.0)
    rot = lambda u, a: np.array([u[0] * math.cos(a) - u[1] * math.sin(a), u[0] * math.sin(a) + u[1] * math.cos(a)])
    for t in (0, 3, 7):
        ct, yt = scenes.cam_pose(cam, float(t))
        assert np.allclose(N.last_to_frame(scenes.to_cam(Pw, c7, y7), t, 0.37, 0.09), scenes.to_cam(Pw, ct, yt))
        assert np.allclose(N.rot_last_to_frame(rot(v, y7), t, 0.09), rot(v, yt))
    pos = [[[0.5 - 0.3 * t, 3.0], [1.0, 4.0 - 0.2 * t]] for t in range(8)]
    vis = [[t < 5, True] for t in range(8)]
    tr = dict(pos=pos, vis=vis, cam_speed=0.3, yaw_rate=0.05)
    P = dict(N.DEFAULT_CA)
    notes, p7, v7 = N.harness_notes(tr, P)
    p7r, v7r, _ = SR.scene_state('ca', P, tr)
    assert np.allclose(p7, p7r) and np.allclose(v7, v7r)
    assert notes[7][0]['seen'] is None and notes[7][0]['mode'] == 'moving'        # hidden ball carried forward
    names = ['red', 'blue']
    back = N.parse_note(N.format_note(7, names, notes[7]), names)
    assert back[0]['seen'] is None and np.allclose(back[0]['est'], notes[7][0]['est'], atol=0.006)
    q = dict(t=9.0, qtype='leftright', options=['left', 'right'])
    r, y = N.forecast(p7, v7, tr, q)
    assert y == SR.answer(p7r, v7r, tr, q)[0] and N.parse_answer(N.forecast_text(names, r, q, y), q['options']) == y


def test_probe_fit_on_synthetic_features():
    """probe_hidden: features carrying the hidden ball's state are decoded; twin-identical features score chance."""
    sys.path.insert(0, str(config.SRC))
    import probe_hidden as PH
    rng = np.random.default_rng(0)
    videos = []
    for p in range(30):
        k = 4
        for tw in (0, 1):
            pos = rng.normal(0, 1, (8, 2, 2)); pos[k, 0] = [0.5, 3.0]          # same last sighting in both twins
            videos.append(dict(pair=p, twin=tw, mode='stop' if tw == 0 else 'cv', exit_slot=0, k_last=k,
                               tracks=dict(pos=pos.tolist(), vis=[[True, True]] * 8)))
    T = PH.targets(videos); n = len(videos)
    M = rng.normal(0, 1, (5, 64))
    good = np.c_[T['hidden_p7'], T['hidden_v'], T['changed']] @ M + 0.05 * rng.normal(0, 1, (n, 64))
    s = PH.score(good, T, videos)
    assert s['changed_pairwise'] > 90 and s['twin_diff_corr'] > 0.9
    blind = np.repeat(rng.normal(0, 1, (n // 2, 64)), 2, 0)                     # twins get identical features
    s = PH.score(blind, T, videos)
    assert s['changed_pairwise'] == 50.0 and s['twin_diff_corr'] == 0.0


def test_beyond3d_adapter():
    """beyond3d_eval: prefix sampling keeps the query frame, letter parsing, both JSONL layouts, macro average."""
    sys.path.insert(0, str(config.SRC))
    import beyond3d_eval as B
    for t, m in ((37, 64), (37, 8), (0, 64), (599, 64)):
        idx = B.frame_indices(t, m)
        assert idx[-1] == int(t) and len(idx) % 2 == 0 and len(idx) <= max(m, 2)
    C, D = ['No', 'Yes'], ['near', 'mid', 'far']
    for text, ch, want in (('A', C, 0), ('B.', C, 1), ('The answer is C', D, 2), ('yes', C, 1), ('far', D, 2), ('', C, -1)):
        assert B.parse_choice(text, ch) == want, text
    rows = [dict(id=str(i), video_id=f'v{i % 4}', qtype=B.TYPES[i % 8], correct=int(B.TYPES[i % 8].endswith('visibility')),
                 pred=0, n_choices=2, n_frames=8) for i in range(80)]
    s = B.summarize(rows)
    assert s['macro_avg'] == 12.5 and s['micro_avg'] == 12.5 and s['parse_rate'] == 100.0   # 1 of 8 types right


def test_beyond3d_loads_flat_and_nested(tmp_path):
    sys.path.insert(0, str(config.SRC))
    import beyond3d_eval as B
    flat = dict(example_id='v1__a__1', trajectory_id='v1__a', video_id='v1', query_time_sec=12, step='1',
                question_type='oos_step1_visibility', question='q', choices=['No', 'Yes'], answer_index=0)
    nested = dict(doc_id='v2__a', video_path='videos/v2.mp4', steps=[dict(step='1', query_time_sec=8.0, question='q',
                  choices=['No', 'Yes'], correct_idx=[1], step_question_class='oos_step1_visibility')])
    (tmp_path / 'q.jsonl').write_text(json.dumps(flat) + '\n' + json.dumps(nested) + '\n')
    qs = B.load_questions(tmp_path / 'q.jsonl')
    assert [(q['video_id'], q['gold'], q['qtype']) for q in qs] == [('v1', 0, 'oos_step1_visibility'), ('v2', 1, 'oos_step1_visibility')]


def test_probe_permutation_null():
    """FoldKernel reproduces a decodable signal; twin-identical features give exactly chance on the pair statistics."""
    sys.path.insert(0, str(config.SRC))
    import probe_hidden as PH
    rng = np.random.default_rng(1)
    videos = []
    for p in range(40):
        for tw in (0, 1):
            pos = rng.normal(0, 1, (8, 2, 2))
            videos.append(dict(pair=p, twin=tw, mode='stop' if tw == 0 else 'cv', exit_slot=0, k_last=4,
                               tracks=dict(pos=pos.tolist(), vis=[[True, True]] * 8)))
    T = PH.targets(videos); tw = PH.twin_index(videos); pairs = np.array([v['pair'] for v in videos])
    good = np.c_[T['changed'] * 2 - 1, T['hidden_p7']] @ rng.normal(0, 1, (3, 32)) + 0.05 * rng.normal(0, 1, (80, 32))
    pw, corr = PH.pair_stats(PH.FoldKernel(good, pairs), T['changed'], T['hidden_p7'], tw)
    assert pw > 90 and corr > 0.9
    blind = np.repeat(rng.normal(0, 1, (40, 32)), 2, 0)
    assert PH.pair_stats(PH.FoldKernel(blind, pairs), T['changed'], T['hidden_p7'], tw) == (50.0, 0.0)


def test_mix_direct_examples():
    """mix_direct adds no-notes examples (8 frames + plain question -> the teacher's option) to the trace arms."""
    sys.path.insert(0, str(config.SRC))
    import notebook_data as N
    pos = [[[0.5 - 0.3 * t, 3.0], [1.0, 4.0 - 0.2 * t]] for t in range(8)]
    tr = dict(pos=pos, vis=[[t < 5, True] for t in range(8)], cam_speed=0.3, yaw_rate=0.05)
    qs = [dict(t=9.0, qtype='leftright', options=['left', 'right'], label=0, differs=True, question='Q1?'),
          dict(t=9.0, qtype='leftright', options=['left', 'right'], label=1, differs=True, question='Q2?')]
    meta = dict(tracks=tr, names=['red', 'blue'], questions=qs)
    for arm, n_trace in (('trace_all', 2), ('notebook', 10)):
        base = N.video_examples(meta, dict(N.DEFAULT_CA), arm, np.random.default_rng(0))
        mixed = N.video_examples(meta, dict(N.DEFAULT_CA), arm, np.random.default_rng(0), mix_direct=1.0)
        assert len(base) == n_trace and len(mixed) == n_trace + 2
        d = mixed[-2:]
        assert all(e['frames'] == list(range(8)) and e['prompt'] in ('Q1?', 'Q2?') and e['target'] in ('left', 'right') for e in d)
