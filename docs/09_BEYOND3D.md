# 9. BEYOND3D: does the problem show up on real video?

*Added 2026-11-22. Adapter written and checked on CPU; not yet run on a GPU or on the real data.*

## What BEYOND3D is, and what it can test here

[BEYOND3D](https://arxiv.org/abs/2609.34630) (Ma et al., 2026) asks about kitchen objects that have left the view of a head-mounted camera. It uses 9,000 multiple-choice questions on about 148 real HD-EPIC cooking videos, with 8 question types:

| Type | Example | Choices |
|---|---|---|
| visible | Is the previously moved fork visible now? | yes / no |
| last_visible | When was it last visible? | 5 times |
| last_placed | When was it last put down? | 5 times |
| fixture | Which fixture is closest to its last known position? | 5 |
| obj_cam_dir / obj_cam_dist | Where is it relative to you, and how far? | 4 / 3 |
| obj_obj_dir / obj_obj_dist | Where is it relative to a reference object marked in red? | 3 / 3 |

Their best model reaches 42.2% (macro average). The same model gets 35.2% with the last frame only and 31.7% with no video; random guessing is 29.7%. **Qwen2.5-VL 3B and 7B are not in the paper**, so these runs add new data points.

**Important difference from our twin task.** In BEYOND3D, an object is **still** while it is out of view. It leaves the view because the wearer moves. So this tests:
- whether the model keeps track of a still object as the camera moves (anchoring under camera motion; part of hypothesis 1);
- recalling *when* an object was last seen (the paper's biggest failure, and exactly what a notebook records).

It does **not** test carrying an object's *own* motion forward (stop / turn / moved), which only the synthetic twins test.

## What the adapter does

[src/beyond3d_eval.py](../src/beyond3d_eval.py) follows the official harness ([Beyond3D-bench/vlm-evaluation](https://github.com/Beyond3D-bench/vlm-evaluation), `lmms_eval/tasks/oos_videoqa`):
- every question is asked on its own;
- it uses their system prompt and the format "Question / Options A. B. … / output only its letter";
- decoding is greedy with 4 new tokens, and letters are parsed the same way (unparsed counts as wrong);
- it reports accuracy per type and the macro average over the 8 types (their headline number), with a 95% range from resampling videos.

Three conditions, as in the paper:
- `video`: frames from the start of the video up to the question's time;
- `last_frame`: only the frame at the question's time;
- `text_only`: no video.

**`video` vs `last_frame` is the anchoring test.** A model that gains nothing from the earlier frames is answering from the present frame only.

**One deliberate difference: a frame cap.** The official harness feeds every 1 fps frame up to the question's time, which can be hundreds. Qwen2.5-VL can't take that many, so the adapter keeps at most `--max_frames` (default 64), spaced evenly and always ending at the question's frame. The frame count is saved with every result. Report this difference.

**Object–object questions need a red marker** on the reference object. The official harness draws it from a pixel-position field. If your JSONL doesn't have that field, those questions are flagged (`marker_missing`), and the summary also gives the macro average without them.

## Getting the data (once, on a machine with about 120 GiB of disk)

On Linux with an NVIDIA GPU or a cluster node, following the benchmark's README:

```bash
git clone https://github.com/Beyond3D-bench/vlm-evaluation.git && cd vlm-evaluation
```

```bash
export OOS_STORAGE_ROOT=/absolute/path/to/storage
```

Next, download the "HD-EPIC intermediate data" from the link in their README into `$OOS_STORAGE_ROOT/data/HD-EPIC/Intermediate_data/`. Check HD-EPIC's access terms first. Then:

```bash
bash setup.sh --data-only
```

That gives `$OOS_STORAGE_ROOT/data/BEYOND3D/videos/<video_id>.mp4` (1 fps, 448 px, timestamps and fisheye mask added) and `vqa_baseline.jsonl`. The processed clips are small. Copy only the subset you evaluate, plus the JSONL, to wherever the GPU runs (for Colab: `MyDrive/spatial_llm/beyond3d/`).

Licences: the BEYOND3D questions are CC BY-NC 4.0 (non-commercial; fine for coursework), and the HD-EPIC videos carry their own terms.

## Running

With `SPATIAL_LLM_WORK=<workspace> PYTHONPATH=src`:

```bash
python src/beyond3d_eval.py list-videos --jsonl vqa_baseline.jsonl --n_videos 30
```

```bash
python src/beyond3d_eval.py run --model 3b --condition video --jsonl vqa_baseline.jsonl --video_dir videos --n_videos 30 --limit 20 --tag smoke
```

```bash
python src/beyond3d_eval.py run --model 3b --condition video --jsonl vqa_baseline.jsonl --video_dir videos --n_videos 30
```

```bash
python src/beyond3d_eval.py table
```

Repeat the full run with `--condition last_frame` and `--condition text_only`, then all three with `--model 7b`.

- `--n_videos 30` is a fixed, reproducible subset (seed 0) of about 1,800 questions. Use `--n_videos 0` for all videos.
- Runs resume where they stopped. Results are in `workspace/beyond3d_runs/<model>_<condition>/`.
- On a T4, use `--max_frames 32` for the 3B. Use an L4 or A100 for the 7B.

The Colab notebook ([notebooks/07_colab_progress_check.ipynb](../notebooks/07_colab_progress_check.ipynb), section E) runs all of this from Drive.

## Reading the result

| Result | Reading |
|---|---|
| video ≈ last_frame | The model answers from the present frame: anchoring on real video too |
| video > last_frame, mostly on last_visible / last_placed | It uses history for *when*, which a notebook could make reliable |
| obj_cam_dir / obj_cam_dist near chance in every condition | It can't place an unseen object relative to itself after moving: the egomotion half of hypothesis 1 |
| 7B ≫ 3B | Scale helps; compare with the twin-test scale check |

## Not done yet (next steps)

- **A notebook on real data:** a text record built from HD-EPIC's annotations (the object's 3D position at its last placement, plus camera poses) for the model to read. Because it comes from exact annotations, it would be a ceiling, like the exact-positions row on the synthetic twins. BEYOND3D's files don't contain these positions, so they have to come from HD-EPIC.
- **The `temporal_cues` variant** (`vqa_temporal_cues.jsonl`) runs with the same script via `--jsonl`. What it changes isn't documented in what was read.
