# Trajectory visualization

Offline tools that turn collected CoDL episodes into annotated videos and a
static showcase page. They only read finished artifacts. They never import
`uni_robot_agent` or connect to an environment.

| Script | Purpose |
|---|---|
| `extract_direct_timeline.py` | Convert a Direct-agent run directory into `<stem>.timeline.json` (`mode: "direct"`) |
| `render_annotated_video.py` | Render a 1600×900 H.264 MP4 with the cameras on the left and the synchronized script, or the model's reasoning, on the right |
| `build_showcase_page.py` | Build `index.html` + `manifest.json` + `media/` with a filterable gallery and a player synchronized to the timeline |

Requirements: Python ≥ 3.11 with `numpy`, `h5py` and `Pillow`, plus ffmpeg.
ffmpeg is found through `CODL_FFMPEG`, then `imageio-ffmpeg`
(`pip install imageio-ffmpeg`), then `ffmpeg` on `PATH`. The page needs no
network access or CDN.

## Inputs per episode

```
<stem>.hdf5            cross_eef_sim/trajectory/v1 (traj_0/actions, success, obs/..., privileged_info/...)
<stem>.metadata.json   env_info.env_id, episodes[0].reset_kwargs.seed, elapsed_steps, success, source_type
<stem>.timeline.json   codl/timeline/v1 (mode, task, seed, control_freq, script_source, events[...])
replay_verify_report.json   optional; any *replay_verify*.json under --data-dir
```

Timeline events cover `[step_start, step_end)` in HDF5 step indices. The
renderer and the page sort events stably by `step_start` and clamp them to
`[0, total_steps]`, so an event index means the same event in both places.

Optional event keys used for display: `feedback` (`pose_reached`,
`stop_reason`, `executed_native_steps`, `native_steps`, `error`, …), `turn`,
`call_success`, `call_index`. Privileged timelines may set `line_no` (1-based
into `script_source`). If it is missing, the line is found by matching `code`.

## 1. Direct runs: extract the timeline

```bash
python scripts/visualization/extract_direct_timeline.py \
    --run-dir runs/<session> --hdf5 data/LiftTray_direct_seed3.hdf5
# -> data/LiftTray_direct_seed3.timeline.json
```

The extractor reads `trajectory.jsonl`, the event stream written by
`EventJsonlSubscriber`, and `result.json`:

- **Reasoning**: `ReasoningSummary` and `AssistantText` records, plus
  `AgentActivity` records with text. These are attached to the next tool call
  in the same turn. Text left after the last call becomes a final
  `agent_thought` event.
- **Tool calls**: these come from `ToolCallBatch`, `ToolCall`,
  `ToolExecution` and `AgentActivity` tool records, plus `ToolResult`
  receipts. Records are merged when they share a `call_id`, `execution_id` or
  `transport_call_id`. When a background call has both an acknowledgement and
  a receipt, the receipt that carries step evidence is kept.
- **Step ranges**: `end = state.native_steps` and
  `start = end - feedback.executed_native_steps`. A call that consumed no steps,
  such as `capture_scene` or a rejected motion, becomes a zero-length event at
  the current step.
- **Missing data**: if the receipts exceed the HDF5 length, the ranges are
  scaled down to fit. If no receipt reports steps, calls are spread by
  wall-clock time, or evenly when timestamps are also missing.
  `source.step_source` in the output records which method was used.
- **Reasoning fallback**: if the event stream has no reasoning at all, the
  extractor reads `exchange_NNNN/response*.body.gz` provider traces
  (Responses, Chat Completions or Messages payloads) and matches the text to
  calls by provider `call_id`.

Options: `--total-steps`, `--control-freq`, `--task`, `--seed`, `--model-label`,
`--metadata` and `--output`.

## 2. Render annotated videos

```bash
python scripts/visualization/render_annotated_video.py \
    --hdf5 data/CanSortDual_privileged_seed0.hdf5 \
    --output data/CanSortDual_privileged_seed0.mp4 \
    --preview-frame data/CanSortDual_privileged_seed0.preview.png
```

| Option | Default | Meaning |
|---|---|---|
| `--timeline`, `--metadata` | sibling files | Override auto-discovered inputs |
| `--fps` | 20 | Output frame rate |
| `--speed` | 1.0 | Playback speed relative to `control_freq` |
| `--max-frames` | all | Truncate for quick checks |
| `--preview-frame PATH` | – | Also save a mid-episode PNG |
| `--preview-only` | off | Write only the PNG (no ffmpeg needed) |
| `--think-hold S` | 1.2 direct / 0 privileged | Freeze on each new model thought; zero-length calls hold 0.6·S |
| `--hold-end S` | 1.5 | Hold the final frame with the outcome banner |
| `--model-label` | `GPT-6.2 Astra` | Direct-mode label in the header and reasoning panel |
| `--crf`, `--preset` | 18, medium | x264 quality |
| `--self-test DIR` | – | Generate privileged and direct fixtures and render both |

Layout (1600×900, dark theme):

- **Header**: task, native env, a mode pill (`DIRECT · <model>` in cyan or
  `PRIVILEGED PLANNER` in emerald), the seed, `STEP n / T` with sim time, and
  a `RUNNING` / `SUCCESS` / `NOT SOLVED` badge. The `SUCCESS` badge appears
  when `success[t]` first becomes true.
- **Left**: the base camera, both wrist cameras, gripper gauges (from action
  columns 7 and 15), a joint-speed sparkline (from `qvel`), and a progress bar
  colored by stage with a marker at the step where success begins.
- **Right, privileged**: the active stage card with live readouts (event
  `telemetry`, object z, `privileged_info/extras`), an 18-line code view of
  `script_source` that scrolls smoothly and highlights the executing line, and
  the stage history.
- **Right, direct**: a turn card, the model reasoning (typed out during the
  think hold and scrolled to the latest line), the tool call with its
  arguments, `EXECUTING` progress or feedback badges, and the last four calls.

Each MP4 is written next to a `<output>.render.json` sidecar. Its `segments`
are `[t0_s, t1_s, step_start, step_end_exclusive, event]` entries that map
video time to episode steps:

- In a play segment, `event` is `-1`.
- In a think hold, `event` is the index of the event being shown.
- In the final hold, `event` is `-2`.

The page uses these segments to stay synchronized even when holds are
inserted.

Fonts are found automatically: Helvetica Neue/Helvetica/DejaVu/Liberation for
text, Menlo/SF Mono/DejaVu Sans Mono for code, and PingFang/Noto CJK for
Chinese text. To override them, set `CODL_FONT_SANS`, `CODL_FONT_BOLD`,
`CODL_FONT_MONO`, `CODL_FONT_MONO_BOLD` or `CODL_FONT_CJK` to a font file
path.

## 3. Build the showcase page

```bash
python scripts/visualization/build_showcase_page.py \
    --data-dir data/ --output-dir showcase/ --render-missing
python3 -m http.server -d showcase 8000   # or open showcase/index.html directly
```

- `--media copy` (default) copies the MP4s, posters and thumbnails into
  `showcase/media/`. `link` writes relative paths instead, and `symlink`
  creates symlinks.
- `--render-missing` calls the renderer for any episode that has no
  `<stem>.mp4`. Use `--fps` and `--speed` to control those renders.
- `--verify-report PATH` adds verification reports in addition to the
  `*replay_verify*.json` files found under `--data-dir`. Accepted shapes:
  - a list of entries;
  - `{episodes|results|files: [...]}`;
  - `{<file>: {...}}`.

  Each entry is matched by an `hdf5`, `file`, `path` or `stem` key. The
  outcome is read from `verified`, `passed`, `ok` or `status`. The error is
  the largest value of any `*qpos*err*` key.

The page has:

- An overview with metrics (episodes, replay-verified %, task coverage,
  success, simulated steps) and summary cards for the Direct and Privileged
  modes.
- A clickable 4-task × 2-mode coverage matrix.
- Filters by task, mode, seed and success, and a thumbnail gallery.
- A player with 0.5×/1×/1.5×/2× speeds, frame and event stepping,
  side-by-side comparison with another episode of the same task (the other
  mode first), and a stage bar you can click to seek.
- Synchronized panels: the script with its current line highlighted, or the
  reasoning and tool call. An event list highlights while the video plays,
  and clicking an event seeks to it.
- HDF5 metadata: camera shapes, actions, objects, file size and replay error.

Keyboard: Space plays and pauses, ←/→ step one frame, Shift+←/→ jump to the
previous or next event, and Esc closes the player. `#ep=<id>` links directly
to an episode.

## Self-test

```bash
PY=/path/to/python-with-h5py-pillow
$PY scripts/visualization/render_annotated_video.py --self-test /tmp/codl_showcase_selftest
$PY scripts/visualization/build_showcase_page.py \
    --data-dir /tmp/codl_showcase_selftest --output-dir /tmp/codl_showcase_selftest/showcase
```

The self-test writes two synthetic episodes:

- `CanSortDual_privileged_seed0` uses a scripted `gen_can_sort.py` source.
- `LiftTray_direct_seed3` uses a fake run directory with `trajectory.jsonl`
  and `result.json`. That directory goes through `extract_direct_timeline.py`
  first, so the extractor is exercised end to end.

It also writes a `replay_verify_report.json`, renders both MP4s with preview
PNGs, and checks the MP4 container header and the sidecars. The fixtures
contain drawn placeholder scenes, not simulator output.
