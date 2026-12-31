# ReBot Lego annotation under annotation_rubric.md (2026-12-30): agent brief

One agent labels ONE window: a stretch of one teleoperated episode (ReBot arm, `top` camera + `wrist` camera, 30 fps).
The user reviews the labels on rendered clips afterwards, so be exact about frame boundaries and say when unsure.

Run every command from the workspace root (`/home/user/Documents/Research/RL/LeRobot`). Sources are read-only; the
only final file you write is `<work>/<window>/labels.json`.

## Read first

Read `lerobot/src/lerobot/annotation/rubrics/annotation_rubric.md` in full. Do **not** label `speed`, `motion`, or `tip`
targets, and do **not** shift frame indices by the 1 s look-ahead (`window_assemble` computes all of those later).

### Key 2026-12-30 Lego rules (read carefully!)

1. **Robot / `wrist`-camera perspective everywhere (`left / right`, `up / down`, `above / below`):**
   - Never use compass words (`north`, `south`, `east`, `west`).
   - Never write `oriented north-south` or `with narrow grip` (all bricks are `2 × n`, oriented vertically in `wrist`,
     and gripped narrow). Never use `flush` or `stacked`.
   - Remember: `top` faces the robot from across the table, so `top` is rotated $180^\circ$ relative to `wrist` (`left`
     in `wrist` = right side of `top`; `up` / top edge of board in `wrist` = bottom edge of board in `top`). Always read
     `left / right` and `up / down` in the **`wrist` camera perspective**!

2. **5 causal subtask classes (`place` merges `move` + `release`):**
   - **`pick`:** previous segment end $\to$ **`hold_settled`** (jaws finish clamping onto the brick and torque/angle
     settle, or reopen frame on a failed pick).
   - **`place`:** `hold_settled` $\to$ **fingers clear after opening** (~0.5–1 s after `grip_command` starts opening, or
     when post-release `adjust` / `push in` starts). Includes carry, held stud alignment, and release.
   - **`adjust` *(post-release only)*:** lateral / side-face / open-jaw squaring of an **already-released** brick.
   - **`push in`:** closed-jaw vertical downward pressing on top of the brick (`push in <color WxL>`).
   - **`return home`:** arm parks at the end of the episode (`return home`).
   - *(Optional `reposition` only if nudging/flipping a loose brick on the table without carrying it.)*

3. **6 board markers & `2 × n` top-left stud indicator (`★`) in `wrist` view:**
   - Top row (`r=0`): `orange` (`c=0..1`), `black` (`c=7..8`), `white` (`c=14..15`).
   - Bottom row (`r=7`): `yellow` (`c=0..1`), `tan` (`c=7..8`), `brown` (`c=14..15`).
   - `★` = **top-left stud** (top 2-stud bar `[ ★  * ]`) of the `2 × n` brick:
     - `Y down` = row of `[ ★  * ]` (`1 down` = touches top marker bar; `2 down` = 1 green row gap below top bar, etc.).
     - `X left / right` = horizontal shift of `[ ★  * ]` from the closest marker's 2-stud bar (`0` = aligned 2-for-2,
       omit `left/right`; `1` = half-overlapping / tucked in corner notch; `2` = touching marker's side with 0 empty
       green cols; `3` = 1 empty green col gap):

   ```text
         <-- ORANGE --> | <---------- BLACK ----------> | <-- WHITE -->
   col:   0   1   2   3 |  4   5   6   7   8   9  10 | 11  12  13  14 | 15
   r=0 [  O   O  2R  3R | 3L  2L  1L   K   K  2R  3R | 3L  2L  1L   W |  W ]  0 down
   r=1 [  O  1R  2R  3R | 3L  2L  1L   0  1R  2R  3R | 3L  2L  1L  -- |  W ]  1 down
   r=2 [  0  1R  2R  3R | 3L  2L  1L   0  1R  2R  3R | 3L  2L  1L   0 | -- ]  2 down
   r=3 [  0  1R  2R  3R | 3L  2L  1L   0  1R  2R  3R | 3L  2L  1L   0 | -- ]  3 down
   r=4 [  0  1R  2R  3R | 3L  2L  1L   0  1R  2R  3R | 3L  2L  1L   0 | -- ]  4 down
   r=5 [  0  1R  2R  3R | 3L  2L  1L   0  1R  2R  3R | 3L  2L  1L   0 | -- ]  5 down
   r=6 [  Y  1R  2R  3R | 3L  2L  1L   0  1R  2R  3R | 3L  2L  1L  -- |  B ]  6 down
   r=7 [  Y   Y  --  -- | --  --  --   T   T  --  -- | --  --  --   B |  B ]
   ```

   - **Examples:**
     - `pick brown 2x4 by the orange marker` / `pick left white 2x6 by the yellow marker`
     - `place brown 2x4 1 down and 1 right from the orange marker`
     - `place white 2x6 1 down and 1 left from the black marker`
     - `place white 2x6 1 down from the black marker` *(when `X = 0`)*
     - Stacking 1-to-1: `place green 2x4 on left brown 2x4`
     - Partial stack (`2x2` on `2x4`/`2x6`, counting `0, 1, 2... down` from support brick's top end):
       `place brown 2x2 2 down on right brown 2x4`

4. **Visibility-first rule (markers are a preference, NOT a rigid rule!):**
   - Prefer top markers (`orange`, `black`, `white`) since the jaws enter from the bottom.
   - **Never name an occluded or off-screen marker!** If tall bricks, jaws, or camera framing hide a marker so the model
     cannot see it:
     - Reference a visible piece on the board (`place brown 2x4 2 right of white 2x6`, `place brown 2x2 below brown 2x4`,
       `pick grey 2x4 left of white 2x6`), **or**
     - Use simple robot-perspective sides (`pick grey 2x4 on the left`, `pick tan 2x4 on the right`,
       `pick white 2x2 above the board`, `pick brown 2x4 below the board`).
   - On `outcome == "mistake"`, label the **intended** target + `mistake`, never the accidental bounce/overhang spot.

5. **3-way Quality (`"high" | "neutral" | "bad"`) on every segment:**
   - `"high"`: crisp, decisive, centered in `wrist`, first close holds (`pick`), clean alignment/release (`place`),
     deliberate clean squaring/seating (`adjust`, `push in`).
   - `"neutral"`: normal functional teleop with minor hesitation, slight re-aiming, or routine multi-tap seating.
   - `"bad"`: clumsy/fumbling/searching/aborted descents/empty half-closes/crooked releases/pressing empty board, **or**
     any segment touched by a `mistake`.

## Your material: `<work>/<window>/`

| file | what |
|---|---|
| `window.json` | `root`, `episode`, `start`, `end` (exclusive), `episode_frames`, `holds` `[start, end)`, `pushes` `[start, end)` |
| `sheet_*.jpg` | every 10th frame, `top` over `wrist`, frame index and gripper angle burned in |
| `events/event_*.jpg` | full-res `640x480` `(top | wrist)` snapshots at hold start/release and push midpoints — check `wrist` (right panel) for exact marker visibility & stud offsets! |
| `signals_*.png` / `signals.csv` | gripper angle/command, torque, fingertip speed, wobble, lag, tip height |

For exact boundaries, mistakes, and close-up stud checks, render denser sheets inside your window folder:

```bash
uv run python -m lerobot.annotation.rebot.sheets <root> <work>/<window>/fine <episode> --start <f> --end <f> --step 3 --tag fine
```

Optional fingertip path diagnostics on `<work>/<window>/segments.json` (`{"segments": [{"start", "end", "subtask"}]}`):

```bash
uv run python -m lerobot.annotation.rebot.tip_motion <root> <episode> --segments <work>/<window>/segments.json
```

## Output: `<work>/<window>/labels.json`

```json
{
 "window": "<name>",
 "episode": 0,
 "segments": [
  {
   "start": 0,
   "end": 180,
   "class": "pick | place | adjust | push in | reposition | return home",
   "subtask": "pick brown 2x4 by the orange marker",
   "quality": "high | neutral | bad",
   "checks": {"centred_in_wrist_view": "mostly | partly | no", "decisive": "yes | no", "first_close_held": "yes | no | n/a"},
   "evidence": "one sentence citing frames for why quality is high / neutral / bad",
   "note": "anything unsure, or empty"
  }
 ],
 "mistakes": [
  {"start": 0, "event_frame": 0, "type": "failed_close | ejected | slip | drop | knock | other", "note": "what happened and the visible result"}
 ],
 "sub_episodes": [
  {"start": 0, "end": 520, "piece": "brown 2x4", "target_coords": "1 down and 1 right from the orange marker", "outcome": "success | mistake", "note": "seated cleanly"}
 ],
 "objects": "any new piece/landmark phrasing used, or empty",
 "rubric_problems": "any case that did not fit the rubric cleanly, or empty"
}
```

Validate your `labels.json` and fix every reported issue before replying:

```bash
uv run python -m lerobot.annotation.rebot.validate_window_labels <work>/<window>
```
