# ReBot Lego annotation under annotation_rubric.md (2026-12-30): agent brief

One agent labels ONE window: a stretch of one teleoperated episode (ReBot arm, `top` camera + `wrist` camera, 30 fps).
The user reviews the labels on rendered 2x clips afterwards, so inspect dense frames carefully and make zero careless
mistakes.

Run every command from the workspace root (`/home/user/Documents/Research/RL/LeRobot`) using
`PYTHONPATH=lerobot/src ./.venv/bin/python ...`. Sources are read-only; the only final file you write is
`<work>/<window>/labels.json`.

## Read first

Read `lerobot/src/lerobot/annotation/rubrics/annotation_rubric.md` in full. Do **not** label `speed`, `motion`, or `tip`
targets, and do **not** shift frame indices by the 1 s look-ahead (`window_assemble` computes all of those later).

### Critical 2026-12-30 rules & anti-mistake checklist

1. **DO NOT CONFUSE `ORANGE` vs `YELLOW` (or `WHITE` vs `BROWN`) BETWEEN `TOP` AND `WRIST`!**
   - The `top` camera faces the robot from across the table, so **`top` is rotated $180^\circ$ relative to `wrist`**:
   ```text
     WRIST VIEW (robot perspective — ALWAYS CHECK THIS FOR MARKER COLOR!):
       top-left:    ORANGE (bright orange)   top-middle:    BLACK    top-right:    WHITE
       bottom-left: YELLOW (pale yellow)     bottom-middle: TAN      bottom-right: BROWN

     TOP VIEW (rotated 180° — upside-down relative to wrist!):
       top-left:    BROWN                    top-middle:    TAN      top-right:    YELLOW
       bottom-left: WHITE                    bottom-middle: BLACK    bottom-right: ORANGE
   ```
   - Before naming a marker on `pick` (e.g. `by the orange marker` vs `by the yellow marker`), **look at the `wrist`
     frames during approach/grasp/lift** where the nearest board corner enters `wrist` and verify its actual pixel color
     (bright orange vs pale yellow; white vs brown) AND check which marker the piece is genuinely closest to!
   - Never use compass words (`north`, `south`, `east`, `west`), never write `oriented north-south` or
     `with narrow grip`, and never use `flush` or `stacked`.

2. **6 causal subtask classes (`pick`, `place`, `adjust`, `push in`, `push off`, `return home`, + optional `reposition`):**
   - **`pick`:** previous segment end $\to$ **`hold_settled`** (jaws finish clamping and torque/angle settle; or reopen
     frame on a failed pick).
   - **`place` *(merged `move` + `release`)*:** `hold_settled` $\to$ **fingers clear after opening** (~0.5–1 s after
     `grip_command` begins opening, or start of post-release `adjust` / `push in`).
   - **`adjust` *(post-release only)*:** lateral / side-face / open-jaw squaring of an **already-released** brick.
   - **`push in`:** vertical closed-jaw downward pressing **on top of a placed brick** to seat it onto studs
     (`push in <color WxL>`).
   - **`push off`:** deliberate horizontal sweeping/pushing with the jaws to clear a fallen, jammed, or upside-down
     piece **off the green board** onto the table (`push <color WxL> off the green board`).
     - *Important:* Do **not** call an intentional board-clearing sweep `push in` and do **not** attach a `knock`
       mistake to `push off`! The mistake belongs on the earlier segment where the brick was grasped upside-down,
       tipped, or knocked out of place.
   - **`return home`:** arm lifts and parks at the end of the episode (`return home`).

3. **Unambiguous `place` / `adjust` targets:**
   - **Bare green board — `2 × n` top-left stud indicator (`★`) in `wrist` view:**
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
     - E.g. `place brown 2x4 1 down and 1 right from the orange marker`,
       `place white 2x6 1 down and 1 left from the black marker`,
       `place white 2x6 1 down from the black marker` (when `X = 0`).
   - **Stacking on an existing brick — NEVER leave position ambiguous!**
     - If two bricks of the same `<color WxL>` are on the board (e.g. two `brown 2x4`s), **always** specify `left` or
       `right` (`left brown 2x4` vs `right brown 2x4`).
     - **Same size (`2x4` on `2x4`, `2x2` on `2x2`, `2x6` on `2x6`):** `place green 2x4 on left brown 2x4`.
     - **Smaller piece on a longer piece (`2x2` on `2x4` or `2x6`; `2x4` on `2x6`) — NEVER write bare `on <support>`!**
       Always specify where along `<support>`:
       - On a `2x4` (3 options for a `2x2`) or `2x4` on `2x6` (3 options):
         - `on the top of [left|right ]<support>` (`0 down`)
         - `in the middle of [left|right ]<support>` (`1 down`)
         - `on the bottom of [left|right ]<support>` (`2 down`)
       - For a `2x2` on a `2x6` (5 options, `0..4 down`):
         - `on the top of <2x6>` (`0`), `at 1 down on <2x6>`, `in the middle of <2x6>` (`2`), `at 3 down on <2x6>`,
           `on the bottom of <2x6>` (`4`).

4. **Visibility-first rule (markers are a preference, NOT a rigid rule!):**
   - **Never name an occluded or off-screen marker.** If tall brick stacks, the gripper, or tight framing hide a marker
     so the model cannot see it, fall back to a visible piece on the board (`place brown 2x4 2 right of white 2x6`,
     `pick grey 2x4 left of white 2x6`) or simple robot-perspective sides (`pick grey 2x4 on the left`,
     `pick tan 2x4 on the right`, `above the board`, `below the board`).
   - On `outcome == "mistake"`, label the **intended** target + `mistake`, never an accidental overhang/bounce spot.

5. **3-way Quality (`"high" | "neutral" | "bad"`) — check `tip_motion` pauses before calling `"high"`!**
   - Run `tip_motion` on your `segments.json`! A `pick` or `place` with a long pause (`pause_s >= 1.0 s`) or re-aiming
     back-off is `"neutral"` (or `"bad"` if fumbling/empty half-close), **not** `"high"`.
   - `"high"`: decisive, centered in `wrist`, smooth commitment, first close holds (`pick`), clean alignment/release
     (`place`), clean purposeful squaring/seating (`adjust`, `push in`).
   - `"neutral"`: functional working teleop with minor pause/hesitation, slight re-aim, or routine multi-tap seating.
   - `"bad"`: clumsy/fumbling/searching/empty half-close/grasping a brick upside-down/crooked release/pressing empty
     board, **or** any segment overlapped by a `mistake`.

## Mandatory inspection workflow on `<work>/<window>/`

1. Read `window.json`, all `signals_*.png`, ALL `sheet_*.jpg`, and ALL `events/event_*.jpg`.
2. Render dense `--step 3` sheets around **every** pick, release, adjustment, push, and suspected mistake so you see the
   exact `wrist` marker color, brick orientation (studs up vs hollow tubes up!), and stud position:
   ```bash
   uv run python -m lerobot.annotation.rebot.sheets <root> <work>/<window>/fine <episode> --start <f> --end <f> --step 3 --tag fine
   ```
3. Run `tip_motion` on `<work>/<window>/segments.json` (`{"segments": [{"start", "end", "subtask"}]}`) to check pauses,
   directness, and back-offs before finalizing `quality`:
   ```bash
   uv run python -m lerobot.annotation.rebot.tip_motion <root> <episode> --segments <work>/<window>/segments.json
   ```
4. Write `<work>/<window>/labels.json` and run the validator until it prints `OK <window>`:
   ```bash
   uv run python -m lerobot.annotation.rebot.validate_window_labels <work>/<window>
   ```
