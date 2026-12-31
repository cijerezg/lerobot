# Annotation rubric (2026-12-30)

> **Status:** in force since 2026-12-30 for every new ReBot pass, starting with
> `outputs/data/rebot_teleop_2026-12-30-lego6-cut-v1`.
> Supersedes the 2026-11-26 / 2026-12-27 compass-coordinate Lego rules, binary `high`-only quality, and
> `slow / normal / fast` speed names. Roots annotated earlier keep their existing parquets (which the loader maps
> cleanly into the 3-way quality and speed levels).

## 1. What is labelled

| channel | per | values | source |
|---|---|---|---|
| subtask | segment | section 2 (`pick`, `place`, `adjust`, `push in`, `push off`, `reposition`, `return home`) | gripper signal proposes boundaries, frames decide |
| quality | segment | `high` / `neutral` / `bad` | frames decide, tip path as support + mistake override (section 5) |
| speed | segment | `low` / `neutral` / `fast` | computed from active fingertip FK speed (section 3) |
| motion | frame | `forward`/`backward`, `left`/`right`, `up`/`down` (`neutral`) | computed from FK (section 3.1) |
| mistake | span | type (section 4) | frames + signals |
| tip target | frame | offset to the next gripper event | computed (section 6) |
| sub-episode (Lego) | unit | `piece`, `target_coords`, `success` / `mistake` | frames + mistakes (section 2.1) |

## 2. Subtask

The text names the object and, for `pick` / `place` / `adjust`, where it is picked from or placed. Short plain English
from the **robot / wrist-camera perspective** (`left`, `right`, `up`, `down`, `above`, `below`), using the same words for
the same things in every episode.

| class | text | from | to |
|---|---|---|---|
| `pick` | `pick <object> <where>` | end of previous segment | `hold_settled` (jaws finish clamping and torque/angle settle; or reopen frame on a failed pick) |
| `place` | `place <object> <target>` | `hold_settled` | fingers clear after opening (~0.5–1 s after `open_onset`, or start of post-release `adjust` / `push in`) |
| `adjust` | `adjust <object> <target>` | post-release lateral/open-jaw squaring starts | alignment ends (arm lifts away or switches to `push in`) |
| `push in` | `push in <object>` | gripper closes to press down vertically on top of the placed object | arm lifts away after the last downward press |
| `push off` | `push <object> off the green board` | jaws move horizontally behind/against an unwanted, jammed, or upside-down piece on the board to sweep it off | piece clears the board and arm lifts away |
| `reposition` | `reposition <object> <where>` | fingers touch the loose object on the table | fingers leave it |
| `return home` | `return home` | end of the last step | arm rests at home |

- **`place` merges `move` + `release`:** carries the gripped piece from `hold_settled`, through any pre-release stud
  fitting while held, through `open_onset` until the fingers clear (or post-release `adjust` / `push in` begins).
- **`adjust` is post-release only:** lateral / side-face nudging or open-jaw straddling to square an **already-released**
  brick on the board. Pre-release held alignment stays inside `place`.
- **`push in` vs `push off`:** `push in <piece>` is strictly top-down vertical pressing to seat a brick onto studs.
  When the operator intentionally sweeps or pushes a fallen, jammed, or upside-down brick horizontally off the board to
  clear it, label `push <piece> off the green board` (class `"push off"`). Because clearing the bad piece is deliberate,
  `push off` itself does **not** carry a `knock` mistake (the mistake belongs on the earlier segment where the brick was
  picked/placed upside-down, tipped, or dropped).
- **Failed pick** (nothing held after closing): stays `pick <object> ...`, carries a `mistake` (`failed_close` or
  `ejected`), and ends at the frame the fingers reopen (a retry $< 1\text{ s}$ after a failed close can be merged or
  started immediately as the next `pick`).
- Segments tile the episode with no gap or overlap. The episode-level `task` string stays `"build on the green board"`
  (or `"tidy up the table"` on non-Lego scenes).

### 2.1 Lego board assembly (`build on the green board`, 2026-12-30 — Robot-Perspective Marker Enumeration)

All directions are from the **robot / wrist-camera perspective**:
- `left` / `right` = left / right in the `wrist` view (robot $+Y$ / $-Y$; note the `top` camera faces the robot from
  across the table, so `top` is rotated $180^\circ$ relative to `wrist`).
- `up` / `down` on the board = away from the robot (toward the top edge of the `wrist` view) / toward the robot (toward
  the bottom edge of the `wrist` view); off the board we also use `above` / `below`.
- Never use compass words (`north`, `south`, `east`, `west`), never add `oriented north-south` (all pieces are oriented
  vertically in `wrist`), never add `with narrow grip` (all grips are narrow), and never use `flush` or `stacked`.

#### The 6 permanent markers on the `8 × 16` green board (`wrist` vs `top` $180^\circ$ flip!)

> **CRITICAL — DO NOT CONFUSE `ORANGE` AND `YELLOW` (OR `WHITE` AND `BROWN`) FROM THE `TOP` CAMERA!**
> The `top` camera faces the robot from across the table, so **`top` is rotated $180^\circ$ relative to `wrist`**.
> Always verify the **actual pixel color of the marker in the `wrist` view** when naming a marker:

```text
  WRIST VIEW (robot perspective — SOURCE OF TRUTH):
    top-left:    ORANGE (bright orange)   top-middle:    BLACK    top-right:    WHITE
    bottom-left: YELLOW (pale yellow)     bottom-middle: TAN      bottom-right: BROWN

  TOP VIEW (rotated 180° — upside-down relative to wrist!):
    top-left:    BROWN                    top-middle:    TAN      top-right:    YELLOW
    bottom-left: WHITE                    bottom-middle: BLACK    bottom-right: ORANGE
```

- **Top edge in `wrist` (`row 0`, far from robot):**
  - `orange` (`O`): `2x2 corner` plate at top-left, 2-stud top bar at cols `0..1` (leg at `r=1, c=0`)
  - `black` (`K`): `1x2` plate at top-center, cols `7..8`
  - `white` (`W`): `2x2 corner` plate at top-right, 2-stud top bar at cols `14..15` (leg at `r=1, c=15`)
- **Bottom edge in `wrist` (`row 7`, near robot):**
  - `yellow` (`Y`): `2x2 corner` plate at bottom-left, cols `0..1` (leg at `r=6, c=0`)
  - `tan` (`T`): `1x2` plate at bottom-center, cols `7..8`
  - `brown` (`B`): `2x2 corner` plate at bottom-right, cols `14..15` (leg at `r=6, c=15`)

#### Which stud of a `2 × n` brick is the indicator (`★`)?

Every piece is `2 × n` (`2x2`, `2x4`, `2x6`), oriented vertically in `wrist`, and every marker bar (`O O`, `K K`, `W W`)
is `2` studs wide:

```text
  2x2: [ ★  * ] <- top edge   2x4: [ ★  * ] <- top edge   2x6: [ ★  * ] <- top edge
       [ .  . ]                    [ .  . ]                    [ .  . ]
                                   [ .  . ]                    [ .  . ]
                                   [ .  . ]                    [ .  . ]
                                                               [ .  . ]
                                                               [ .  . ]
```

- **Vertical indicator (`Y down`):** always the **top row `[ ★  * ]`** of the `2 × n` brick (so a `2x2`, `2x4`, and
  `2x6` starting immediately below the top marker bar all have `1 down`).
- **Horizontal indicator (`X left / right`):** how many studs the brick's 2-wide top edge `[ ★  * ]` is shifted left or
  right relative to the closest marker's 2-wide bar `[ M  M ]` — uniquely indexed by where the brick's **top-left stud
  `★`** lands on the `8 × 16` board:

```text
  Master lookup by where ★ (TOP-LEFT stud of the 2×n brick) lands on the 8×16 board:

        <-- ORANGE --> | <---------- BLACK ----------> | <-- WHITE -->
  col:   0   1   2   3 |  4   5   6   7   8   9  10 | 11  12  13  14 | 15
      +----------------+----------------------------+----------------+----+
  r=0 |  O   O  2R  3R | 3L  2L  1L   K   K  2R  3R | 3L  2L  1L   W |  W |  0 down
  r=1 |  O  1R  2R  3R | 3L  2L  1L   0  1R  2R  3R | 3L  2L  1L  -- |  W |  1 down
  r=2 |  0  1R  2R  3R | 3L  2L  1L   0  1R  2R  3R | 3L  2L  1L   0 | -- |  2 down
  r=3 |  0  1R  2R  3R | 3L  2L  1L   0  1R  2R  3R | 3L  2L  1L   0 | -- |  3 down
  r=4 |  0  1R  2R  3R | 3L  2L  1L   0  1R  2R  3R | 3L  2L  1L   0 | -- |  4 down
  r=5 |  0  1R  2R  3R | 3L  2L  1L   0  1R  2R  3R | 3L  2L  1L   0 | -- |  5 down
  r=6 |  Y  1R  2R  3R | 3L  2L  1L   0  1R  2R  3R | 3L  2L  1L  -- |  B |  6 down
  r=7 |  Y   Y  --  -- | --  --  --   T   T  --  -- | --  --  --   B |  B |
      +----------------+----------------------------+----------------+----+
```

#### Vertical & horizontal boards written stud-by-stud

1. **Vertical (`down` from top row `r=0`):**
   ```text
   r=0 [ O  O  0  0  0  0  0  K  K  0  0  0  0  0  W  W ]  <- 0 down (top edge)
   r=1 [ O  1  1  1  1  1  1  1  1  1  1  1  1  1  1  W ]  <- 1 down (touches top marker bar)
   r=2 [ 2  2  2  2  2  2  2  2  2  2  2  2  2  2  2  2 ]  <- 2 down (1 green row gap below top bar)
   r=3 [ 3  3  3  3  3  3  3  3  3  3  3  3  3  3  3  3 ]  <- 3 down (2 green rows gap below top bar)
   r=4 [ 4  4  4  4  4  4  4  4  4  4  4  4  4  4  4  4 ]  <- 4 down (3 green rows gap below top bar)
   r=5 [ 5  5  5  5  5  5  5  5  5  5  5  5  5  5  5  5 ]  <- 5 down (4 green rows gap below top bar)
   r=6 [ Y  6  6  6  6  6  6  6  6  6  6  6  6  6  6  B ]  <- 6 down
   r=7 [ Y  Y  7  7  7  7  7  T  T  7  7  7  7  7  B  B ]  <- bottom marker bar
   ```
   - **Prefer top markers (`orange`, `black`, `white`):** the gripper enters from the bottom of `wrist` and often blocks
     `yellow / tan / brown`, while top markers stay visible. Use `down` from a top marker whenever visible.
   - **Bottom-marker fallback (`up`):** only when top markers are occluded or cropped out of `wrist`, reference
     `yellow` / `tan` / `brown` using the brick's **bottom row** (`r_bot = 7 -> 0 up`, `r_bot = 6 -> 1 up`,
     `r_bot = 5 -> 2 up`, `r_bot = 4 -> 3 up`), with the exact same horizontal column offsets.

2. **Horizontal territory (`orange` vs `black` vs `white`):**
   - Because `orange (0..1)`, `black (7..8)`, and `white (14..15)` are spaced by 7 studs, every 2-wide brick has a
     unique closest marker with `|X| <= 3`:
     - **`0`** (`★` at `c=0`, `c=7`, or `c=14`): aligned 2-for-2 with the marker $\to$ omit `left/right`
       (e.g. `place white 2x6 1 down from the black marker`).
     - **`1 left / 1 right`**: half-overlapping the marker (1 stud in, 1 stud out — e.g. tucked in a corner notch, or
       `place white 2x6 1 down and 1 left from the black marker`, `place brown 2x2 1 down and 1 right from the black marker`).
     - **`2 left / 2 right`**: side-by-side touching the marker's outer edge (**0 empty green columns** between marker
       and brick — e.g. `place brown 2x4 2 down and 2 left from the black marker`).
     - **`3 left / 3 right`**: **1 empty green column** between the marker and the brick
       (e.g. `place brown 2x4 2 down and 3 left from the white marker`).
   - *Sanity check:* if you count **2 or more empty green columns** from a marker, switch to the adjacent marker!

#### Stacking on an existing brick (MUST always be unambiguous!)

- **Disambiguate duplicate support bricks:** if two identical bricks of `<support_piece>` are on the board (e.g. two
  `brown 2x4`s), always specify which one (`left brown 2x4`, `right brown 2x4`, `upper ...`, `lower ...`).
- **Exact 1-to-1 overlap ONLY when same dimensions** (`2x4` on `2x4`, `2x2` on `2x2`, `2x6` on `2x6`):
  - `place <piece> on [left|right|upper|lower ]<support_piece>` (e.g. `place green 2x4 on left brown 2x4`).
- **Smaller brick on a longer support brick (`2x2` on `2x4` or `2x6`; `2x4` on `2x6`) — NEVER write bare `on <support>`!**
  Because there are multiple valid stud positions along a longer brick, you **must always specify where**:
  - **3-position cases (`2x2` on `2x4`, or `2x4` on `2x6`):** use plain position words `on the top of`, `in the middle of`, or `on the bottom of`:
    - `r_off = 0` (top 2 studs of `2x4`): `place brown 2x2 on the top of right brown 2x4`
    - `r_off = 1` (middle 2 studs of `2x4`): `place brown 2x2 in the middle of right brown 2x4`
    - `r_off = 2` (bottom 2 studs of `2x4`): `place brown 2x2 on the bottom of right brown 2x4`
  - **5-position case (`2x2` on `2x6`, `r_off = 0..4`):** use `on the top of <2x6>` (`0`), `at 1 down on <2x6>`,
    `in the middle of <2x6>` (`2`), `at 3 down on <2x6>`, `on the bottom of <2x6>` (`4`) (or `at <0..4> down on <support>`,
    always writing `at` before the number so `2x2` and the offset digit never run together).

#### Picking up pieces (`pick`)

Reference the **truly closest visible marker** of the 6 perimeter markers (`orange`, `black`, `white`, `yellow`, `tan`, `brown`) at `pick_start` / approach — checking both `wrist` (for true marker color!) and distance on the table:

```text
          by the orange marker     by the black marker     by the white marker
                    \                       |                       /
                     +---------------------------------------------+
      on the left    | O  O  .  .  .   GREEN BOARD   .  .  .  W  W |    on the right
                     | Y  Y  .  .  .  .  .  T  T  .  .  .  .  B  B |
                     +---------------------------------------------+
                    /                       |                       \
          by the yellow marker      by the tan marker      by the brown marker
```

- **Check which marker the piece is actually closest to in `wrist`!** Do not label a piece next to `orange` as `yellow`
  or a piece next to `yellow` as `orange` because of the $180^\circ$-flipped `top` view — verify the marker's color in
  the `wrist` frames where the gripper approaches/grasps the piece.
- `pick [left|right|upper|lower ]<piece> by the <orange|black|white|yellow|tan|brown> marker`
  (add `left`/`right`/`upper`/`lower` when two identical pieces share that marker sector).
- Picking off the board: `pick <piece> on [the top of | in the middle of | on the bottom of ][left|right ]<support_piece>`
  or `pick <piece> on the board[ by the <color> marker]`.

#### Visibility-first rule & fallbacks (markers are a preference, NOT a rigid rule!)

- **Never name an occluded or off-screen marker.** Tall brick towers, the gripper jaws, or tight camera framing can
  block markers. If the model cannot see a marker during the step, do **not** reference it:
  1. **Use another visible piece on the board:** e.g. `place brown 2x4 2 right of white 2x6`,
     `place brown 2x2 below brown 2x4`, `pick grey 2x4 left of white 2x6`.
  2. **Or fall back to simple robot-perspective sides:** e.g. `pick grey 2x4 on the left`, `pick tan 2x4 on the right`,
     `pick white 2x2 above the board`, `pick brown 2x4 below the board`, `place brown 2x4 on the left of the board`.
- **Anti-oracle mistake target rule:** On failed/misaligned placements (`outcome == "mistake"`), label the **intended**
  target + `mistake`, never the accidental bounce or 1-stud overhang spot.

#### Sub-episodes (critic units)

- Each piece attempt forms one sub-episode (`meta/sub_episodes.parquet`), spanning from `pick` (or `reposition`) through
  the last `push in` / `adjust` / `place` on that piece (or end of a failed attempt).
- `target_coords` stores the target phrase without `place <piece> ` (e.g. `"1 down and 1 right from the orange marker"`,
  `"on left brown 2x4"`, `"2 down on right brown 2x4"`), or `""` if abandoned before reaching the board.
- `outcome` is `"success"` when the piece ends seated on its target studs and `"mistake"` otherwise. All non-`return home`
  frames belong to a sub-episode.

## 3. Speed (`low` / `neutral` / `fast`)

Computed deterministically after the subtask pass, never judged by eye.

- **Measure:** active fingertip speed over the segment, `cm/s`, from forward kinematics of the recorded joints — mean
  over moving frames (`tip_speed >= 0.5 cm/s`, falling back to raw segment mean if stationary), so end-of-segment pauses
  do not mislabel brisk motions as `low`.
- **Levels:** `low` / `neutral` / `fast`, cut at the terciles (`1/3`, `2/3` quantiles) of active speed **within each
  subtask class** (`"fast push in"` means fast for a `push in`; `"fast place"` means fast for a `place`).
- When a frozen reference table is passed to `window_assemble`, its class terciles are used; otherwise terciles are fit
  per class on the pass (falling back to global pass terciles if a rare class has fewer than 3 segments).
- Stored in `meta/speed_level.parquet` with `level` in `{"low", "neutral", "fast"}` and rendered in captions as
  `"The speed is low."` / `"The speed is neutral."` / `"The speed is fast."`.

### 3.1 Motion direction (`FB`, `LR`, `UD`)

Computed per frame from fingertip forward kinematics (`rebot/motion_labels.py`, robot base frame):
- `FB` (`+X` / `-X`): `forward` (`+1`), `neutral` (`0`), `backward` (`-1`)
- `LR` (`+Y` / `-Y`): `left` (`+1`), `neutral` (`0`), `right` (`-1`)
- `UD` (`+Z` / `-Z`): `up` (`+1`), `neutral` (`0`), `down` (`-1`)
- Stored in `frames.csv` (`fb`, `lr`, `ud`, `motion`) and `meta/motion_level.parquet`.

## 4. Mistake

| type | event |
|---|---|
| `failed_close` | gripper closes on or at the object and nothing is held when the arm lifts or reopens |
| `ejected` | gripper closes on the object and the object shoots out of the fingers |
| `slip` | object leaves a closed gripper during a lift or carry |
| `drop` | gripper opens and the object comes to rest outside its intended target studs / place |
| `knock` | arm or held object moves/tips another piece or structure and it stays displaced |
| `other` | a concrete failure (e.g. brick released crooked / unseated across studs) fitting no row above; explain in `note` |

- **Timing:** covers `[start, event_frame]` — from the start of the motion that goes wrong (e.g. onset of a badly aimed
  gripper close, or start of the sweep/press that knocks or misseats a brick) through `event_frame`. Recovery after
  `event_frame` carries no mistake.
- **1 s look-ahead (`HORIZON = 30` frames):** printed on frames `[start - 30, event_frame]` as `"Mistakes are made."`
  (else `"No mistakes are made."`).

## 5. Quality (`high` / `neutral` / `bad`)

Every segment receives one of three quality grades: `"high"`, `"neutral"`, or `"bad"`.

- **`high`** — decisive, clean, and on target (motion you actively want the policy to copy):
  - **`pick`:** approaches in one smooth commitment, target stays near the centre of `wrist`, first close holds cleanly.
  - **`place`:** direct transport + confident stud alignment and clean release onto target studs without fumbling.
  - **`adjust`:** deliberate side/open-jaw nudges that stay on the brick and square it cleanly without knocking neighbors.
  - **`push in`:** downward presses land squarely on top of the brick and seat it cleanly.
  - **`return home`:** smooth direct park.
- **`neutral`** — normal working teleop:
  - Succeeds without major fumbling, but includes minor hesitation, slight re-aiming, arriving slightly off-centre and
    shifting over cleanly before closing/releasing, or routine multi-tap pressing.
- **`bad`** — clumsy, sloppy, or failed execution (motion to steer away from):
  - Any segment overlapped by a **`mistake`**, or any `place` on a failed sub-episode (`outcome == "mistake"`).
  - Non-mistake sloppiness: wandering/searching across pieces, aborted descents, half-closes that reopen empty before
    touching, wild overshoot/drift, pressing empty board or wrong bricks during `push in`, or releasing a brick visibly
    crooked so rescue is required.

- **Fixed assembly rules & 1 s look-ahead (`HORIZON = 30` frames):**
  - Run `rebot/tip_motion.py` on your segments before grading `high`: any `pick` or `place` with a long freeze/pause
    ($\ge 1.0\text{ s}$) or large re-aiming back-off is at best `"neutral"` (never `"high"`).
  - In `window_assemble`, any segment touched by a `mistake` is forced to `"bad"`, and any `place` / `adjust` / `push in`
    inside a failed sub-episode is capped at `"neutral"` (never `"high"`, and `"bad"` if the agent graded that segment
    `"bad"` or a mistake overlaps it).
  - Per frame, quality looks `1 s` (`30` frames) ahead by taking the **worst** grade in `[f, f + 30]`
    (`bad < neutral < high`), and every frame carrying a `mistake` label (`[start - 30, event_frame]`) is `"bad"`.
  - Stored in `meta/quality_level.parquet` (`level` in `{"bad", "neutral", "high"}`), alongside `meta/quality_high.parquet`
    for legacy consumers, and rendered in captions as `"The quality is high."` / `"The quality is neutral."` /
    `"The quality is bad."`.

- **Support, not a rigid gate (`rebot/tip_motion.py`):**

| measure | `pick`, `place` | `adjust`, `push in` |
|---|---|---|
| directness (straight line / path length) | typically $\ge 0.55$ for `high` | exempt (oscillatory / multi-tap) |
| backs off | typically $\le 0.5\text{ cm}$ | exempt |
| longest pause ($< 1\text{ cm/s}$) | typically $\le 0.4\text{ s}$ | exempt during contact |

## 6. Tip target

Per frame (`lerobot/adhocs/tip_offset/build.py`), the vector from the fingertip now to the fingertip at the next gripper
event (`hold_settled` of `pick` / `grasp`, or `open_onset` of `place` / `release` / `insert`), in the current tool frame.

## 7. Order of work

1. `rebot/window_prepare <work>`: generates contact sheets, `events/event_*.jpg`, `signals_*.png`, `signals.csv`, `window.json`.
2. One agent per window (`rebot/WINDOW_BRIEF.md`): writes `<work>/<window>/labels.json` and runs `rebot/validate_window_labels`.
3. `rebot/window_assemble <work> [<ref_table.json>]`: applies quality/mistake rules, active-speed class terciles, 3D FK motion, and 1 s look-ahead (`table.json`, `frames.csv`, `mistakes.json`, `sub_episodes.json`, `review.md`).
4. `rebot/window_render <work>`: renders review MP4s with subtask, 3-way quality, 3-way speed, motion, and mistake overlays.
5. `rebot/window_labels_root <work> --suffix=-annotated-v1`: writes the finished annotated root (`meta/quality_level.parquet`, `meta/speed_level.parquet`, `meta/mistakes.parquet`, `meta/motion_level.parquet`, `meta/sub_episodes.parquet`).
