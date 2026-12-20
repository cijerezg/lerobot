# Annotation rubric (2026-11-26)

> **Status:** in force since 2026-11-26 for every new ReBot pass, starting with
> `outputs/data/rebot_teleop_2026-11-25-cut-v2` and `outputs/data/rebot_teleop_2026-11-26-small-objects-cut-v1`.
> It replaces `archive/annotation_principles.md`, `archive/quality_mistake_rubric_v2.md`, `archive/precision_rubric.md`
> and `archive/contact_strategy_rubric.md`. Roots annotated before this date keep the labels they were printed with.

Why it changed: the 1-5 quality scale, precision and contact strategy did not steer the policy. Fewer channels, each one either computed from the signals or a yes / no
read off the frames.

## 1. What is labelled

| channel | per | values | source |
|---|---|---|---|
| subtask | segment | section 2 | gripper signal proposes the boundaries, frames decide |
| speed | segment | slow / normal / fast | computed (section 3) |
| motion | frame | forward/backward, left/right, up/down (`neutral`) | computed from FK (section 3.1) |
| mistake | span | type (section 4) | frames + signals |
| quality | segment | high, or nothing | frames decide, tip path as support (section 5) |
| tip target | frame | offset to the next gripper event | computed (section 6) |
| sub-episode (Lego) | unit | piece, target coords, `success` / `mistake` | frames + mistakes (section 2.1) |

Not labelled any more: precision, contact strategy, control mode, quality grades 1-4, quality spans and their causes.

## 2. Subtask

The text names the object and, for a move, where it goes. Short plain nouns, the same word for the same thing in
every episode (list below; a new object or place gets a new line there).

| class | text | from | to |
|---|---|---|---|
| approach | approach `<object>` | end of the previous segment | 2.5 s before the hold starts |
| grasp | grasp `<object>` | 2.5 s before the hold starts | the hold starts (object gripped) |
| move | move `<object>` to `<place>` | the hold starts | the object arrives at its place (~0.5–1 s before opening, or when `adjust` starts) |
| adjust | adjust `<object>` | back-and-forth fitting starts (held at target, or after release) | alignment ends (opening starts, or arm lifts / switches to `push in`) |
| release | release `<object>` | end of `move` (or open onset after pre-release `adjust`) | ~1 s after the gripper opens, fingers clear (or post-release `adjust` / `push in` starts) |
| push in | push in `<object>` | gripper closes to press down on top of the placed object | arm lifts away after the last downward press |
| reposition | reposition `<object>` | the fingers touch the loose object on the table | they leave it |
| return home | return home | end of the last step | the arm rests |

- **Object** = what it is, with the colour only when the scene holds the same thing in several colours: `die`, `nut`,
  `ring`, `screwdriver`, `hex key`, `yellow plug`, `red plug`, `blue plug`, `bit` (screwdriver bit), `bottle` (black spray bottle), `cup` (when the cup itself is picked up).
- **Place** = where the operator puts it, as seen in the frames: `to cup`, `to case` (screwdriver case),
  `to peg` (the holder the ring / nut goes on, also when the nut ends in a hole of its base), `with the other yellow
  plugs` / `red plugs` / `blue plugs` (its compartment of the box), `to the top left drawer`, `on the other cup` (a cup stacked on a cup), `to box` (nuts dropped
  into the clear parts box), `to basket` (the wicker basket). Example texts: "approach die", "grasp die", "move die to cup", "release die",
  "move yellow plug with the other yellow plugs", "move nut to peg".
- The place is where the object ends up in that segment. On non-Lego tidy-up tasks, brief seating at the place stays inside `move`; on Lego assembly (section 2.1), sustained back-and-forth fitting at the target studs (`>= 1.5 s`) is split out as `adjust <piece>`.
- A segment shorter than 1 s between a failed grasp and its retry is merged into the retry grasp.
- **Hold starts** = the first frame the gripper stops closing on the object. Read it from the gripper torque rise
  (the angle is clipped at 0 on thin objects).
- **Grasp is shorter than 2.5 s** when the previous segment ended later than that; it then starts where that one ended.
- **Reposition** = a loose object **on the table** is pushed, nudged, flipped or separated from another piece into a better pose for grasping, without being carried. Aligning or squaring a piece at its target spot on the Lego board is `adjust <piece>`, never `reposition`. A second close on the same object after letting go is a new `approach` + `grasp`, not a `reposition`.
- **Failed grasp** (nothing held after the close): the segment stays `grasp <object>` and gets a mistake (section 4);
  it runs from 2.5 s before the fingers shut to the frame they reopen. What follows is `approach <object>`.
- **The tube episode** (episode 0 of `rebot_teleop_2026-11-25-cut-v2`, the only one) keeps the tube texts of the
  2026-11-14 pass (approach tube / grasp tube / move tube to peg / insert tube in peg, with the side naming of that
  pass).
- Segments tile the episode with no gap. Idle stretches and aimless motion are cut before labelling, as before; an
  episode ends when its last useful step is done.
- The task string stays the operator's short goal ("tidy up the table", or "build on the green board" for Lego).

### 2.1 Lego board assembly (`build on the green board`, revised 2026-12-19)

- **Board coordinate system (`8 x 16` green baseplate):**
  - One yellow `2x2` L-corner piece (3 studs) is glued to a corner of the green board. **`(0, 0)`** is the outermost corner stud *under* that yellow piece, **`x ∈ 0..15`** runs along the **long 16-stud edge** away from `(0, 0)`, and **`y ∈ 0..7`** runs along the **short 8-stud edge** away from `(0, 0)` (so the glued yellow L-piece itself covers `(0, 0)`, `(1, 0)` and `(0, 1)`).
  - Verify stud coordinates against the piece size: a `WxL` brick placed axis-aligned covers `(x1, y1)-(x2, y2)` with `x1 <= x2`, `y1 <= y2`, and `{x2 - x1 + 1, y2 - y1 + 1} == {W, L}`.
  - **Edge overhangs:** If a brick lands partially overhanging the baseplate edge by 1–2 studs while overlapping the board, write its true grid coordinates (e.g. `y1 = -1` or `x2 = 16`) so `{x2 - x1 + 1, y2 - y1 + 1} == {W, L}` still holds. Its sub-episode `outcome` is `"success"` if the in-bounds studs interlock and the brick stays seated as part of the build, or `"mistake"` (`drop`) if it fails to interlock or falls off.
- **Piece naming & location disambiguation:**
  - Format `<color> <WxL>` with `W <= L`: e.g. `white 2x6`, `white 2x4`, `white 2x3`, `white 2x2`, `white 1x6`, `white 1x4`, `tan 2x4`, `tan 2x3`, `tan 2x2`, `brown 2x4`, `brown 2x2`, `light blue 2x4`, `light blue 2x2`, `green 2x4`, `green 2x2`, `yellow 2x2`, `grey 2x4`, `grey 2x3`, `grey 2x2`, `orange 2x3`, `white 2x2 corner`, `light blue 2x2 corner`, `yellow 2x2 corner`, `grey 2x2 corner`.
  - On `approach` and `grasp`:
    - When duplicate loose pieces of the same `<color> <WxL>` sit on the table, disambiguate relative to the green board in the fixed top-camera view using canonical single-word compass directions: `{north, south, east, west, northwest, northeast, southwest, southeast} of the green board` (`north` = upper part of top view, `south` = lower/near-robot part, `west` = left, `east` = right; never hyphenate `northwest`, `southeast`, etc.).
    - When picking or re-picking a piece that is **already resting on the green board or assembly**, append **`on the green board`** (e.g. `approach brown 2x4 on the green board along long side`).
    - Once grasped (`move`, `adjust`, `release`, `push in`), omit the location phrase.
- **Grasp orientation on `approach` and `grasp`:**
  - For rectangular bricks (`W < L`): append **`along long side`** when the two finger pads contact/run parallel to the long faces (narrow 1- or 2-stud grip span, `grip_angle` during hold typically `-5°..-48°`), or **`along short side`** when the finger pads contact the two short ends (wide 3-, 4- or 6-stud grip span, `grip_angle` during hold typically `-65°..-155°`).
  - Omit `along ...` on symmetric `2x2` squares and `2x2 corner` pieces.
- **Lego step sequence (per piece):**
  1. `approach`: `approach <piece>[ <location>][ along long side | along short side]` (end of previous step to ~2.5 s before hold starts).
  2. `grasp`: `grasp <piece>[ <location>][ along long side | along short side]` (~2.5 s before hold starts to hold starts).
  3. `move`: `move <piece> to (x1, y1)-(x2, y2)[ open (xo, yo)][ on top of <color WxL> | second layer | third layer | fourth layer | ...]` — free-space transport from hold start until the brick arrives at its target stud neighborhood:
     - If placed directly without sustained back-and-forth fitting (`< 1.5 s` of settling), `move` ends ~0.5–1 s before the fingers open for `release`.
     - If the operator spends **`>= 1.5 s` moving/wiggling/sliding the held brick back and forth** at the target studs to align it cleanly, `move` ends when the brick arrives at the target stud neighborhood and `adjust <piece>` begins.
     - For a `2x2 corner` piece (3 studs), include `open (xo, yo)` naming the empty stud of its `2x2` bounding box.
     - When stacking above Layer 1, append `on top of <color WxL>` whenever resting cleanly within the footprint of a single brick directly below (at any layer height), or `second layer` / `third layer` / `fourth layer` / `fifth layer` / `sixth layer` when bridging across multiple bricks (or a brick + empty span) at that height.
  4. `adjust` *(optional, pre-release and/or post-release)*: `adjust <piece>` — in-plane / lateral back-and-forth alignment of a brick **at its target spot on the board** so it fits cleanly onto the studs or flush against neighboring bricks, without lifting and carrying it elsewhere. Covers two cases:
     - **Pre-release (`move` → `adjust` → `release`):** `>= 1.5 s` of back-and-forth wiggling, sliding, or rubbing against adjacent bricks/studs while still holding the piece at the target coordinates, ending when `grip_command` begins opening for `release`.
     - **Post-release (`release` or `push in` → `adjust`):** lateral/side/front/back nudging, tapping, or straddling squeezes — whether with **open jaws** straddling the brick *or* with a **closed gripper (`~0°`)** pushing against the brick's front/back/left/right faces to square it up.
  5. `release`: `release <piece>` (fingers open to leave the piece on the studs — starting ~0.5–1 s before open after a direct `move`, or at open onset after a pre-release `adjust` — until fingers clear or begin post-release `adjust` / closing for `push in`).
  6. `push in` *(optional)*: `push in <piece>` — **top-down vertical seating**: gripper closes (typically near `0°` as a plunger) and presses **down onto the top surface** of the brick to snap it onto the studs (including multi-spot top presses along a long brick or brief rocking while pressing straight down on top), until the arm lifts away for a side `adjust`, the next `approach`, or `return home`.
     - *`adjust` vs. `push in` with closed jaws:* Top-surface downward pressing belongs to `push in <piece>`; side/edge lateral nudging to square a crooked brick belongs to `adjust <piece>`. Split them whenever a stretch of `>= 1 s` clearly switches between side-face squaring and top-down vertical pressing; brief `< 1 s` incidental shifts during a top press stay inside `push in`.
  7. `reposition` *(optional, table only)*: `reposition <piece>` — nudging, flipping, or separating loose piece(s) **on the table** before grasping (never on the board).
  8. `return home`: `return home` (at episode end when the arm parks).
- **Sub-episodes (critic units):**
  - Each piece attempt forms one sub-episode (`meta/sub_episodes.parquet`), spanning from the start of `approach` (or `reposition` / retry `grasp`) through the end of the last `push in` / `adjust` / `release` on that piece (or end of a failed attempt when abandoned or dropped before switching pieces / parking).
  - `outcome` is `"success"` when the piece ends seated on its target studs on the board at the end of the sub-episode, and `"mistake"` when the attempt fails to seat the piece (missed/abandoned grasp, dropped off-target, placed upside down without interlocking, or knocked off). All non-`return home` frames belong to a sub-episode.

## 3. Speed

Computed after the subtask pass, never judged by eye.

- Measure: mean fingertip speed over the segment, cm/s, from forward kinematics of the recorded joints.
- Levels: slow / normal / fast, cut at the terciles of that measure **within the class**. "Fast grasp" means fast for a
  grasp.
- The cut points are computed once on the two roots named above and frozen in a file next to the labels; roots added
  later are labelled with the same cuts.
- A class with fewer than 30 segments has no cuts yet and gets no speed label.
- The older speed scale (`speed_hybrid_v1`, fixed to the earlier training data) is not used for these roots.

Basis (2026-11-26, phases taken from the gripper torque, 194 grasp cycles): within a class the mean speed spreads about
3x between the 10th and 90th percentile (approach 3.1-8.7 cm/s, grasp 1.2-3.7, move 2.7-10.9), 2.5-3x is left after
path length is taken out, and a fast stretch is followed by a fast one (rank correlation 0.55 approach, 0.71 move).

### 3.1 Motion direction (`FB`, `LR`, `UD`; 2026-12-19)

Computed per frame from fingertip forward kinematics (`rebot/motion_labels.py`, robot base frame):

- **Axes & vocabulary (robot perspective):**
  - `FB` (`+X` / `-X`): `forward` (`+1`), `neutral` (`0`), `backward` (`-1`)
  - `LR` (`+Y` / `-Y`): `left` (`+1`), `neutral` (`0`), `right` (`-1`)
  - `UD` (`+Z` / `-Z`): `up` (`+1`), `neutral` (`0`), `down` (`-1`)
  - Combined phrase joins active axes in `(FB, LR, UD)` order (e.g. `forward + right + up`, `down`), or `neutral` when all three are `0`.
- **Timing & micro-adjustment filtering:**
  - Smooth fingertip trajectory with a 5-frame (`0.17 s`) box filter, split each axis at monotonic turnarounds of prominence `prom_cm = 0.8 cm`, and integrate future steps up to the next turnaround (capped at `horizon_frames = 60` = `2.0 s`) with exponential decay (`half_life_s = 0.35 s`) to get effective look-ahead displacement `d_eff`.
  - An axis is active when `|d_eff| >= 0.42 cm`, its directional share `|d_eff| / ||d_eff||_2 >= 0.30`, the monotonic leg excursion between turnarounds is **`leg_span >= 1.8 cm`** (so `< 1.8 cm` back-and-forth stud adjustments naturally stay `neutral` while slow, steady `>= 1.8 cm` descents still register), and immediate motion over the next `10` frames (`0.33 s`) reaches `>= 0.15 cm` in the same sign (`pause_gate`).
  - Per-axis and joint 3-tuple debouncing (`min_dwell_frames = 8` = `0.27 s`) eliminates sub-`0.27 s` transitional flicker.
  - Stored in `frames.csv` (`fb`, `lr`, `ud`, `motion`) and on each annotated root in `meta/motion_level.parquet`.

## 4. Mistake

| type | event |
|---|---|
| `failed_close` | the gripper closes on or at the object and the object is not held when the arm lifts or the gripper reopens |
| `ejected` | the gripper closes on the object and the object shoots out of the fingers |
| `slip` | the object leaves a closed gripper during a lift or a carry |
| `drop` | the gripper opens and the object comes to rest outside where it was being taken |
| `knock` | the arm or the held object moves another object or a container, and it stays moved |
| `other` | a failure that passes both tests below and fits no row above; say what in the note |

- **Two tests, both must hold:** you can point at the frame where it happens, and you can see the result.
- **Timing:** a mistake covers the whole mistaken motion, not the instant it shows. It starts where the motion that
  goes wrong starts (a missed grasp: the frame the gripper starts closing with the arm badly placed, staged closes
  included; a slip: the close of that grasp; a knock: the start of the sweep that hits) and ends at the event frame
  (the fingers are shut on nothing; the torque drops while the gripper is commanded shut; the object leaves the
  fingers). The recovery after the event (reopening, re-aiming) carries no mistake.
- **Look-ahead:** the policy predicts the next 1 s of actions, so a frame's label describes its next 1 s. When the
  labels are printed, the mistake starts 1 s before the annotated start (a fixed offset; the annotator marks the
  motion itself). Boundaries cannot be exact; when in doubt, start the mistake earlier, not later.
- **Not a mistake:** a half close that reopens before the fingers shut or touch the object (it stays inside the
  approach, which is then not high); a hard squeeze that holds the object; hovering, a slow or indirect approach, searching; a
  reposition; picking a different object than expected.

## 5. Quality

One label, `high`, per segment: it is judged on the whole motion and covers the segment from its first frame. A
segment is either high or carries no quality label.

**Look-ahead** (same reason as section 4): a frame is high only when its next 1 s is high. When the labels are
printed, high is dropped on the last 1 s of a high segment that is followed by a segment that is not high, and on
every frame that carries a mistake.

High = decisive and on target: the motion you would want the policy to copy. It does not have to be perfect, and it
is neither rare nor the default. The annotator judges it from the frames, wrist view first.

**Immediately high:** a move and its release that end with the object seated on a peg or in a hole (nut on the peg,
tube in the peg, screwdriver in its slot of the case), whatever the path looked like, unless the object is lost on the way.

**High:**

- decisive: the arm goes to the object or place in one go and commits; it does not stop to re-aim;
- on target: in the wrist view the object (in a move: the place) sits near the centre for most of the segment, and
  the fingers arrive around it. Judged on the frames where it is in view: in an approach the object, and in a carry
  the place, comes in from the edge of the frame, and what counts is that it then comes straight to the fingers.
  Over a wide container (cup, drawer) anywhere inside the rim is on target;
- grasp: the first close holds, and the object is not lost in the carry that follows;
- release: the object lands at its place and stays;
- adjust (Lego): the back-and-forth wiggles (while held) or side/straddling nudges (after release) stay deliberately on the brick and leave it squared and aligned on its target studs without fumbling or knocking neighboring pieces;
- push in (Lego): the closed-gripper downward press(es) land squarely on top of the brick and seat it onto the studs without slipping off onto adjacent bricks or tilting/popping the piece loose.

**Not high:**

- missing a little: the fingers arrive beside the object or place and shift over, before or during the close (or, on `push in`, press empty board / neighboring bricks before finding the target brick);
- sideways motion on free-space `approach` / `move`: the arm drifts off its line and comes back, or slides sideways while searching (note: intentional back-and-forth contact fitting at the target studs belongs in `adjust`, where back-and-forth reversals are expected and not a defect);
- a search over several objects, an aborted descent, a change of slot, a stop to think;
- a mistake (section 4) overlaps the segment, or (for `release`, `adjust`, `push in`) the piece attempt ends in a failed sub-episode (`outcome == "mistake"`).

**Support, not a gate:** the fingertip path measured by `rebot/tip_motion.py` (forward kinematics of the recorded
joints). Typical values of a high **free-space / pre-contact** segment are below; **`adjust` and `push in` are exempt from these free-space directness / reversal thresholds** because back-and-forth fitting and multi-spot presses oscillate by design. For other classes, the annotator can decide against the numbers either way and says why.

| measure | approach, move | grasp | release | adjust, push in |
|---|---|---|---|---|
| directness (straight line / path length) | at least 0.6 | - | - | exempt (oscillatory / multi-tap) |
| backs off (largest rise of the distance to where the tip ends) | at most 0.5 cm | at most 0.3 cm | - | exempt |
| longest pause (below 1 cm/s) | at most 0.3 s | at most 0.5 s | - | exempt during contact |
| turns of more than 2 mm within 1 s (shaking) | at most 2 | at most 2 | at most 2 | exempt |

A release is judged with the placement step it finishes: it is high only when the preceding `move` (or pre-release `adjust`) is high.

- A retry can be high: the grasp after a failed close is judged on its own.
- How the object sits in the fingers (end grip, off centre) does not matter if it is held.
- The typical values come from the 65 segments of the 2026-11-26 pilot.
- Stored in the existing `quality` column as 5 for high and -1 otherwise.

## 6. Tip target

As built in `lerobot/adhocs/tip_offset` (2026-11-14): for every frame, the vector from the fingertip now to the
fingertip at the next gripper event of the episode, in the current tool frame.

- Events: the hold start of each grasp segment, and the frame the gripper starts opening in each release (or insert)
  segment.
- The event frame comes from the gripper torque where the angle is clipped (thin objects).
- A grasp with a `failed_close` or `ejected` mistake is not an event: the frames that would aim at it have no target.
- Frames after the last event of an episode have no target.

## 7. Order of work

`<work>` = the results folder of the pass; commands and file formats are in the README ("A pass under
annotation_rubric.md").

1. `rebot/window_prepare`: per window (a stretch of an episode) sheets, signals and the holds from the gripper torque.
2. One agent per window (`rebot/WINDOW_BRIEF.md`): segments, texts, mistakes, quality. The agents are Opus 5.5
   (`model: opus`), the same model for every window of a pass, about 8 running at a time.
3. `rebot/window_assemble`: fixed quality rules, tip path measures, speed, per-frame labels with the 1 s look-ahead.
4. `rebot/window_render`: clips with the labels burned in; the user reviews those, and the feedback goes into this
   rubric and the brief.
5. Tip target, print the root, `verify_root` (not built for this rubric yet).

## 8. Open

| item | pending |
|---|---|
| typical tip values of a high segment (section 5) | from the pilot; no shaking seen yet, so the turns value is untested |
| prompt wording of the quality, mistake and speed clauses | with the trainer change |
| gripper torque levels ("N of 8") | bounds were fit on the tube roots (max about 0.5 N*m); recompute on this data |
