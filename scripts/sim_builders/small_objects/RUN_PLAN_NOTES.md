# Writing plans for run_plan.py

What the pilot (3 episodes, 2026-11-27) found. The plan format is in the docstring of `run_plan.py`.

## Check before every run

`run_plan.py <episode folder> <plan.json>` (no out folder, under a second) walks the reference through the IK and lists the points out of reach (also turns that go the short way out of the wrist range) and, at every waypoint with open fingers, what the arm overlaps (the dice cup under the gripper body). Run a plan only when it prints `0 problems`. It does not see a carry or empty move that sweeps through the cup between waypoints.

Since the first 100 episodes the executor turns the closing at 45 deg/s at most (it stretches the segment), and after the plan the tip moves 40 mm up and back for up to 1.5 s while the last object settles, so no retreat waypoint is needed.

## Added after episodes 100-229

- Write drafts in the scratchpad; copy to plans/ only after `0 problems`.
- The check measures overlaps against the objects' START positions: an overlap with an object the plan has already moved is the one accepted exception. It has no clearance margin and does not see the cup during descents or moves between waypoints.
- Keep every move below 0.10 at least 100 mm from the cup centre. A hover can overlap the cup up to about 126 mm from it.
- Before writing, scan which closings reach at each grasp point, over each container and at each pin, at the heights you will use (`scripted_reach: ok` covers only the scripted solver's heights). Cup on the right (y about -0.18): about -30 to 150; on the left: about 45 to 190.
- Nut at the pin: the printed goal closing, or + or - 60 if it is out of reach or puts a finger on something. Nut grasp: early_s 0.2 at 0.03 m/s.
- Second nut on the same pin: release at 0.019 (the 0.012 further down is the scripted solver's value).
- The printed `grasp_tip_z` 0.001 is below the 0.002 floor: use 0.002.
- A die at the edge of what reaches over the cup: set a goal closing well inside the reachable band and turn along the carry.
- A die next to another die: shift the grasp 2.5 mm away from the neighbour.
- Plug or screwdriver next to a container: turn the closing 10-20 deg off perpendicular and shift the grasp a few mm along the object, both AWAY from the container.
- Two screwdrivers into one case: release with fingers -25.
- `track` on a via waypoint is fine.
- Stay about 5 deg inside the reach limit of a closing (scan in 1 deg steps near the edge): the check walks the nominal reference only, the run adds a few mm of correction and a closing right on the limit fails at the release.
- A thin object grasped up to about 30 deg off perpendicular turns square in the fingers as they close, so the goal closing stays the printed one. If 20 deg off is not enough next to the cup, scan closings and shifts with the check (25 mm shift + 30-40 deg off has worked).
- A turn that comes out near or over 180 deg: give the closings in between explicitly (steps of about 50-60 deg), or it goes the short way.
- Far carries (0.46 m or more from the base): at 0.14 m/s the arm hits the 50 deg/s joint limit, falls behind and the run fails although the check passes. Keep routing vias within about 0.44 m of the base, carry far-to-near and near-to-far legs at 0.10, and scan reach at z + 0.03 too.
- Cup between an object and its container: lift straight to 0.115, cross over the cup to a point 100 mm past it, then go down.
- Off-centre grasp: the waypoint where `track` starts uses the object's centre xy, not the shifted tip xy.
- Turns of 160 deg or more on empty moves (release to next grasp) need a via closing too. For a plug or screwdriver the printed grasp closing + 180, if in reach, can make the turn small.
- A second nut that misses or hangs on the pin top: retry at where the first nut actually ended (the holder moves 2-4 mm).
- The check poses the fingers fully open (wider than a plan's open), so finger overlaps are over-reported; overlaps of `gripper_end` are real.

## Shape of one object's waypoints

| # | xy | z | fingers | speed (m/s) | other |
|---|---|---|---|---|---|
| 1 | object | 0.04 (or the last carry height) | open | 0.10-0.16 | closing_deg = grasp closing |
| 2 | object | grasp z + 0.012 | open | 0.08 | |
| 3 | object | grasp z | closed | 0.03-0.08 | early_s 0.3, hold_s 0.1 |
| 4 | object | carry z | closed | 0.08 | |
| 5 | (via, then) goal | carry z | closed | 0.10-0.16 | track = object, closing_deg = goal closing |
| 6 | goal | release z + 0.012 | closed | 0.08 | track |
| 7 | goal | release z | open | 0.03-0.08 | track, early_s 0.25, hold_s 0.1 |
| 8 | goal | carry z | open | 0.08 | |

No other hold_s anywhere: the arm must not stand still. Example: `outputs/sim_rl/round0/_test/ep_0007_nopause/plan.json`.

## Heights

- Grasp z: the printed `grasp_tip_z`, but never below 0.002 (the fingertips sit on the desk at about 0.0025; lower only presses into it).
- Release z, carry z: as printed. Dice into the cup: carry 0.115 is out of reach beyond x of about 0.43; lift a far die to 0.06 first, go to the printed `via_xy` at 0.115, then over the cup. Leave the cup at 0.115 until clear of the rim.
- Carrying at 0.06 clears the plug box and the screwdriver case.

## Closing direction

- Only one of d and d + 180 is usually in reach: use the printed sign.
- Screwdriver, plugs: grasp closing = printed `grasp_closing_deg` (yaw + 90); goal closing as printed; the turn happens along the carry.
- Nut: `grasp_closing_deg` is null. Choose one yourself (not null) and turn to the printed goal closing during the carry. Check that an open finger does not land on a neighbour.
- Die: goal closing null = keep the grasp closing.

## Other objects in the way

- The describe output checks reach, not clearance. An object close to a container or to another object: pick the closing direction, or shift the grasp along a long object (the screwdriver's handle runs 30 mm either side of its centre; with track the shift does not matter at the place), so the open fingers and the gripper body stay clear.
- Take the object that crowds the others first. A second nut on the same pin: release at 0.012.

## Added after episodes 0-9

- Nut grasp: early_s 0.3 closes the fingers over the top of the nut. Use early_s 0.15, hold_s 0.1, then lift the first 10 mm at 0.03 m/s, then the normal lift.
- Leaving the dice cup: the next object's xy at 0.115 is often out of reach. Go to the next die's `via_xy` at 0.115 (or 70 mm out of the cup toward the next object), then down to the hover.
- A die can also be held at the printed closing + or - 90. Over the cup only some closings are in reach; if the IK fails there, grasp at + 90 or turn along the carry (closing_deg on the via waypoint). The describe output does not check this.
- A carry at 0.06 must not pass over the dice cup: go round it or at 0.115.

## Added after episodes 60-69

- Big turns (100 deg or more): the wrist slews at 50 deg/s, so a turn squeezed into a fast carry is still going at the release and a long object lands crooked. Start the turn on the lift waypoint and carry at about 0.09 m/s. (The executor now stretches the segment itself; a normal carry speed is fine.)
- Holding one closing across a wide sideways carry can fail the IK; turn a die by 90 along the carry.
- Nut: any closing in steps of 60 holds it. At the pin use the printed goal closing (others put an open finger on the holder).
- A grasp closing that spreads the fingers toward a cup within about 80 mm hits its rim: use the closing + 90.
- A die right next to the cup: lift to 0.06, then a via at 0.115 about 40 mm toward the cup.
- Nut release: 0.016 for the first nut on a pin and 0.019 for the second worked throughout (describe prints the scripted solver's 0.008 / 0.012, and gives the second height to `nut_2` by name, not by plan order).
- Nut early_s: 0.15 and 0.3 have both worked; if a nut slips, go to 0.15.
- Reach can be checked without physics by walking `run_plan.Tip` along the plan's lines (well under a second).

## Added after episodes 40-49

- Nut grasp: approach at 0.03 m/s with early_s 0.2. Good grasps had the tip at 0.0027-0.0039 when the fingers closed; 0.0043-0.0047 failed.
- Turns: keep each segment's turn at or under 45-50 deg/s (turn / segment time); split a big turn over several waypoints.
- Nut: check that the chosen closing is in reach at the first waypoint too (an unreachable first waypoint crashes the run).

## Added after episodes 50-59

- A die goes straight up to 0.115 only within about 0.44 m of the robot base (distance, not x). Beyond it: lift to 0.06, then `via_xy`.
- Die at the cup: on a cup at (0.357, 0.198) closings from about 45 to 190 reach, negative and near 0 do not.
- The gripper body and the open fingers stick out about 50 mm along the closing direction. A container within about 100 mm of the cup: let go higher with the fingers half open (screwdriver: tip z 0.034, fingers -25 worked).
- Empty-hand moves need routing too: a low move must not cross the 0.09 m tall cup. Go round it or at 0.115.
- A die within about 25 mm of a lying screwdriver: take the screwdriver first.
- Two nuts close together: close across the line between them, then turn to the goal closing along the carry.

## Added after episodes 90-99

- The dice cup between the base and the object (about 80-125 mm inward of it): the gripper body lands on the rim. Signs: tip stops about 20 mm above the grasp, `dice_cup` in touched, torque cost -2 to -6. Use another closing (die: + k * 90; nut: any).
- A nut can be grasped and placed at the goal closing + or - 60.
- Keep the final descent at grasp z + 0.012. A longer one with early_s 0.3 closes the fingers before the tip is down and the object slips on the lift.

## Added after episodes 70-79

- early_s must be shorter than the final descent (0.012 / speed seconds): grasp early_s = min(0.3, descent - 0.1), release early_s = min(0.25, descent - 0.05), floor 0.1.
- A plug may go into its compartment a quarter turn off the printed goal closing if the printed one points the jaws at the cup.
- The nut holder is light (15.5 g) and moves 4-10 mm when a nut is released low or dropped. Release nuts at 0.016-0.018; for a second nut check where the pin is after the first.
- After a die, do not hover over a far object at 0.115: go down to 0.06 once clear of the cup.

## Added after episodes 80-89

- Approach at 0.08 m/s is too fast for a grasp: the tip trails the reference by 6-8 mm and the fingers close above the object. Use 0.06 or less.
- A carry or empty move at 0.06 within about 70 mm of the cup's centre tips it; a die in a tipped cup does not count as placed.
- Keep both open-finger directions at least 35 deg away from a cup within about 120 mm.
- Reachable closings span only about 180 deg. A turn of about 170 goes the short way and fails the IK: add a waypoint at a closing in between, on empty moves and carries alike.

## Added after episodes 30-39

- A die close to the cup (about 80 mm): take it first, coming from the park side, not from over the cup.
- A screwdriver near the cup: shift the grasp along it (25 mm worked) and turn the closing up to 20 deg off perpendicular.
- Several dice into one cup stack if released at the same xy: release each about 8 mm off the cup centre, in different directions.
- Do not narrow the open fingers on a die (16 mm): a finger lands on top of it.

## Added after episodes 20-29

- Nut: close across the flats (closing = yaw + k * 60); near the corners it slips. (The generator in agent_0080 uses yaw + 90 + 60k, the corners: do not copy that.) Beyond about 0.43 m from the base approach a nut at 0.03 m/s.
- Die: of the closings yaw + k * 90 take the reachable one nearest the previous closing, to keep wrist turns short.
- The tip sits 7-20 mm above the planned height at waypoint 0 (it is reached in joint space).

## Reading the summary

- `tip_off_reference_mm` on track segments compares the tip with where the object should be; with an off-centre grasp it is not an error.
- An IK failure prints the reference plus the correction offset, so its height can differ from the waypoint's.
