# agent_policy

**Question.** Can an LLM agent complete a table task on the rebot by calling robot commands itself (look,
locate, move the tool, gripper), with no learned policy underneath?

**Files.**
- `server.py` — session server. Holds the robot, answers the commands of Agent as Policy
  (`state`, `frames`, `deproject`, `move_ee`, `move_delta`, `move_joints`, `home`, `gripper`). Every move is
  planned completely (stepwise placo IK, follower joint limits, link hulls against the table) before the first
  target is sent. Sim rig only (`rebot_b601_sim`, robot block of `config_rl_sim.yaml`); it polls the scene's
  scorer and records the top camera with the command burned in.
  `--rig real` connects the follower with torque OFF: state and cameras only, every motion is refused.
- `calib_wrist.py` — wrist camera pose on the hand from hand-held views of fixed table features (no board);
  result in `calib_real.json`, read by the real rig. `table_plane.py`, `touch.py` — the checks behind the
  table height.
- `robot_client.py` — the agent's CLI, copied unchanged from Agent as Policy (Apache-2.0).
- `README_interface.md` — what the agent is told about the robot. `PROMPT_die_cup.md` — a task prompt.

**Run** (from the workspace root).

```bash
uv run python lerobot/adhocs/agent_policy/server.py --session outputs/analysis/agent_policy_<date>/<name> --scene die_cup_left_p1
# the agent, from the session directory:
python3 robot_client.py . frames
```

Stop the server with Ctrl-C; it then writes `result.json` (scorer) and `top.mp4`. `actions.jsonl` has every
command with all joints before and after.

**Found (2026-11-27, sim, `die_cup_left_p1`, Claude as the agent in the chat session).** Die into the cup at
the first attempt: scorer `inside`, reward 1.0, 36 commands (15 of them motions), 32 s of sim time
(`outputs/analysis/agent_policy_2026-11-27/sim_die_cup_01`). One move was refused (`IK_FAILED`, straight-down
lift above z = 0.14 at 0.43 m reach); tilting the tool 20 deg forward solved it. Camera calibration is exact in
the sim, so this says nothing yet about the real cameras.

**Found (2026-11-27, real arm, torque off, posed by hand;
`outputs/analysis/agent_policy_2026-11-27/real_readonly_01`).** The table is at about z = -0.02 m in the arm
frame (fingertips resting on it), not 0. The wrist camera pose of the MJCF is off by about 7 deg and 2 cm on
the real arm. After the fit the fingertip lands where it is seen and the table comes out at -18 mm, but the
same table feature still lands 1 to 3 cm apart between views taken from 25 to 40 cm. The arm was not moved.

**Reuse.** `RealRig.send` is missing: wall-clock pacing, a torque stop, the table height per rig. The top
camera has no calibration on the real rig. Grasping a 16 mm object needs a close look and a relative move, not
one absolute `deproject` from far away.
