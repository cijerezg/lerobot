# Task

On the table in front of the arm there is a small white die (a 16 mm cube) and an open cup. Put the die into
the cup, then move the arm back to the observe posture (`home`).

# Interface

Read `README_interface.md` in this directory first. Every action goes through `robot_client.py`; nothing else
reaches the robot.

# Rules

- Look before you move: take `frames`, read the images, and locate things with `deproject`.
- After every grasp attempt check `gripper` / `state` and a new frame before you carry on.
- No reset exists. If the die is dropped, find it again and retry.
- Keep working notes in `scratch/`. When done, write `scratch/RESULT.md`: what you did, whether you believe
  the die is in the cup, and the evidence (frame numbers).
