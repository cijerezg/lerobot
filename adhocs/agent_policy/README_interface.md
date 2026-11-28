# Robot interface (reBot B601, 6-DOF arm + parallel gripper)

You control the arm only through the CLI below. The server holds state between commands (persistent scene,
persistent robot). There is no reset and no undo.

## Calling convention

```
python3 robot_client.py . <command> ['<json-args>']
```

Run from the session directory. One command at a time; each call blocks until the robot has finished it. The
response is one JSON object on stdout, always with an `"ok"` field, and an `"error_code"` when `ok` is false.

## Frames and units

- Poses are in the **robot base frame**: origin at the arm mount, x forward over the table, z up, metres.
  The table surface is at z = 0.
- Joints are in degrees, in the order shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_yaw, wrist_roll.
- Quaternions are scalar first: `{"w","x","y","z"}`.
- Tool frame: origin at the **grasp point** between the finger pads, **+z out of the fingers**, y the jaw axis
  (the fingers close along it). Rotation `{"w":0,"x":1,"y":0,"z":0}` points the tool straight down with the jaw
  axis along base y. `state` also returns `tool_axis` and `jaw_axis` as unit vectors in the base frame.
- The pads are about 10 mm tall; with the tool straight down the fingertips touch the table when the grasp
  point is at z = 0.012.
- A single move may travel at most 0.25 m. Moves are straight lines at up to 0.05 m/s and 20 deg/s of tool
  rotation; joint moves run at up to 30 deg/s.
- Every move is checked completely before the arm starts. A refused move leaves the arm where it is:
  `IK_FAILED` (no joint solution somewhere along the line; the message says how far along), `JOINT_LIMIT`,
  `TABLE` (a link would go below the table), `TOO_FAR`.
- `SETTLE_MISS`: the move ran but the arm stopped away from the target, so something is in the way. The response
  carries the achieved `ee_pose`. Look again before the next action.
- The wrist cannot bend the tool past straight down toward the base. Tilting the tool forward (away from the
  base) is always possible and reaches farther and higher.

## Commands

| command | args (JSON) | effect / returns |
|---|---|---|
| `status` | none | rig, whether motion is enabled, number of captures |
| `state` | none | `joints_deg`, `ee_pose`, `tool_axis`, `jaw_axis`, `gripper_fraction`, `gripper_width_m`, `torque_nm` per motor |
| `frames` | `{"cams":["wrist","top"],"depth":true}` (both optional) | saves `frames/NNNN_<cam>.png`, `frames/NNNN_wrist_depth.npy` (float32 metres, 0 = invalid), `frames/NNNN_calib.json`; returns the paths and the capture number |
| `deproject` | `{"capture":N,"cam":"wrist","u":<px>,"v":<px>}` | base-frame 3D point of that pixel from the wrist depth (5x5 median). With `"plane_z":<m>` the pixel ray is intersected with the horizontal plane z = plane_z instead; this is the only option for `top` |
| `move_ee` | `{"position":{"x","y","z"},"rotation":{"w","x","y","z"}}` | straight line to that tool pose; returns the achieved `ee_pose` and `target_error_mm` |
| `move_delta` | `{"dpos":[dx,dy,dz],"drot_deg":[rx,ry,rz]}` (either optional) | relative straight-line move; the rotation is about the BASE axes, applied on top of the current rotation |
| `move_joints` | `{"joints":[6 angles in degrees]}` | joint-space move |
| `home` | none | joint-space move to the observe posture: tool at (0.18, 0, 0.30), tilted 45 deg forward, wrist camera overlooking the table |
| `gripper` | `{"action":"open"\|"close"\|<fraction 0..1>}` | returns `fraction` (0 closed, 1 open) and `width_m`. `close` stops on contact: a clearly nonzero fraction after `close` means something is held |

## Cameras

- `wrist`: 640 x 480 RGB-D on the hand, moves with the arm. Its lower edge shows the gripper.
- `top`: 1280 x 960 RGB, fixed above the table, no depth. The arm base is at the top of the image.

`frames/NNNN_calib.json` holds, per camera, `intrinsics` (3x3 K), `pose` (camera position and orientation in the
base frame at capture time; camera z forward, x right, y down) and `image_size`, plus `_meta` with the joints,
`ee_pose` and gripper fraction at that instant. For a base-frame point X: `Xc = R^T (X - t)`,
pixel = `K @ (Xc / Xc[2])`. `deproject` is the inverse.
