# OpenArm collision-aware RRT demos

## Convex-hull pick/place progression

Run `collision_aware_pick_place_rrt.py` in Isaac Sim's Script Editor with the
grasp demo scene loaded, then press Play. It builds convex hulls from the USD
collision meshes and plans each segment: pregrasp, grasp, lift, place, retreat,
and home. Table, cube, and any configured dynamic obstacle bounds are refreshed
before each segment; a detected obstacle move pauses the arm and replans from
the measured joint state. The carried cube is represented by a box hull attached
to link7 during lift/transfer. The cube prim itself is not treated as a static
obstacle while attached.

This script requires `scipy.spatial.ConvexHull` in Isaac Sim's Python runtime.
Dense mesh hulls are limited to a bounded set of face and edge SAT axes so
collision checks do not allocate an unbounded edge-pair matrix. This keeps
checks conservative but may report extra collisions for complex meshes.
To monitor additional moving obstacles, add their USD prim paths to
`EXTRA_DYNAMIC_OBSTACLE_PATHS` near the top of the script. Convex hulls fill in
concavities in each collision mesh, so they can still produce conservative
false positives; validate the path in the simulator before changing the scene
or increasing speed.

### Moving obstacle replan check

With the grasp demo scene loaded and the timeline stopped, run
`moving_obstacle_replan_setup.py` in the Script Editor, then run
`collision_aware_pick_place_rrt.py`, then press Play. The setup adds a small
red collision cube and waits until the `place` segment starts. It moves the
cube onto the PREGRASP-to-PLACE transfer corridor, then returns it outside the
workspace after placement and before retreat. The pick/place script registers
that prim automatically. Expect `Obstacle moved ... replanning from measured
joints.` and a detour if the cube blocks the current route. The setup reads the
sequence phase from a uniquely named `builtins` state handle instead of
relying on a guessed startup delay.

### Static obstacle avoidance check

With the timeline stopped, run `static_obstacle_avoidance_setup.py` in the
Script Editor, then load `collision_aware_pick_place_rrt.py` and press Play.
The red cube is fixed at its configured pose before Play and the setup script
does not move it. Its test pose is centered near the carried cube's lift-to-
place transfer corridor, away from the earlier HOME-to-PREGRASP approach.
This isolates the place segment more effectively than the previous test pose.
The setup clears any old viewport transform ops and verifies the resulting
world-space center before printing READY; the planner's `dynamic_0 AABB` should
be approximately `(0.0876, 0.1125, 0.4752)` to `(0.1076, 0.1325, 0.4952)`.
This candidate was derived from an intermediate attached-cube hull on the
actual PREGRASP-to-PLACE joint-space edge. The earlier Cartesian midpoint was
not on that modeled sweep. The obstacle is 2 cm across and joint-space edges
are sampled at 0.010 rad intervals.

A successful avoidance check must show all of the following in the log:

1. The `place` segment is planned while `dynamic_0` is at the configured static
   pose.
2. The direct reference corridor is rejected and RRT-Connect reports a path
   with more than 2 waypoints and a nonzero iteration count.
3. The place segment reaches its target and the complete pick/place sequence
   finishes. `0 RRT iterations` means the route was not forced to detour; a
   tracking fault means the simulated robot was blocked despite the planner's
   collision model and is not a successful avoidance result.

## Code-only alternative (no Lula editor)

Run `code_only_collision_rrt.py` in Isaac Sim's Script Editor with the grasp
demo scene loaded, then press Play. The script reads the URDF joint tree,
builds sphere/capsule approximations from the collision meshes in the loaded
OpenArm USD, reads the table and cube bounds, and plans a joint-space RRT path
to the validated PREGRASP pose. It checks the path against the table, cube,
and non-adjacent arm links. It does not require
`openarm_robot_description.yaml` or any hand-created sphere previews.

The code-only planner still uses `openarm.urdf` for joint origins, axes, and
limits. Set `OPENARM_URDF_PATH` before launching Isaac Sim to use a different
URDF path. Collision geometry is conservatively approximated from USD
collision-mesh bounds, so this is a learning/demo planner, not a certified
collision-safety system. It can report false positives or miss details that
require triangle-level collision checking.

The original Lula-based workflow remains below for comparison.

This directory contains an isolated Lula RRT reach demo. It plans a Cartesian
tool move around the table and cube collision geometry, while Lula checks the
OpenArm collision spheres and self-collision pairs from the robot description.

The OpenArm USD is already in the repository at
`openarm_isaac_lab-main/source/openarm/openarm/tasks/manager_based/openarm_manipulation/usds/openarm_unimanual/openarm_unimanual.usd`.
The Isaac Lab config at
`openarm_isaac_lab-main/source/openarm/openarm/tasks/manager_based/openarm_manipulation/assets/openarm_unimanual.py`
has the seven joint names, a default pose, and drive limits. The reach task
config also has the joint position limits. These are useful model inputs, but
they are not Lula's planner files.

`openarm_rrt_config.yaml` is now included for the seven-DOF arm. It follows
the planner schema bundled with this workstation's Isaac Sim 4.5 installation;
the task-space bounds and sampling weights are initial values that should be
checked against the loaded stage.

Generate the remaining two files from the same OpenArm USD used by the scene:

1. Open the OpenArm USD in Isaac Sim and use **File > Export to URDF**. Set the
   root prim to `/openarm`, save the result here as `openarm.urdf`, and verify
   it contains `openarm_joint1` through `openarm_joint7` and the
   `openarm_link7` frame. Keep any exported mesh directory beside the URDF.
2. Open **Tools > Robotics > Lula Robot Description Editor**, select the
   articulation at `/openarm`, mark the seven arm joints Active, and set both
   finger joints Fixed at the open position (`0.044 m`). Add collision spheres
   over the arm links and fingers, review self-collision exclusions, then use
   **Export To File > Export to Lula Robot Description File** and save it here
   as `openarm_robot_description.yaml`.

The script resolves this workspace directory explicitly because Isaac Sim's
Script Editor can run a temporary copy from `/tmp/carb.*`. To use another
directory, set `OPENARM_LULA_CONFIG_DIR` before launching Isaac Sim:

- `openarm.urdf` (kinematics, joint limits, and the `openarm_link7` frame)
- `openarm_robot_description.yaml` (actuated joints, default configuration,
  collision spheres, and self-collision ignore pairs)
- `openarm_rrt_config.yaml` (RRT sampling parameters)

The Lula collision spheres are geometry-specific and should be reviewed in the
viewport. The USD obstacle boxes represent the table and cube, while the Lula
robot description represents the arm and gripper for planning. The script stops
with a preflight error until the URDF and robot description are present.

Export the current OpenArm USD (not a different OpenArm generation), run
`test/10_GRASP_DEMO_SCENE_CREATED.py`, then run
`collision_aware_rrt_demo.py` from Isaac Sim's Script Editor and press Play.
The demo plans from the measured tool pose to a nearby offset target and
executes the interpolated plan. It does not replace the pick/place controller.
