
import omni
import omni.kit.app
from pxr import UsdPhysics
import math
import time

# ==========================================
# OpenArm 7-DOF Smooth Motion Controller
# ==========================================

stage = omni.usd.get_context().get_stage()
app = omni.kit.app.get_app()

JOINT_PATHS = [
    f"/openarm/joints/openarm_joint{i}"
    for i in range(1, 8)
]

# Motion configuration
START_ANGLES = [0.0] * 7

TARGET_ANGLES = [
    20.0,
    -20.0,
    30.0,
    20.0,
    15.0,
    -30.0,
    10.0
]

MOTION_DURATION = 2.0

# ==========================================
# Find joint drives
# ==========================================

drives = []

for path in JOINT_PATHS:
    prim = stage.GetPrimAtPath(path)

    if not prim.IsValid():
        raise RuntimeError(f"Joint not found: {path}")

    drive = UsdPhysics.DriveAPI.Get(prim, "angular")

    if not drive:
        raise RuntimeError(f"Angular drive not found: {path}")

    drives.append(drive)

# ==========================================
# Smooth interpolation
# ==========================================

def smooth_step(t):
    return 3.0 * t * t - 2.0 * t * t * t


def set_joint_targets(angles):
    for drive, angle in zip(drives, angles):
        drive.GetTargetPositionAttr().Set(float(angle))


# ==========================================
# Motion execution
# ==========================================

def move_joints(target_angles, duration):
    if len(target_angles) != 7:
        raise ValueError("Exactly 7 target angles are required.")

    if duration <= 0:
        raise ValueError("Duration must be greater than zero.")

    start_angles = list(START_ANGLES)
    target_angles = [float(x) for x in target_angles]

    start_time = time.monotonic()

    print("========================================")
    print("OPENARM MOTION STARTED")
    print("Start:", start_angles)
    print("Target:", target_angles)
    print("Duration:", duration, "seconds")
    print("========================================")

    def update_motion(event):
        elapsed = time.monotonic() - start_time
        progress = min(elapsed / duration, 1.0)
        factor = smooth_step(progress)

        current_angles = [
            start + (target - start) * factor
            for start, target in zip(start_angles, target_angles)
        ]

        set_joint_targets(current_angles)

        if progress >= 1.0:
            set_joint_targets(target_angles)
            subscription = motion_subscription[0]
            subscription.unsubscribe()
            motion_subscription[0] = None

            print("========================================")
            print("OPENARM MOTION COMPLETED")
            print("Final angles:", target_angles)
            print("========================================")

    motion_subscription = [
        app.get_update_event_stream().create_subscription_to_pop(
            update_motion,
            name="OpenArmSmoothMotion"
        )
    ]


# ==========================================
# Start motion
# ==========================================

move_joints(TARGET_ANGLES, MOTION_DURATION)

