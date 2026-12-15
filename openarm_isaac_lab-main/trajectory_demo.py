import json
import time
import urllib.request
import urllib.error

API_URL = "http://127.0.0.1:8000/api/joints/target"

JOINTS = [
    "openarm_joint1",
    "openarm_joint2",
    "openarm_joint3",
    "openarm_joint4",
    "openarm_joint5",
    "openarm_joint6",
    "openarm_joint7",
]

HOME = [80, 0, -45, 90, 0, 0, 0]
POSE_A = [85, 10, -35, 95, 5, 5, 0]
POSE_B = [90, 0, -25, 100, 0, -5, 5]

CONTROL_HZ = 10
SEGMENT_DURATION = 5.0
HOLD_SECONDS = 1.0
CYCLES = 2


def send_joint_target(joint, angle):
    payload = {
        "joint": joint,
        "angle_deg": float(angle),
    }

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        API_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=3) as response:
            result = json.loads(response.read().decode("utf-8"))

        if not result.get("ok"):
            raise RuntimeError(f"Target rejected: {result}")

    except urllib.error.URLError as exc:
        raise RuntimeError(f"API connection failed: {exc}") from exc


def send_pose(pose):
    for joint, angle in zip(JOINTS, pose):
        send_joint_target(joint, angle)


def smoothstep(t):
    return 3 * t * t - 2 * t * t * t


def move_smoothly(start_pose, target_pose):
    steps = max(2, int(CONTROL_HZ * SEGMENT_DURATION))
    interval = 1.0 / CONTROL_HZ

    print(f"Moving to: {target_pose}")

    for step in range(1, steps + 1):
        frame_start = time.monotonic()

        t = step / steps
        alpha = smoothstep(t)

        current_pose = [
            start + (target - start) * alpha
            for start, target in zip(start_pose, target_pose)
        ]

        send_pose(current_pose)

        elapsed = time.monotonic() - frame_start
        time.sleep(max(0, interval - elapsed))

    print("Segment completed.")


def main():
    print("OpenArm trajectory started.")
    print("Press Ctrl+C to stop sending targets.")

    current_pose = HOME.copy()

    try:
        for cycle in range(CYCLES):
            print(f"Cycle {cycle + 1}/{CYCLES}")

            for target_pose in [POSE_A, POSE_B, HOME]:
                move_smoothly(current_pose, target_pose)
                current_pose = target_pose.copy()
                time.sleep(HOLD_SECONDS)

        print("Trajectory completed.")

    except KeyboardInterrupt:
        print("Trajectory stopped.")

    except Exception as exc:
        print(f"Trajectory error: {exc}")


if __name__ == "__main__":
    main()
