from isaaclab.app import AppLauncher

app_launcher = AppLauncher({"headless": True})

from source.openarm.openarm.tasks.manager_based.openarm_manipulation.assets.openarm_unimanual import OPEN_ARM_CFG

print("\n===== OPENARM CONFIG CHECK =====")
print("USD path:", OPEN_ARM_CFG.spawn.usd_path)

print("\n===== INITIAL JOINT POSITIONS =====")
for name, value in OPEN_ARM_CFG.init_state.joint_pos.items():
    print(f"{name}: {value}")

print("\n===== ACTUATORS =====")
for name, actuator in OPEN_ARM_CFG.actuators.items():
    print(f"\nActuator: {name}")
    print("Joint expressions:", actuator.joint_names_expr)
    print("Stiffness:", actuator.stiffness)
    print("Damping:", actuator.damping)

print("\n===== CONFIG IMPORT SUCCESS =====")

app_launcher.app.close()
