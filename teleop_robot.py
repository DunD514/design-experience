import pybullet as p
import pybullet_data
import time

# ====================================
# Start PyBullet
# ====================================

physicsClient = p.connect(p.GUI)

p.setAdditionalSearchPath(pybullet_data.getDataPath())

p.setGravity(0, 0, -9.81)

# ====================================
# Environment
# ====================================

p.loadURDF("plane.urdf")

robot = p.loadURDF(
    "robot.urdf",
    basePosition=[0, 0, 0.2],
    useFixedBase=False
)

# ====================================
# Camera Setup
# ====================================

p.resetDebugVisualizerCamera(
    cameraDistance=2,
    cameraYaw=45,
    cameraPitch=-30,
    cameraTargetPosition=[0, 0, 0]
)

print("Controls:")
print("W = Forward")
print("S = Backward")
print("A = Turn Left")
print("D = Turn Right")

# ====================================
# Main Loop
# ====================================

move_speed = 0.02
turn_speed = 0.05

while True:

    keys = p.getKeyboardEvents()

    pos, orn = p.getBasePositionAndOrientation(robot)

    euler = p.getEulerFromQuaternion(orn)

    x = pos[0]
    y = pos[1]
    z = pos[2]

    yaw = euler[2]

    # Forward
    if ord('w') in keys:
        x += move_speed * __import__("math").cos(yaw)
        y += move_speed * __import__("math").sin(yaw)

    # Backward
    if ord('s') in keys:
        x -= move_speed * __import__("math").cos(yaw)
        y -= move_speed * __import__("math").sin(yaw)

    # Rotate Left
    if ord('a') in keys:
        yaw += turn_speed

    # Rotate Right
    if ord('d') in keys:
        yaw -= turn_speed

    new_orn = p.getQuaternionFromEuler(
        [0, 0, yaw]
    )

    p.resetBasePositionAndOrientation(
        robot,
        [x, y, z],
        new_orn
    )

    p.stepSimulation()

    time.sleep(1 / 240)