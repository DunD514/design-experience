import pybullet as p
import pybullet_data
import time

# ==========================
# Start PyBullet
# ==========================

physicsClient = p.connect(p.GUI)

p.setAdditionalSearchPath(pybullet_data.getDataPath())

p.setGravity(0, 0, -9.81)

# ==========================
# Load Environment
# ==========================

plane = p.loadURDF("plane.urdf")

robot = p.loadURDF(
    "robot.urdf",
    basePosition=[0,0,0.2],
    useFixedBase=False
)

# ==========================
# Print Joint Information
# ==========================

print("\n===== JOINT LIST =====")

num_joints = p.getNumJoints(robot)

for i in range(num_joints):
    joint_name = p.getJointInfo(robot, i)[1].decode()
    print(f"{i} -> {joint_name}")

print("======================\n")

# ==========================
# Create Sliders
# ==========================

joint1_slider = p.addUserDebugParameter(
    "Joint1",
    -3.14,
    3.14,
    0
)

joint2_slider = p.addUserDebugParameter(
    "Joint2",
    -1.57,
    1.57,
    0
)

joint3_slider = p.addUserDebugParameter(
    "Joint3",
    -1.57,
    1.57,
    0
)

joint4_slider = p.addUserDebugParameter(
    "Joint4",
    -1.57,
    1.57,
    0
)

# ==========================
# Main Loop
# ==========================

while True:

    # Read slider values

    j1 = p.readUserDebugParameter(joint1_slider)
    j2 = p.readUserDebugParameter(joint2_slider)
    j3 = p.readUserDebugParameter(joint3_slider)
    j4 = p.readUserDebugParameter(joint4_slider)

    # Control joints

    p.setJointMotorControl2(
        robot,
        7,
        p.POSITION_CONTROL,
        targetPosition=j1,
        force=100
    )

    p.setJointMotorControl2(
        robot,
        8,
        p.POSITION_CONTROL,
        targetPosition=j2,
        force=100
    )

    p.setJointMotorControl2(
        robot,
        9,
        p.POSITION_CONTROL,
        targetPosition=j3,
        force=100
    )

    p.setJointMotorControl2(
        robot,
        10,
        p.POSITION_CONTROL,
        targetPosition=j4,
        force=100
    )

    p.stepSimulation()

    time.sleep(1 / 240)