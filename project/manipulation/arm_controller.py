import time
import math
import numpy as np

class ArmController:
    """
    Manages high-level control of the robot arm.
    Links the IK solver with joint actuators to move the end-effector (gripper)
    to target positions in space.
    """
    def __init__(self, robot, ik_solver):
        self.robot = robot
        self.ik_solver = ik_solver
        
        # Safe tuck position (neutral posture)
        self.tuck_pose = [0.0, -1.0, 1.2, 0.0]

    def tuck(self):
        """Moves the arm to a safe, folded tuck position for navigation."""
        self.robot.set_arm_positions(self.tuck_pose)

    def move_to_pose(self, target_pos, target_orn=None, teleport=True):
        """
        Solves IK and moves the arm to target_pos [x, y, z] in the world.
        Returns:
            success: True if a joint solution was found and sent.
        """
        target_angles = self.ik_solver.solve(target_pos, target_orn)
        if target_angles is not None:
            self.robot.set_arm_positions(target_angles)
            # In simulation, snap joints instantly so grasp can proceed without
            # waiting for slow position-control convergence (demo reliability).
            import pybullet as p
            if teleport and p.isConnected():
                for idx, joint_idx in enumerate(self.robot.arm_joints):
                    p.resetJointState(self.robot.id, joint_idx, target_angles[idx])
            return True
        return False

    def get_gripper_pose(self):
        """Returns the world position [x,y,z] and orientation [x,y,z,w] of the gripper."""
        try:
            return self.robot.get_link_pose("gripper")
        except ValueError:
            # Fallback to last arm joint pose
            last_joint = self.robot.arm_joints[-1] if self.robot.arm_joints else None
            if last_joint is not None:
                import pybullet as p
                state = p.getLinkState(self.robot.id, last_joint)
                return list(state[0]), list(state[1])
            return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]

    def is_at_target(self, target_pos, tolerance=0.03):
        """
        Checks if the gripper is close to the target world position.
        """
        gripper_pos, _ = self.get_gripper_pose()
        dist = math.sqrt(
            (gripper_pos[0] - target_pos[0])**2 +
            (gripper_pos[1] - target_pos[1])**2 +
            (gripper_pos[2] - target_pos[2])**2
        )
        return dist < tolerance
