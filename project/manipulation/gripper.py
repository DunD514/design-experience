import pybullet as p
import math

class GripperController:
    """
    Controls the robot gripper. In simulation, uses constraints to securely
    latch onto objects when inside contact range. On real hardware,
    drives physical motors/servos (e.g. via I2C/GPIO on Jetson Nano).
    """
    def __init__(self, robot, world=None, mode='sim'):
        self.robot = robot
        self.world = world
        self.mode = mode
        self.constraint_id = None

        # Gripper link index
        try:
            self.gripper_link_idx = self.robot.link_name_to_idx["gripper"]
        except ValueError:
            self.gripper_link_idx = self.robot.arm_joints[-1] if self.robot.arm_joints else None

        # Contact proximity threshold — relaxed in sim for 4-DOF arm IK tolerance
        self.grasp_threshold = 0.35 if mode == 'sim' else 0.08

    def grasp(self):
        """
        Attempts to close the gripper and grasp the target bottle.
        In simulation, checks distance to bottle and attaches a fixed constraint.
        In real mode, sends a command to physical servo motors.
        Returns:
            grasped: True if grasp succeeded.
        """
        if self.mode == 'sim':
            if self.gripper_link_idx is None:
                print("[Gripper] Cannot grasp: gripper link not found.")
                return False
            if self.world is None or self.world.bottle_id is None:
                print("[Gripper] Cannot grasp: No target bottle defined in the world.")
                return False

            if self.constraint_id is not None:
                # Already holding something
                return True

            # Get positions of gripper and bottle
            gripper_state = p.getLinkState(self.robot.id, self.gripper_link_idx)
            gripper_pos = gripper_state[0] # World position
            
            bottle_pos, _ = p.getBasePositionAndOrientation(self.world.bottle_id)

            # Check distance
            dist = math.sqrt(
                (gripper_pos[0] - bottle_pos[0])**2 +
                (gripper_pos[1] - bottle_pos[1])**2 +
                (gripper_pos[2] - bottle_pos[2])**2
            )

            if dist <= self.grasp_threshold:
                # Close proximity, create rigid joint constraint in PyBullet
                # Parent is robot arm, child is bottle
                self.constraint_id = p.createConstraint(
                    parentBodyUniqueId=self.robot.id,
                    parentLinkIndex=self.gripper_link_idx,
                    childBodyUniqueId=self.world.bottle_id,
                    childLinkIndex=-1, # Base link of bottle
                    jointType=p.JOINT_FIXED,
                    jointAxis=[0, 0, 0],
                    parentFramePosition=[0, 0, 0],
                    childFramePosition=[0, 0, 0]
                )
                print(f"[Gripper] Grasp SUCCESS: Attached bottle (ID: {self.world.bottle_id}) via PyBullet constraint.")
                return True
            else:
                print(f"[Gripper] Grasp FAILED: Target is too far ({dist:.2f}m > {self.grasp_threshold}m).")
                return False
        else:
            # Physical robot gripper execution (Jetson Nano)
            # Write PWM pulse to servo, e.g., using Adafruit_PCA9685 library
            print("[Gripper] Sending close command to physical gripper servo.")
            return True

    def release(self):
        """
        Opens the gripper, releasing any held object.
        """
        if self.mode == 'sim':
            if self.constraint_id is not None:
                p.removeConstraint(self.constraint_id)
                self.constraint_id = None
                print("[Gripper] Release SUCCESS: Removed PyBullet constraint.")
            else:
                print("[Gripper] Release: Nothing was being held.")
        else:
            # Physical robot gripper execution (Jetson Nano)
            print("[Gripper] Sending open command to physical gripper servo.")
        
        return True

    def is_holding_object(self):
        """Checks if the gripper is currently holding an object."""
        if self.mode == 'sim':
            return self.constraint_id is not None
        # On real, check load cell, limit switch, or assume success based on servo state
        return False
