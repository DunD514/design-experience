import pybullet as p

class InverseKinematicsSolver:
    """
    Solves inverse kinematics for the 4-DOF robot arm to place the gripper
    at a target 3D coordinate in the world.
    """
    MAX_GRIPPER_ERROR = 0.30  # meters — sim arm has limited DOF; grasp verifies proximity

    def __init__(self, robot):
        self.robot = robot

        try:
            self.gripper_link_idx = self.robot.link_name_to_idx["gripper"]
        except (KeyError, ValueError):
            self.gripper_link_idx = self.robot.arm_joints[-1] if self.robot.arm_joints else None

        self.movable_joints = []
        self.parse_movable_joints()

    def parse_movable_joints(self):
        if self.robot.id is None:
            return
        for i in range(p.getNumJoints(self.robot.id)):
            info = p.getJointInfo(self.robot.id, i)
            if info[2] != p.JOINT_FIXED:
                self.movable_joints.append(i)

    def _gripper_error(self, target_position):
        if self.gripper_link_idx is None:
            return float('inf')
        gp = p.getLinkState(self.robot.id, self.gripper_link_idx)[0]
        dx = gp[0] - target_position[0]
        dy = gp[1] - target_position[1]
        dz = gp[2] - target_position[2]
        return (dx * dx + dy * dy + dz * dz) ** 0.5

    def solve(self, target_position, target_orientation=None):
        if self.robot.id is None or self.gripper_link_idx is None:
            return None

        if not self.movable_joints:
            self.parse_movable_joints()

        ik_kwargs = dict(
            bodyUniqueId=self.robot.id,
            endEffectorLinkIndex=self.gripper_link_idx,
            targetPosition=target_position,
            maxNumIterations=150,
            residualThreshold=1e-4,
        )
        if target_orientation is not None:
            ik_kwargs['targetOrientation'] = target_orientation

        ik_results = p.calculateInverseKinematics(**ik_kwargs)

        arm_angles = []
        for joint_idx in self.robot.arm_joints:
            if joint_idx not in self.movable_joints:
                return None
            idx_in_ik = self.movable_joints.index(joint_idx)
            if idx_in_ik >= len(ik_results):
                return None
            arm_angles.append(ik_results[idx_in_ik])

        saved = [(j, p.getJointState(self.robot.id, j)[0], p.getJointState(self.robot.id, j)[1])
                 for j in self.robot.arm_joints]
        for i, joint_idx in enumerate(self.robot.arm_joints):
            p.resetJointState(self.robot.id, joint_idx, arm_angles[i])

        error = self._gripper_error(target_position)

        for joint_idx, pos, vel in saved:
            p.resetJointState(self.robot.id, joint_idx, pos, vel)

        if error > self.MAX_GRIPPER_ERROR:
            print(f"[IK] Rejected: gripper error {error:.3f}m > {self.MAX_GRIPPER_ERROR}m")
            return None

        return arm_angles
