import pybullet as p
import os
import math

class Robot:
    """
    Represents the custom mobile manipulator robot in PyBullet.
    Handles joint discovery, differential drive kinematics, arm joint control,
    and retrieving odometry and link poses.
    """
    def __init__(self, urdf_path=None, start_pos=[0.0, 0.0, 0.25], start_orn=[0.0, 0.0, 0.0, 1.0]):
        if urdf_path is None:
            # Look in parent directory of simulation/ (i.e. project parent dir)
            curr_dir = os.path.dirname(os.path.abspath(__file__))
            urdf_path = os.path.abspath(os.path.join(curr_dir, "../../robot.urdf"))
            
        self.urdf_path = urdf_path
        self.start_pos = start_pos
        self.start_orn = start_orn
        self.id = None
        
        # Joint maps
        self.joint_name_to_idx = {}
        self.wheel_joints = {
            'left': [],
            'right': []
        }
        self.arm_joints = []
        self.link_name_to_idx = {}

        # Physical parameters for differential drive
        self.wheel_radius = 0.05
        self.wheel_track = 0.30 # distance between left and right wheels
        self.wheel_force = 200.0 # motor force limit

    def load(self):
        """Loads the robot URDF and parses its joint and link index configurations."""
        if not os.path.exists(self.urdf_path):
            raise FileNotFoundError(f"Robot URDF file not found at {self.urdf_path}")

        self.id = p.loadURDF(
            self.urdf_path,
            basePosition=self.start_pos,
            baseOrientation=self.start_orn,
            useFixedBase=False
        )

        # Parse joints
        num_joints = p.getNumJoints(self.id)
        for i in range(num_joints):
            joint_info = p.getJointInfo(self.id, i)
            joint_idx = joint_info[0]
            joint_name = joint_info[1].decode('utf-8')
            link_name = joint_info[12].decode('utf-8')

            self.joint_name_to_idx[joint_name] = joint_idx
            self.link_name_to_idx[link_name] = joint_idx

            # Classify joints
            if 'wheel' in joint_name:
                # Disable the default joint motor constraint to allow velocity control
                p.setJointMotorControl2(self.id, joint_idx, p.VELOCITY_CONTROL, force=0)
                if '_fl' in joint_name or '_rl' in joint_name:
                    self.wheel_joints['left'].append(joint_idx)
                elif '_fr' in joint_name or '_rr' in joint_name:
                    self.wheel_joints['right'].append(joint_idx)
            elif joint_name.startswith('joint') and joint_info[2] == p.JOINT_REVOLUTE: # joint1, joint2, joint3, joint4
                self.arm_joints.append(joint_idx)

        # Sort arm joints so they are in sequential order (joint1, joint2, etc.)
        self.arm_joints.sort()

    def set_wheel_velocities(self, linear_vel, angular_vel):
        """
        Controls the mobile base using differential drive kinematics.
        linear_vel: Forward velocity (m/s)
        angular_vel: Rotational velocity (rad/s, positive is CCW/left turn)
        """
        if self.id is None:
            return

        # Kinematic calculation for left and right wheels linear velocity
        v_left = linear_vel - angular_vel * (self.wheel_track / 2.0)
        v_right = linear_vel + angular_vel * (self.wheel_track / 2.0)

        # Convert linear wheel velocities to angular wheel velocities (rad/s)
        # Negated because positive joint velocity rotates the URDF wheels backward.
        omega_left = -v_left / self.wheel_radius
        omega_right = -v_right / self.wheel_radius

        # Set velocities to the joints
        for joint_idx in self.wheel_joints['left']:
            p.setJointMotorControl2(
                self.id,
                joint_idx,
                p.VELOCITY_CONTROL,
                targetVelocity=omega_left,
                force=self.wheel_force
            )
        for joint_idx in self.wheel_joints['right']:
            p.setJointMotorControl2(
                self.id,
                joint_idx,
                p.VELOCITY_CONTROL,
                targetVelocity=omega_right,
                force=self.wheel_force
            )

    def set_arm_positions(self, target_angles):
        """
        Sets the position targets for the 4 revolute arm joints.
        target_angles: List of 4 angles (in radians) for joint1, joint2, joint3, joint4.
        """
        if self.id is None or len(target_angles) < len(self.arm_joints):
            return

        for idx, joint_idx in enumerate(self.arm_joints):
            p.setJointMotorControl2(
                self.id,
                joint_idx,
                p.POSITION_CONTROL,
                targetPosition=target_angles[idx],
                force=100.0
            )

    def get_arm_positions(self):
        """Gets current positions of the arm joints."""
        if self.id is None:
            return []
        positions = []
        for joint_idx in self.arm_joints:
            state = p.getJointState(self.id, joint_idx)
            positions.append(state[0])
        return positions

    def get_pose(self):
        """Returns the current [x, y, z] position and [x, y, z, w] orientation of the base."""
        if self.id is None:
            return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]
        pos, orn = p.getBasePositionAndOrientation(self.id)
        return list(pos), list(orn)

    def get_velocity(self):
        """Returns base linear velocity [vx, vy, vz] and angular velocity [wx, wy, wz]."""
        if self.id is None:
            return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        linear, angular = p.getBaseVelocity(self.id)
        return list(linear), list(angular)

    def get_link_pose(self, link_name):
        """
        Returns the [x, y, z] position and [x, y, z, w] orientation of a specific link.
        If link_name is base_link, returns base pose.
        """
        if link_name == "base_link":
            return self.get_pose()

        joint_idx = self.link_name_to_idx.get(link_name)
        if joint_idx is None:
            # Let's search if they matched the name exactly or partially
            for name, idx in self.link_name_to_idx.items():
                if link_name in name:
                    joint_idx = idx
                    break
            if joint_idx is None:
                raise ValueError(f"Link {link_name} not found in robot URDF.")

        # getLinkState returns world position and orientation of the link's frame center
        state = p.getLinkState(self.id, joint_idx, computeForwardKinematics=True)
        # state[0]: linkWorldPosition, state[1]: linkWorldOrientation
        return list(state[0]), list(state[1])
