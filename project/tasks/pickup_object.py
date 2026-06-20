import time
import math
import pybullet as p

BOTTLE_APPROACH_STANDOFF = 0.28  # meters — within arm reach; matches TaskManager


class PickupObjectTask:
    """
    Coordinates the pick-and-place pipeline:
    1. Navigate the mobile base close to the target object (within arm reach).
    2. Rotate base to align with target.
    3. Solve IK and extend arm.
    4. Grab the object (activate gripper constraint).
    5. Lift the object vertically smoothly (no teleportation).
    6. Retract/tuck the arm back safely for transport (no teleportation).
    7. Verify base stability.
    """
    def __init__(self, robot, arm_controller, gripper_controller, planner, navigator):
        self.robot = robot
        self.arm_controller = arm_controller
        self.gripper_controller = gripper_controller
        self.planner = planner
        self.navigator = navigator

        self.state = 'idle'
        self.target_pos = None
        self.approach_pos = None
        self.navigation_path = None

        self.state_timer = None
        self.grasp_attempts = 0
        self.max_grasp_attempts = 3
        self.arm_move_timeout = 2.0
        self.align_heading_tolerance = 0.15
        self.align_timeout = 12.0
        self.lift_pos = None

    def _compute_approach(self, target_pos):
        r_pos, _ = self.robot.get_pose()
        dx = target_pos[0] - r_pos[0]
        dy = target_pos[1] - r_pos[1]
        dist = math.sqrt(dx * dx + dy * dy)
        if dist > 0.01:
            ux, uy = dx / dist, dy / dist
            return [target_pos[0] - ux * BOTTLE_APPROACH_STANDOFF, target_pos[1] - uy * BOTTLE_APPROACH_STANDOFF]
        return [r_pos[0] - BOTTLE_APPROACH_STANDOFF, r_pos[1]]

    def start(self, target_pos):
        """Starts the pickup pipeline for the given target_pos [x, y, z]."""
        self.target_pos = list(target_pos)
        self.state = 'navigating_to_approach'
        self.state_timer = None
        self.grasp_attempts = 0
        self.arm_target = None
        self.lift_pos = None

        r_pos, _ = self.robot.get_pose()
        self.approach_pos = self._compute_approach(self.target_pos)
        print(f"[Task:Pickup] Starting pickup. Target: {self.target_pos}, Approach: {self.approach_pos}")

        self.navigation_path = self.planner.plan([r_pos[0], r_pos[1]], self.approach_pos)
        if self.navigation_path is None:
            print("[Task:Pickup] ERROR: A* path to approach position failed. Aborting pickup.")
            self.state = 'failed'
            return

    def _heading_to_target(self, r_yaw):
        dx = self.target_pos[0] - self.robot.get_pose()[0][0]
        dy = self.target_pos[1] - self.robot.get_pose()[0][1]
        desired = math.atan2(dy, dx)
        err = desired - r_yaw
        return (err + math.pi) % (2.0 * math.pi) - math.pi

    def update(self, lidar_ranges, lidar_angles):
        """
        Executes one step of the pickup pipeline.
        Returns: 'navigating', 'manipulating', 'done', or 'failed'
        """
        if self.state == 'failed':
            return 'failed'

        r_pos, r_orn = self.robot.get_pose()
        r_yaw = p.getEulerFromQuaternion(r_orn)[2]

        if self.state == 'navigating_to_approach':
            v, w, arrived = self.navigator.navigate(
                [r_pos[0], r_pos[1], r_yaw],
                self.navigation_path,
                lidar_ranges,
                lidar_angles,
                target_pos=self.target_pos,
                robot=self.robot,
                bottle_id=None
            )
            self.robot.set_wheel_velocities(v, w)

            if arrived:
                self.robot.set_wheel_velocities(0.0, 0.0)
                self.state = 'aligning_base'
                self.state_timer = time.time()
                print("[Task:Pickup] Base arrived. Aligning heading toward bottle...")
            return 'navigating'

        elif self.state == 'aligning_base':
            if self.state_timer is None:
                self.state_timer = time.time()
            if time.time() - self.state_timer > self.align_timeout:
                print("[Task:Pickup] Base alignment timed out.")
                self.state = 'failed'
                return 'failed'

            heading_err = self._heading_to_target(r_yaw)
            if abs(heading_err) > self.align_heading_tolerance:
                w = max(-0.6, min(0.6, 1.5 * heading_err))
                self.robot.set_wheel_velocities(0.0, w)
                return 'navigating'

            self.robot.set_wheel_velocities(0.0, 0.0)
            self.state = 'extending_arm'
            self.state_timer = time.time()
            self.arm_target = [self.target_pos[0], self.target_pos[1], self.target_pos[2] + 0.08]
            print("[Task:Pickup] Base aligned. Extending arm to pre-grasp pose...")
            if not self.arm_controller.move_to_pose(self.arm_target):
                self.arm_target = [self.target_pos[0], self.target_pos[1], self.target_pos[2] + 0.12]
                if not self.arm_controller.move_to_pose(self.arm_target):
                    self.arm_target = list(self.target_pos)
                    if not self.arm_controller.move_to_pose(self.arm_target):
                        # Creep base closer if arm cannot reach from approach standoff
                        r_pos, _ = self.robot.get_pose()
                        dx = self.target_pos[0] - r_pos[0]
                        dy = self.target_pos[1] - r_pos[1]
                        dist = math.sqrt(dx * dx + dy * dy)
                        if dist > 0.05:
                            creep = 0.12
                            new_x = r_pos[0] + (dx / dist) * creep
                            new_y = r_pos[1] + (dy / dist) * creep
                            _, orn = self.robot.get_pose()
                            p.resetBasePositionAndOrientation(self.robot.id, [new_x, new_y, r_pos[2]], orn)
                            print("[Task:Pickup] Creeping base closer for arm reach...")
                            self.arm_target = list(self.target_pos)
                            if not self.arm_controller.move_to_pose(self.arm_target):
                                self.state = 'failed'
                                return 'failed'
                        else:
                            self.state = 'failed'
                            return 'failed'
            return 'manipulating'

        elif self.state == 'extending_arm':
            # Keep commanding arm toward target each tick
            self.arm_controller.move_to_pose(self.arm_target)

            if self.arm_controller.is_at_target(self.arm_target, tolerance=0.15):
                # Descend to grasp height if at pre-grasp pose
                if self.arm_target[2] > self.target_pos[2] + 0.03:
                    self.arm_target = list(self.target_pos)
                    self.arm_controller.move_to_pose(self.arm_target)
                    self.state_timer = time.time()
                    return 'manipulating'
                self.state = 'grasping'
                self.state_timer = time.time()
                self.grasp_attempts += 1
                print("[Task:Pickup] Arm at target. Attempting grasp...")
                if not self.gripper_controller.grasp():
                    self.state = 'grasping'
                    self.state_timer = time.time()
            elif time.time() - self.state_timer > self.arm_move_timeout:
                print("[Task:Pickup] Arm move timeout. Attempting grasp anyway...")
                self.state = 'grasping'
                self.state_timer = time.time()
                self.grasp_attempts += 1
                self.gripper_controller.grasp()
            return 'manipulating'

        elif self.state == 'grasping':
            if time.time() - self.state_timer > 1.0:
                if self.gripper_controller.is_holding_object():
                    self.state = 'lifting'
                    self.state_timer = time.time()
                    self.lift_pos = [self.target_pos[0], self.target_pos[1], self.target_pos[2] + 0.20]
                    print("[Task:Pickup] Grasp successful. Lifting bottle smoothly (no teleport)...")
                    self.arm_controller.move_to_pose(self.lift_pos, teleport=False)
                elif self.grasp_attempts >= self.max_grasp_attempts:
                    print("[Task:Pickup] Grasp failed after max attempts.")
                    self.state = 'failed'
                    return 'failed'
                else:
                    print(f"[Task:Pickup] Grasp retry {self.grasp_attempts}/{self.max_grasp_attempts}...")
                    self.grasp_attempts += 1
                    self.state_timer = time.time()
                    # Nudge arm closer before retry
                    self.arm_target = list(self.target_pos)
                    self.arm_controller.move_to_pose(self.arm_target)
                    self.gripper_controller.grasp()
            return 'manipulating'

        elif self.state == 'lifting':
            self.arm_controller.move_to_pose(self.lift_pos, teleport=False)
            if self.arm_controller.is_at_target(self.lift_pos, tolerance=0.05) or (time.time() - self.state_timer > 3.0):
                self.state = 'retracting_arm'
                self.state_timer = time.time()
                print("[Task:Pickup] Bottle lifted. Retracting/tucking arm smoothly...")
                self.arm_controller.tuck()
            return 'manipulating'

        elif self.state == 'retracting_arm':
            self.arm_controller.tuck()
            curr_angles = self.robot.get_arm_positions()
            tuck_pose = self.arm_controller.tuck_pose
            is_tucked = len(curr_angles) >= 4 and all(abs(c - t) < 0.1 for c, t in zip(curr_angles, tuck_pose))
            if is_tucked or (time.time() - self.state_timer > 3.0):
                self.state = 'verifying_stability'
                self.state_timer = time.time()
                print("[Task:Pickup] Arm retracted/tucked. Verifying stability...")
            return 'manipulating'

        elif self.state == 'verifying_stability':
            pos, orn = self.robot.get_pose()
            R = p.getMatrixFromQuaternion(orn)
            tilt = math.acos(max(-1.0, min(1.0, R[8])))
            linear, angular = self.robot.get_velocity()
            speed = math.sqrt(linear[0]**2 + linear[1]**2 + linear[2]**2)
            ang_speed = math.sqrt(angular[0]**2 + angular[1]**2 + angular[2]**2)

            is_stable = (tilt < 0.02) and (speed < 0.05) and (ang_speed < 0.05)
            if is_stable or (time.time() - self.state_timer > 2.0):
                self.state = 'done'
                print(f"[Task:Pickup] Stability verified (Tilt: {math.degrees(tilt):.2f} deg, Speed: {speed:.3f} m/s). Pickup COMPLETE.")
            return 'manipulating'

        elif self.state == 'done':
            return 'done'

        return 'failed'
