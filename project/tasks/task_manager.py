import math


class TaskManager:
    """
    Central Coordinator / Finite State Machine for the robot.
    Integrates voice parser inputs, switches between tasks (find, pickup, navigate),
    and feeds sensor/camera data into active controllers.
    """
    def __init__(self, robot, find_task, pickup_task, arm_controller, gripper_controller, planner, navigator,
                 chain_pickup_after_find=False, chain_delivery_after_pickup=False):
        self.robot = robot
        self.find_task = find_task
        self.pickup_task = pickup_task
        self.arm_controller = arm_controller
        self.gripper_controller = gripper_controller
        self.planner = planner
        self.navigator = navigator

        # Demo mode: each voice command completes independently.
        # Full-mission mode: find -> pickup -> deliver (set both True).
        self.chain_pickup_after_find = chain_pickup_after_find
        self.chain_delivery_after_pickup = chain_delivery_after_pickup

        # Global states
        self.state = 'idle'
        self.pending_action = None  # action to run after find completes

        self.saved_bottle_pos = None
        self.home_pos = [0.0, 0.0]
        self.table_dropoff_pos = [2.0, -1.5]
        self.delivery_path = None
        self.bottle_nav_path = None
        self.bottle_approach_pos = None

    def _plan_or_fail(self, start_xy, goal_xy, label):
        path = self.planner.plan(start_xy, goal_xy)
        if path is None:
            print(f"[TaskManager] ERROR: A* failed to plan path for {label}. Aborting.")
            return None
        return path

    def _compute_bottle_approach(self, bottle_pos):
        r_pos, _ = self.robot.get_pose()
        dx = bottle_pos[0] - r_pos[0]
        dy = bottle_pos[1] - r_pos[1]
        dist = math.sqrt(dx * dx + dy * dy)
        if dist > 0.01:
            ux, uy = dx / dist, dy / dist
            return [bottle_pos[0] - ux * 0.28, bottle_pos[1] - uy * 0.28]
        return [r_pos[0] - 0.28, r_pos[1]]

    def _start_navigate_to_bottle(self):
        if self.saved_bottle_pos is None:
            print("[TaskManager] Bottle location unknown. Starting search first.")
            self.pending_action = 'navigate_bottle'
            self.state = 'finding'
            self.find_task.start()
            return

        r_pos, _ = self.robot.get_pose()
        self.bottle_approach_pos = self._compute_bottle_approach(self.saved_bottle_pos)
        print(f"[TaskManager] Planning navigation to bottle approach: {self.bottle_approach_pos}")
        self.bottle_nav_path = self._plan_or_fail(
            [r_pos[0], r_pos[1]], self.bottle_approach_pos, "bottle approach"
        )
        if self.bottle_nav_path is None:
            self.state = 'idle'
            return
        self.state = 'navigating_to_bottle'

    def _start_return_home(self):
        r_pos, _ = self.robot.get_pose()
        print(f"[TaskManager] Planning return to home: {self.home_pos}")
        self.delivery_path = self._plan_or_fail([r_pos[0], r_pos[1]], self.home_pos, "home")
        if self.delivery_path is None:
            self.state = 'idle'
            return
        self.state = 'returning_home'

    def handle_command(self, parsed_cmd):
        """
        Processes a parsed command structure.
        parsed_cmd: {'action': str, 'target': str, 'error': str|None}
        """
        action = parsed_cmd.get('action')
        target = parsed_cmd.get('target')
        error = parsed_cmd.get('error')

        if error:
            print(f"[TaskManager] Command rejected: {error}")
            return

        if action == 'stop':
            self.state = 'idle'
            self.pending_action = None
            self.robot.set_wheel_velocities(0.0, 0.0)
            print("[TaskManager] Emergency STOP. State reset to IDLE.")
            return

        if self.state != 'idle':
            print(f"[TaskManager] Busy! Cannot accept new command. Current state: '{self.state}'")
            return

        if action == 'find':
            self.pending_action = None
            self.state = 'finding'
            self.find_task.start()
            print("[TaskManager] Transitioned to state: FINDING")

        elif action == 'pickup':
            if self.saved_bottle_pos is not None:
                self.state = 'picking'
                self.pickup_task.start(self.saved_bottle_pos)
                print(f"[TaskManager] Transitioned to state: PICKING (saved location: {self.saved_bottle_pos})")
            else:
                print("[TaskManager] Bottle location unknown. Searching first, then picking up.")
                self.pending_action = 'pickup'
                self.state = 'finding'
                self.find_task.start()

        elif action == 'navigate':
            if target == 'bottle':
                self._start_navigate_to_bottle()
            elif target in ('table', 'home'):
                goal = self.table_dropoff_pos if target == 'table' else self.home_pos
                r_pos, _ = self.robot.get_pose()
                label = target
                print(f"[TaskManager] Planning navigation to {label}: {goal}")
                self.delivery_path = self._plan_or_fail([r_pos[0], r_pos[1]], goal, label)
                if self.delivery_path is None:
                    return
                self.state = 'delivering' if target == 'table' else 'returning_home'
            else:
                print(f"[TaskManager] Navigation target '{target}' unknown. Try: bottle, table, home.")

        elif action == 'return_home':
            self._start_return_home()

        elif action == 'tuck_arm':
            self.state = 'tucking'
            print("[TaskManager] Tucking arm...")
            self.arm_controller.tuck()
            self.state = 'idle'

        else:
            print(f"[TaskManager] Unrecognized command (action='{action}', target='{target}').")
            print("[TaskManager] Try: 'Find the bottle', 'Navigate to the bottle', "
                  "'Pick up the bottle', 'Return home'.")

    def step(self, lidar_ranges, lidar_angles, view_matrix, proj_matrix):
        """Executes one control loop tick based on current state."""
        if self.state == 'idle':
            self.robot.set_wheel_velocities(0.0, 0.0)

        elif self.state == 'finding':
            status, bottle_pos = self.find_task.update(view_matrix, proj_matrix)
            if status == 'found':
                self.saved_bottle_pos = bottle_pos
                print(f"[TaskManager] Bottle located at {bottle_pos}")

                if self.pending_action == 'pickup' or self.chain_pickup_after_find:
                    self.pending_action = None
                    self.state = 'picking'
                    self.pickup_task.start(self.saved_bottle_pos)
                    print("[TaskManager] Transitioning to state: PICKING")
                elif self.pending_action == 'navigate_bottle':
                    self.pending_action = None
                    self._start_navigate_to_bottle()
                else:
                    self.state = 'idle'
                    print("[TaskManager] Find complete. Returning to IDLE.")
            elif status == 'failed':
                self.pending_action = None
                self.state = 'idle'
                print("[TaskManager] Find task failed. Returning to IDLE.")

        elif self.state == 'navigating_to_bottle':
            r_pos, r_orn = self.robot.get_pose()
            import pybullet as p
            r_yaw = p.getEulerFromQuaternion(r_orn)[2]

            v, w, arrived = self.navigator.navigate(
                [r_pos[0], r_pos[1], r_yaw],
                self.bottle_nav_path,
                lidar_ranges,
                lidar_angles,
                target_pos=self.saved_bottle_pos,
                robot=self.robot,
                bottle_id=None
            )

            # Stability Controller
            R = p.getMatrixFromQuaternion(r_orn)
            tilt = math.acos(max(-1.0, min(1.0, R[8])))
            try:
                arm_base_pos, _ = self.robot.get_link_pose("arm_base")
                gripper_pos, _ = self.arm_controller.get_gripper_pose()
                arm_ext = math.sqrt(sum((g - b)**2 for g, b in zip(gripper_pos, arm_base_pos)))
            except:
                arm_ext = 0.0

            if tilt > 0.05 or arm_ext > 0.35:
                v, w = 0.0, 0.0
                if arm_ext > 0.35:
                    self.arm_controller.tuck()

            self.robot.set_wheel_velocities(v, w)

            if arrived:
                self.robot.set_wheel_velocities(0.0, 0.0)
                self.state = 'idle'
                print("[TaskManager] Arrived at bottle approach position. IDLE.")

        elif self.state == 'picking':
            status = self.pickup_task.update(lidar_ranges, lidar_angles)
            if status == 'done':
                if self.chain_delivery_after_pickup:
                    self.state = 'delivering'
                    r_pos, _ = self.robot.get_pose()
                    print(f"[TaskManager] Object picked up. Delivering to table: {self.table_dropoff_pos}")
                    self.delivery_path = self._plan_or_fail(
                        [r_pos[0], r_pos[1]], self.table_dropoff_pos, "table delivery"
                    )
                    if self.delivery_path is None:
                        self.state = 'idle'
                else:
                    self.state = 'idle'
                    print("[TaskManager] Pickup complete. Returning to IDLE.")
            elif status == 'failed':
                self.state = 'idle'
                print("[TaskManager] Pickup task failed. Returning to IDLE.")

        elif self.state == 'delivering':
            r_pos, r_orn = self.robot.get_pose()
            import pybullet as p
            r_yaw = p.getEulerFromQuaternion(r_orn)[2]

            bottle_pos = None
            bottle_id = None
            if self.gripper_controller.is_holding_object():
                if p.isConnected() and self.gripper_controller.world is not None:
                    bottle_id = self.gripper_controller.world.bottle_id
                    if bottle_id is not None:
                        bottle_pos, _ = p.getBasePositionAndOrientation(bottle_id)
            if bottle_pos is None:
                bottle_pos = self.saved_bottle_pos

            v, w, arrived = self.navigator.navigate(
                [r_pos[0], r_pos[1], r_yaw],
                self.delivery_path,
                lidar_ranges,
                lidar_angles,
                target_pos=bottle_pos,
                robot=self.robot,
                bottle_id=bottle_id
            )

            # Stability Controller
            R = p.getMatrixFromQuaternion(r_orn)
            tilt = math.acos(max(-1.0, min(1.0, R[8])))
            try:
                arm_base_pos, _ = self.robot.get_link_pose("arm_base")
                gripper_pos, _ = self.arm_controller.get_gripper_pose()
                arm_ext = math.sqrt(sum((g - b)**2 for g, b in zip(gripper_pos, arm_base_pos)))
            except:
                arm_ext = 0.0

            if tilt > 0.05 or arm_ext > 0.35:
                v, w = 0.0, 0.0
                if arm_ext > 0.35:
                    self.arm_controller.tuck()

            self.robot.set_wheel_velocities(v, w)

            if arrived:
                self.robot.set_wheel_velocities(0.0, 0.0)
                print("[TaskManager] Arrived at table dropoff. Releasing object...")
                self.gripper_controller.release()
                self.arm_controller.tuck()
                self._start_return_home()
                print("[TaskManager] Transitioned to state: RETURNING_HOME")

        elif self.state == 'returning_home':
            r_pos, r_orn = self.robot.get_pose()
            import pybullet as p
            r_yaw = p.getEulerFromQuaternion(r_orn)[2]

            v, w, arrived = self.navigator.navigate(
                [r_pos[0], r_pos[1], r_yaw],
                self.delivery_path,
                lidar_ranges,
                lidar_angles,
                target_pos=None,
                robot=self.robot,
                bottle_id=None
            )

            # Stability Controller
            R = p.getMatrixFromQuaternion(r_orn)
            tilt = math.acos(max(-1.0, min(1.0, R[8])))
            try:
                arm_base_pos, _ = self.robot.get_link_pose("arm_base")
                gripper_pos, _ = self.arm_controller.get_gripper_pose()
                arm_ext = math.sqrt(sum((g - b)**2 for g, b in zip(gripper_pos, arm_base_pos)))
            except:
                arm_ext = 0.0

            if tilt > 0.05 or arm_ext > 0.35:
                v, w = 0.0, 0.0
                if arm_ext > 0.35:
                    self.arm_controller.tuck()

            self.robot.set_wheel_velocities(v, w)

            if arrived:
                self.robot.set_wheel_velocities(0.0, 0.0)
                self.state = 'idle'
                print("[TaskManager] Returned home. IDLE.")
