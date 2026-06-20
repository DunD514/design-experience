import os
import sys
import time
import math
import numpy as np
import cv2
import pybullet as p

# Ensure the root of the project directory is in the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from project.simulation.world import SimulationWorld
from project.simulation.robot import Robot
from project.simulation.sensors import SimulatedCamera, SimulatedIMU
from project.perception.camera import Camera
from project.perception.yolo_detector import YoloDetector
from project.perception.object_localizer import ObjectLocalizer
from project.navigation.lidar import SimulatedLiDAR
from project.navigation.mapper import OccupancyGridMapper
from project.navigation.planner import AStarPlanner
from project.navigation.navigator import PathNavigator
from project.manipulation.ik_solver import InverseKinematicsSolver
from project.manipulation.arm_controller import ArmController
from project.manipulation.gripper import GripperController
from project.voice.command_parser import VoiceCommandParser
from project.tasks.find_object import FindObjectTask
from project.tasks.pickup_object import PickupObjectTask
from project.tasks.task_manager import TaskManager

def draw_map_viz(mapper, robot_pose, path, bottle_pos):
    grid = mapper.get_occupancy_grid()
    w, h = grid.shape
    map_img = np.zeros((w, h, 3), dtype=np.uint8)
    
    map_img[grid == -1] = [160, 160, 160]   # Grey
    map_img[grid == 0] = [245, 245, 245]    # White
    map_img[grid == 100] = [40, 40, 40]     # Dark grey
    
    map_img = cv2.resize(map_img, (400, 400), interpolation=cv2.INTER_NEAREST)
    
    def world_to_pixel(wx, wy):
        gx, gy = mapper.world_to_grid(wx, wy)
        px = int(gx * (400.0 / w))
        py = int(gy * (400.0 / h))
        px = max(0, min(399, px))
        py = max(0, min(399, py))
        return px, 399 - py

    if path is not None and len(path) > 1:
        for k in range(len(path) - 1):
            p1 = world_to_pixel(path[k][0], path[k][1])
            p2 = world_to_pixel(path[k+1][0], path[k+1][1])
            cv2.line(map_img, p1, p2, (255, 0, 0), 2)

    rx, ry, _ = robot_pose
    r_px, r_py = world_to_pixel(rx, ry)
    cv2.circle(map_img, (r_px, r_py), 7, (0, 200, 0), -1)

    if bottle_pos is not None:
        bx, by = bottle_pos[0], bottle_pos[1]
        b_px, b_py = world_to_pixel(bx, by)
        cv2.circle(map_img, (b_px, b_py), 5, (0, 0, 255), -1)

    return map_img

def run_test():
    print("==================================================")
    print("      Running Automated Integration Test          ")
    print("==================================================")

    use_gui = "--headless" not in sys.argv
    original_sleep = time.sleep

    # Setup simulated clock for deterministic simulation time
    class SimClock:
        def __init__(self):
            self.sim_time = 0.0
        def time(self):
            return self.sim_time

    sim_clock = SimClock()
    original_time = time.time
    time.time = sim_clock.time

    step_count = 0

    # 1. Initialize simulation world
    sim_world = SimulationWorld(use_gui=use_gui)
    sim_world.connect()

    def step_sim():
        nonlocal step_count
        sim_world.step()
        step_count += 1
        sim_clock.sim_time = step_count * (1.0 / 240.0)

    # Move bottle slightly closer to make the path planning and drive faster for testing
    # Placed at [1.0, 1.2]
    sim_world.spawn_bottle([1.0, 1.2])

    # 2. Spawning the robot (starts at origin, slightly elevated)
    curr_dir = os.path.dirname(os.path.abspath(__file__))
    urdf_path = os.path.abspath(os.path.join(curr_dir, "../robot.urdf"))
    robot = Robot(urdf_path=urdf_path, start_pos=[0.0, 0.0, 0.25])
    robot.load()

    # Tuck arm initially
    # Use real sleep for initialization since PyBullet is just starting up
    original_sleep(0.5)
    robot.set_arm_positions([0.0, -1.0, 1.2, 0.0])

    # 3. Setup sensors
    sim_camera = SimulatedCamera(robot, width=640, height=480)
    camera = Camera(mode='sim', sim_camera=sim_camera)
    imu = SimulatedIMU(robot, dt=1.0/240.0)
    lidar = SimulatedLiDAR(robot, num_rays=180, max_range=5.0)

    # 4. Setup perception
    yolo_detector = YoloDetector(model_path="yolov8n.pt", bottle_id=sim_world.bottle_id, enable_sim_mock=True)
    localizer = ObjectLocalizer(camera_fov_y=60.0)

    # 5. Setup navigation
    mapper = OccupancyGridMapper(width=200, height=200, resolution=0.05)
    planner = AStarPlanner(mapper, safety_radius=0.20)
    navigator = PathNavigator(max_linear_speed=0.25, max_angular_speed=0.8)

    # 6. Setup manipulation
    ik_solver = InverseKinematicsSolver(robot)
    arm_controller = ArmController(robot, ik_solver)
    gripper_controller = GripperController(robot, sim_world, mode='sim')

    # 7. Setup task structures
    find_task = FindObjectTask(robot, camera, yolo_detector, localizer, target_class='bottle')
    pickup_task = PickupObjectTask(robot, arm_controller, gripper_controller, planner, navigator)
    task_manager = TaskManager(
        robot, find_task, pickup_task, arm_controller, gripper_controller, planner, navigator,
        chain_pickup_after_find=True,
        chain_delivery_after_pickup=True,
    )

    print("\nInitial Mapping Scan...")
    # Spin robot in place for 1 second to build initial map of environment
    for _ in range(240):
        step_sim()
        pos, orn = robot.get_pose()
        yaw = p.getEulerFromQuaternion(orn)[2]
        ranges, angles, _ = lidar.scan()
        mapper.update_map(pos[0], pos[1], yaw, ranges, angles, max_range=5.0)

    # Programmatically inject command: "Find the bottle"
    print("\n[Test] Injecting voice command: 'Find the bottle'")
    parser = VoiceCommandParser()
    parsed_cmd = parser.parse("Find the bottle")
    task_manager.handle_command(parsed_cmd)

    last_vision_time = 0
    vision_dt = 1.0 / 30.0
    
    max_steps = 8000 # ~33 seconds timeout in simulation time
    
    print("\nStarting control loop...")
    try:
        while step_count < max_steps:
            step_sim()

            pos, orn = robot.get_pose()
            yaw = p.getEulerFromQuaternion(orn)[2]
            robot_pose_2d = [pos[0], pos[1], yaw]

            # Sensor updates
            ranges, angles, _ = lidar.scan()
            mapper.update_map(pos[0], pos[1], yaw, ranges, angles, max_range=5.0)
            
            # Step the task coordinator
            view_mat, proj_mat = camera.get_view_matrix(), camera.get_projection_matrix()
            task_manager.step(ranges, angles, view_mat, proj_mat)

            if task_manager.state == 'picking' and step_count % 30 == 0:
                euler = p.getEulerFromQuaternion(orn)
                print(f"[DEBUG PICKING] Step {step_count} | Substate: {pickup_task.state}")
                print(f"  Pos: [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}] | Rpy: [{euler[0]:.3f}, {euler[1]:.3f}, {euler[2]:.3f}]")
                print(f"  Target: {pickup_task.target_pos} | Approach: {pickup_task.approach_pos}")
                print(f"  Path: {pickup_task.navigation_path}")

            # Vis updates (30Hz)
            current_time = time.time()
            if current_time - last_vision_time >= vision_dt:
                last_vision_time = current_time

                if use_gui:
                    # Capture view
                    rgb, depth, _, _ = camera.capture()
                    detections = yolo_detector.last_detections
                    camera_view = yolo_detector.plot_detections(rgb, detections)
                    camera_view_bgr = cv2.cvtColor(camera_view, cv2.COLOR_RGB2BGR)

                    state_text = f"State: {task_manager.state.upper()}"
                    cv2.putText(camera_view_bgr, state_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    cv2.imshow("Robot Camera Feed", camera_view_bgr)

                    # Show map
                    active_path = None
                    if task_manager.state == 'picking' and pickup_task.state == 'navigating_to_approach':
                        active_path = pickup_task.navigation_path
                    elif task_manager.state == 'delivering':
                        active_path = task_manager.delivery_path

                    map_viz = draw_map_viz(mapper, robot_pose_2d, active_path, task_manager.saved_bottle_pos)
                    cv2.imshow("Occupancy Grid Map", map_viz)

                    cv2.waitKey(1)
                else:
                    # In headless mode, print progress info occasionally to show it is running
                    if step_count % 240 == 0:
                        print(f"Step {step_count}/{max_steps} | State: {task_manager.state} | Pos: [{pos[0]:.2f}, {pos[1]:.2f}]")

            # Break early if the state transitions back to idle (mission complete)
            if task_manager.state == 'idle' and step_count > 300:
                print("\n[Test] SUCCESS: Task manager returned to IDLE (mission complete!).")
                break

            if use_gui:
                time.sleep(1.0 / 240.0)

        if step_count >= max_steps:
            print("\n[Test] FAILED: Simulation timed out.")

    except KeyboardInterrupt:
        print("\n[Test] Interrupted.")
    finally:
        time.time = original_time
        camera.close()
        cv2.destroyAllWindows()
        sim_world.disconnect()
        print("[Test] Cleanup done.")

if __name__ == "__main__":
    run_test()
