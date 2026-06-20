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
from project.voice.whisper_interface import WhisperVoiceInterface
from project.voice.command_parser import VoiceCommandParser
from project.tasks.find_object import FindObjectTask
from project.tasks.pickup_object import PickupObjectTask
from project.tasks.task_manager import TaskManager

def draw_map_viz(mapper, robot_pose, path, bottle_pos):
    """
    Draws a visual representation of the occupancy grid map,
    overlaying the robot, the planned path, and the target object.
    """
    grid = mapper.get_occupancy_grid()
    w, h = grid.shape
    map_img = np.zeros((w, h, 3), dtype=np.uint8)
    
    # Color mapping
    map_img[grid == -1] = [160, 160, 160]   # Grey (unknown)
    map_img[grid == 0] = [245, 245, 245]    # White (free space)
    map_img[grid == 100] = [40, 40, 40]     # Dark grey (obstacles)
    
    # Resize map for visibility
    map_img = cv2.resize(map_img, (400, 400), interpolation=cv2.INTER_NEAREST)
    
    # Translate world position to pixel coordinates
    def world_to_pixel(wx, wy):
        gx, gy = mapper.world_to_grid(wx, wy)
        px = int(gx * (400.0 / w))
        py = int(gy * (400.0 / h))
        px = max(0, min(399, px))
        py = max(0, min(399, py))
        return px, 399 - py # Flip vertical axis to align with Cartesian coords

    # Draw path
    if path is not None and len(path) > 1:
        for k in range(len(path) - 1):
            p1 = world_to_pixel(path[k][0], path[k][1])
            p2 = world_to_pixel(path[k+1][0], path[k+1][1])
            cv2.line(map_img, p1, p2, (255, 0, 0), 2) # Blue line for path

    # Draw robot
    rx, ry, _ = robot_pose
    r_px, r_py = world_to_pixel(rx, ry)
    cv2.circle(map_img, (r_px, r_py), 7, (0, 200, 0), -1) # Green circle for robot

    # Draw bottle
    if bottle_pos is not None:
        bx, by = bottle_pos[0], bottle_pos[1]
        b_px, b_py = world_to_pixel(bx, by)
        cv2.circle(map_img, (b_px, b_py), 5, (0, 0, 255), -1) # Red circle for bottle

    return map_img

def main():
    print("==================================================")
    print("   Starting Mobile Manipulator Control System     ")
    print("==================================================")

    # 1. Initialize simulation world
    sim_world = SimulationWorld(use_gui=True)
    sim_world.connect()

    # 2. Spawning the robot (starts at origin, slightly elevated)
    curr_dir = os.path.dirname(os.path.abspath(__file__))
    urdf_path = os.path.abspath(os.path.join(curr_dir, "../robot.urdf"))
    robot = Robot(urdf_path=urdf_path, start_pos=[0.0, 0.0, 0.25])
    robot.load()

    # Tuck the arm initially
    # Need to wait for model parsing to complete
    time.sleep(0.5)
    robot.set_arm_positions([0.0, -1.0, 1.2, 0.0]) # Tuck posture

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
    planner = AStarPlanner(mapper, safety_radius=0.22)
    navigator = PathNavigator(max_linear_speed=0.25, max_angular_speed=0.8)

    # 6. Setup manipulation
    ik_solver = InverseKinematicsSolver(robot)
    arm_controller = ArmController(robot, ik_solver)
    gripper_controller = GripperController(robot, sim_world, mode='sim')

    # 7. Setup voice commands
    voice_interface = WhisperVoiceInterface(model_name="tiny")
    command_parser = VoiceCommandParser()

    # 8. Setup task structures
    find_task = FindObjectTask(robot, camera, yolo_detector, localizer, target_class='bottle')
    pickup_task = PickupObjectTask(robot, arm_controller, gripper_controller, planner, navigator)
    task_manager = TaskManager(
        robot, find_task, pickup_task, arm_controller, gripper_controller, planner, navigator,
        chain_pickup_after_find=False,
        chain_delivery_after_pickup=False,
    )

    print("\nInitial mapping scan...")
    for _ in range(240):
        sim_world.step()
        pos, orn = robot.get_pose()
        yaw = p.getEulerFromQuaternion(orn)[2]
        ranges, angles, _ = lidar.scan()
        mapper.update_map(pos[0], pos[1], yaw, ranges, angles, max_range=5.0)
    robot.set_wheel_velocities(0.0, 0.0)

    print("\nInitialization complete.")
    print("Controls:")
    print("  Press 'V' in the PyBullet GUI window to enter a voice command.")
    print("  Press 'ESC' on CV2 window or 'Q' to quit.")

    # Time tracking for rendering/vision loop (run at 30 Hz)
    last_vision_time = 0
    vision_dt = 1.0 / 30.0
    step_count = 0
    map_update_interval = 12  # ~20 Hz mapping at 240 Hz physics

    # Print out initial prompt
    print("\nReady! State: IDLE")

    try:
        while True:
            # Step the simulation physics (240 Hz)
            sim_world.step()
            step_count += 1

            # Retrieve robot pose and velocity
            pos, orn = robot.get_pose()
            yaw = p.getEulerFromQuaternion(orn)[2]
            robot_pose_2d = [pos[0], pos[1], yaw]

            # Trigger LiDAR scan
            ranges, angles, hit_positions = lidar.scan()

            # Update map at reduced rate to save CPU (Jetson readiness)
            if step_count % map_update_interval == 0:
                mapper.update_map(pos[0], pos[1], yaw, ranges, angles, max_range=5.0)

            # Step active high-level tasks
            view_mat = camera.get_view_matrix()
            proj_mat = camera.get_projection_matrix()
            
            task_manager.step(ranges, angles, view_mat, proj_mat)

            # Poll voice trigger every physics step (not only during vision refresh)
            keys = p.getKeyboardEvents()
            if 118 in keys and (keys[118] & p.KEY_WAS_TRIGGERED):
                print("\n[Voice Triggered]")
                raw_cmd = voice_interface.get_user_command()
                if raw_cmd:
                    parsed = command_parser.parse(raw_cmd)
                    task_manager.handle_command(parsed)

            # Handle 30 Hz perception and visualization loop
            current_time = time.time()
            if current_time - last_vision_time >= vision_dt:
                last_vision_time = current_time

                # 1. Capture RGB frame for CV2 GUI
                rgb, depth, _, _ = camera.capture()

                if rgb is not None:
                    detections = yolo_detector.last_detections
                    camera_view = yolo_detector.plot_detections(rgb, detections)
                    camera_view_bgr = cv2.cvtColor(camera_view, cv2.COLOR_RGB2BGR)
                else:
                    camera_view_bgr = np.zeros((480, 640, 3), dtype=np.uint8)

                # Add state overlay text to CV2 camera window
                state_text = f"State: {task_manager.state.upper()}"
                cv2.putText(camera_view_bgr, state_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                # Show camera window
                cv2.imshow("Robot Camera Feed", camera_view_bgr)

                # 2. Render and show the Occupancy Grid Map
                active_path = None
                if task_manager.state == 'picking' and pickup_task.state == 'navigating_to_approach':
                    active_path = pickup_task.navigation_path
                elif task_manager.state == 'navigating_to_bottle':
                    active_path = task_manager.bottle_nav_path
                elif task_manager.state in ('delivering', 'returning_home'):
                    active_path = task_manager.delivery_path

                map_viz = draw_map_viz(mapper, robot_pose_2d, active_path, task_manager.saved_bottle_pos)
                cv2.imshow("Occupancy Grid Map", map_viz)

                # Read keys on CV2 window
                key = cv2.waitKey(1) & 0xFF
                if key == 27 or key == ord('q'): # ESC or Q
                    break

            # Control loop frequency sleep (physics steps at ~240Hz, time.sleep aligns)
            time.sleep(1.0 / 240.0)

    except KeyboardInterrupt:
        print("\nShutdown requested by user.")
    finally:
        camera.close()
        cv2.destroyAllWindows()
        sim_world.disconnect()
        print("Disconnected. Clean exit.")

if __name__ == "__main__":
    main()
