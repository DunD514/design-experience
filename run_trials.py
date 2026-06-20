import os
import sys
import time
import math
import numpy as np
import pybullet as p

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from project.simulation.world import SimulationWorld
from project.simulation.robot import Robot
from project.simulation.sensors import SimulatedCamera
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

def run_trial(trial_idx, bottle_pos_nominal=[1.0, 1.2]):
    # Randomize bottle position slightly
    # Nominal is [1.0, 1.2]
    # Randomize in X and Y within +-0.15m
    bx = bottle_pos_nominal[0] + np.random.uniform(-0.15, 0.15)
    by = bottle_pos_nominal[1] + np.random.uniform(-0.15, 0.15)
    bottle_pos = [bx, by, 0.225]
    
    # 1. Initialize simulation world
    sim_world = SimulationWorld(use_gui=False)
    sim_world.connect()
    sim_world.spawn_bottle(bottle_pos)
    
    # 2. Spawning the robot (starts at origin, slightly elevated)
    curr_dir = os.path.dirname(os.path.abspath(__file__))
    urdf_path = os.path.abspath(os.path.join(curr_dir, "robot.urdf"))
    robot = Robot(urdf_path=urdf_path, start_pos=[0.0, 0.0, 0.25])
    robot.load()
    
    # Tuck arm initially
    # Need to wait a moment for initial settling
    for _ in range(30):
        sim_world.step()
    robot.set_arm_positions([0.0, -1.0, 1.2, 0.0])
    
    # 3. Setup sensors
    sim_camera = SimulatedCamera(robot, width=640, height=480)
    camera = Camera(mode='sim', sim_camera=sim_camera)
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
    
    # Spin to build initial map
    for _ in range(240):
        sim_world.step()
        pos, orn = robot.get_pose()
        yaw = p.getEulerFromQuaternion(orn)[2]
        ranges, angles, _ = lidar.scan()
        mapper.update_map(pos[0], pos[1], yaw, ranges, angles, max_range=5.0)
        
    # Inject command
    parser = VoiceCommandParser()
    parsed_cmd = parser.parse("Find the bottle")
    task_manager.handle_command(parsed_cmd)
    
    # Diagnostics tracking variables
    max_tilt = 0.0
    sum_arm_ext_delivery = 0.0
    count_arm_ext_delivery = 0
    
    pickup_succeeded = False
    delivery_succeeded = False
    flipped = False
    
    # Maximum steps: 8000
    step_count = 0
    max_steps = 8000
    
    # Query bottle mass once
    bottle_mass = p.getDynamicsInfo(sim_world.bottle_id, -1)[0]
    
    try:
        while step_count < max_steps:
            sim_world.step()
            step_count += 1
            
            # Base pose & velocity
            pos, orn = robot.get_pose()
            yaw = p.getEulerFromQuaternion(orn)[2]
            
            # 1. Base tilt angle
            R = p.getMatrixFromQuaternion(orn)
            tilt = math.acos(max(-1.0, min(1.0, R[8])))
            if tilt > max_tilt:
                max_tilt = tilt
                
            if tilt > math.radians(45.0):
                flipped = True
                print(f"Trial {trial_idx}: Robot Flipped! (Tilt={math.degrees(tilt):.2f} deg)")
                break
                
            # 2. Center of mass (CoM) calculation
            total_mass = 0.0
            sum_com = np.zeros(3)
            
            # Base link
            base_mass = p.getDynamicsInfo(robot.id, -1)[0]
            local_com = p.getDynamicsInfo(robot.id, -1)[3]
            world_com, _ = p.multiplyTransforms(pos, orn, local_com, [0,0,0,1])
            total_mass += base_mass
            sum_com += base_mass * np.array(world_com)
            
            # Robot other links
            for i in range(p.getNumJoints(robot.id)):
                mass = p.getDynamicsInfo(robot.id, i)[0]
                if mass > 0:
                    link_state = p.getLinkState(robot.id, i)
                    local_com = p.getDynamicsInfo(robot.id, i)[3]
                    world_com, _ = p.multiplyTransforms(link_state[0], link_state[1], local_com, [0,0,0,1])
                    total_mass += mass
                    sum_com += mass * np.array(world_com)
                    
            # Bottle
            b_pos, b_orn = p.getBasePositionAndOrientation(sim_world.bottle_id)
            if gripper_controller.is_holding_object():
                local_com = p.getDynamicsInfo(sim_world.bottle_id, -1)[3]
                world_com, _ = p.multiplyTransforms(b_pos, b_orn, local_com, [0,0,0,1])
                total_mass += bottle_mass
                sum_com += bottle_mass * np.array(world_com)
                
            com = sum_com / total_mass
            
            # 3. Arm extension
            arm_base_pos, _ = robot.get_link_pose("arm_base")
            gripper_pos, _ = arm_controller.get_gripper_pose()
            arm_ext = math.sqrt(sum((g - b)**2 for g, b in zip(gripper_pos, arm_base_pos)))
            
            # 4. Payload offset
            payload_offset = math.sqrt((b_pos[0] - pos[0])**2 + (b_pos[1] - pos[1])**2)
            
            # 5. Constraint force
            constraint_force = 0.0
            if gripper_controller.is_holding_object() and gripper_controller.constraint_id is not None:
                try:
                    c_forces = p.getConstraintState(gripper_controller.constraint_id)
                    constraint_force = math.sqrt(c_forces[0]**2 + c_forces[1]**2 + c_forces[2]**2)
                except:
                    pass
            
            # If in delivering state, record arm extension
            if task_manager.state == 'delivering':
                sum_arm_ext_delivery += arm_ext
                count_arm_ext_delivery += 1
                pickup_succeeded = True  # reached delivery state holding bottle
                
            if task_manager.state == 'returning_home':
                pickup_succeeded = True
                delivery_succeeded = True
                
            if task_manager.state == 'idle' and step_count > 300:
                # Successfully returned home or completed task
                break
                
            # Scan update
            ranges, angles, _ = lidar.scan()
            mapper.update_map(pos[0], pos[1], yaw, ranges, angles, max_range=5.0)
            
            # Step task
            view_mat = camera.get_view_matrix()
            proj_mat = camera.get_projection_matrix()
            task_manager.step(ranges, angles, view_mat, proj_mat)
            
    except Exception as e:
        print(f"Trial {trial_idx} Exception: {e}")
    finally:
        camera.close()
        sim_world.disconnect()
        
    avg_arm_ext = 0.0
    if count_arm_ext_delivery > 0:
        avg_arm_ext = sum_arm_ext_delivery / count_arm_ext_delivery
        
    return {
        'pickup_success': pickup_succeeded,
        'delivery_success': delivery_succeeded,
        'flipped': flipped,
        'max_tilt': max_tilt,
        'avg_arm_ext_delivery': avg_arm_ext,
        'bottle_mass': bottle_mass
    }

def main():
    print("=" * 60)
    print("  Running 20 Simulation Trials for Mobile Manipulator")
    print("=" * 60)
    
    trials_results = []
    
    num_trials = 20
    for i in range(1, num_trials + 1):
        print(f"Starting Trial {i}/{num_trials}...")
        res = run_trial(i)
        trials_results.append(res)
        print(f"Trial {i} finished. Flipped: {res['flipped']}, Pickup: {res['pickup_success']}, Delivery: {res['delivery_success']}, Max Tilt: {math.degrees(res['max_tilt']):.2f} deg, Avg Arm Ext: {res['avg_arm_ext_delivery']:.2f}m")
        
    # Aggregate results
    pickups = sum(1 for r in trials_results if r['pickup_success'])
    deliveries = sum(1 for r in trials_results if r['delivery_success'])
    flips = sum(1 for r in trials_results if r['flipped'])
    max_tilts = [r['max_tilt'] for r in trials_results]
    arm_exts = [r['avg_arm_ext_delivery'] for r in trials_results if r['pickup_success']]
    
    pickup_rate = (pickups / num_trials) * 100
    delivery_rate = (deliveries / num_trials) * 100
    flip_rate = (flips / num_trials) * 100
    avg_max_tilt_deg = math.degrees(sum(max_tilts) / num_trials)
    avg_arm_ext_del = sum(arm_exts) / len(arm_exts) if arm_exts else 0.0
    
    print("\n" + "=" * 60)
    print("  SIMULATION TRIALS SUMMARY REPORT")
    print("=" * 60)
    print(f"Total Trials: {num_trials}")
    print(f"Pickup Success Rate: {pickup_rate:.1f}% ({pickups}/{num_trials})")
    print(f"Delivery Success Rate: {delivery_rate:.1f}% ({deliveries}/{num_trials})")
    print(f"Flip Rate: {flip_rate:.1f}% ({flips}/{num_trials})")
    print(f"Average Maximum Tilt: {avg_max_tilt_deg:.2f} degrees")
    print(f"Average Arm Extension During Delivery: {avg_arm_ext_del:.3f} meters")
    print("=" * 60)

if __name__ == '__main__':
    main()
