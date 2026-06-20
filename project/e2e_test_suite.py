"""
End-to-end integration test suite for demo voice commands.

Usage:
    python project/e2e_test_suite.py              # all tests, headless
    python project/e2e_test_suite.py --gui          # with PyBullet GUI
    python project/e2e_test_suite.py --test find    # single test
"""
import io
import os
import sys
import time
import math
import contextlib

import pybullet as p

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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


BOTTLE_POS = [1.0, 1.2]
MAX_STEPS = 6000
MAP_SPIN_STEPS = 240


def build_system(use_gui=False):
    sim_world = SimulationWorld(use_gui=use_gui)
    sim_world.connect()
    sim_world.spawn_bottle(BOTTLE_POS)

    curr_dir = os.path.dirname(os.path.abspath(__file__))
    urdf_path = os.path.abspath(os.path.join(curr_dir, "../robot.urdf"))
    robot = Robot(urdf_path=urdf_path, start_pos=[0.0, 0.0, 0.25])
    robot.load()
    time.sleep(0.3)
    robot.set_arm_positions([0.0, -1.0, 1.2, 0.0])

    sim_camera = SimulatedCamera(robot, width=640, height=480)
    camera = Camera(mode='sim', sim_camera=sim_camera)
    lidar = SimulatedLiDAR(robot, num_rays=180, max_range=5.0)

    yolo_detector = YoloDetector(
        model_path="yolov8n.pt",
        bottle_id=sim_world.bottle_id,
        enable_sim_mock=True,
    )
    localizer = ObjectLocalizer(camera_fov_y=60.0)
    mapper = OccupancyGridMapper(width=200, height=200, resolution=0.05)
    planner = AStarPlanner(mapper, safety_radius=0.22)
    navigator = PathNavigator(max_linear_speed=0.25, max_angular_speed=0.8)

    ik_solver = InverseKinematicsSolver(robot)
    arm_controller = ArmController(robot, ik_solver)
    gripper_controller = GripperController(robot, sim_world, mode='sim')

    find_task = FindObjectTask(robot, camera, yolo_detector, localizer, target_class='bottle')
    pickup_task = PickupObjectTask(robot, arm_controller, gripper_controller, planner, navigator)
    task_manager = TaskManager(
        robot, find_task, pickup_task, arm_controller, gripper_controller, planner, navigator,
        chain_pickup_after_find=False,
        chain_delivery_after_pickup=False,
    )

    return {
        'sim_world': sim_world,
        'robot': robot,
        'camera': camera,
        'lidar': lidar,
        'mapper': mapper,
        'task_manager': task_manager,
        'pickup_task': pickup_task,
        'gripper_controller': gripper_controller,
        'parser': VoiceCommandParser(),
    }


def initial_map_scan(sys_dict, step_fn):
    robot = sys_dict['robot']
    lidar = sys_dict['lidar']
    mapper = sys_dict['mapper']
    for _ in range(MAP_SPIN_STEPS):
        step_fn()
        pos, orn = robot.get_pose()
        yaw = p.getEulerFromQuaternion(orn)[2]
        ranges, angles, _ = lidar.scan()
        mapper.update_map(pos[0], pos[1], yaw, ranges, angles, max_range=5.0)


def run_command_test(command_text, success_fn, setup_fn=None, use_gui=False):
    """Run a single command test in an isolated simulation."""
    log_buffer = io.StringIO()
    result = {
        'command': command_text,
        'success': False,
        'failure_point': None,
        'final_state': None,
        'steps': 0,
        'logs': '',
    }

    sim_clock = {'t': 0.0}
    original_time = time.time
    time.time = lambda: sim_clock['t']

    sys_dict = None
    try:
        with contextlib.redirect_stdout(log_buffer), contextlib.redirect_stderr(log_buffer):
            sys_dict = build_system(use_gui=use_gui)
            sim_world = sys_dict['sim_world']
            robot = sys_dict['robot']
            camera = sys_dict['camera']
            lidar = sys_dict['lidar']
            mapper = sys_dict['mapper']
            task_manager = sys_dict['task_manager']
            parser = sys_dict['parser']

            step_count = [0]

            def step_fn():
                sim_world.step()
                step_count[0] += 1
                sim_clock['t'] = step_count[0] * (1.0 / 240.0)

            initial_map_scan(sys_dict, step_fn)

            if setup_fn:
                setup_fn(sys_dict, step_fn)

            parsed = parser.parse(command_text)
            if parsed.get('error'):
                result['failure_point'] = f"Parser: {parsed['error']}"
                result['final_state'] = task_manager.state
                return result

            task_manager.handle_command(parsed)

            for _ in range(MAX_STEPS):
                step_fn()
                pos, orn = robot.get_pose()
                yaw = p.getEulerFromQuaternion(orn)[2]
                ranges, angles, _ = lidar.scan()
                if step_count[0] % 12 == 0:
                    mapper.update_map(pos[0], pos[1], yaw, ranges, angles, max_range=5.0)

                # Avoid getCameraImage every physics step — find_task captures internally
                view_mat = camera.get_view_matrix()
                proj_mat = camera.get_projection_matrix()
                task_manager.step(ranges, angles, view_mat, proj_mat)

                if task_manager.state == 'idle' and step_count[0] > MAP_SPIN_STEPS + 60:
                    if success_fn(sys_dict):
                        result['success'] = True
                    else:
                        result['failure_point'] = 'Idle reached but success criteria not met'
                    break

                if task_manager.state == 'failed' or sys_dict['pickup_task'].state == 'failed':
                    result['failure_point'] = f"Task failed in state {task_manager.state}"
                    break
            else:
                result['failure_point'] = f"Timeout after {MAX_STEPS} steps (state={task_manager.state})"

            result['steps'] = step_count[0]
            result['final_state'] = task_manager.state

    except Exception as e:
        result['failure_point'] = f"Exception: {e}"
    finally:
        time.time = original_time
        if sys_dict:
            sys_dict['camera'].close()
            sys_dict['sim_world'].disconnect()

    result['logs'] = log_buffer.getvalue()
    return result


def dist_xy(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def test_find_bottle(sys_dict):
    tm = sys_dict['task_manager']
    return tm.saved_bottle_pos is not None


def test_navigate_bottle(sys_dict):
    tm = sys_dict['task_manager']
    robot = sys_dict['robot']
    if tm.saved_bottle_pos is None:
        return False
    r_pos, _ = robot.get_pose()
    approach = tm._compute_bottle_approach(tm.saved_bottle_pos)
    return dist_xy(r_pos[:2], approach) < 0.55


def test_pickup_bottle(sys_dict):
    return sys_dict['gripper_controller'].is_holding_object()


def test_return_home(sys_dict):
    robot = sys_dict['robot']
    r_pos, _ = robot.get_pose()
    return dist_xy(r_pos[:2], [0.0, 0.0]) < 0.45


def setup_for_navigate(sys_dict, step_fn):
    """Pre-localize bottle so navigate test doesn't depend on find."""
    b_pos, _ = sys_dict['sim_world'].get_bottle_pose()
    sys_dict['task_manager'].saved_bottle_pos = list(b_pos)


def setup_for_pickup(sys_dict, step_fn):
    b_pos, _ = sys_dict['sim_world'].get_bottle_pose()
    # Grasp at mid-cylinder height for reliable reach
    grasp_pos = [b_pos[0], b_pos[1], b_pos[2]]
    sys_dict['task_manager'].saved_bottle_pos = list(grasp_pos)


def setup_for_return_home(sys_dict, step_fn):
    """Move robot to a position with a clear path to origin."""
    p.resetBasePositionAndOrientation(
        sys_dict['robot'].id,
        [0.7, 0.3, 0.25],
        p.getQuaternionFromEuler([0, 0, 0.0])
    )
    for _ in range(60):
        step_fn()


TESTS = [
    {
        'id': 'find',
        'command': 'Find the bottle',
        'success_fn': test_find_bottle,
        'setup_fn': None,
    },
    {
        'id': 'navigate',
        'command': 'Navigate to the bottle',
        'success_fn': test_navigate_bottle,
        'setup_fn': setup_for_navigate,
    },
    {
        'id': 'pickup',
        'command': 'Pick up the bottle',
        'success_fn': test_pickup_bottle,
        'setup_fn': setup_for_pickup,
    },
    {
        'id': 'return_home',
        'command': 'Return home',
        'success_fn': test_return_home,
        'setup_fn': setup_for_return_home,
    },
]


def main():
    use_gui = '--gui' in sys.argv
    selected = None
    for arg in sys.argv[1:]:
        if arg.startswith('--test='):
            selected = arg.split('=')[1]
        elif arg == '--test' and sys.argv.index(arg) + 1 < len(sys.argv):
            selected = sys.argv[sys.argv.index(arg) + 1]

    tests = TESTS
    if selected:
        tests = [t for t in TESTS if t['id'] == selected]
        if not tests:
            print(f"Unknown test: {selected}. Options: find, navigate, pickup, return_home")
            sys.exit(1)

    print("=" * 60)
    print("  E2E Integration Test Suite")
    print("=" * 60)

    results = []
    for t in tests:
        print(f"\n--- Running: \"{t['command']}\" ---")
        r = run_command_test(t['command'], t['success_fn'], t['setup_fn'], use_gui=use_gui)
        results.append(r)
        status = "PASS" if r['success'] else "FAIL"
        print(f"  Result: {status} | Steps: {r['steps']} | State: {r['final_state']}")
        if r['failure_point']:
            print(f"  Failure: {r['failure_point']}")
        # Print last 15 log lines for diagnostics
        log_lines = [ln for ln in r['logs'].splitlines() if ln.strip()]
        if log_lines:
            print("  Recent logs:")
            for ln in log_lines[-15:]:
                print(f"    {ln}")

    passed = sum(1 for r in results if r['success'])
    total = len(results)
    print("\n" + "=" * 60)
    print(f"  SUMMARY: {passed}/{total} passed ({100 * passed // total if total else 0}% success rate)")
    print("=" * 60)

    return 0 if passed == total else 1


if __name__ == '__main__':
    sys.exit(main())
