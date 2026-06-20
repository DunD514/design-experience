import cv2
import numpy as np

class Camera:
    """
    Unified Camera interface. Wraps either a PyBullet simulated camera
    or a real-world physical camera (using OpenCV).
    """
    def __init__(self, mode='sim', sim_camera=None, camera_index=0):
        self.mode = mode
        self.sim_camera = sim_camera
        self.camera_index = camera_index
        self.cap = None
        self._last_view_matrix = None
        self._last_proj_matrix = None

        if self.mode == 'real':
            self.cap = cv2.VideoCapture(self.camera_index)
            if not self.cap.isOpened():
                print(f"[Warning] Physical camera index {self.camera_index} not found. Camera mode: real")

    def capture(self):
        """
        Captures RGB and Depth data.
        Returns:
            rgb: H x W x 3 numpy array (RGB)
            depth: H x W float array (depth in meters), or None if unavailable in real mode
            view_matrix: PyBullet view matrix used for capture (sim only), or None
            proj_matrix: PyBullet projection matrix used for capture (sim only), or None
        """
        if self.mode == 'sim':
            if self.sim_camera is None:
                raise ValueError("Simulation camera not attached.")
            rgb, depth, view_matrix, proj_matrix = self.sim_camera.capture()
            if rgb is None or rgb.size == 0:
                print("[Camera] Warning: Simulation capture returned empty frame.")
                return None, None, None, None
            self._last_view_matrix = view_matrix
            self._last_proj_matrix = proj_matrix
            return rgb, depth, view_matrix, proj_matrix

        if self.cap is None or not self.cap.isOpened():
            print("[Camera] Warning: Physical camera not available.")
            return None, None, None, None

        ret, frame = self.cap.read()
        if not ret or frame is None:
            print("[Camera] Warning: Physical camera read failed.")
            return None, None, None, None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return rgb, None, None, None

    def get_projection_matrix(self):
        """Returns projection matrix (primarily used in simulation)."""
        if self.mode == 'sim' and self.sim_camera is not None:
            if self._last_proj_matrix is not None:
                return self._last_proj_matrix
            return self.sim_camera.get_projection_matrix()
        return None

    def get_view_matrix(self):
        """Returns camera view matrix in PyBullet (sim only)."""
        if self.mode == 'sim' and self.sim_camera is not None:
            if self._last_view_matrix is not None:
                return self._last_view_matrix
            cam_pos, cam_orn = self.sim_camera.robot.get_link_pose("camera_link")
            import pybullet as p
            rot_matrix = np.array(p.getMatrixFromQuaternion(cam_orn)).reshape(3, 3)
            forward = rot_matrix[:, 0]
            up = rot_matrix[:, 2]
            target = np.array(cam_pos) + forward * 1.0
            return p.computeViewMatrix(cam_pos, target.tolist(), up.tolist())
        return None

    def close(self):
        """Releases camera resources."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
