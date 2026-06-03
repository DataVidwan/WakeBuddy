from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np


@dataclass
class HeadPose:
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0


@dataclass
class FaceDetectionResult:
    face_detected: bool
    confidence: float
    bbox: tuple[int, int, int, int] | None
    landmarks_2d: np.ndarray | None
    landmarks_3d: np.ndarray | None
    head_pose: HeadPose


class FaceDetector:
    _MODEL_FILENAME = "face_landmarker.task"

    def __init__(self, settings: dict[str, Any]) -> None:
        mediapipe_settings = settings["mediapipe"]

        # Locate the model file relative to this source file.
        model_path = Path(__file__).resolve().parent / "assets" / self._MODEL_FILENAME
        if not model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe model not found at {model_path}. "
                f"Download it from https://storage.googleapis.com/mediapipe-models/"
                f"face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
            )

        base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=mediapipe_settings["min_detection_confidence"],
            min_face_presence_confidence=mediapipe_settings["min_detection_confidence"],
            min_tracking_confidence=mediapipe_settings["min_tracking_confidence"],
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self.face_landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

        self._head_pose_indices = {
            "nose": 1,
            "chin": 152,
            "left_eye_outer": 33,
            "right_eye_outer": 263,
            "mouth_left": 61,
            "mouth_right": 291,
        }

        # Monotonically increasing timestamp for VIDEO mode (microseconds).
        self._frame_timestamp_ms = 0

    def detect(self, frame: np.ndarray) -> FaceDetectionResult:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        self._frame_timestamp_ms += 33  # ~30 fps step
        result = self.face_landmarker.detect_for_video(mp_image, self._frame_timestamp_ms)

        if not result.face_landmarks:
            return FaceDetectionResult(
                face_detected=False,
                confidence=0.0,
                bbox=None,
                landmarks_2d=None,
                landmarks_3d=None,
                head_pose=HeadPose(),
            )

        height, width = frame.shape[:2]
        face_landmarks = result.face_landmarks[0]

        # Build 2D and 3D landmark arrays (same format as the old mp.solutions API).
        landmarks_2d = np.array(
            [[lm.x * width, lm.y * height] for lm in face_landmarks],
            dtype=np.float32,
        )
        landmarks_3d = np.array(
            [[lm.x * width, lm.y * height, lm.z * width] for lm in face_landmarks],
            dtype=np.float32,
        )

        # Compute a bounding box from the landmarks.
        xs = landmarks_2d[:, 0]
        ys = landmarks_2d[:, 1]
        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        bbox = (max(0, x_min), max(0, y_min), x_max - x_min, y_max - y_min)

        head_pose = self._estimate_head_pose(frame.shape, landmarks_2d)

        return FaceDetectionResult(
            face_detected=True,
            confidence=0.9,  # FaceLandmarker does not expose per-frame confidence directly.
            bbox=bbox,
            landmarks_2d=landmarks_2d,
            landmarks_3d=landmarks_3d,
            head_pose=head_pose,
        )

    def _estimate_head_pose(self, frame_shape: tuple[int, ...], landmarks_2d: np.ndarray) -> HeadPose:
        image_points = np.array(
            [
                landmarks_2d[self._head_pose_indices["nose"]],
                landmarks_2d[self._head_pose_indices["chin"]],
                landmarks_2d[self._head_pose_indices["left_eye_outer"]],
                landmarks_2d[self._head_pose_indices["right_eye_outer"]],
                landmarks_2d[self._head_pose_indices["mouth_left"]],
                landmarks_2d[self._head_pose_indices["mouth_right"]],
            ],
            dtype=np.float64,
        )
        model_points = np.array(
            [
                (0.0, 0.0, 0.0),
                (0.0, -63.6, -12.5),
                (-43.3, 32.7, -26.0),
                (43.3, 32.7, -26.0),
                (-28.9, -28.9, -24.1),
                (28.9, -28.9, -24.1),
            ],
            dtype=np.float64,
        )
        height, width = frame_shape[:2]
        focal_length = float(width)
        center = (width / 2.0, height / 2.0)
        camera_matrix = np.array(
            [[focal_length, 0, center[0]], [0, focal_length, center[1]], [0, 0, 1]],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        success, rotation_vector, translation_vector = cv2.solvePnP(
            model_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return HeadPose()

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        projection_matrix = np.hstack((rotation_matrix, translation_vector))
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(projection_matrix)
        pitch, yaw, roll = (float(angle) for angle in euler_angles.flatten())
        return HeadPose(pitch=pitch, yaw=yaw, roll=roll)
