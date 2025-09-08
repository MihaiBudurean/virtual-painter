# hand_tracking.py
from __future__ import annotations

import time
from typing import List

import cv2
import mediapipe as mp


class HandDetector:
    """
    Lightweight wrapper around MediaPipe Hands with a stable API:
      - find_hands(image, draw=True) -> image
      - find_position(image, hand_number=0, draw=True) -> landmark_list
      - fingers_up() -> [thumb, index, middle, ring, pinky] as 0/1

    Notes:
      * This class stores the last processed results so call order matters:
        call find_hands() first, then find_position(), then fingers_up().
      * All methods are defensive and will return empty results instead of crashing.
    """

    def __init__(
        self,
        max_num_hands: int = 1,
        detection_confidence: float = 0.7,
        tracking_confidence: float = 0.5,
    ) -> None:
        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self.mpDraw = mp.solutions.drawing_utils
        self.results = None

        # Landmark indices for fingertips (as per MediaPipe)
        self.tip_id = [4, 8, 12, 16, 20]

        # Will be populated by find_position()
        self.landmark_list: List[List[int]] = []

    def find_hands(self, image, draw: bool = True):
        """
        Run MediaPipe on the frame and optionally draw landmarks.
        Returns the same image for chaining.
        """
        if image is None:
            return image

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(image_rgb)

        if self.results and self.results.multi_hand_landmarks:
            for hand_landmark in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(
                        image, hand_landmark, self.mpHands.HAND_CONNECTIONS
                    )
        return image

    def find_position(self, image, hand_number: int = 0, draw: bool = True):
        """
        Extract (index, x, y) for landmarks of the selected hand.
        Returns a list like: [[0, x0, y0], [1, x1, y1], ...]
        """
        self.landmark_list = []

        if not self.results or not self.results.multi_hand_landmarks:
            return self.landmark_list

        hands = self.results.multi_hand_landmarks
        if hand_number < 0 or hand_number >= len(hands):
            # Invalid hand index; return empty list instead of raising.
            return self.landmark_list

        my_hand = hands[hand_number]
        h, w = image.shape[:2]

        for idx, lm in enumerate(my_hand.landmark):
            cx, cy = int(lm.x * w), int(lm.y * h)
            self.landmark_list.append([idx, cx, cy])
            if draw:
                cv2.circle(image, (cx, cy), 5, (0, 255, 0), cv2.FILLED)

        return self.landmark_list

    def fingers_up(self):
        """
        Returns a list of 5 ints (0/1) for [thumb, index, middle, ring, pinky].
        If landmarks are unavailable, returns all zeros.
        """
        # Defensive: ensure we have a full landmark set (21 points)
        if not self.landmark_list or len(self.landmark_list) < 21:
            return [0, 0, 0, 0, 0]

        fingers = []

        # Thumb: compare x with previous joint (works for a single, mirrored view)
        # Note: For robust handedness-aware logic, you'd also use handedness info.
        thumb_tip_x = self.landmark_list[self.tip_id[0]][1]
        thumb_prev_x = self.landmark_list[self.tip_id[0] - 1][1]
        fingers.append(1 if thumb_tip_x > thumb_prev_x else 0)

        # Other fingers: tip y is above (smaller) than pip y -> finger is up
        for i in range(1, 5):
            tip_y = self.landmark_list[self.tip_id[i]][2]
            pip_y = self.landmark_list[self.tip_id[i] - 2][2]
            fingers.append(1 if tip_y < pip_y else 0)

        return fingers

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self.hands:
            self.hands.close()

    # Optional context manager support
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


def main():
    previous_time = 0.0
    cap = cv2.VideoCapture(0)

    detector = HandDetector()

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            detector.find_hands(frame, draw=True)
            lm_list = detector.find_position(frame, draw=True)

            if lm_list:
                # Example: draw FPS
                current_time = time.time()
                fps = 1.0 / max(current_time - previous_time, 1e-6)
                previous_time = current_time
                cv2.putText(
                    frame,
                    str(int(fps)),
                    (10, 70),
                    cv2.FONT_HERSHEY_PLAIN,
                    3,
                    (0, 255, 0),
                    3,
                )

            cv2.imshow("Image", frame)
            if cv2.waitKey(1) == ord("q"):
                break
    finally:
        cap.release()
        cv2.de
