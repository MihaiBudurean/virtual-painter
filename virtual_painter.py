# virtual_painter.py
from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path
import hand_tracking as ht
from dataclasses import dataclass


@dataclass
class AppConfig:
    camera_index: int = 0
    frame_size: tuple[int, int] = (480, 640)  # (h, w)
    header_height: int = 100
    brush_thickness: int = 15
    eraser_thickness: int = 100
    # UI selection regions for the three header buttons (x ranges)
    select_ranges: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] = (
        (190, 270),  # color 1
        (370, 450),  # eraser (black)
        (0, 0),      # unused (kept for compatibility/extension)
    )
    draw_color_default: tuple[int, int, int] = (0, 0, 0)  # black as "eraser"
    draw_color_alt: tuple[int, int, int] = (0, 255, 0)    # green brush


def load_headers(images_dir: Path, width: int, header_height: int) -> list[np.ndarray]:
    """
    Load and resize header images. Expects at least 3 images (original code referenced indices 0,1,2).
    """
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    paths = sorted([p for p in images_dir.iterdir() if p.is_file()])
    if len(paths) < 3:
        raise FileNotFoundError(
            f"Expected at least 3 header images in {images_dir}, found {len(paths)}."
        )

    headers = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            raise ValueError(f"Failed to read image: {p}")
        headers.append(cv2.resize(img, (width, header_height)))
    return headers


def compose_frame_with_canvas(frame: np.ndarray, canvas: np.ndarray) -> np.ndarray:
    """
    Composite the drawing canvas over the live frame so strokes look solid.
    """
    image_gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, image_inverse = cv2.threshold(image_gray, 50, 255, cv2.THRESH_BINARY_INV)
    image_inverse = cv2.cvtColor(image_inverse, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, image_inverse)
    frame = cv2.bitwise_or(frame, canvas)
    return frame


def main():
    cfg = AppConfig()

    h, w = cfg.frame_size
    canvas = np.zeros((h, w, 3), np.uint8)

    cap = cv2.VideoCapture(cfg.camera_index)
    # Set capture size (best-effort; many webcams ignore this)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)

    detector = ht.HandDetector()

    # Load header images (resized to frame width x header height)
    images_dir = Path("images")
    headers = load_headers(images_dir, width=w, header_height=cfg.header_height)
    header = headers[0]

    draw_color = cfg.draw_color_default
    prev_x, prev_y = 0, 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)

            # Defensive: ensure frame matches expected size
            fh, fw = frame.shape[:2]
            if (fh, fw) != cfg.frame_size:
                # Resize to our working resolution to keep math simple
                frame = cv2.resize(frame, (w, h))

            # Detect & get landmarks
            detector.find_hands(frame, draw=True)
            lm_list = detector.find_position(frame, draw=False)

            if lm_list:
                # Landmark indices used in original code
                index_x, index_y = lm_list[8][1:]
                middle_x, middle_y = lm_list[12][1:]

                fingers = detector.fingers_up()
                index_up = bool(fingers[1])
                middle_up = bool(fingers[2])

                # Selection mode: index & middle up
                if index_up and middle_up:
                    prev_x, prev_y = 0, 0  # reset previous point

                    # If hand is in the header area, choose tool/color
                    if index_y < cfg.header_height:
                        r1, r2, r3 = cfg.select_ranges
                        if r1[0] < index_x < r1[1]:
                            header = headers[1]
                            draw_color = cfg.draw_color_alt
                        elif r2[0] < index_x < r2[1]:
                            header = headers[2]
                            draw_color = cfg.draw_color_default
                        else:
                            # No change, but we could add more buttons/ranges here
                            pass

                    # Visual feedback rectangle
                    cv2.rectangle(
                        frame,
                        (index_x, index_y - 25),
                        (middle_x, middle_y + 25),
                        draw_color,
                        cv2.FILLED,
                    )

                # Drawing mode: only index up
                elif index_up and not middle_up:
                    cv2.circle(frame, (index_x, index_y), 15, draw_color, cv2.FILLED)

                    if prev_x == 0 and prev_y == 0:
                        prev_x, prev_y = index_x, index_y

                    thickness = (
                        cfg.eraser_thickness
                        if draw_color == cfg.draw_color_default
                        else cfg.brush_thickness
                    )

                    # Draw on both the live frame (for immediate feedback) and the canvas
                    cv2.line(frame, (prev_x, prev_y), (index_x, index_y), draw_color, thickness)
                    cv2.line(canvas, (prev_x, prev_y), (index_x, index_y), draw_color, thickness)

                    prev_x, prev_y = index_x, index_y

                else:
                    # No draw: reset header to default
                    header = headers[0]

            # Composite canvas over the frame
            frame = compose_frame_with_canvas(frame, canvas)

            # Blit header at the top
            frame[0 : cfg.header_height, 0:w] = header

            cv2.imshow("Virtual Painter", frame)
            if cv2.waitKey(1) == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()