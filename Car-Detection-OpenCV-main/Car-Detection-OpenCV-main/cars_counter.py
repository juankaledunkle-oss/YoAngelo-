#!/usr/bin/env python3
from pathlib import Path
import sys
import cv2


WINDOW_NAME = "Camera Feed"


def _resolve_cascade(base_dir: Path, cascade_path: Path | None = None) -> Path:
    if cascade_path is not None:
        return cascade_path
    candidates = [
        base_dir / "haarcascade_cars.xml",
        base_dir / "Car-Detection-OpenCV-main" / "haarcascade_cars.xml",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    found = next(base_dir.rglob("haarcascade_*.xml"), None)
    return found if found is not None else candidates[0]


def _open_camera(camera_index: int) -> cv2.VideoCapture:
    for idx in ([camera_index, 0] if camera_index != 0 else [0]):
        for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW):
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                return cap
            cap.release()
    raise RuntimeError(f"Failed to open camera index {camera_index}")


def _window_closed(name: str) -> bool:
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def open_camera_stream(camera_index: int = 1, cascade_path: Path | None = None) -> None:
    base_dir = Path(__file__).resolve().parent
    xml_path = _resolve_cascade(base_dir, cascade_path)

    car_cascade = cv2.CascadeClassifier(str(xml_path))
    if car_cascade.empty():
        raise FileNotFoundError(f"Failed to load cascade classifier from {xml_path}")

    cap = _open_camera(camera_index)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            cars = car_cascade.detectMultiScale(gray, 1.1, 3)

            for x, y, w, h in cars:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            if _window_closed(WINDOW_NAME):
                break

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(10) & 0xFF
            if key in (ord("q"), 27) or _window_closed(WINDOW_NAME):
                break
    finally:
        cap.release()
        try:
            cv2.destroyWindow(WINDOW_NAME)
        except cv2.error:
            pass
        cv2.destroyAllWindows()
        cv2.waitKey(1)


if __name__ == "__main__":
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    open_camera_stream(camera_index=idx)