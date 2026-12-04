from pathlib import Path
import cv2


def detect_cars(
    source: int | str = "cars.mp4",
    cascade_path: Path | None = None,
    delay_ms: int = 25,
) -> None:
    base_dir = Path(__file__).resolve().parent
    xml_path = cascade_path or (base_dir / "haarcascade_cars.xml")

    car_cascade = cv2.CascadeClassifier(str(xml_path))
    if car_cascade.empty():
        raise FileNotFoundError(f"Failed to load cascade classifier from {xml_path}")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {source}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            cars = car_cascade.detectMultiScale(gray, 1.1, 3)

            for x, y, w, h in cars:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                _crop_img = frame[y : y + h, x : x + w]

            cv2.imshow("video", frame)
            if cv2.waitKey(delay_ms) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    detect_cars()