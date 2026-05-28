from __future__ import annotations

import sys

import cv2


def open_first_camera(indexes: tuple[int, ...] = (0, 1, 2), width: int = 640, height: int = 480):
    for index in indexes:
        print(f"[DEBUG] Trying camera index {index} with AVFoundation...")
        capture = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)

        opened = capture.isOpened()
        print(f"[DEBUG] Camera {index} open status: {opened}")

        if not opened:
            capture.release()
            continue

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        ok, frame = capture.read()
        print(f"[DEBUG] Camera {index} initial frame read status: {ok}")

        if ok and frame is not None:
            print(f"[INFO] Using camera index: {index}")
            return capture, index

        capture.release()

    return None, None


def main() -> None:
    capture, camera_index = open_first_camera()

    if capture is None:
        print("[ERROR] No working camera found on indexes 0, 1, or 2.")
        sys.exit(1)

    cv2.namedWindow("Camera", cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = capture.read()
            print(f"[DEBUG] Frame read status: {ok}", end="\r", flush=True)

            if not ok or frame is None:
                print(f"\n[ERROR] Failed to read frame from camera index {camera_index}.")
                break

            cv2.imshow("Camera", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\n[INFO] Quit requested.")
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        print("[INFO] Camera released and windows destroyed.")


if __name__ == "__main__":
    main()
