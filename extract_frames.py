import cv2
import os

os.makedirs("frames", exist_ok=True)

cap = cv2.VideoCapture("video.mp4")

fps = int(cap.get(cv2.CAP_PROP_FPS))

frame_count = 0
saved = 0

while True:

    success, frame = cap.read()

    if not success:
        break

    if frame_count % fps == 0:
        cv2.imwrite(
            f"frames/frame_{saved}.jpg",
            frame
        )
        saved += 1

    frame_count += 1

cap.release()

print("Saved", saved, "images")