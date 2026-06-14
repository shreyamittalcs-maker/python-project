import cv2
from utils import detect_face_eyes

cap = cv2.VideoCapture(0)

score = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    faces, gray = detect_face_eyes(frame)

    for (x, y, w, h) in faces:

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0,255,0),
            2
        )

        score += 1

        if score > 20:

            cv2.putText(
                frame,
                "DROWSY!",
                (100,100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,0,255),
                2
            )

    cv2.imshow("Driver Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()