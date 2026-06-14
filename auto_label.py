import cv2
import os
import pandas as pd
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

# EAR calculation helper
def eye_aspect_ratio(landmarks, eye_points, w, h):

    p = []

    for idx in eye_points:
        lm = landmarks[idx]
        x, y = int(lm.x * w), int(lm.y * h)
        p.append((x, y))

    # vertical distances
    A = np.linalg.norm(np.array(p[1]) - np.array(p[5]))
    B = np.linalg.norm(np.array(p[2]) - np.array(p[4]))

    # horizontal distance
    C = np.linalg.norm(np.array(p[0]) - np.array(p[3]))

    ear = (A + B) / (2.0 * C)

    return ear


LEFT_EYE = [33, 160, 158, 133, 153, 144]

data = []

folder = "frames"

for img_name in os.listdir(folder):

    img_path = os.path.join(folder, img_name)
    img = cv2.imread(img_path)

    if img is None:
        continue

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:

        h, w, _ = img.shape

        for face in results.multi_face_landmarks:

            ear = eye_aspect_ratio(
                face.landmark,
                LEFT_EYE,
                w,
                h
            )

            # AUTO LABELING RULE
            if ear > 0.25:
                label = 0   # ALERT
            elif ear < 0.20:
                label = 1   # DROWSY
            else:
                continue  # skip uncertain frames

            data.append([ear, label])

df = pd.DataFrame(data, columns=["EAR", "Label"])
df.to_csv("features.csv", index=False)

print("features.csv created successfully!")