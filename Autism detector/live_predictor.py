import cv2
import mediapipe as mp
import numpy as np
import joblib

model = joblib.load('autism_model.pkl')

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
mp_face = mp.solutions.face_mesh

cap = cv2.VideoCapture(0)

with mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5) as pose, \
     mp_face.FaceMesh(static_image_mode=False, max_num_faces=1, min_detection_confidence=0.5) as face:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read from webcam.")
            break

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        pose_results = pose.process(image_rgb)
        face_results = face.process(image_rgb)

        features = []

        if pose_results.pose_landmarks:
            for lm in pose_results.pose_landmarks.landmark:
                features.extend([lm.x, lm.y, lm.z, lm.visibility])
            mp_drawing.draw_landmarks(frame, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        if face_results.multi_face_landmarks:
            for face_landmarks in face_results.multi_face_landmarks:
                for lm in face_landmarks.landmark:
                    features.extend([lm.x, lm.y, lm.z])
                mp_drawing.draw_landmarks(frame, face_landmarks, mp_face.FACEMESH_CONTOURS)

        if features:
            try:
                prediction = model.predict([features])[0]
                label = "Autistic" if prediction == 1 else "Non-Autistic"
                color = (0, 0, 255) if label == "Autistic" else (0, 255, 0)
                cv2.putText(frame, f'Prediction: {label}', (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            except Exception as e:
                print(f"[WARNING] Prediction failed: {e}")

        cv2.imshow("Live Autism Detection", frame)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
