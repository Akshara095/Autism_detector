import cv2
import mediapipe as mp
import numpy as np
import joblib
from feature_extractor import extract_features_from_frame

model = joblib.load('autism_model.pkl')

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
mp_face = mp.solutions.face_mesh

cap = cv2.VideoCapture(0)
frame_predictions = []

with mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5) as pose, \
     mp_face.FaceMesh(static_image_mode=False, max_num_faces=1, min_detection_confidence=0.5) as face:

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Extract features
        features = extract_features_from_frame(frame)

        # Predict only if landmarks exist
        if np.any(features):
            prediction = model.predict([features])[0]
            frame_predictions.append(prediction)

        # Draw only landmarks (no prediction text)
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results_face = face.process(image_rgb)
        results_pose = pose.process(image_rgb)

        if results_face.multi_face_landmarks:
            for landmarks in results_face.multi_face_landmarks:
                mp_drawing.draw_landmarks(frame, landmarks, mp_face.FACEMESH_TESSELATION)

        if results_pose.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results_pose.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        cv2.imshow("Live Autism Detection", frame)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

# Final prediction
if frame_predictions:
    final_prediction = max(set(frame_predictions), key=frame_predictions.count)
    final_label = "Autistic" if final_prediction == 1 else "Non-Autistic"
    print(f"\n[RESULT] Final Prediction: {final_label}")
