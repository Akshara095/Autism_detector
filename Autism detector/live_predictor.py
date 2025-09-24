import cv2
import mediapipe as mp
import numpy as np
import joblib
import time
import warnings


warnings.filterwarnings("ignore")


model = joblib.load('autism_model.pkl')


mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
mp_face = mp.solutions.face_mesh

cap = cv2.VideoCapture(0)
frame_predictions = []  

duration = 60  
start_time = time.time()


def normalize_features(features):
    features = np.array(features)
    min_val = np.min(features)
    max_val = np.max(features)
    if max_val - min_val == 0:
        return features
    return (features - min_val) / (max_val - min_val)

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
        else:
            continue  

        
        if face_results.multi_face_landmarks:
            for face_landmarks in face_results.multi_face_landmarks:
                for lm in face_landmarks.landmark:
                    features.extend([lm.x, lm.y, lm.z])
                mp_drawing.draw_landmarks(frame, face_landmarks, mp_face.FACEMESH_CONTOURS)
        else:
            continue  

       
        features_normalized = normalize_features(features)

        prediction = model.predict([features_normalized])[0]

       
        frame_predictions.append(prediction)

        cv2.imshow("Live Autism Detection", frame)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

       
        if time.time() - start_time > duration:
            break

cap.release()
cv2.destroyAllWindows()


if frame_predictions:
  
    final_prediction = max(set(frame_predictions), key=frame_predictions.count)
    final_label = "Autistic" if final_prediction == 1 else "Non-Autistic"

    print(f"[RESULT] Final Prediction: {final_label}")

   
    text = f'Final Prediction: {final_label}'
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size = 2
    text_thickness = 4

    text_width, text_height = cv2.getTextSize(text, font, text_size, text_thickness)[0]

    padding_x, padding_y = 100, 100
    frame_width = text_width + 2 * padding_x
    frame_height = text_height + 2 * padding_y

    result_frame = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
    color = (0, 0, 255) if final_prediction == 1 else (0, 255, 0)
    text_x = (frame_width - text_width) // 2
    text_y = (frame_height + text_height) // 2

    cv2.putText(result_frame, text, (text_x, text_y), font, text_size, color, text_thickness, cv2.LINE_AA)
    cv2.imshow("Final Result", result_frame)
    print("[INFO] Press 'q' to close the result window.")

    while True:
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cv2.destroyAllWindows()
