import cv2
import numpy as np
import os
import joblib
import sys
import pandas as pd
import mediapipe as mp


from feature_extractor import extract_features_from_frame, generate_column_names

mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh
mp_pose = mp.solutions.pose

drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

def extract_and_show_features_from_video(video_path, model_path="autism_model.pkl"):
    
    model = joblib.load(model_path)

    cap = cv2.VideoCapture(video_path)
    features_list = []

   
    os.makedirs("predicted_features", exist_ok=True)

    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)
    pose = mp_pose.Pose(static_image_mode=False)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results_face = face_mesh.process(image_rgb)
        results_pose = pose.process(image_rgb)

        display_frame = cv2.resize(frame, (960, 720))

        
        if results_face.multi_face_landmarks:
            for landmarks in results_face.multi_face_landmarks:
                mp_drawing.draw_landmarks(
                    display_frame, landmarks,
                    mp_face_mesh.FACEMESH_TESSELATION,
                    drawing_spec, drawing_spec
                )

    
        if results_pose.pose_landmarks:
            mp_drawing.draw_landmarks(
                display_frame, results_pose.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                drawing_spec, drawing_spec
            )

      
        features = extract_features_from_frame(frame)
        features_list.append(features)

        cv2.imshow("Autism Prediction", display_frame)
        if cv2.waitKey(50) & 0xFF == ord('q'):
            break

    print("[INFO] Video ended. Calculating final prediction...")
    cap.release()
    cv2.destroyAllWindows()

    if features_list:
       
        predictions = [model.predict([f])[0] for f in features_list]
        final_prediction = max(set(predictions), key=predictions.count)
        final_label = "Autistic" if final_prediction == 1 else "Non-Autistic"

        print(f"[RESULT] Final Prediction: {final_label}")

        
       
        column_names = generate_column_names()[:-1]  
        df = pd.DataFrame(features_list, columns=column_names)

       
        output_csv = f"predicted_features/{os.path.basename(video_path).split('.')[0]}_predicted_features.csv"
        df.to_csv(output_csv, index=False)
        print(f"[INFO] Predicted features saved at: {output_csv}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_video_image.py <video_path>")
    else:
        video_path = sys.argv[1]
        extract_and_show_features_from_video(video_path)
