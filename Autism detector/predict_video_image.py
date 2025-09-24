import cv2
import numpy as np
import os
import joblib
import sys
import pandas as pd
from feature_extractor import extract_features_from_frame
import mediapipe as mp


mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh
mp_pose = mp.solutions.pose

drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

def extract_and_show_features_from_video(video_path, model_path="autism_model.pkl"):
   
    model = joblib.load(model_path)
    cap = cv2.VideoCapture(video_path)
    features_list = []

    os.makedirs("features", exist_ok=True)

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

        if cv2.waitKey(100) & 0xFF == ord('q'):
            break

    print("[INFO] Video ended. Calculating final prediction...")
    cap.release()
    cv2.destroyAllWindows()

   
    if features_list:
       
        predictions = [model.predict([f])[0] for f in features_list]
        final_prediction = max(set(predictions), key=predictions.count)
        final_label = "Autistic" if final_prediction == 1 else "Non-Autistic"

        
        text = f'Final Prediction: {final_label}'
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size = 2.5
        text_thickness = 5

       
        text_size_data = cv2.getTextSize(text, font, text_size, text_thickness)[0]
        text_width, text_height = text_size_data

       
        padding_x, padding_y = 100, 100
        frame_width = text_width + 2 * padding_x
        frame_height = text_height + 2 * padding_y

        result_frame = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)

        color = (0, 0, 255) if final_prediction == 1 else (0, 255, 0)

       
        text_x = (frame_width - text_width) // 2
        text_y = (frame_height + text_height) // 2

       
        cv2.putText(result_frame, text, (text_x, text_y),
                    font, text_size, color, text_thickness, cv2.LINE_AA)

       
        cv2.imshow("Final Result", result_frame)
        print(f"[RESULT] Final Prediction: {final_label}")
        print("[INFO] Press 'q' to close the result window.")
        while True:
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cv2.destroyAllWindows()
        
        num_features = len(features_list[0])
        face_cols = [f'face_{i}_{axis}' for i in range(468) for axis in ['x', 'y', 'z']]
        pose_cols = [f'pose_{i}_{axis}' for i in range(33) for axis in ['x', 'y', 'z', 'visibility']]
        all_columns = face_cols + pose_cols
        df = pd.DataFrame(features_list, columns=all_columns)

        output_csv = f"features/{os.path.basename(video_path).split('.')[0]}_features.csv"
        df.to_csv(output_csv, index=False)
        print(f"[INFO] Feature CSV saved at: {output_csv}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict_video_image.py <video_path>")
    else:
        video_path = sys.argv[1]
        extract_and_show_features_from_video(video_path)
