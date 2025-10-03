import cv2
import mediapipe as mp
import os
import numpy as np
import pandas as pd

mp_face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)
mp_pose = mp.solutions.pose.Pose(static_image_mode=False)


def extract_features_from_frame(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results_pose = mp_pose.process(image_rgb)
    results_face = mp_face_mesh.process(image_rgb)

    features = []

   
    if results_pose.pose_landmarks:
        for lm in results_pose.pose_landmarks.landmark:
            features.extend([lm.x, lm.y, lm.z, lm.visibility])
    else:
        features.extend([0] * (33 * 4))

   
    if results_face.multi_face_landmarks:
        for face_landmarks in results_face.multi_face_landmarks:
            for lm in face_landmarks.landmark:
                features.extend([lm.x, lm.y, lm.z])
    else:
        features.extend([0] * (468 * 3))

    return features



def extract_from_video(video_path, label=None, max_frames=10):
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    data = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame_count >= max_frames:
            break

        features = extract_features_from_frame(frame)
        features.append(label)  
        data.append(features)

        frame_count += 1

    cap.release()
    return data


def generate_column_names():
    columns = []
    # Pose
    for i in range(33):
        columns.extend([f"pose_{i}_x", f"pose_{i}_y", f"pose_{i}_z", f"pose_{i}_vis"])
    # Face
    for i in range(468):
        columns.extend([f"face_{i}_x", f"face_{i}_y", f"face_{i}_z"])
    # Label
    columns.append("label")
    return columns


def save_features_separately():
    autistic_folder = r"C:\Users\hp\OneDrive\Desktop\Autism detection system\Autism detector\Autistic"
    non_autistic_folder = r"C:\Users\hp\OneDrive\Desktop\Autism detection system\Autism detector\Non Autistic"

    autistic_data = []
    non_autistic_data = []

   
    for file in os.listdir(autistic_folder):
        if file.endswith(('.mp4', '.avi')):
            path = os.path.join(autistic_folder, file)
            print(f"[INFO] Extracting Autistic: {file}")
            autistic_data.extend(extract_from_video(path, label=1))

    
    for file in os.listdir(non_autistic_folder):
        if file.endswith(('.mp4', '.avi')):
            path = os.path.join(non_autistic_folder, file)
            print(f"[INFO] Extracting Non-Autistic: {file}")
            non_autistic_data.extend(extract_from_video(path, label=0))

    column_names = generate_column_names()
    os.makedirs("features", exist_ok=True)

   
    df_autistic = pd.DataFrame(autistic_data, columns=column_names)
    df_non_autistic = pd.DataFrame(non_autistic_data, columns=column_names)

    df_autistic.to_csv("features/autistic_features.csv", index=False)
    df_non_autistic.to_csv("features/non_autistic_features.csv", index=False)

    print(f"[INFO] Saved autistic features: {df_autistic.shape}")
    print(f"[INFO] Saved non-autistic features: {df_non_autistic.shape}")
    print("[INFO] Files stored in 'features/' folder.")


if __name__ == "__main__":
    save_features_separately()
