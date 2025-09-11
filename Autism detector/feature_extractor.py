import cv2
import mediapipe as mp
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

mp_face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1)
mp_pose = mp.solutions.pose.Pose(static_image_mode=False)

def extract_features_from_frame(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results_face = mp_face_mesh.process(image_rgb)
    results_pose = mp_pose.process(image_rgb)

    features = []

    if results_face.multi_face_landmarks:
        for face_landmarks in results_face.multi_face_landmarks:
            for lm in face_landmarks.landmark:
                features.extend([lm.x, lm.y, lm.z])
    else:
        features.extend([0] * (468 * 3))

    if results_pose.pose_landmarks:
        for lm in results_pose.pose_landmarks.landmark:
            features.extend([lm.x, lm.y, lm.z, lm.visibility])
    else:
        features.extend([0] * (33 * 4))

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

    for i in range(33):
        columns.extend([
            f"pose_{i}_x",
            f"pose_{i}_y",
            f"pose_{i}_z",
            f"pose_{i}_vis"
        ])

    for i in range(468):
        columns.extend([
            f"face_{i}_x",
            f"face_{i}_y",
            f"face_{i}_z"
        ])

    columns.append("label")
    return columns

def save_features():
    autistic_folder = r'C:\Users\hp\OneDrive\Desktop\Autism detection system\Autism detector\Autistic'
    non_autistic_folder = r'C:\Users\hp\OneDrive\Desktop\Autism detection system\Autism detector\Non Autistic'


    autistic_data = []
    non_autistic_data = []

    for file in os.listdir(autistic_folder):
        if file.endswith(('.mp4', '.avi')):
            path = os.path.join(autistic_folder, file)
            autistic_data.extend(extract_from_video(path, label=1))

    for file in os.listdir(non_autistic_folder):
        if file.endswith(('.mp4', '.avi')):
            path = os.path.join(non_autistic_folder, file)
            non_autistic_data.extend(extract_from_video(path, label=0))

    all_data = autistic_data + non_autistic_data
    print(f"[INFO] Total samples: {len(all_data)}")

    train_data, test_data = train_test_split(all_data, test_size=0.2, random_state=42)

    column_names = generate_column_names()

    os.makedirs("features", exist_ok=True)

    pd.DataFrame(train_data, columns=column_names).to_csv('features/train_features.csv', index=False)
    pd.DataFrame(test_data, columns=column_names).to_csv('features/test_features.csv', index=False)

    print("[INFO] Training and testing CSV files saved in 'features/' folder")

if __name__ == "__main__":
    save_features()
