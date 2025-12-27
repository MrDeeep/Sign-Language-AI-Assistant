import os
import pickle
import mediapipe as mp
import cv2
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
# Based on your structure: sign_lan_ass/data/data
DATA_DIR = './data/data'

# --- MEDIAPIPE SETUP ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

data = []
labels = []

# --- PROCESSING ---
print(f"Scanning images in {DATA_DIR}...")

# Iterate through each class folder (0, 1, 2...)
for dir_ in os.listdir(DATA_DIR):
    class_path = os.path.join(DATA_DIR, dir_)
    
    # Skip if it's not a folder (e.g. .DS_Store files)
    if not os.path.isdir(class_path):
        continue

    # Iterate through each image in the class folder
    for img_path in os.listdir(class_path):
        data_aux = []
        x_ = []
        y_ = []

        img = cv2.imread(os.path.join(class_path, img_path))
        
        if img is None:
            continue # Skip corrupted images

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Detect hand landmarks
        results = hands.process(img_rgb)
        
        # If a hand is detected
        if results.multi_hand_landmarks:
            # We only take the first hand detected to keep it simple
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # 1. Collect all X and Y coordinates to normalize them later
            for i in range(len(hand_landmarks.landmark)):
                x = hand_landmarks.landmark[i].x
                y = hand_landmarks.landmark[i].y
                x_.append(x)
                y_.append(y)

            # 2. Normalize: Subtract the minimum value so the hand is centered
            # (This makes the model robust to where the hand is on the screen)
            for i in range(len(hand_landmarks.landmark)):
                x = hand_landmarks.landmark[i].x
                y = hand_landmarks.landmark[i].y
                data_aux.append(x - min(x_))
                data_aux.append(y - min(y_))

            data.append(data_aux)
            labels.append(dir_)

# --- SAVING ---
f = open('data.pickle', 'wb')
pickle.dump({'data': data, 'labels': labels}, f)
f.close()

print(f"Done! Processed {len(data)} images.")
print("File 'data.pickle' has been created successfully.")