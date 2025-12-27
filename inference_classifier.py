import pickle
import cv2
import mediapipe as mp
import numpy as np
import time

# --- IMPORTS ---
from text_speech import speak_text 
from brain import ask_ai   # <--- CONNECTING THE BRAIN

# --- LOAD MODEL ---
model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

# --- CONFIGURATION ---
# Make sure these match the folders you created!
labels_dict = {0: 'Hello', 1: 'Yes', 2: 'No'}
stability_threshold = 20
reset_threshold = 1.5

cap = cv2.VideoCapture(0)

# --- MEDIAPIPE SETUP ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

# --- VARIABLES ---
current_sentence = ""
last_prediction = None
frame_counter = 0

while True:
    data_aux = []
    x_ = []
    y_ = []

    ret, frame = cap.read()
    if not ret:
        break

    H, W, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(frame_rgb)
    
    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        
        mp_drawing.draw_landmarks(
            frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style())

        for i in range(len(hand_landmarks.landmark)):
            x = hand_landmarks.landmark[i].x
            y = hand_landmarks.landmark[i].y
            x_.append(x)
            y_.append(y)

        for i in range(len(hand_landmarks.landmark)):
            x = hand_landmarks.landmark[i].x
            y = hand_landmarks.landmark[i].y
            data_aux.append(x - min(x_))
            data_aux.append(y - min(y_))

        prediction = model.predict([np.asarray(data_aux)])
        predicted_char = labels_dict[int(prediction[0])]

        if predicted_char == last_prediction:
            frame_counter += 1
        else:
            frame_counter = 0
            last_prediction = predicted_char

        if frame_counter == stability_threshold:
            current_sentence += predicted_char + " "
            frame_counter = 0

        x1 = int(min(x_) * W) - 10
        y1 = int(min(y_) * H) - 10
        x2 = int(max(x_) * W) + 10
        y2 = int(max(y_) * H) + 10

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
        cv2.putText(frame, predicted_char, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)

    # --- DISPLAY SENTENCE ---
    cv2.rectangle(frame, (0, H-60), (W, H), (255, 255, 255), -1)
    cv2.putText(frame, f"Sent: {current_sentence}", (10, H-20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, "Press 'S' to Ask AI | 'C' to Clear", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow('Sign Language Assistant', frame)
    
    key = cv2.waitKey(1)
    
    if key & 0xFF == ord('q'):
        break
    elif key & 0xFF == ord('c'):
        current_sentence = ""
    elif key & 0xFF == ord('s'):
        if current_sentence.strip() != "":
            # 1. Print to terminal so you know it's working
            print(f"Asking Brain about: {current_sentence}...")
            
            # 2. Get Answer from Brain
            ai_response = ask_ai(current_sentence)
            print(f"Brain says: {ai_response}")
            
            # 3. Speak the Answer
            speak_text(ai_response)
            
            # Optional: Clear after asking
            current_sentence = "" 

cap.release()
cv2.destroyAllWindows()