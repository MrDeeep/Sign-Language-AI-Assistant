import os
import cv2

# --- CONFIGURATION ---
DATA_DIR = './data'
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

number_of_classes = 3    # We will record 3 signs: "Hello", "Yes", "No"
dataset_size = 100       # We will take 100 photos of each sign

# Open Camera
cap = cv2.VideoCapture(0)

for j in range(number_of_classes):
    # Create a folder for this specific class (0, 1, or 2)
    class_dir = os.path.join(DATA_DIR, str(j))
    if not os.path.exists(class_dir):
        os.makedirs(class_dir)

    print(f'Collecting data for class {j}')

    # 1. WAIT SCREEN: Wait for you to get ready
    while True:
        ret, frame = cap.read()
        # Flip it so it acts like a mirror
        frame = cv2.flip(frame, 1)
        
        # Add text instructions
        cv2.putText(frame, f'Ready? Press "Q" to start recording Class {j} !', (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow('Frame', frame)
        
        # Wait for user to press 'Q'
        if cv2.waitKey(25) == ord('q'):
            break

    # 2. RECORDING SCREEN: Snap 100 photos fast
    counter = 0
    while counter < dataset_size:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        
        cv2.imshow('Frame', frame)
        cv2.waitKey(25) # Small delay to ensure unique frames

        # Save the raw image to the folder
        cv2.imwrite(os.path.join(class_dir, '{}.jpg'.format(counter)), frame)

        counter += 1

cap.release()
cv2.destroyAllWindows()