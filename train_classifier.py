import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --- LOAD DATA ---
print("Loading data...")
data_dict = pickle.load(open('./data.pickle', 'rb'))

# Convert list format to numpy arrays (required for Scikit-Learn)
data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])

# --- SPLIT DATA ---
# 80% for training, 20% for testing to see how good the model is
x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, shuffle=True, stratify=labels)

# --- TRAIN MODEL ---
print("Training the Random Forest model...")
model = RandomForestClassifier()

model.fit(x_train, y_train)

# --- EVALUATE ---
y_predict = model.predict(x_test)
score = accuracy_score(y_predict, y_test)

print(f"{score * 100:.2f}% of samples were classified correctly !")

# --- SAVE MODEL ---
f = open('model.p', 'wb')
pickle.dump({'model': model}, f)
f.close()

print("Success! Model saved to 'model.p'.")