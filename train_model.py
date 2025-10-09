import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import os
from sklearn.model_selection import train_test_split

def load_and_preprocess_data(data_dir):
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5
    )
    
    X = []  # landmarks
    y = []  # labels
    
    # Process each letter folder
    for letter_idx, letter in enumerate(sorted(os.listdir(data_dir))):
        letter_path = os.path.join(data_dir, letter)
        if not os.path.isdir(letter_path):
            continue
            
        print(f"Processing letter {letter}...")
        
        # Process each image in the letter folder
        for img_name in os.listdir(letter_path):
            img_path = os.path.join(letter_path, img_name)
            
            # Read and process image
            image = cv2.imread(img_path)
            if image is None:
                continue
                
            # Convert to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Process image
            results = hands.process(image_rgb)
            
            if results.multi_hand_landmarks:
                # Get landmarks
                hand_landmarks = results.multi_hand_landmarks[0]
                points = []
                for landmark in hand_landmarks.landmark:
                    points.append([landmark.x, landmark.y])
                
                X.append(points)
                y.append(letter_idx)  # A=0, B=1, etc.
    
    return np.array(X), np.array(y)

def create_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(21, 2)),  # 21 landmarks with x,y coordinates
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(26, activation='softmax')  # 26 classes for A-Z
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def main():
    # Load and preprocess data
    data_dir = "SIBI_datasets_LEMLITBANG_SIBI_R_90.10_V02/SIBI_datasets_LEMLITBANG_SIBI_R_90.10_V02/training"
    X, y = load_and_preprocess_data(data_dir)
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create and train model
    model = create_model()
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=32
    )
    
    # Save the model
    model.save('sibi_model.h5')
    print("Model saved as 'sibi_model.h5'")

if __name__ == "__main__":
    main()
