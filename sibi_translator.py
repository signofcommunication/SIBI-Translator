import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp

class SIBITranslator:
    def __init__(self):
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Load the trained model
        self.model = self.load_model()
        
        # Dictionary to map indices to letters
        self.letters = {i: chr(65 + i) for i in range(26)}  # A=0, B=1, ..., Z=25
        
    def load_model(self):
        try:
            # Load the trained model from file
            model = tf.keras.models.load_model('sibi_model.h5')
            print("Model loaded successfully!")
            return model
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            print("Creating new model instead...")
            
            # Create a simple CNN model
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
    
    def preprocess_landmarks(self, hand_landmarks):
        points = []
        for landmark in hand_landmarks.landmark:
            points.append([landmark.x, landmark.y])
        return np.array(points)
    
    def translate(self):
        cap = cv2.VideoCapture(0)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Flip the frame horizontally for a later selfie-view display
            frame = cv2.flip(frame, 1)
            
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process the frame and detect hands
            results = self.hands.process(rgb_frame)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw landmarks on frame
                    self.mp_draw.draw_landmarks(
                        frame, 
                        hand_landmarks, 
                        self.mp_hands.HAND_CONNECTIONS
                    )
                    
                    # Preprocess landmarks
                    landmarks = self.preprocess_landmarks(hand_landmarks)
                    landmarks = np.expand_dims(landmarks, axis=0)
                    
                    # Get prediction
                    prediction = self.model.predict(landmarks, verbose=0)
                    predicted_letter = self.letters[np.argmax(prediction[0])]
                    
                    # Display predicted letter
                    cv2.putText(
                        frame,
                        f"Predicted: {predicted_letter}",
                        (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )
            
            # Display the frame
            cv2.imshow('SIBI Translator', frame)
            
            # Break the loop if 'q' is pressed
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Release resources
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    translator = SIBITranslator()
    translator.translate()