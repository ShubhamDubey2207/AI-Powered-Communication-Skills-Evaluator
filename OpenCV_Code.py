import cv2
from deepface import DeepFace
import numpy as np
from collections import deque, Counter
import csv
import os
from datetime import datetime

# Parameters
EMOTION_WINDOW = 10   # Number of frames for smoothing
EMOTION_EVERY_N_FRAMES = 5  # Run emotion detection every N frames
CSV_LOG = "session_log.csv"

# Emotion → Feedback Mapping
emotion_feedback = {
    "happy": ("High", "Great! Keep up the positive energy."),
    "neutral": ("Medium", "Good, but try adding more expressions."),
    "sad": ("Low", "Try to be more confident and cheerful."),
    "angry": ("Low", "Maintain calmness and avoid negative expressions."),
    "fear": ("Low", "Try to stay relaxed and confident."),
    "disgust": ("Low", "Maintain a pleasant demeanor."),
    "surprise": ("Medium", "Nice reaction, but stay composed.")
}

# Setup video
cap = cv2.VideoCapture(0)

# Load Haar cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Emotion smoothing
emotion_window = deque(maxlen=EMOTION_WINDOW)
frame_idx = 0

# Initialize CSV file if not exists
if not os.path.exists(CSV_LOG):
    with open(CSV_LOG, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Timestamp", "Emotion", "Feedback Score", "Suggestion"])

print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_idx += 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        # Crop face
        face_roi = frame[y:y+h, x:x+w]

        # Run emotion detection every N frames
        if frame_idx % EMOTION_EVERY_N_FRAMES == 0:
            try:
                result = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)
                dominant_emotion = result[0]['dominant_emotion']
                emotion_window.append(dominant_emotion)
            except Exception as e:
                print("Emotion detection error:", e)
                continue

        # Smoothed emotion prediction
        if len(emotion_window) > 0:
            most_common_emotion = Counter(emotion_window).most_common(1)[0][0]
            feedback_score, suggestion = emotion_feedback.get(most_common_emotion, ("Medium", "Keep going."))

            # Display on screen
            cv2.putText(frame, f"Emotion: {most_common_emotion}", (x, y - 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"Score: {feedback_score}", (x, y - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
            cv2.putText(frame, suggestion, (x, y + h + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # Save to CSV with timestamp
            with open(CSV_LOG, mode="a", newline="") as file:
                writer = csv.writer(file)
                writer.writerow([
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    most_common_emotion,
                    feedback_score,
                    suggestion
                ])

        # Draw face box
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

    cv2.imshow('Facial Expression & Feedback', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
