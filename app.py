import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from collections import defaultdict
import time

face_cascade = cv2.CascadeClassifier(
    r"C:\Users\hp\Desktop\Emotion detection\haarcascade_frontalface_default.xml"
)

model = tf.keras.models.load_model(
    r"C:\Users\hp\Desktop\Emotion detection\emotion_model.h5",
    compile=False
)

emotion_labels = {
    0: "Angry",
    1: "Disgusted",
    2: "Fearful",
    3: "Happy",
    4: "Neutral",
    5: "Sad",
    6: "Surprised"
}

emotion_count = defaultdict(int)

plt.ion()
fig, ax = plt.subplots()

cap = cv2.VideoCapture(0)
start_time = time.time()
RESET_TIME = 10  

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]

        if face.size == 0:
            continue

        face = cv2.resize(face, (48, 48))
        face = face.astype("float32") / 255.0
        face = face.reshape(1, 48, 48, 1)

        prediction = model.predict(face, verbose=0)
        emotion_index = np.argmax(prediction)
        emotion = emotion_labels[emotion_index]
        confidence = prediction[0][emotion_index] * 100

        emotion_count[emotion] += 1

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"{emotion} ({confidence:.1f}%)",
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 0, 0),
            2
        )

    if time.time() - start_time > RESET_TIME:
        emotion_count.clear()
        start_time = time.time()

    ax.clear()
    emotions = list(emotion_labels.values())
    counts = [emotion_count[e] for e in emotions]
    total = sum(counts) if sum(counts) > 0 else 1
    percentages = [(c / total) * 100 for c in counts]
    
    ax.bar(emotions, percentages)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Live Emotion Distribution")

    plt.pause(0.01)
    cv2.imshow("Live Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
plt.ioff()
plt.show()
