import cv2
from fer import FER
ALLOWED_EMOTIONS = ["neutral", "happy", "sad", "surprise"]
detector = FER(mtcnn=False)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
window_name = "Emotion Detection"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(
    window_name,
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)
print("Emotion detection started. Press Q to exit.")
while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    small_frame = cv2.resize(frame, (640, 360))
    results = detector.detect_emotions(small_frame)
    if results:
        face = results[0]
        emotions = face["emotions"]
        x, y, w, h = face["box"]
        scale_x = frame.shape[1] / 640
        scale_y = frame.shape[0] / 360
        x, y, w, h = int(x * scale_x), int(y * scale_y), int(w * scale_x), int(h * scale_y)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        filtered_emotions = {k: emotions[k] for k in ALLOWED_EMOTIONS}
        dominant_emotion = max(filtered_emotions, key=filtered_emotions.get)
        cv2.putText(
            frame,
            f"MOOD: {dominant_emotion.upper()}",
            (x, y - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2
        )
        y_text = 30
        for emo, score in filtered_emotions.items():
            text = f"{emo.upper()}: {score * 100:.1f}%"
            cv2.putText(
                frame,
                text,
                (20, y_text),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )
            y_text += 25
    cv2.imshow(window_name, frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
