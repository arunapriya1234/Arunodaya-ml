
import cv2

cap = cv2.VideoCapture(2, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera 2 could not be opened.")
    raise SystemExit

print("Camera 2 opened. Move your phone to test the live feed.")
print("Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret or frame is None:
        print("No frame received.")
        break

    cv2.imshow("Camera 2 - Live Feed Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
