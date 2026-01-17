from ultralytics import YOLO
import cv2 as cv

model = YOLO("yolov8n.pt")
cap = cv.VideoCapture(1);

while 1:
    ret,frame = cap.read()
    if not ret:
        break
    
    results = model(frame)
    an = results[0].plot()
    cv.imshow("Data rec", an)
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()