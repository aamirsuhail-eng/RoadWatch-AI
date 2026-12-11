
import cv2
from ultralytics import YOLO

# Load lightweight YOLO model
model = YOLO("yolo11n.pt")

# Vehicle classes in the COCO dataset
VEHICLE_CLASSES = [2, 3, 5, 7]
# 2 = car, 3 = motorcycle, 5 = bus, 7 = truck

# Open laptop webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

print("RoadWatch AI - Live Vehicle Detection Started")
print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to read camera frame.")
        break

    # Run YOLO detection
    results = model(frame, verbose=False)

    # Draw detections
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            if class_id in VEHICLE_CLASSES and confidence > 0.45:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                label = f"{model.names[class_id]} {confidence:.2f}"

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

    # Display project name
    cv2.putText(
        frame,
        "RoadWatch AI | Live Vehicle Detection",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.imshow("RoadWatch AI - Live Detection", frame)

    # Press q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
