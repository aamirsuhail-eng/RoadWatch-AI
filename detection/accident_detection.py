
from pathlib import Path
import cv2
from tkinter import Tk, filedialog
from ultralytics import YOLO

# Load model
MODEL_PATH = Path(__file__).resolve().parent / "best.pt"
model = YOLO(str(MODEL_PATH))

print("RoadWatch AI - Accident Image Test")
print("Model classes:", model.names)

# Open image picker
root = Tk()
root.withdraw()
root.attributes("-topmost", True)

image_path = filedialog.askopenfilename(
    title="Select an accident or traffic image",
    filetypes=[
        ("Image files", "*.jpg *.jpeg *.png *.webp *.bmp"),
        ("All files", "*.*")
    ]
)

root.destroy()

if not image_path:
    print("No image selected.")
    exit()

# Load image
image = cv2.imread(image_path)

if image is None:
    print("Error: Could not read selected image.")
    exit()

print("Image loaded successfully!")

# Run prediction
results = model.predict(image, conf=0.25, verbose=False)

accident_detected = False

for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        label = model.names[class_id]

        print(f"Detected: {label} | Confidence: {confidence:.2f}")

        if label.lower() == "accident":
            accident_detected = True

if accident_detected:
    print("\n⚠️ ACCIDENT DETECTED!")
else:
    print("\nNo accident detected.")

# Display annotated result
annotated_image = results[0].plot()

cv2.imshow("RoadWatch AI - Accident Detection", annotated_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
