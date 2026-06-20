from ultralytics import YOLO
import cv2

# Load model
model = YOLO("yolov8n.pt")

# Load image
img = cv2.imread("robot_view.jpg")

# Run inference
results = model(img)

for r in results:

    print("\nDetections:")

    for box in r.boxes:

        cls = int(box.cls[0])

        conf = float(box.conf[0])

        print(
            model.names[cls],
            round(conf, 2)
        )

    annotated = r.plot()

cv2.imshow(
    "YOLO Detection",
    annotated
)

cv2.waitKey(0)
cv2.destroyAllWindows()