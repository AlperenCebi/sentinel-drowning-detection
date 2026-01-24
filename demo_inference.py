"""
Simple demo inference for SENTINEL
Example only – not full project
"""

from ultralytics import YOLO

def main():
    model = YOLO("yolov8n.pt")
    model.predict(source="input.mp4", save=True, conf=0.25)

if __name__ == "__main__":
    main()
