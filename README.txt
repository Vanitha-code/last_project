# 🌊 Flood Detection and Alert System using YOLOv8 Segmentation

## 📌 Objective
- Detect flooded (water) regions using deep learning
- Calculate water coverage percentage
- Generate warning and danger alerts
- Support image, video, and webcam inputs

## 🧠 Technologies Used
- Python 3.10
- YOLOv8 (Ultralytics)
- OpenCV
- NumPy
- PyTorch
- SMTP (Email Alerts)

## 📂 Project Structure
flood_last/
├── dataset/
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   ├── masks/
│   │   ├── train/
│   │   └── val/
│   ├── labels/
│   │   ├── train/
│   │   └── val/
│   └── flood.yaml
├── src/
│   ├── generate_yolo_seg_labels.py
│   ├── train_yolov8_seg.py
│   └── flood_detection_yolov8.py
├── weights/
│   └── yolov8_water_seg.pt
├── runs/
│   └── segment/
├── .venv/
└── README.md

## 📊 Dataset Details
- Flood images collected from real-world scenarios
- Pixel-wise segmentation masks
- YOLOv8 polygon format labels
- Train and validation split

## 🏷️ Label Format
- Class ID: 0 (Water)
- Normalized polygon coordinates
- One .txt file per image

## ⚙️ Environment Setup
python -m venv .venv
.venv\Scripts\activate
pip install ultralytics opencv-python numpy torch polars[rtcompat]

## 🏋️ Model Training
python src/train_yolov8_seg.py

- Model: yolov8n-seg.pt
- Epochs: 30
- Image Size: 416
- Device: CPU

## 🧪 Flood Detection Execution
python src/flood_detection_yolov8.py

## 🎥 Input Options
- 1 → Webcam
- 2 → Video
- 3 → Image

## 🚨 Alert Thresholds
- Normal: < 50%
- Warning: ≥ 50%
- Danger: ≥ 60%

## 🔊 Alert Types
- Beep sound
- Email notification
- On-screen warning message

## 📧 Email Configuration
- Gmail App Password required
- Configure inside flood_detection_yolov8.py

## 📷 Output
- Original frame
- Water-segmented region
- Water percentage display
- Alert status message

## 💡 Key Features
- Segmentation-based flood detection
- Works on images, videos, and webcam
- CPU compatible
- Real-time alert system

## 🔮 Future Enhancements
- SMS alerts
- Mobile application
- Multi-class flood segmentation
- CCTV integration

## 👩‍💻 Author
- Vanitha

## 📜 License
- Educational and research use only
