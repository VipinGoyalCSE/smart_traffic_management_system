import os
import sys
import cv2
import json
import subprocess

raw_path = input("Video ka path daalein (ya video file yahan drag-and-drop karein): ").strip()

# macOS drag-and-drop quotes aur escaped spaces clean karein
video_path = raw_path.strip("'").strip('"').replace("\\ ", " ")

if not os.path.exists(video_path):
    print(f"Error: File nahi mili -> {video_path}")
    sys.exit(1)

lanes_input = input("Road par kitni lanes hain? (Default 4 ke liye seedha Enter dabayein): ").strip()
lanes = int(lanes_input) if lanes_input.isdigit() and int(lanes_input) > 0 else 4

cap = cv2.VideoCapture(video_path)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()

if w == 0 or h == 0:
    print("Error: Ye valid video file nahi hai ya read nahi ho pa rahi.")
    sys.exit(1)

config = {
    "video_path": video_path,
    "roi_mode": "straight",
    "parameters": {
        "num_road_lanes": lanes,
        "target_width": 25.0,
        "target_height": 100.0
    },
    "polygons": {
        "source": [
            [int(w * 0.2), int(h * 0.35)],
            [int(w * 0.8), int(h * 0.35)],
            [int(w * 0.95), int(h * 0.95)],
            [int(w * 0.05), int(h * 0.95)]
        ]
    }
}

with open("traffic_config.json", "w") as f:
    json.dump(config, f, indent=2)

print(f"\nConfig ready: {os.path.basename(video_path)} ({w}x{h}, {lanes} lanes)")
print("Starting traffic_monitor.py...\n")

subprocess.run([sys.executable, "traffic_monitor.py"])
