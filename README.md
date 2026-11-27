
1. Windows PC par (100% Terminal se)
Step 1: Python aur Git install karein
Start menu se Command Prompt (cmd) ya PowerShell kholein aur ye dono commands chalayein:

DOS
winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
winget install -e --id Git.Git --accept-package-agreements --accept-source-agreements
(Install hone ke baad Command Prompt ko band karke dobara kholein, taaki python aur git PATH mein load ho jayein.)

Step 2: Project setup aur AI Engine chalayein (Window 1)

DOS
git clone https://github.com/VipinGoyalCSE/smart_traffic_management_system.git
cd smart_traffic_management_system
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run.py
(Video path mangne par koi bhi .mp4 video drag-and-drop karke Enter dabayein, phir lanes ke liye seedha Enter dabayein.)

Step 3: Live Dashboard chalayein (Window 2)
Ek naya Command Prompt kholein aur chalayein:

DOS
cd smart_traffic_management_system
python -m streamlit run app.py
2. Mac par (100% Terminal se)
Step 1: Python3 aur Git install karein
Terminal mein chalayein aur pop-up mein Install par click karein:

Bash
xcode-select --install
Step 2: Project setup aur AI Engine chalayein (Tab 1)

Bash
git clone https://github.com/VipinGoyalCSE/smart_traffic_management_system.git
cd smart_traffic_management_system
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
python3 run.py
(Video path mangne par Finder se koi bhi .mp4 video drag-and-drop karke Enter dabayein, phir lanes ke liye seedha Enter dabayein.)

Step 3: Live Dashboard chalayein (Tab 2)Cmd + T dabakar naya tab kholein aur chalayein:

Bash
cd smart_traffic_management_system
python3 -m streamlit run app.py








# Traffic Surveillance & Cognitive Digital Twin System

A real-time traffic analysis platform that uses YOLOv8 and computer vision to detect vehicles, estimate speeds, flag lane crossings, compute traffic risk scores, predict future traffic density and risk, adaptively control traffic signal timings, detect emergency vehicles via a custom-trained dual-model pipeline, and mirror the live scene into a **SUMO-powered digital twin** rendered in an interactive web dashboard — all from video footage, for straight roads, divided carriageways, or full intersections.

> **Tip — Run the analysis engine on Google Colab with a T4 GPU**
> Processing traffic video with `yolov8x.pt` at high resolution (plus a second custom model pass) is compute-intensive. If you don't have a local GPU, **Google Colab's free T4 GPU** is an excellent option that can be 10–20× faster than CPU.
> 1. Go to [colab.research.google.com](https://colab.research.google.com) and create a new notebook.
> 2. Enable the GPU: **Runtime → Change runtime type → T4 GPU → Save**.
> 3. Upload `traffic_monitor.py`, `adaptive_signal.py`, `best.pt`, `traffic_config.json` (see [ROI Calibration](#roi-calibration) below), and your video, then install dependencies and run the script in a cell.
> 4. Download `output.mp4` and the CSV files from the Colab file browser when done.
>
> ```python
> # In a Colab cell:
> !pip install ultralytics supervision opencv-python-headless numpy pandas matplotlib tqdm
> !python traffic_monitor.py
> ```
>
> The **digital twin dashboard** (`app.py`) is a separate, always-on Streamlit process meant to run alongside `traffic_monitor.py` — typically on a local machine or a server with SUMO installed — reading the live telemetry the analysis engine publishes each frame. See [Digital Twin Dashboard](#digital-twin-dashboard) below.

---

## Features

- **ROI Calibration Tool** — A standalone Tkinter + OpenCV GUI (`roi_calibrator.py`) for interactively drawing lane/approach polygons on the first frame of your video and generating a `traffic_config.json`. No more hand-editing pixel coordinates in the analysis script.
- **Three Road Topologies** — The analysis engine supports three calibrated ROI modes, selected in the calibrator and consumed automatically by `traffic_monitor.py`:
  - **Straight** — a single carriageway with N parallel lanes.
  - **Divided** — two independent carriageways split by a physical median, each with its own lane count and independently calibrated perspective transform.
  - **Intersection** — a 3-way (T-junction) or 4-way crossing, with a separately calibrated approach (North/South/East/West) for each direction of traffic plus a shared junction box.
- **Vehicle Detection & Tracking** — Detects cars, motorcycles, buses, and trucks using YOLOv8, tracked across frames with ByteTrack.
- **Emergency Vehicle Detection (Dual-Model Approach)** — Runs a second, custom-trained YOLOv8 model (`best.pt`) in parallel with the standard model to detect ambulances, fire trucks, and police vehicles. Detections from the custom model are spatially matched to the standard model's tracked boxes, permanently "upgrading" that vehicle's class label so it stays correctly identified across frames even if the emergency model misses it in later frames.
- **Emergency Signal Priority Override** — When an emergency vehicle is detected in a lane (or approach, in intersection mode), the adaptive signal controller immediately forces that lane/approach's signal to GREEN, overriding normal adaptive logic, and logs the event to `emergency_activation_log.txt`.
- **Speed Estimation** — Computes per-vehicle speed in km/h using perspective transformation to map pixel coordinates to real-world distances, independently calibrated per carriageway/approach.
- **Overspeed Detection** — Flags and highlights vehicles exceeding a configurable speed limit.
- **Lane Crossing Detection** — Detects illegal lane changes using the calibrated polygon boundaries; logs events and displays on-screen alerts.
- **Traffic Risk Scoring** — Calculates a composite risk score per frame based on vehicle count, speed variance, and congestion level.
- **Risk Trend Analysis** — Classifies whether the traffic risk is **Increasing**, **Decreasing**, or **Stable** by fitting a linear trend to the recent risk score history.
- **Traffic Density Prediction** — Forecasts the number of vehicles expected on the road `N` seconds into the future using linear regression over a rolling history window, and pre-classifies predicted congestion level.
- **Predicted Risk Score** — Projects the traffic risk score `N` seconds ahead using the same linear regression approach applied to the rolling risk score history.
- **Congestion Monitoring** — Classifies traffic density as Low, Medium, or High and triggers on-screen warning banners.
- **Adaptive Signal Control (Lane & Intersection)** — Dynamically adjusts green signal durations based on real-time vehicle density, speed variance, and congestion level.
  - `AdaptiveSignalController` — independent GREEN → YELLOW → RED cycles per lane, used in **straight** and **divided** modes.
  - `IntersectionSignalController` — a single-ring, fixed-sequence controller that gives exactly one approach right-of-way at a time, cycling clockwise starting from West and skipping any approach not calibrated (e.g. a T-junction), used in **intersection** mode.
  - Both include emergency override to force green for critically congested lanes/approaches **and** for those carrying a detected emergency vehicle (emergency override always takes precedence).
- **Decision Recommendation Engine** — Produces live actionable recommendations (e.g. "URGENT: Emergency Priority", "Issue Congestion Alert", "Increase/Reduce Green Duration") based on emergency status, predicted congestion, and risk trend, prioritized in that order.
- **Digital Twin Dashboard** — A Streamlit web app (`app.py`) that mirrors the live analysis session in real time:
  - Reads live telemetry (`/dev/shm/live_state.json`) and the current annotated frame (`current_frame.jpg`) published by `traffic_monitor.py` every frame.
  - Renders a **SUMO/TraCI-backed simulated scene** as an SVG "digital twin" of the calibrated ROI — vehicles, lanes, median (divided mode) or junction box and per-approach signal heads (intersection mode) — scaled to the exact real-world ROI dimensions from calibration.
  - Falls back to a clearly labeled "fallback plot mode" if the SUMO/TraCI engine can't be started, so the dashboard stays usable without a working SUMO install.
  - Side-by-side real-world camera feed and simulated twin, live metrics panel (vehicle count, congestion, risk, emergency status), and a color-coded legend (overspeeding, lane crossing, emergency, nominal).
- **Annotated Video Output** — Produces an output video with bounding boxes, speed labels, trace trails, HUD stats (including live predictions, risk trend, and recommendations), adaptive signal status, emergency vehicle highlighting, and warning banners.
- **CSV Data Export** — Writes per-frame, per-vehicle summary, and per-frame metrics CSVs (including predicted density and predicted risk) for downstream analysis.
- **Post-run Plots** — Generates matplotlib charts of overspeed events, lane crossings, and risk scores over time.

---

## Project Structure

```
.
├── roi_calibrator.py               # Interactive GUI: draw ROI polygons, generate traffic_config.json
├── traffic_config.json             # Calibration output (generated by roi_calibrator.py)
├── traffic_monitor.py              # Main analysis script
├── adaptive_signal.py              # Adaptive signal controller module (lane + intersection)
├── app.py                          # Digital twin dashboard (Streamlit + SUMO/TraCI)
├── assets/                         # Vehicle icon images used by the digital twin (car/truck/bus/etc.)
├── best.pt                         # Custom-trained emergency vehicle detection model
├── traffic_emergency.mp4           # Input video (user-supplied)
├── output.mp4                      # Annotated output video (generated)
├── vehicle_speeds.csv              # Per-frame vehicle data (generated)
├── vehicle_speed_summary.csv       # Per-vehicle summary (generated)
├── frame_metrics.csv               # Per-frame aggregate metrics with predictions (generated)
├── emergency_activation_log.txt    # Log of emergency signal override events (generated)
├── current_frame.jpg               # Latest annotated frame, published for the dashboard (generated)
└── /dev/shm/live_state.json        # Live telemetry snapshot, published every frame (generated, in-memory)
```

---

## Requirements

**Python 3.8+**

### Analysis engine (`traffic_monitor.py`, `adaptive_signal.py`, `roi_calibrator.py`)

```bash
pip install ultralytics supervision opencv-python numpy pandas matplotlib tqdm
```

| Package | Purpose |
|---|---|
| `ultralytics` | YOLOv8 model inference (both standard and custom emergency model) |
| `supervision` | Tracking, annotation, video I/O |
| `opencv-python` | Frame processing, perspective transform, ROI calibration GUI |
| `numpy` | Array math and linear regression (`np.polyfit`) |
| `pandas` | CSV loading for plot generation |
| `matplotlib` | Post-run metric charts |
| `tqdm` | Progress bar |
| `tkinter` | ROI calibrator UI (bundled with most Python installs; on Linux may need `python3-tk`) |

### Digital twin dashboard (`app.py`)

```bash
pip install streamlit pillow
```

Plus a working **SUMO** (Simulation of Urban MObility) installation with its Python **TraCI** bindings on your `PYTHONPATH`, and the `sumo` and `netconvert` binaries available on `PATH`:

| Package / Tool | Purpose |
|---|---|
| `streamlit` | Dashboard web app framework |
| `pillow` | Image handling for vehicle icon assets |
| `sumo` / `traci` | Microscopic traffic simulation engine and its Python control API — powers the digital twin's physics layer |
| `netconvert` | SUMO tool used to auto-generate a placeholder network on first launch |

> If SUMO isn't installed or `traci.start()` fails for any reason, the dashboard still runs — it shows a **"FALLBACK PLOT MODE"** status pill instead of **"SUMO ENGINE ONLINE"** and continues rendering the twin from the live telemetry alone.

---

## Setup

### 1. Download / place the YOLO models

The script uses `yolov8x.pt` by default for general vehicle detection. It will auto-download on first run if you have `ultralytics` installed. To use a lighter model, change `MODEL_NAME` in `traffic_monitor.py`:

```python
MODEL_NAME = "yolov8n.pt"  # nano — fastest
MODEL_NAME = "yolov8s.pt"  # small
MODEL_NAME = "yolov8x.pt"  # extra-large — most accurate (default)
```

In addition, place your **custom-trained emergency vehicle model** (`best.pt`) at the path pointed to by `EMERGENCY_MODEL_PATH`. This model must be trained to detect the following classes, in this order:

```
0 = Ambulance
1 = Fire Truck
2 = Police Vehicle
```

### 2. Prepare your video

Place your traffic video somewhere accessible and note its path — you'll select it in the ROI calibrator in the next step, which writes it into `traffic_config.json` for you.

### 3. ROI Calibration

Geometry (SOURCE quads, lane counts, target real-world dimensions, approach lengths, junction box) is **no longer hand-edited** as Python arrays. Instead, run the calibrator once per camera setup:

```bash
python roi_calibrator.py
```

This opens a GUI where you:

1. **Browse** to select your video file.
2. Choose a **calibration mode**:
   - **Straight (1 Polygon)** — enter number of lanes, target width, and target height (metres).
   - **Divided (2 Polygons)** — enter lane counts for left/right carriageways, the median gap, and target height.
   - **Intersection (3–4 Approaches + Junction)** — check which of North/South/East/West are present (minimum 3), and enter lane count + approach length for each.
3. Click **Next: Draw Polygons & Save**, then, for each region prompted, **left-click 4 points** on the video frame to outline it (right-click to undo a point, Enter to confirm, Q/Esc to cancel). For intersection mode you'll draw one polygon per active approach, then a final polygon for the shared **junction box**.

The result is written to `traffic_config.json` in the working directory, containing the video path, ROI mode, all parameters, and every calibrated polygon. `traffic_monitor.py` reads this file at startup — set `CONFIG_PATH` at the top of the script if you keep it somewhere other than the default location.

To find good corner points, it helps to have the calibrator window resized (it opens resizable) and to zoom into the road edges before clicking.

### 4. Configure emergency detection thresholds

Emergency detection has its own confidence and NMS thresholds, separate from the standard model, since custom-trained models often need stricter filtering to avoid false positives:

```python
em_detections = em_detections[em_detections.confidence > 0.75]  # High confidence threshold
em_detections = em_detections.with_nms(0.3)                     # Aggressive NMS
em_detections = em_detections[np.isin(em_detections.class_id, [0, 1, 2])]  # Enforce known classes
```

The emergency model runs at a fixed inference resolution of `640px` (independent of `MODEL_RESOLUTION`), since custom models are commonly trained at that size and running them at a mismatched resolution can cause spurious detections.

### 5. (Optional) Install SUMO for the digital twin

The dashboard's simulated scene is driven by SUMO via TraCI. Install SUMO for your platform (see [sumo.dlr.de](https://sumo.dlr.de) for OS-specific instructions) and make sure `SUMO_HOME`, `sumo`, and `netconvert` are resolvable. `app.py` will attempt to auto-detect `SUMO_HOME` at `/usr/share/sumo` or `/usr/local/share/sumo` if the environment variable isn't already set. On first launch, it auto-generates a minimal placeholder network (`twin.net.xml` / `twin.sumocfg`) sized to match your calibrated ROI, purely to get the TraCI engine running — the visible twin itself is rendered from live telemetry, not from SUMO's own road geometry.

### 6. (Optional) Add vehicle icon assets

Place PNG/JPG vehicle images in an `assets/` folder next to `app.py` (e.g. `car_icon.png`, `truck_icon.png`, `bus_icon.png`, `firetruck_icon.png`) for the digital twin to render image-based vehicle sprites instead of plain shapes. Missing assets are skipped gracefully.

---

## Usage

Run the analysis engine (produces the annotated video, CSVs, and — every frame — the live telemetry file the dashboard reads):

```bash
python traffic_monitor.py
```

The script starts processing immediately with no GUI interaction required (assuming `traffic_config.json` already exists from calibration). A progress bar tracks frame-by-frame progress.

In a separate terminal, launch the digital twin dashboard to watch the session live:

```bash
streamlit run app.py
```

Open the URL Streamlit prints (typically `http://localhost:8501`). The dashboard polls `/dev/shm/live_state.json` and `current_frame.jpg` continuously, so it will show a "waiting for live feed" state until `traffic_monitor.py` is actively running and has written its first frame of telemetry.

---

## ROI Calibration

### Straight Mode

One polygon, one perspective transform. Parameters: `num_road_lanes`, `target_width`, `target_height` (real-world metres the polygon maps to).

### Divided Mode

Two independently drawn and calibrated polygons — `source_left` and `source_right` — each with its own lane count, side by side with `median_gap` real-world units of physical median between them. `target_height` is shared across both carriageways.

### Intersection Mode

One polygon per active approach (minimum 3 of North/South/East/West — a T-junction omits one), each with its own `num_lanes` and approach `length`, plus one additional polygon for the **junction box**: the shared patch of pavement where all approaches physically overlap. Vehicles turning, waiting, or passing through the junction box are tracked separately from any single approach's lane grid. All approaches and the junction box are transformed into one unified twin-space coordinate system shaped like the intersection itself (cross/plus/T), so the digital twin can render them as a single coherent scene.

All three modes are saved to `traffic_config.json` and picked up automatically — `traffic_monitor.py` and `adaptive_signal.py` branch their entire geometry, lane-assignment, and signal-control logic on `roi_mode` read from that file.

---

## Configuration Reference

### `traffic_monitor.py`

| Parameter | Default | Description |
|---|---|---|
| `CONFIG_PATH` | *(project-specific path)* | Path to the `traffic_config.json` produced by `roi_calibrator.py` |
| `TARGET_VIDEO_PATH` | `output.mp4` (env override: `TRAFFIC_OUTPUT_VIDEO_PATH`) | Annotated output video path |
| `CSV_PER_FRAME` | `vehicle_speeds.csv` (env override: `TRAFFIC_CSV_PER_FRAME`) | Per-frame vehicle data export |
| `CSV_SUMMARY` | `vehicle_speed_summary.csv` (env override: `TRAFFIC_CSV_SUMMARY`) | Per-vehicle summary export |
| `CSV_FRAME_METRICS` | `frame_metrics.csv` (env override: `TRAFFIC_CSV_FRAME_METRICS`) | Per-frame aggregate metrics export (includes predictions) |
| `CONFIDENCE_THRESHOLD` | `0.3` | Minimum YOLO detection confidence (standard model) |
| `IOU_THRESHOLD` | `0.5` | NMS IoU threshold (standard model) |
| `MODEL_NAME` | `yolov8x.pt` | YOLO model weights (standard vehicle detection) |
| `MODEL_RESOLUTION` | `960` | Inference resolution (pixels) for the standard model |
| `EMERGENCY_MODEL_PATH` | *(project-specific path)* | Path to the custom-trained emergency vehicle model |
| `EMERGENCY_CLASSES` | `AMBULANCE, FIRE TRUCK/FIRE_TRUCK, POLICE VEHICLE/POLICE_VEHICLE` | Class-name labels recognized as emergency vehicles |
| `SPEED_LIMIT` | `60.0` | Speed limit in km/h |
| `HIGH_DENSITY_THRESHOLD` | `10` | Vehicle count to trigger high-density alert |
| `CONGESTION_THRESHOLDS` | `low: 5, medium: 10` | Vehicle count thresholds for congestion levels |
| `RISK_WEIGHTS` | `α=1.2, β=0.4, γ=3.0` | Weights for risk score formula |
| `ROI_MODE`, `SOURCE(_LEFT/_RIGHT)`, lane counts, approach lengths, `TARGET_WIDTH/HEIGHT`, `median_gap` | *(from `traffic_config.json`)* | All geometry/calibration, loaded at startup — see [ROI Calibration](#roi-calibration) |

Emergency model-specific inference settings (hard-coded inline near the detection loop):

| Setting | Default | Description |
|---|---|---|
| Emergency inference resolution | `640` | Fixed resolution for the custom model, independent of `MODEL_RESOLUTION` |
| Emergency confidence threshold | `0.75` | Minimum confidence for the custom model (stricter than standard model) |
| Emergency NMS IoU | `0.3` | Aggressive NMS to remove duplicate/overlapping emergency detections |
| Emergency class IDs | `0, 1, 2` | Enforced class IDs: Ambulance, Fire Truck, Police Vehicle |

### `adaptive_signal.py`

Signal timing parameters are tunable at the top of `adaptive_signal.py` and apply to **both** `AdaptiveSignalController` (lane mode) and `IntersectionSignalController` (intersection mode):

| Parameter | Default | Description |
|---|---|---|
| `BASE_GREEN_SEC` | `20.0` | Default green phase duration (seconds) |
| `BASE_RED_SEC` | `15.0` | Default red phase duration (seconds) |
| `MIN_GREEN_SEC` | `8.0` | Minimum green time (floor) |
| `MAX_GREEN_SEC` | `60.0` | Maximum green time (cap, to prevent starvation) |
| `YELLOW_SEC` | `3.0` | Fixed yellow phase duration |
| `DENSITY_WEIGHT` | `1.5` | Extra seconds per vehicle above the low-density threshold |
| `SPEED_VAR_WEIGHT` | `0.4` | Extra seconds per unit of speed standard deviation |
| `CONGESTION_BONUS` | `low: 0, medium: 8, high: 20` | Flat green-time bonus (seconds) by congestion level |
| `LOW_DENSITY_THRESH` | `3` | Vehicle count below which no density bonus is applied |
| `APPROACH_COMPASS_ORDER` | `west, north, east, south` | Fixed clockwise cycling order used by `IntersectionSignalController`, starting from West; missing approaches are skipped |

### `app.py` (Digital Twin Dashboard)

| Setting | Default | Description |
|---|---|---|
| Live state path | `/dev/shm/live_state.json` | In-memory file `traffic_monitor.py` writes telemetry to every frame |
| Live frame path | `current_frame.jpg` | Latest annotated frame, written by `traffic_monitor.py` for the dashboard's camera panel |
| `SUMO_HOME` | auto-detected (`/usr/share/sumo` or `/usr/local/share/sumo`) | Can be set manually as an environment variable before launch |
| Twin scaffold files | `twin.nod.xml`, `twin.edg.xml`, `twin.net.xml`, `twin.sumocfg` | Auto-generated placeholder SUMO network, sized from the live ROI dimensions (or a generic fallback if telemetry isn't available yet) |
| `assets/` | *(project directory)* | Vehicle icon images for the twin's SVG scene |

---

## Traffic Prediction & Risk Trend

### Overview

Every frame, the system maintains two rolling history buffers (each capped at `HISTORY_WINDOW_SEC` × fps samples):

- `global_density_history` — vehicle count per frame
- `global_risk_history` — risk score per frame

Once at least 3 seconds of data has accumulated in a buffer, the system fits a **first-degree polynomial (linear regression)** using NumPy's `np.polyfit` and extrapolates `PREDICTION_HORIZON_SEC` seconds into the future.

### Traffic Density Prediction

```
predicted_density = m × future_frame + c
```

Where `m` and `c` are the slope and intercept of the linear fit over the recent density history, and `future_frame` is the frame index at `PREDICTION_HORIZON_SEC` seconds ahead. The result is clamped to `≥ 0` to prevent negative vehicle counts.

The predicted density is then classified into a **predicted congestion level** (Low / Medium / High) using the same `CONGESTION_THRESHOLDS` as the live reading.

### Predicted Risk Score

```
predicted_risk = m_risk × future_frame + c_risk
```

The same linear regression approach is applied to `global_risk_history` to project the risk score `PREDICTION_HORIZON_SEC` seconds ahead.

### Risk Trend

The risk trend is derived by comparing the predicted risk score to the current risk score:

| Condition | Trend label |
|---|---|
| `predicted_risk > current_risk + 1.0` | `Increasing` |
| `predicted_risk < current_risk − 1.0` | `Decreasing` |
| Otherwise | `Stable` |

All three values (predicted density, predicted congestion, predicted risk, and risk trend) are displayed live in the HUD and exported to `frame_metrics.csv`.

---

## Emergency Vehicle Detection (Dual-Model Approach)

### Overview

The system runs **two YOLOv8 models in parallel** on every frame:

1. **Standard model** (`yolov8x.pt`) — detects and tracks general vehicle classes (car, motorcycle, bus, truck) via ByteTrack, providing stable tracker IDs across frames.
2. **Custom emergency model** (`best.pt`) — a separately trained YOLOv8 model that detects ambulances, fire trucks, and police vehicles specifically.

This dual-model design keeps general vehicle tracking robust (the standard model is well-generalized and stable) while letting a specialized model handle the harder, rarer task of emergency vehicle recognition — instead of relying on one model to do both jobs.

### How Detections Are Merged

Since the emergency model does not track vehicles across frames itself, its detections are **spatially matched** to the standard model's currently tracked boxes each frame:

```python
for each emergency detection:
    compute its center point (em_cx, em_cy)
    for each standard-model tracked box:
        if the emergency detection's center falls inside that tracked box:
            permanently relabel that tracker_id's class as the emergency class
            (e.g. "AMBULANCE", "FIRE TRUCK", "POLICE VEHICLE")
```

Once a tracked vehicle is relabeled as an emergency class, that label is **locked in** — the standard model is prevented from overwriting it in later frames, even if the emergency model temporarily fails to detect it again. This avoids flickering between "Car" and "Ambulance" labels on the same vehicle.

### Detection Filtering

The custom model uses stricter filtering than the standard model to reduce false positives typical of smaller, specialized datasets:

- **Confidence threshold**: `0.75` (vs. `0.3` for the standard model)
- **Inference resolution**: fixed at `640px` (matching the model's training resolution)
- **NMS**: `0.3` IoU to eliminate duplicate overlapping boxes
- **Class enforcement**: only class IDs `0` (Ambulance), `1` (Fire Truck), and `2` (Police Vehicle) are accepted

### Visual Priority

Emergency vehicles take the **highest annotation priority** in the color/label system, in both the annotated video and the digital twin:

```
Emergency (orange/red) > Lane Crossing (purple) > Overspeed (red) > Normal (green)
```

An emergency vehicle is drawn distinctly regardless of its speed or lane-crossing status, so it's immediately visible in both the output video and the live twin.

### Signal Priority Override

When an emergency vehicle is detected in a lane (straight/divided) or approach (intersection), the system **immediately forces that lane or approach's signal to GREEN**, taking priority over both normal adaptive logic and the high-congestion fallback override:

```python
signal_controller.force_green(emergency_lane_or_approach)
```

### Emergency Activation Logging

Each time an emergency override is triggered for a **new** vehicle (tracked by its unique tracker ID, so the same vehicle isn't logged repeatedly across frames), an entry is appended to `emergency_activation_log.txt`:

```
Frame 342 (Time: 11.4s) - OVERRIDE ACTIVATED: AMBULANCE (ID: 17) in Lane 2
```

### Decision Recommendation Engine

A lightweight rule-based engine produces a live recommendation each frame, with emergency status taking top priority:

| Priority | Condition | Recommendation |
|---|---|---|
| 1 | Emergency vehicle detected | `URGENT: Emergency Priority (<class>)` + `Recommend Alternate Routing` |
| 2 | Predicted congestion is High, or risk trend is Increasing at medium+ density | `Issue Congestion Alert` + `Recommend Alternate Routing` |
| 3 | Predicted risk is very high (erratic speeds) | `Issue Erratic Traffic / Speed Alert` |
| 4 | Predicted congestion is Medium | `Increase Green Duration` |
| 5 | Predicted congestion is Low | `Reduce Green Duration` |
| 6 | None of the above | `Maintain Nominal Timing` |

The top 2 recommendations are shown live in the HUD.

---

## Adaptive Signal Control

The adaptive signal system (`adaptive_signal.py`) runs alongside the main detector and adjusts green light durations every frame based on live lane/approach data. Which controller is active depends entirely on the calibrated `roi_mode`.

### Lane Mode — `AdaptiveSignalController` (straight / divided)

Each lane gets its own independent signal phase cycle: **GREEN → YELLOW → RED → GREEN**. The green duration is recomputed each cycle using:

```
green = BASE_GREEN_SEC
      + DENSITY_WEIGHT  × max(0, vehicle_count − LOW_DENSITY_THRESH)
      + SPEED_VAR_WEIGHT × speed_std_dev_kmh
      + CONGESTION_BONUS[congestion_level]
```

The result is clamped to `[MIN_GREEN_SEC, MAX_GREEN_SEC]`.

### Intersection Mode — `IntersectionSignalController`

A single-ring, fixed-sequence controller: exactly **one approach is GREEN → YELLOW at a time**, every other approach is RED. The cycle always starts with the **West** approach GREEN (if calibrated) and advances **clockwise** (West → North → East → South) through whichever approaches were actually calibrated — any approach missing (as in a T-junction) is simply skipped in the ring. Each approach's green duration is computed with the same adaptive formula as lane mode, evaluated continuously so the *next* approach in line always gets the most current adaptive estimate, not a stale one from its last green phase.

### Per-lane / Per-approach Stats Fed to the Controller

Every frame, the main script computes a `LaneStats` snapshot for each lane (or approach):

| Field | Description |
|---|---|
| `vehicle_count` | Number of vehicles whose bounding-box centre falls inside the lane/approach polygon |
| `avg_speed_kmh` | Mean speed of vehicles in the lane/approach |
| `speed_std_kmh` | Speed standard deviation (traffic chaos indicator) |
| `congestion_level` | `"low"` / `"medium"` / `"high"` based on vehicle count thresholds |
| `lane_crossing_count` | Active lane-crossing events in this lane |
| `overspeed_count` | Active overspeeding vehicles in this lane/approach |

### Override Priority

Two override mechanisms can force a lane/approach to GREEN, checked in this order of precedence each frame:

1. **Emergency override** (highest priority) — if an emergency vehicle is present, that lane/approach is forced green immediately, regardless of congestion state.
2. **High-congestion fallback override** — if no emergency vehicle is present, but a lane/approach is classified as `"high"` congestion and its signal is currently RED, the system forces it to GREEN to prevent severe queue build-up:

```python
signal_controller.force_green(lane_or_approach_id)
```

### Signal Phase Staggering

On startup, lane-mode signals are given staggered offsets so they naturally alternate rather than all turning green at once. Intersection mode instead always begins the ring at West by design, so ordering is deterministic rather than staggered.

### HUD Display

The adaptive signal status is rendered in the video as a live panel below the main stats HUD (`draw_signal_hud` for lane mode, `draw_intersection_signal_hud` for intersection mode), showing each lane/approach's current color, countdown timer, progress bar, and the reason for the current green adjustment (e.g. `+12s density(9v), +8s medium-cong`, or an emergency override indicator). The same signal state is published to the digital twin for live rendering there too.

---

## Digital Twin Dashboard

`app.py` is a **Streamlit** web application that runs independently of `traffic_monitor.py` and mirrors the analysis session in real time. It's designed to be left running throughout a monitoring session, refreshing continuously as new telemetry arrives.

### Architecture

- **Analysis engine → dashboard, one-way IPC:** `traffic_monitor.py` writes a JSON snapshot of the current frame's state to `/dev/shm/live_state.json` (in-memory, so it never touches disk I/O) and the latest annotated frame to `current_frame.jpg`, every frame. `app.py` polls both continuously and re-renders. No data flows back from the dashboard into the analysis engine.
- **SUMO/TraCI simulation layer:** On launch, `app.py` verifies (or generates) a minimal placeholder SUMO network sized to match the calibrated ROI's real-world dimensions, then starts a SUMO subprocess and connects to it over **TraCI**. This gives the twin a genuine microscopic-simulation physics engine underneath it rather than just replaying raw coordinates. If SUMO can't be started (not installed, binary not on `PATH`, etc.), the dashboard degrades gracefully to **"FALLBACK PLOT MODE"** — it stays fully functional, just without the SUMO physics layer.
- **SVG scene renderer:** `render_digital_twin_svg()` draws the actual visible twin — lanes, vehicles (as icons or shape sprites depending on class and available assets), heading-aware orientation (estimated frame-to-frame from each vehicle's position deltas), the median band (divided mode) or junction box and per-approach signal heads (intersection mode) — scaled and laid out to match the real calibrated geometry from `traffic_config.json`, not a generic template.

### What's Shown

- **Header status pill** — `SUMO ENGINE ONLINE` or `FALLBACK PLOT MODE`, depending on whether the TraCI connection is live.
- **Live Metrics row** — Live Vehicles, Congestion Index, Risk Level, Emergency Status (all sourced from the same per-frame state as the video HUD).
- **Real-World Feed panel** — the latest annotated camera frame from `traffic_monitor.py`.
- **Digital Twin panel** — the live SVG-rendered simulated scene, scrollable/zoomable and expandable to fullscreen, matching whichever ROI topology (straight/divided/intersection) was calibrated.
- **Legend** — color key for overspeeding, lane crossing, emergency vehicle, and nominal states, shared between the real feed's annotation colors and the twin's vehicle coloring.

### Notes on the Twin's Geometry

- ROI dimensions for the twin come **exclusively** from the live telemetry (`roi_width` / `roi_height`, themselves derived from calibration) — there's no hardcoded fallback size, since a fixed value would misrepresent any video calibrated to different real-world dimensions. Until that telemetry arrives, the twin shows a clear "waiting for calibration" state rather than guessing.
- Vehicle heading in the twin is estimated on the fly from consecutive real-world position deltas per tracker ID (not read directly from the analysis engine), since the twin only receives position snapshots, not velocity vectors.
- The placeholder SUMO network (`twin.net.xml` etc.) exists solely to give TraCI something to attach to — it is **not** what determines the twin's visible geometry; that's driven entirely by the live telemetry and `render_digital_twin_svg()`.

---

## Outputs

### Annotated Video (`output.mp4`)

Each tracked vehicle is annotated with:
- Bounding box coloured by status: **green** (normal), **red** (overspeeding), **purple** (lane crossing), **orange** (emergency vehicle)
- Label showing vehicle class (including emergency class, e.g. `AMBULANCE`) and current speed
- Motion trace trail

Lane/approach boundaries are drawn as white outlines. The HUD in the top-left corner shows:
- Live and total vehicle counts
- Congestion level and risk score
- Risk trend (`Increasing` / `Stable` / `Decreasing`)
- Predicted vehicle density `+5s` ahead and predicted congestion level
- Predicted risk score `+5s` ahead
- Overspeed and lane-crossing counts
- Top recommendations from the decision engine
- **Adaptive signal status panel** — per-lane or per-approach phase, countdown, and adjustment reason (including emergency override)

Full-width warning banners appear at the bottom for active high-density, overspeed, and lane-crossing alerts.

### Live Telemetry (`/dev/shm/live_state.json`)

Written every processed frame for the digital twin dashboard to consume. Includes frame index, timestamp, vehicle count, congestion, risk level, emergency status, full signal phase status, ROI type and dimensions, median/junction geometry (mode-dependent), per-lane polygons and lane-to-approach metadata, and the current list of tracked vehicle positions/classes.

### Per-frame CSV (`vehicle_speeds.csv`)

| Column | Description |
|---|---|
| `frame` | Frame index |
| `timestamp_sec` | Time in seconds |
| `track_id` | Unique vehicle ID |
| `vehicle_class` | Detected class (Car, Bus, Ambulance, etc. — reflects the final, upgraded class if applicable) |
| `speed_kmh` | Estimated speed |
| `overspeed_flag` | 1 if exceeding speed limit |
| `lane_crossing_flag` | 1 if crossing a lane boundary |
| `risk_score` | Composite risk score for the frame |

### Per-frame Metrics CSV (`frame_metrics.csv`)

Aggregate frame-level data including predictions — one row per frame:

| Column | Description |
|---|---|
| `frame` | Frame index |
| `timestamp_sec` | Time in seconds |
| `live_vehicles` | Active vehicle count in the frame |
| `pred_vehicles_5s` | Predicted vehicle count 5 seconds ahead |
| `overspeeding_vehicles` | Number of vehicles exceeding the speed limit |
| `lane_crossings` | Number of active lane-crossing events |
| `speed_variation` | Speed standard deviation across all vehicles (km/h) |
| `risk_score` | Current composite risk score |
| `pred_risk_score_5s` | Predicted risk score 5 seconds ahead |

### Per-vehicle Summary CSV (`vehicle_speed_summary.csv`)

One row per tracked vehicle with `track_id`, `vehicle_class` (final class, including emergency upgrades), `first_frame`, `last_frame`, `max_speed_kmh`, `avg_speed_kmh`, `overspeed_flag`, and `total_lane_crossings`.

### Emergency Activation Log (`emergency_activation_log.txt`)

Plain-text log, one line per unique emergency vehicle override event, containing the frame number, timestamp, emergency class, tracker ID, and lane/approach.

### Charts

After processing, three time-series plots are displayed:
- Overspeeding vehicle count over time
- Lane crossing count over time
- Traffic risk score over time

---

## Risk Score Formula

```
risk_score = α × active_vehicles + β × speed_std_dev + γ × congestion_level
```

Where congestion level is 1 (Low), 2 (Medium), or 3 (High), and the default weights are α = 1.2, β = 0.4, γ = 3.0.

---

## Notes

- **GPU strongly recommended.** Running `yolov8x.pt` at high resolution *plus* a second custom model pass per frame is slow on CPU. See the Google Colab T4 tip at the top of this file for a free GPU option.
- **Calibration is per-camera-angle.** `traffic_config.json`, produced by `roi_calibrator.py`, is specific to a single camera position and zoom. Any change in camera position or zoom requires re-running the calibrator.
- The script detects COCO classes 2 (car), 3 (motorcycle), 5 (bus), and 7 (truck) via the standard model. Other vehicle types are ignored unless caught by the emergency model.
- The custom emergency model (`best.pt`) must be trained on classes `0=Ambulance`, `1=Fire Truck`, `2=Police Vehicle` in that order — the script enforces these IDs directly.
- Emergency class relabeling is **sticky**: once a tracker ID is identified as an emergency vehicle, it will not be reverted to a standard vehicle class for the rest of the video, even if later frames fail to re-detect it with the emergency model. This avoids label flicker but means a misclassification, if it occurs, will persist for that tracker ID.
- On headless servers (no display), replace `plt.show()` with `plt.savefig("traffic_plots.png")` to save charts to disk instead. Note that `roi_calibrator.py` requires a display (it's a Tkinter + OpenCV GUI) — calibrate on a machine with a screen, then copy the resulting `traffic_config.json` to your headless processing environment.
- `adaptive_signal.py` must be in the same directory as `traffic_monitor.py`, as it is imported as a module. `best.pt` must also be present at the configured `EMERGENCY_MODEL_PATH`.
- Predictions require at least 3 seconds of accumulated history before they activate. Before that threshold, predicted values fall back to the current frame's readings.
- The prediction model uses **linear regression only** — it extrapolates a short-term trend and works best over the configured `PREDICTION_HORIZON_SEC` window. It is not a substitute for long-range forecasting.
- The adaptive signal controller has no effect on actual physical hardware — it is a simulation layer that annotates the video output and drives the digital twin. To use it with real signals, integrate `AdaptiveSignalController` / `IntersectionSignalController` with your signal hardware API and call `force_green()` as needed (including on emergency detection).
- `/dev/shm` is a Linux-specific in-memory filesystem; running the digital twin's telemetry bridge on Windows or macOS will require changing the live-state path in both `traffic_monitor.py` and `app.py` to a regular file location.
- The digital twin dashboard (`app.py`) and the analysis engine (`traffic_monitor.py`) are **separate processes** — start the analysis engine first (or alongside), then launch `streamlit run app.py` in a second terminal/session. The dashboard will simply show a waiting state until telemetry appears.
