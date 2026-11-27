import cv2
import json
import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np

class ROICalibratorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Traffic ROI Calibrator")
        self.root.geometry("500x700")
        
        self.video_path = tk.StringVar()
        self.roi_mode = tk.StringVar(value="straight")
        
        # UI Elements
        tk.Label(root, text="1. Select Video File", font=("Arial", 12, "bold")).pack(pady=10)
        
        file_frame = tk.Frame(root)
        file_frame.pack(fill="x", padx=20)
        tk.Entry(file_frame, textvariable=self.video_path).pack(side="left", fill="x", expand=True)
        tk.Button(file_frame, text="Browse", command=self.browse_file).pack(side="right")
        
        tk.Label(root, text="2. Select Calibration Mode", font=("Arial", 12, "bold")).pack(pady=10)
        mode_frame = tk.Frame(root)
        mode_frame.pack()
        tk.Radiobutton(mode_frame, text="Straight (1 Polygon)", variable=self.roi_mode, value="straight", command=self.update_params_ui).pack(anchor="w")
        tk.Radiobutton(mode_frame, text="Divided (2 Polygons)", variable=self.roi_mode, value="divided", command=self.update_params_ui).pack(anchor="w")
        tk.Radiobutton(mode_frame, text="Intersection (3-4 Approaches + Junction)", variable=self.roi_mode, value="intersection", command=self.update_params_ui).pack(anchor="w")
        
        tk.Label(root, text="3. Enter Parameters", font=("Arial", 12, "bold")).pack(pady=10)
        self.params_frame = tk.Frame(root)
        self.params_frame.pack(fill="both", expand=True, padx=20)
        
        self.param_vars = {}
        self.update_params_ui()
        
        tk.Button(root, text="Next: Draw Polygons & Save", bg="green", fg="white", font=("Arial", 12, "bold"), command=self.start_calibration).pack(pady=20)

    def browse_file(self):
        filename = filedialog.askopenfilename(filetypes=[("Video Files", "*.mp4 *.avi *.mov")])
        if filename:
            self.video_path.set(filename)

    def update_params_ui(self):
        for widget in self.params_frame.winfo_children():
            widget.destroy()
        self.param_vars.clear()
        
        mode = self.roi_mode.get()
        if mode == "straight":
            self.add_param("num_road_lanes", "Number of Lanes:", "3")
            self.add_param("target_width", "Target Width (units):", "11.0")
            self.add_param("target_height", "Target Height (units):", "140.0")
            
        elif mode == "divided":
            self.add_param("num_lanes_left", "Num Lanes (Left):", "3")
            self.add_param("num_lanes_right", "Num Lanes (Right):", "3")
            self.add_param("median_gap", "Median Gap (units):", "7.0")
            self.add_param("target_height", "Target Height (units):", "210.0")
            
        elif mode == "intersection":
            tk.Label(self.params_frame, text="Check approaches present (3 = T-Junction, 4 = full crossing):", fg="gray").grid(row=0, column=0, columnspan=2, pady=5)
            dirs = ["north", "south", "east", "west"]
            for i, d in enumerate(dirs):
                var_check = tk.BooleanVar(value=True)
                var_lanes = tk.StringVar(value="2")
                var_len = tk.StringVar(value="40.0")
                
                row = i * 2 + 1
                tk.Checkbutton(self.params_frame, text=d.capitalize() + " Approach", variable=var_check).grid(row=row, column=0, sticky="w")
                
                sub_frame = tk.Frame(self.params_frame)
                sub_frame.grid(row=row+1, column=0, columnspan=2, sticky="w", padx=20)
                tk.Label(sub_frame, text="Lanes:").pack(side="left")
                tk.Entry(sub_frame, textvariable=var_lanes, width=5).pack(side="left", padx=5)
                tk.Label(sub_frame, text="Length:").pack(side="left")
                tk.Entry(sub_frame, textvariable=var_len, width=5).pack(side="left")
                
                self.param_vars[d] = {"active": var_check, "lanes": var_lanes, "length": var_len}

    def add_param(self, key, label, default):
        row = len(self.param_vars)
        tk.Label(self.params_frame, text=label).grid(row=row, column=0, sticky="w", pady=5)
        var = tk.StringVar(value=default)
        tk.Entry(self.params_frame, textvariable=var).grid(row=row, column=1, sticky="ew", pady=5)
        self.param_vars[key] = var

    def start_calibration(self):
        video = self.video_path.get()
        if not video:
            messagebox.showerror("Error", "Please select a video file.")
            return
            
        cap = cv2.VideoCapture(video)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            messagebox.showerror("Error", "Could not read the video file.")
            return

        mode = self.roi_mode.get()
        config_data = {
            "video_path": video,
            "roi_mode": mode,
            "parameters": {}
        }
        
        polygons = {}
        
        if mode == "straight":
            pts = self.draw_polygon_opencv(frame, "Draw Straight ROI")
            if not pts: return
            polygons["source"] = pts
            config_data["parameters"] = {
                "num_road_lanes": int(self.param_vars["num_road_lanes"].get()),
                "target_width": float(self.param_vars["target_width"].get()),
                "target_height": float(self.param_vars["target_height"].get())
            }
            
        elif mode == "divided":
            pts_left = self.draw_polygon_opencv(frame, "Draw LEFT Carriageway")
            if not pts_left: return
            pts_right = self.draw_polygon_opencv(frame, "Draw RIGHT Carriageway")
            if not pts_right: return
            
            polygons["source_left"] = pts_left
            polygons["source_right"] = pts_right
            config_data["parameters"] = {
                "num_lanes_left": int(self.param_vars["num_lanes_left"].get()),
                "num_lanes_right": int(self.param_vars["num_lanes_right"].get()),
                "median_gap": float(self.param_vars["median_gap"].get()),
                "target_height": float(self.param_vars["target_height"].get())
            }
            
        elif mode == "intersection":
            config_data["parameters"]["approaches"] = {}
            active_dirs = [d for d in ["north", "south", "east", "west"]
                           if self.param_vars[d]["active"].get()]
            if len(active_dirs) < 3:
                messagebox.showerror(
                    "Error",
                    "Select at least 3 approaches (a T-junction needs 3; "
                    "a full 4-way needs 4)."
                )
                return

            for d in active_dirs:
                pts = self.draw_polygon_opencv(frame, f"Draw {d.capitalize()} Approach")
                if not pts: return
                polygons[d] = pts
                config_data["parameters"]["approaches"][d] = {
                    "num_lanes": int(self.param_vars[d]["lanes"].get()),
                    "length": float(self.param_vars[d]["length"].get())
                }

            # The junction region itself: the shared patch of pavement where
            # all approaches overlap (the actual crossing box). Vehicles
            # turning, waiting, or passing through this box are tracked
            # separately from any single approach's lane grid.
            pts_junction = self.draw_polygon_opencv(frame, "Draw JUNCTION (central overlap) region")
            if not pts_junction: return
            polygons["junction"] = pts_junction

        config_data["polygons"] = polygons
        
        with open("traffic_config.json", "w") as f:
            json.dump(config_data, f, indent=4)
            
        messagebox.showinfo("Success", "Configuration saved to traffic_config.json successfully!")
        self.root.quit()

    def draw_polygon_opencv(self, frame, window_title):
        """Interactive GUI to let the user draw a 4-point polygon region."""
        current_pts = []
        
        def mouse_cb(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                if len(current_pts) < 4:
                    current_pts.append((x, y))
                else:
                    print("[INFO] 4 points already selected. Press ENTER to save, or RIGHT CLICK to undo.")
            elif event == cv2.EVENT_RBUTTONDOWN:
                if current_pts: 
                    current_pts.pop()
                    
        # Resizable window support 
        cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_title, 1280, 720) 
        cv2.setMouseCallback(window_title, mouse_cb)
        
        print("\n" + "="*50)
        print(f" INTERACTIVE DRAWING TOOL: {window_title}")
        print(" - LEFT CLICK  : Place a point (Need exactly 4)")
        print(" - RIGHT CLICK : Undo the last point")
        print(" - ENTER       : Save the 4-point polygon")
        print(" - Q or ESC    : Cancel")
        print("="*50 + "\n")

        saved_polygon = None

        while True:
            temp = frame.copy()
            
            # Draw currently active polygon
            if current_pts:
                pts_array = np.array(current_pts, np.int32)
                # Close the polygon visually only if 4 points are placed
                cv2.polylines(temp, [pts_array], isClosed=(len(current_pts)==4), color=(0, 165, 255), thickness=2, lineType=cv2.LINE_AA)
                for pt in current_pts: 
                    cv2.circle(temp, pt, 4, (0, 0, 255), -1)
                    
            # Instructions overlay (Drop-shadow effect for readability)
            cv2.putText(temp, "LEFT CLICK: Add Point | RIGHT CLICK: Undo", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 3)
            cv2.putText(temp, "LEFT CLICK: Add Point | RIGHT CLICK: Undo", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            cv2.putText(temp, "ENTER: Save Region | Q/ESC: Cancel", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 3)
            cv2.putText(temp, "ENTER: Save Region | Q/ESC: Cancel", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
            
            # Point Tracker overlay
            pts_status = f"Points: {len(current_pts)} / 4"
            status_color = (0, 255, 0) if len(current_pts) == 4 else (0, 165, 255)
            cv2.putText(temp, pts_status, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 3)
            cv2.putText(temp, pts_status, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            
            cv2.imshow(window_title, temp)
            key = cv2.waitKey(1) & 0xFF
            
            if key == 13: # ENTER key
                if len(current_pts) == 4:
                    saved_polygon = current_pts.copy()
                    print(f"[INFO] Saved {window_title}: {saved_polygon}")
                    break
                else:
                    print(f"[WARNING] You must select exactly 4 points. Currently have {len(current_pts)}.")
            elif key in [27, ord('q'), ord('Q')]:
                break
                
        cv2.destroyWindow(window_title)
        
        if not saved_polygon:
            messagebox.showwarning("Cancelled", f"Cancelled plotting for {window_title}.")
            return None
            
        return saved_polygon

if __name__ == "__main__":
    root = tk.Tk()
    app = ROICalibratorApp(root)
    root.mainloop()