import io
import json
import os
import threading
import tkinter as tk
from tkinter import ttk, filedialog
from datetime import datetime
from urllib.error import URLError, HTTPError
from urllib.request import Request, urlopen

import cv2
from PIL import Image, ImageTk

try:
    from dashboard.rgb_frame_view import (
        compose_rgb_frame, parse_frame_headers,
    )
except ModuleNotFoundError:
    from rgb_frame_view import (
        compose_rgb_frame, parse_frame_headers,
    )

# Install dependencies first:
# python -m pip install opencv-python pillow

# Set this to the camera you want to use:
# 0 = first camera, 1 = second camera, etc.
CAMERA_INDEX = 0

# FastAPI backend URL. Override it with the BACKEND_URL environment variable when needed.
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

# Backend endpoint paths. Change these only if your FastAPI route names differ.
HEALTH_ENDPOINT = f"{BACKEND_URL}/api/v1/system/status"
SENSORS_ENDPOINT = f"{BACKEND_URL}/api/v1/system/sensors"
FUSION_ENDPOINT = f"{BACKEND_URL}/api/v1/dashboard/summary"
ALERTS_ENDPOINT = f"{BACKEND_URL}/api/v1/alerts/active"
FRAME_ENDPOINT = "http://127.0.0.1:8002/api/v1/camera/frame"

# Backend polling interval in milliseconds.
BACKEND_POLL_INTERVAL = 1000

# Color Palette
COLORS = {
    "background": "#0F172A",
    "panel": "#1E293B",
    "camera": "#020617",
    "border": "#334155",
    "text": "#E2E8F0",
    "muted_text": "#94A3B8",
    "blue": "#2563EB",
    "blue_hover": "#3B82F6",
    "green": "#22C55E",
    "tracking": "#84CC16",
    "amber": "#F59E0B",
    "alert": "#EF4444",
}


class CameraTrackingApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Camera Feed")
        self.geometry("1000x700")
        self.minsize(850, 820)
        self.configure(bg=COLORS["background"])
        self.protocol("WM_DELETE_WINDOW", self.close_app)

        self.paused = False
        self.confidence_score = tk.DoubleVar(value=0.0)
        # Bounding-box coordinates are supplied by the YOLO detector through the backend.
        self.box_x_ratio = None
        self.box_y_ratio = None
        self.box_width_ratio = None
        self.box_height_ratio = None
        self.visual_detection_available = False
        self.camera = None
        self.current_frame = None
        self.current_photo = None
        self.backend_online = False
        self.backend_connection_logged = False
        self.acoustic_data_logged = False
        self.backend_thread = None
        self.backend_stop = False
        self.latest_backend_data = {}
        self.frame_metadata = None

        # Health state is kept separately from the visual dashboard widgets.
        self.health_vars = {}
        self.health_labels = {}
        self.health_updated = tk.StringVar(value="Last checked: --")

        self._build_styles()
        self._build_ui()
        # The YOLO detector owns the physical camera; this dashboard only reads backend data.
        self._refresh_health_status()
        self._start_backend_polling()

    # Visual Styles
    def _build_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Panel.TFrame", background=COLORS["panel"], borderwidth=1, relief="flat")
        style.configure("PanelLabel.TLabel", background=COLORS["panel"], foreground=COLORS["text"], font=("Arial", 9))
        style.configure("Heading.TLabel", background=COLORS["panel"], foreground=COLORS["text"], font=("Arial", 9, "bold"))
        style.configure("Control.TButton", background=COLORS["blue"], foreground="white", borderwidth=0, padding=(8, 3), font=("Arial", 9))
        style.map("Control.TButton", background=[("active", COLORS["blue_hover"])])

    # Return Stylized Panel
    def _panel(self, parent, padding=6):
        return ttk.Frame(parent, style="Panel.TFrame", padding=padding)

    def _metric_panel(self, parent, title, metrics):
        panel = self._panel(parent, 6)
        ttk.Label(panel, text=title, style="Heading.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        for row, (label, value) in enumerate(metrics, start=1):
            ttk.Label(panel, text=label, style="PanelLabel.TLabel").grid(row=row, column=0, sticky="w", pady=1)
            ttk.Label(panel, text=value, style="PanelLabel.TLabel").grid(row=row, column=1, sticky="e", pady=1)
        panel.columnconfigure(1, weight=1)
        return panel

    # Create and arrange all widgets in app
    def _build_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self.rowconfigure(5, weight=1)

        tk.Label(
            self, text="Camera Feed", bg=COLORS["background"], fg=COLORS["text"],
            font=("Arial", 22), anchor="w"
        ).grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))

        # The workspace contains the camera feed and telemetry panels.
        workspace = tk.Frame(self, bg=COLORS["background"])
        workspace.grid(row=1, column=0, sticky="nsew", padx=10)
        workspace.columnconfigure(0, weight=3)
        workspace.columnconfigure(1, weight=2)
        workspace.rowconfigure(0, weight=1)

        camera_panel = self._panel(workspace, 0)
        camera_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        camera_panel.rowconfigure(0, weight=1)
        camera_panel.columnconfigure(0, weight=1)

        self.camera_canvas = tk.Canvas(camera_panel, bg=COLORS["camera"], highlightthickness=0)
        self.camera_canvas.grid(row=0, column=0, sticky="nsew")
        self.camera_canvas.bind("<Configure>", self._draw_camera)
        # The bounding box is backend-controlled; mouse movement no longer changes it.

        # Keep the camera fixed while scrolling the telemetry column.
        telemetry_container = tk.Frame(
            workspace, bg=COLORS["background"]
        )
        telemetry_container.grid(
            row=0, column=1, sticky="nsew"
        )
        telemetry_container.rowconfigure(0, weight=1)
        telemetry_container.columnconfigure(0, weight=1)

        telemetry_canvas = tk.Canvas(
            telemetry_container,
            bg=COLORS["background"],
            highlightthickness=0,
            borderwidth=0,
            width=460,
            height=500,
        )
        telemetry_canvas.grid(
            row=0, column=0, sticky="nsew"
        )

        telemetry_scrollbar = ttk.Scrollbar(
            telemetry_container,
            orient="vertical",
            command=telemetry_canvas.yview,
        )
        telemetry_scrollbar.grid(
            row=0, column=1, sticky="ns"
        )

        telemetry_canvas.configure(
            yscrollcommand=telemetry_scrollbar.set
        )

        telemetry = tk.Frame(
            telemetry_canvas, bg=COLORS["background"]
        )
        telemetry.columnconfigure(0, weight=1)

        telemetry_window = telemetry_canvas.create_window(
            (0, 0),
            window=telemetry,
            anchor="nw",
        )

        def update_telemetry_scrollregion(event=None):
            telemetry_canvas.configure(
                scrollregion=telemetry_canvas.bbox("all")
            )

        def resize_telemetry(event):
            telemetry_canvas.itemconfigure(
                telemetry_window,
                width=event.width,
            )

        telemetry.bind(
            "<Configure>",
            update_telemetry_scrollregion,
        )
        telemetry_canvas.bind(
            "<Configure>",
            resize_telemetry,
        )

        # Enable wheel scrolling while the pointer is over
        # the telemetry column, including its child widgets.
        def scroll_telemetry(event):
            if getattr(event, "delta", 0):
                telemetry_canvas.yview_scroll(
                    -int(event.delta / 120)
                    if abs(event.delta) >= 120
                    else (-1 if event.delta > 0 else 1),
                    "units",
                )

        def enable_telemetry_wheel(event):
            telemetry_canvas.bind_all(
                "<MouseWheel>", scroll_telemetry
            )

        def disable_telemetry_wheel(event):
            telemetry_canvas.unbind_all("<MouseWheel>")

        telemetry_container.bind(
            "<Enter>", enable_telemetry_wheel
        )
        telemetry_container.bind(
            "<Leave>", disable_telemetry_wheel
        )

        # Acoustic sensor information.
        acoustic_panel = self._panel(telemetry, 6)
        acoustic_panel.grid(row=0, column=0, sticky="ew", pady=(0, 5))
        ttk.Label(acoustic_panel, text="Acoustic Branch", style="Heading.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))

        self.acoustic_vars = {
            "bearing": tk.StringVar(value="WAITING"),
            "probability": tk.StringVar(value="WAITING"),
            "snr": tk.StringVar(value="WAITING"),
        }

        for row, (label, key) in enumerate((
            ("Bearing", "bearing"),
            ("Drone Probability", "probability"),
            ("SNR", "snr"),
        ), start=1):
            ttk.Label(acoustic_panel, text=label, style="PanelLabel.TLabel").grid(row=row, column=0, sticky="w", pady=1)
            ttk.Label(acoustic_panel, textvariable=self.acoustic_vars[key], style="PanelLabel.TLabel").grid(row=row, column=1, sticky="e", pady=1)
        acoustic_panel.columnconfigure(1, weight=1)


        self.thermal_vars = {
            "motion": tk.StringVar(value="WAITING"),
            "track": tk.StringVar(value="WAITING"),
            "position": tk.StringVar(value="WAITING"),
        }

        thermal_panel = self._panel(telemetry, 6)
        thermal_panel.grid(row=1, column=0, sticky="ew", pady=(0, 5))

        ttk.Label(
            thermal_panel,
            text="Thermal Branch",
            style="Heading.TLabel",
        ).grid(row=0, column=0, columnspan=2, sticky="w")

        for row, (label, key) in enumerate((
            ("Motion Candidate", "motion"),
            ("Track ID", "track"),
            ("Pixel Position", "position"),
        ), start=1):
            ttk.Label(
                thermal_panel,
                text=label,
                style="PanelLabel.TLabel",
            ).grid(row=row, column=0, sticky="w", pady=1)

            ttk.Label(
                thermal_panel,
                textvariable=self.thermal_vars[key],
                style="PanelLabel.TLabel",
            ).grid(row=row, column=1, sticky="e", pady=1)

        thermal_panel.columnconfigure(1, weight=1)

        # Keep Visual Branch coordinates linked to the bounding-box position
        self.bounding_box_position = tk.StringVar(value=self._box_position_text())

        # Visual tracking panel
        visual_panel = self._panel(telemetry, 6)
        visual_panel.grid(row=2, column=0, sticky="ew", pady=(0, 5))
        ttk.Label(visual_panel, text="Visual Branch", style="Heading.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        ttk.Label(visual_panel, text="Bounding Box (x,y)", style="PanelLabel.TLabel").grid(row=1, column=0, sticky="w", pady=1)
        ttk.Label(visual_panel, textvariable=self.bounding_box_position, style="PanelLabel.TLabel").grid(row=1, column=1, sticky="e", pady=1)
        ttk.Label(visual_panel, text="Visual Confidence", style="PanelLabel.TLabel").grid(row=2, column=0, sticky="w", pady=1)
        self.confidence_display = tk.StringVar(value="WAITING")
        ttk.Label(visual_panel, textvariable=self.confidence_display, style="PanelLabel.TLabel").grid(row=2, column=1, sticky="e", pady=1)
        ttk.Label(visual_panel, text="Detections", style="PanelLabel.TLabel").grid(row=3, column=0, sticky="w", pady=1)
        self.detections_display = tk.StringVar(value="WAITING")
        ttk.Label(visual_panel, textvariable=self.detections_display, style="PanelLabel.TLabel").grid(row=3, column=1, sticky="e", pady=1)
        visual_panel.columnconfigure(1, weight=1)

        # Predictive tracking information
        self.predicted_position = tk.StringVar(value="WAITING")
        self.velocity = tk.StringVar(value="WAITING")
        predictive_panel = self._panel(telemetry, 6)
        predictive_panel.grid(row=3, column=0, sticky="ew", pady=(0, 5))
        ttk.Label(predictive_panel, text="Predictive Tracking", style="Heading.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        ttk.Label(predictive_panel, text="Predicted Position", style="PanelLabel.TLabel").grid(row=1, column=0, sticky="w", pady=1)
        ttk.Label(predictive_panel, textvariable=self.predicted_position, style="PanelLabel.TLabel").grid(row=1, column=1, sticky="e", pady=1)
        ttk.Label(predictive_panel, text="Velocity", style="PanelLabel.TLabel").grid(row=2, column=0, sticky="w", pady=1)
        ttk.Label(predictive_panel, textvariable=self.velocity, style="PanelLabel.TLabel").grid(row=2, column=1, sticky="e", pady=1)
        predictive_panel.columnconfigure(1, weight=1)

        # Fusion Layer Panel
        self.fusion_score = tk.StringVar(value="WAITING")
        self.fusion_state = tk.StringVar(value="WAITING")
        fusion_panel = self._panel(telemetry, 6)
        fusion_panel.grid(row=4, column=0, sticky="ew", pady=(0, 5))
        ttk.Label(fusion_panel, text="Sensor Fusion Layer", style="Heading.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        ttk.Label(fusion_panel, text="Fused Confidence", style="PanelLabel.TLabel").grid(row=1, column=0, sticky="w", pady=1)
        ttk.Label(fusion_panel, textvariable=self.fusion_score, style="PanelLabel.TLabel").grid(row=1, column=1, sticky="e", pady=1)
        ttk.Label(fusion_panel, text="Operational State", style="PanelLabel.TLabel").grid(row=2, column=0, sticky="w", pady=1)
        ttk.Label(fusion_panel, textvariable=self.fusion_state, style="PanelLabel.TLabel").grid(row=2, column=1, sticky="e", pady=1)
        fusion_panel.columnconfigure(1, weight=1)

        # The dashboard reports health from the backend instead of using placeholders.
        self._build_health_panel(telemetry)

        # Operator control panel
        controls = self._panel(telemetry, 6)
        controls.grid(row=6, column=0, sticky="ew")
        controls.columnconfigure(0, weight=1)
        controls.columnconfigure(1, weight=1)
        ttk.Label(controls, text="Operator Controls", style="Heading.TLabel").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 5))
        self.pause_button = ttk.Button(controls, text="Pause Display", style="Control.TButton", command=self.toggle_pause)
        self.pause_button.grid(row=1, column=0, sticky="ew", padx=(0, 5), pady=2)
        ttk.Button(controls, text="Export Log", style="Control.TButton", command=self.export_log).grid(row=1, column=1, sticky="ew", pady=2)
        ttk.Label(controls, text="Tracking and bounding boxes are controlled by YOLO/backend data.", style="PanelLabel.TLabel").grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))

        ttk.Separator(self, orient="horizontal").grid(row=2, column=0, sticky="ew", padx=10, pady=6)

        # Bottom status row
        status_row = tk.Frame(self, bg=COLORS["background"])
        status_row.grid(row=3, column=0, sticky="ew", padx=10)
        status_row.columnconfigure(0, weight=1)
        status_row.columnconfigure(1, weight=2)
        status_row.columnconfigure(2, weight=1)
        self._status_panel(status_row, "System Status", "CHECKING", 0, COLORS["amber"])
        self._confidence_panel(status_row)
        self._alert_button(status_row)

        alert_panel = self._panel(self, 6)
        alert_panel.grid(row=4, column=0, sticky="ew", padx=10, pady=(6, 0))
        ttk.Label(alert_panel, text="Alert List", style="Heading.TLabel").pack(anchor="w")
        self.alert_list = tk.Listbox(alert_panel, height=4, bg=COLORS["camera"], fg=COLORS["text"], selectbackground=COLORS["blue"], selectforeground="white", highlightthickness=0, relief="flat", borderwidth=0, font=("Arial", 9))
        self.alert_list.pack(fill="both", expand=True)

        # System log panel
        log_panel = self._panel(self, 6)
        log_panel.grid(row=5, column=0, sticky="nsew", padx=10, pady=(6, 10))
        ttk.Label(log_panel, text="System Log", style="Heading.TLabel").pack(anchor="w")
        self.log = tk.Text(log_panel, height=4, bg=COLORS["camera"], fg=COLORS["muted_text"], insertbackground=COLORS["text"], relief="flat", borderwidth=0, font=("Arial", 9))
        self.log.pack(fill="both", expand=True)
        self._write_log("Tracking initialized")
        self._write_log("Waiting for camera...")
        self._write_log("Waiting for backend health data...")

    # Display current reported health of available sensors and devices.
    def _build_health_panel(self, parent):
        health_panel = self._panel(parent, 6)
        health_panel.grid(row=5, column=0, sticky="ew", pady=(0, 5))
        health_panel.columnconfigure(1, weight=1)
        ttk.Label(health_panel, text="Sensor and Device Health", style="Heading.TLabel").grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(health_panel, textvariable=self.health_updated, style="PanelLabel.TLabel").grid(row=0, column=2, sticky="e")
        health_items = [("Camera", "camera"), ("Visual Tracker", "visual"), ("Acoustic Sensor", "acoustic"), ("Thermal Sensor", "thermal"), ("Fusion Layer", "fusion")]
        for row, (label, key) in enumerate(health_items, start=1):
            ttk.Label(health_panel, text=label, style="PanelLabel.TLabel").grid(row=row, column=0, sticky="w", pady=2)
            self.health_vars[key] = tk.StringVar(value="CHECKING")
            status_label = tk.Label(health_panel, textvariable=self.health_vars[key], bg=COLORS["muted_text"], fg=COLORS["camera"], font=("Arial", 8, "bold"), padx=6, pady=1)
            status_label.grid(row=row, column=1, columnspan=2, sticky="e", pady=2)
            self.health_labels[key] = status_label

    def _set_health_status(self, key, status):
        status = str(status).upper()
        colors = {"HEALTHY": COLORS["green"], "READY": COLORS["blue_hover"], "SIMULATED": COLORS["muted_text"], "CHECKING": COLORS["muted_text"], "DEGRADED": COLORS["amber"], "WAITING": COLORS["amber"], "OFFLINE": COLORS["alert"]}
        if key in self.health_vars:
            self.health_vars[key].set(status)
        if key in self.health_labels:
            self.health_labels[key].configure(bg=colors.get(status, COLORS["muted_text"]))

    def _refresh_health_status(self):
        # Camera and visual health are reported by the backend/YOLO detector.
        # This dashboard no longer opens or manages the physical camera.
        if not self.backend_online:
            self._set_health_status("camera", "OFFLINE")
            self._set_health_status("visual", "OFFLINE")
            self._set_health_status("acoustic", "OFFLINE")
            self._set_health_status("thermal", "OFFLINE")
            self._set_health_status("fusion", "OFFLINE")
        self.health_updated.set(f"Last checked: {datetime.now().strftime('%H:%M:%S')}")
        self.after(1000, self._refresh_health_status)

    # Read JSON data from a FastAPI endpoint without blocking the Tkinter UI thread.
    def _get_backend_json(self, endpoint):
        request = Request(endpoint, headers={"Accept": "application/json"}, method="GET")
        with urlopen(request, timeout=3) as response:
            return json.loads(response.read().decode("utf-8"))

    # Read the latest annotated JPEG frame from the backend.
    def _get_backend_frame(self, endpoint):
        request = Request(endpoint, headers={"Accept": "image/jpeg"}, method="GET")
        with urlopen(request, timeout=3) as response:
            return (
                response.read(),
                parse_frame_headers(response.headers),
            )

    # Poll the FastAPI backend for current health, fusion, and detection data.
    def _start_backend_polling(self):
        self.backend_stop = False
        self._poll_backend()

    def _poll_backend(self):
        if self.backend_stop:
            return

        def worker():
            result = {"online": False, "error": None}
            try:
                health = self._get_backend_json(HEALTH_ENDPOINT)
                result.update({"online": True, "health": health})
                # Retrieve current sensor health from the backend.
                try:
                    result["sensors"] = self._get_backend_json(SENSORS_ENDPOINT)
                except (HTTPError, URLError, TimeoutError, json.JSONDecodeError):
                    result["sensors"] = None
                # Retrieve current fusion and dashboard data from the backend.
                try:
                    result["fusion"] = self._get_backend_json(FUSION_ENDPOINT)
                except (HTTPError, URLError, TimeoutError, json.JSONDecodeError):
                    result["fusion"] = None
                # Retrieve backend-generated alerts instead of manually triggered alerts.
                try:
                    result["alerts"] = self._get_backend_json(ALERTS_ENDPOINT)
                except (HTTPError, URLError, TimeoutError, json.JSONDecodeError):
                    result["alerts"] = None
                # Retrieve the latest annotated frame after YOLO draws the green outline.
                try:
                    result["frame"], result["frame_metadata"] = (
                        self._get_backend_frame(FRAME_ENDPOINT)
                    )
                except (HTTPError, URLError, TimeoutError):
                    result["frame"] = None
            except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as error:
                result["error"] = str(error)
            self.after(0, self._apply_backend_data, result)

        self.backend_thread = threading.Thread(target=worker, daemon=True)
        self.backend_thread.start()
        self.after(BACKEND_POLL_INTERVAL, self._poll_backend)

    def _apply_backend_data(self, result):
        previous_backend_online = self.backend_online
        self.backend_online = result.get("online", False)
        self.latest_backend_data = result
        if not self.backend_online:
            self._set_health_status("acoustic", "OFFLINE")
            self._set_health_status("thermal", "OFFLINE")
            self._set_health_status("fusion", "OFFLINE")
            self.system_status.set("BACKEND OFFLINE")
            self.system_status_label.configure(bg=COLORS["alert"])
            # Only write the unavailable message when the connection changes state.
            if previous_backend_online or not self.backend_connection_logged:
                self._write_log("Backend unavailable; dashboard is waiting for live data")
            self.backend_connection_logged = False
            return
        self.system_status.set("BACKEND CONNECTED")
        self.system_status_label.configure(bg=COLORS["green"])
        # Record the successful connection once, even when the database has no rows yet.
        if not previous_backend_online:
            self._write_log("Backend connected; live database data is being monitored")
        self.backend_connection_logged = True
        # Apply the live annotated frame on Tkinter's UI thread.
        frame_bytes = result.get("frame")
        self.frame_metadata = result.get("frame_metadata")
        if not frame_bytes:
            self.current_frame = None
        if frame_bytes:
            try:
                image = Image.open(io.BytesIO(frame_bytes)).convert("RGB")
                self.current_frame = cv2.cvtColor(
                    __import__("numpy").array(image),
                    cv2.COLOR_RGB2BGR,
                )
                self._draw_camera()
            except (OSError, ValueError):
                pass

        health = result.get("health") or {}
        sensors = result.get("sensors") or []
        self._apply_health_payload(health)
        self._apply_health_payload(sensors)
        self._apply_fusion_payload(result.get("fusion"))
        # Display alerts reported by the backend instead of manually triggered alerts.
        self._apply_alert_payload(result.get("alerts") or result.get("fusion"))
        self._draw_camera()

    def _apply_alert_payload(self, payload):
        # Add only backend-reported detections to the alert list.
        if payload is None:
            return
        # The active-alerts endpoint may return a list directly.
        if isinstance(payload, list):
            for alert in payload:
                self._apply_alert_payload(alert)
            return
        if not isinstance(payload, dict):
            return
        data = payload.get("data", payload)
        if isinstance(data, list):
            for alert in data:
                self._apply_alert_payload(alert)
            return
        if not isinstance(data, dict):
            return
        alert_value = data.get("alert", data.get("alert_status", data.get("operational_state", data.get("status"))))
        detection = data.get("detection", data.get("latest_detection", data.get("message")))
        if alert_value is not None:
            alert_text = str(alert_value).upper()
            self.alert_status.set(alert_text)
            alert_color = COLORS["alert"] if alert_text in {"ALERT", "TARGET_ALERT", "DETECTED", "ACTIVE"} else COLORS["green"]
            self.alert_button.configure(bg=alert_color)
        if isinstance(detection, dict):
            detection = detection.get("message", detection.get("event_id", "Backend detection"))
        if detection:
            detection_text = str(detection)
            existing_entries = self.alert_list.get(0, "end")
            if detection_text not in existing_entries:
                self.alert_list.insert("end", f"{datetime.now().strftime('%H:%M:%S')} â€” {detection_text}")
                self.alert_list.see("end")

    def _apply_health_payload(self, payload):
        # Accept common response shapes: {"camera": ...}, {"data": {...}}, {"devices": {...}}, or a sensor list.
        if payload is None:
            return
        # The /api/v1/system/sensors endpoint returns a list when sensors exist.
        if isinstance(payload, list):
            for sensor in payload:
                if not isinstance(sensor, dict):
                    continue
                sensor_name = str(sensor.get("name", sensor.get("sensor_type", sensor.get("sensor_id", "")))).lower()
                sensor_status = sensor.get("status", sensor.get("health", sensor.get("state", "HEALTHY" if sensor.get("enabled", True) else "OFFLINE")))
                if "camera" in sensor_name:
                    self._set_health_status("camera", sensor_status)
                elif "visual" in sensor_name:
                    self._set_health_status("visual", sensor_status)
                elif "thermal" in sensor_name:
                    self._set_health_status("thermal", sensor_status)
                elif "acoustic" in sensor_name:
                    self._set_health_status("acoustic", sensor_status)
                elif "fusion" in sensor_name:
                    self._set_health_status("fusion", sensor_status)
            return
        if not isinstance(payload, dict):
            return
        data = payload.get("data", payload)
        if isinstance(data, list):
            self._apply_health_payload(data)
            return
        if not isinstance(data, dict):
            return
        # Some backend responses wrap sensor data inside a devices object.
        data = data.get("devices", data)
        if not isinstance(data, dict):
            return
        key_aliases = {"camera": ("camera", "camera_sensor", "camera_device"), "visual": ("visual", "visual_tracker", "visual_detector"), "acoustic": ("acoustic", "acoustic_sensor", "acoustic_device"), "thermal": ("thermal", "thermal_sensor", "thermal_device"), "fusion": ("fusion", "fusion_layer", "sensor_fusion")}
        for key, aliases in key_aliases.items():
            value = next((data[name] for name in aliases if name in data), None)
            status = self._extract_status(value)
            if status:
                self._set_health_status(key, status)

    def _extract_status(self, value):
        if isinstance(value, dict):
            value = value.get("status", value.get("health", value.get("state")))
        if value is None:
            return None
        return str(value).upper()

    def _apply_fusion_payload(self, payload):
        # Accept dashboard summary responses returned as dictionaries or lists.
        if payload is None:
            return
        if isinstance(payload, list):
            if not payload:
                return
            payload = payload[-1]
        if not isinstance(payload, dict):
            return

        # Some API responses wrap the result inside a data property.
        data = payload.get("data", payload)
        if isinstance(data, list):
            if not data:
                return
            data = data[-1]

        replay_mode = (
            isinstance(data, dict)
            and data.get("source") == "recorded_replay"
        )
        if not isinstance(data, dict):
            return

        if not replay_mode:
            try:
                import urllib.request
                import json
                with urllib.request.urlopen(
                    f"{BACKEND_URL}/api/v1/diagnostics",
                    timeout=0.5
                ) as response:
                    diagnostics = json.load(response)
                if "acoustic" in diagnostics:
                    data["acoustic"] = diagnostics["acoustic"]
                if "thermal" in diagnostics:
                    data["thermal"] = diagnostics["thermal"]
            except Exception:
                pass

        if not replay_mode:
            try:
                import urllib.request
                import json
                with urllib.request.urlopen(
                    "http://127.0.0.1:8001/api/v1/dashboard/summary",
                    timeout=0.5
                ) as response:
                    simulated = json.load(response)

                data["operational_state"] = simulated.get(
                    "operational_state", "HOLD"
                )
                data["fusion_reason"] = "SIMULATED: " + str(
                    simulated.get("fusion_reason", "")
                )
                data["ptz_command_authorized"] = False

            except Exception:
                pass

        # The acoustic branch may be nested or may be returned directly
        # using the database column names from acoustic_observations.
        acoustic = data.get("acoustic", data.get("acoustic_observation", data.get("latest_acoustic_observation", data)))
        if isinstance(acoustic, dict):
            bearing = acoustic.get("azimuth_deg")
            if bearing is None:
                bearing = acoustic.get("bearing", acoustic.get("bearing_deg", acoustic.get("azimuth")))
            probability = acoustic.get("drone_probability", acoustic.get("probability", "--"))
            snr = acoustic.get("snr", acoustic.get("snr_db", acoustic.get("signal_to_noise_ratio", "--")))

            # Update the Acoustic Branch values when live backend data exists.
            if bearing is not None and bearing != "--":
                try:
                    bearing_label = f"{float(bearing):.1f}\N{DEGREE SIGN}"
                    if acoustic.get("coordinate_frame") == "uma16_array_local":
                        bearing_label += " (array)"
                    self.acoustic_vars["bearing"].set(bearing_label)
                except (TypeError, ValueError):
                    self.acoustic_vars["bearing"].set(str(bearing))
            else:
                self.acoustic_vars["bearing"].set("WAITING")
            if probability != "--" and probability is not None:
                try:
                    self.acoustic_vars["probability"].set(f"{float(probability):.2f}")
                except (TypeError, ValueError):
                    self.acoustic_vars["probability"].set(str(probability))
            else:
                self.acoustic_vars["probability"].set("WAITING")
            if snr != "--" and snr is not None:
                try:
                    self.acoustic_vars["snr"].set(f"{float(snr):.1f} dB")
                except (TypeError, ValueError):
                    self.acoustic_vars["snr"].set(str(snr))

            # Sensor health must come from the backend, not dictionary presence.
            has_observation = any(
                acoustic.get(key) is not None
                for key in (
                    "bearing", "bearing_deg", "azimuth", "azimuth_deg",
                    "drone_probability", "probability",
                    "snr", "snr_db", "signal_to_noise_ratio",
                )
            )

            if replay_mode:
                self._set_health_status("acoustic", "SIMULATED")
            elif acoustic.get("healthy") is False:
                self._set_health_status("acoustic", "OFFLINE")
            elif acoustic.get("healthy") is True or has_observation:
                self._set_health_status("acoustic", "HEALTHY")

            if has_observation and not self.acoustic_data_logged:
                self._write_log("Acoustic observation received from backend")
                self.acoustic_data_logged = True


        # Recorded thermal motion is not verified drone identification.
        thermal = data.get("thermal") or {}
        motion = data.get("thermal_motion")

        self.thermal_vars["motion"].set(
            "YES" if thermal.get("detected") else
            "NO" if thermal.get("healthy") else "WAITING"
        )

        if isinstance(motion, dict) and thermal.get("healthy"):
            track_id = motion.get("track_id")
            x = motion.get("center_x_px")
            y = motion.get("center_y_px")

            self.thermal_vars["track"].set(
                str(track_id) if track_id is not None else "WAITING"
            )

            if x is not None and y is not None:
                self.thermal_vars["position"].set(
                    f"({float(x):.1f}, {float(y):.1f}) px"
                )
            else:
                self.thermal_vars["position"].set("WAITING")
        else:
            self.thermal_vars["track"].set("WAITING")
            self.thermal_vars["position"].set("WAITING")

        # Read the latest YOLO visual observation from the backend.
        visual = data.get(
            "latest_visual_observation",
            data.get("visual", data.get("visual_observation")),
        )

        if isinstance(visual, dict):
            center_x = visual.get("center_x")
            center_y = visual.get("center_y")
            box_x = visual.get("bbox_x")
            box_y = visual.get("bbox_y")
            box_width = visual.get("bbox_width")
            box_height = visual.get("bbox_height")
            visual_confidence = visual.get(
                "visual_confidence",
                visual.get("class_probability", visual.get("confidence")),
            )

            # Use the stored center coordinates when available.
            if center_x is None and box_x is not None and box_width is not None:
                center_x = float(box_x) + (float(box_width) / 2)
            if center_y is None and box_y is not None and box_height is not None:
                center_y = float(box_y) + (float(box_height) / 2)

            if center_x is not None and center_y is not None:
                self.box_x_ratio = max(0.0, min(1.0, float(center_x)))
                self.box_y_ratio = max(0.0, min(1.0, float(center_y)))
                self.box_width_ratio = (
                    max(0.0, min(1.0, float(box_width)))
                    if box_width is not None else None
                )
                self.box_height_ratio = (
                    max(0.0, min(1.0, float(box_height)))
                    if box_height is not None else None
                )
                self.visual_detection_available = not replay_mode
                self._set_health_status(
                    "visual",
                    "SIMULATED" if replay_mode else "HEALTHY"
                )
                self._draw_camera()

            if visual_confidence is not None:
                try:
                    formatted_visual_confidence = f"{float(visual_confidence):.2f}"
                    self.confidence_display.set(formatted_visual_confidence)
                    self.confidence_score.set(float(visual_confidence))
                except (TypeError, ValueError):
                    self.confidence_display.set(str(visual_confidence))

            class_name = visual.get("class_name", visual.get("classification"))
            if class_name:
                self.detections_display.set(str(class_name))

        # Recorded thermal footage already contains its candidate marker.
        # Clear stale visual observations between replay checkpoints.
        if replay_mode:
            self.visual_detection_available = False

            if not isinstance(visual, dict):
                self.box_x_ratio = None
                self.box_y_ratio = None
                self.box_width_ratio = None
                self.box_height_ratio = None
                self.detections_display.set("NONE")
                self.bounding_box_position.set("--")
                self.confidence_display.set("N/A")

            self._set_health_status("visual", "SIMULATED")
            self._set_health_status("acoustic", "SIMULATED")
            self._set_health_status("fusion", "SIMULATED")
            self._draw_camera()

        # Read fusion confidence from common backend field names.
        score = data.get("fused_confidence", data.get("fusion_confidence", data.get("confidence", data.get("fusion_score"))))
        if score is not None:
            try:
                formatted_score = f"{float(score):.2f}"
                self.fusion_score.set(formatted_score)
                self.confidence_display.set(formatted_score)
                self.confidence_label.configure(text=formatted_score)
            except (TypeError, ValueError):
                self.fusion_score.set(str(score))
                self.confidence_display.set(str(score))
                self.confidence_label.configure(text=str(score))

        # Read the operational fusion state from the backend.
        state = data.get("operational_state", data.get("fusion_state", data.get("state", data.get("status"))))
        if state is not None:
            self.fusion_state.set(str(state).upper())

        # Read detection count when the backend provides it.
        detections = data.get("detections", data.get("detection_count"))
        if detections is not None:
            self.detections_display.set(str(detections))

    # The YOLO detector owns the physical camera feed.
    # This dashboard does not call cv2.VideoCapture and does not compete for the camera.
    def _start_camera(self):
        self._write_log("Camera is managed by the YOLO detector/backend")
        self._draw_camera()

    def _update_camera(self):
        # Camera frames can be added later through a backend frame endpoint.
        # For now, this dashboard displays backend telemetry and detections only.
        return

    # Redraw the backend-provided camera frame and bounding box.
    def _draw_camera(self, event=None):
        self.camera_canvas.delete("all")
        width = self.camera_canvas.winfo_width()
        height = self.camera_canvas.winfo_height()
        if width <= 1 or height <= 1:
            return

        if self.current_frame is not None:
            frame_for_display = compose_rgb_frame(
                self.current_frame,
                self.frame_metadata,
                (self.latest_backend_data.get("fusion") or {}),
            )
            frame_rgb = cv2.cvtColor(
                frame_for_display, cv2.COLOR_BGR2RGB
            )
            image = Image.fromarray(frame_rgb)
            # Resize the backend-provided frame to exactly match the camera panel dimensions.
            image = image.resize((width, height), Image.Resampling.LANCZOS)
            self.current_photo = ImageTk.PhotoImage(image=image)
            self.camera_canvas.create_image(0, 0, image=self.current_photo, anchor="nw")
        else:
            self.camera_canvas.create_text(
                width / 2,
                height / 2,
                text="Waiting for YOLO camera data from backend",
                fill=COLORS["muted_text"],
                justify="center",
                font=("Arial", 11),
            )

        self._update_box_position_display()

    # Create a status panel with a colored value indicator.
    def _status_panel(self, parent, label, value, column, status_color):
        panel = self._panel(parent, 6)
        panel.grid(row=0, column=column, sticky="ew", padx=(0 if column == 0 else 5, 5 if column < 2 else 0))
        panel.columnconfigure(1, weight=1)
        ttk.Label(panel, text=label, style="PanelLabel.TLabel").grid(row=0, column=0, sticky="w")
        self.system_status = tk.StringVar(value=value)
        self.system_status_label = tk.Label(panel, textvariable=self.system_status, bg=status_color, fg=COLORS["camera"], font=("Arial", 9, "bold"))
        self.system_status_label.grid(row=0, column=1, sticky="ew", padx=(8, 0))

    # Show alert status reported by the backend instead of requiring a manual alert button.
    def _alert_button(self, parent):
        panel = self._panel(parent, 6)
        panel.grid(row=0, column=2, sticky="ew", padx=(5, 0))
        panel.columnconfigure(1, weight=1)
        ttk.Label(panel, text="Alert Status", style="PanelLabel.TLabel").grid(row=0, column=0, sticky="w")
        self.alert_status = tk.StringVar(value="WAITING")
        self.alert_button = tk.Label(panel, textvariable=self.alert_status, bg=COLORS["muted_text"], fg=COLORS["camera"], font=("Arial", 9, "bold"), padx=6, pady=2)
        self.alert_button.grid(row=0, column=1, sticky="ew", padx=(8, 0))

    # Confidence is reported by the backend; operators no longer set it manually.
    def _confidence_panel(self, parent):
        panel = self._panel(parent, 6)
        panel.grid(row=0, column=1, sticky="ew", padx=5)
        panel.columnconfigure(1, weight=1)
        ttk.Label(panel, text="Confidence Score", style="PanelLabel.TLabel").grid(row=0, column=0, sticky="w")
        self.confidence_label = ttk.Label(panel, text="WAITING", style="PanelLabel.TLabel")
        self.confidence_label.grid(row=0, column=2, sticky="e", padx=(6, 0))
        ttk.Label(panel, text="BACKEND", style="PanelLabel.TLabel").grid(row=0, column=1, sticky="e", padx=(10, 0))

    # Return the backend-provided bounding-box center as normalized x,y coordinates.
    def _box_position_text(self):
        if self.box_x_ratio is None or self.box_y_ratio is None:
            return "WAITING"
        return f"({self.box_x_ratio:.2f}, {self.box_y_ratio:.2f})"

    # Update Visual Branch coordinates to match the camera-feed box.
    def _update_box_position_display(self):
        self.bounding_box_position.set(self._box_position_text())

    # Bounding-box movement is controlled by YOLO/backend data, not the mouse.

    # Append a timestamped message to the system log.
    def _write_log(self, message):
        if hasattr(self, "log"):
            timestamp = datetime.now().strftime("%H:%M:%S")
            self.log.insert("end", f"{timestamp} â€” {message}\n")
            self.log.see("end")

    # Alerts are now received from the backend; manual triggering is disabled.
    def trigger_alert(self):
        self._write_log("Manual alerts are disabled; waiting for backend detections")

    # Toggle tracking between paused and active states.
    def toggle_pause(self):
        self.paused = not self.paused
        self.pause_button.configure(text="Resume" if self.paused else "Pause")
        self._write_log("Camera paused" if self.paused else "Camera resumed")

    # Track reset and camera centering are controlled by the YOLO/backend pipeline.
    def reset_track(self):
        self._write_log("Track reset is controlled by the YOLO/backend pipeline")

    # Camera centering is not performed by this telemetry dashboard.
    def center_view(self):
        self._write_log("Camera centering is controlled by the YOLO/backend pipeline")

    # Save the current system log to a user-selected text file.
    def export_log(self):
        path = filedialog.asksaveasfilename(title="Export System Log", defaultextension=".txt", filetypes=[("Text files", "*.txt"), ("All files", "*.*")])
        if path:
            with open(path, "w", encoding="utf-8") as file:
                file.write(self.log.get("1.0", "end"))
            self._write_log("Log exported")

    def close_app(self):
        self.backend_stop = True
        if self.camera is not None:
            self.camera.release()
        self.destroy()


if __name__ == "__main__":
    app = CameraTrackingApp()
    app.mainloop()
