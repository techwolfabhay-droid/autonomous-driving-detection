import sys
import subprocess
import importlib

_REQUIRED = {
    "cv2":           "opencv-python",
    "numpy":         "numpy",
    "torch":         "torch",
    "torchvision":   "torchvision",
    "PIL":           "pillow",
    "scipy":         "scipy",
    "matplotlib":    "matplotlib",
    "supervision":   "supervision",
    "ultralytics":   "ultralytics",
    "tqdm":          "tqdm",
}

def _auto_install():
    missing = []
    for module, package in _REQUIRED.items():
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(package)
    if missing:
        print(f"\n[SETUP] Installing: {', '.join(missing)}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet"] + missing)
        print("[SETUP] Done.\n")

_auto_install()

# ──────────────────────────────────────────────────────────────────────────────
import os, time, math, argparse, warnings, json
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from datetime import datetime
from collections import deque, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from scipy.ndimage import gaussian_filter

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────────────
#  CONFIG SAVE / LOAD
# ──────────────────────────────────────────────────────────────────────────────

CONFIG_FILE = "adas_config.json"

def load_config():
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {"last_rtsp": "", "last_source_type": "file", "webcam_idx": 0}

def save_config(d):
    with open(CONFIG_FILE, "w") as f:
        json.dump(d, f, indent=2)

# ──────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

CFG = {
    "yolo_model":        "yolov8n.pt",
    "yolo_conf":         0.35,
    "yolo_iou":          0.45,
    "yolo_classes":      [0, 1, 2, 3, 5, 7],
    "track_buffer":      40,
    "trail_len":         30,
    "depth_model":       "MiDaS_small",
    "depth_interval":    2,
    "lane_roi_top":      0.55,
    "lane_canny_lo":     50,
    "lane_canny_hi":     150,
    "ttc_warn_secs":     3.0,
    "ttc_caution_secs":  6.0,
    "danger_dist_m":     8.0,
    "bev_w":             240,
    "bev_h":             320,
    "bev_scale":         12.0,
    "pc_points":         1800,
    "pc_panel_w":        240,
    "pc_panel_h":        200,
    "display_w":         1280,
    "display_h":         720,
    "font":              cv2.FONT_HERSHEY_SIMPLEX,
    "font_mono":         cv2.FONT_HERSHEY_DUPLEX,
    "fp16":              True,
    "seg_interval":      4,
}

COL = {
    "cyan":      (255, 220,   0),
    "green":     ( 60, 255,  60),
    "lime":      ( 30, 255, 180),
    "orange":    (  0, 160, 255),
    "red":       (  0,  40, 255),
    "magenta":   (255,   0, 200),
    "blue":      (255, 100,   0),
    "white":     (240, 240, 240),
    "dark":      ( 10,  12,  16),
    "panel_bg":  ( 18,  20,  26),
    "yellow":    (  0, 220, 255),
    "teal":      (200, 230,  50),
}

CLASS_LABELS = {0:"PEDESTRIAN",1:"CYCLIST",2:"CAR",3:"MOTORCYCLE",5:"BUS",7:"TRUCK"}
CLASS_COLORS = {0:COL["magenta"],1:COL["teal"],2:COL["cyan"],
                3:COL["lime"],5:COL["orange"],7:COL["red"]}

# ──────────────────────────────────────────────────────────────────────────────
#  DEVICE
# ──────────────────────────────────────────────────────────────────────────────

def get_device():
    if torch.cuda.is_available():
        dev=torch.device("cuda")
        name=torch.cuda.get_device_name(0)
        vram=torch.cuda.get_device_properties(0).total_memory//(1024**2)
        print(f"[DEVICE] GPU: {name} ({vram} MB)")
        return dev, True
    print("[DEVICE] No GPU — CPU mode.")
    return torch.device("cpu"), False

DEVICE, USE_GPU = get_device()
USE_FP16 = USE_GPU and CFG["fp16"]

# ──────────────────────────────────────────────────────────────────────────────
#  LAUNCHER GUI
# ──────────────────────────────────────────────────────────────────────────────

class LauncherGUI:
    def __init__(self):
        self.source    = None
        self.use_depth = False
        self.use_yolo  = True
        self._full_file_path = None
        self._saved = load_config()
        self._build()

    def _build(self):
        self.root = tk.Tk()
        self.root.title("ADAS — Select Video Source")
        self.root.configure(bg="#0a0c12")
        self.root.resizable(True, True)

        win_w, win_h = 560, 620
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        self.root.geometry(f"{win_w}x{win_h}+{(sw-win_w)//2}+{(sh-win_h)//2}")

        # ── Title ─────────────────────────────────────────────────────────
        tk.Label(self.root,
                 text="ADAS PERCEPTION PIPELINE",
                 bg="#0a0c12", fg="#00e5ff",
                 font=("Consolas", 15, "bold")).pack(pady=(16,2))
        tk.Label(self.root,
                 text="Autonomous Driving AI System",
                 bg="#0a0c12", fg="#2a3a4a",
                 font=("Consolas", 9)).pack(pady=(0,4))
        tk.Label(self.root,
                 text="Dev: tubakhxn  |  github.com/tubakhxn",
                 bg="#0a0c12", fg="#1a2a3a",
                 font=("Consolas", 8)).pack(pady=(0,10))

        ttk.Separator(self.root, orient="horizontal").pack(fill="x", padx=20)

        saved_type = self._saved.get("last_source_type", "file")
        self._src_var = tk.StringVar(value=saved_type)

        frame = tk.Frame(self.root, bg="#0a0c12")
        frame.pack(pady=10, padx=30, fill="x")

        # ── Video File ───────────────────────────────────────────────────
        tk.Radiobutton(frame,
                       text="  Video File (Dashcam / Driving Footage)",
                       variable=self._src_var, value="file",
                       bg="#0a0c12", fg="#e0e0e0", selectcolor="#141820",
                       activebackground="#0a0c12", activeforeground="#00e5ff",
                       font=("Consolas", 11),
                       command=self._on_radio).grid(row=0, column=0,
                                                    sticky="w", pady=6,
                                                    columnspan=3)

        self._file_path = tk.StringVar(value="No file selected")
        self._file_lbl  = tk.Label(frame, textvariable=self._file_path,
                                   bg="#0a0c12", fg="#3a5a7a",
                                   font=("Consolas", 8), width=38, anchor="w")
        self._file_lbl.grid(row=1, column=0, columnspan=3,
                            sticky="w", padx=(20,0), pady=(0,4))

        self._browse_btn = tk.Button(
            self.root,
            text="  Browse Video File  (MP4 / AVI / MOV)",
            bg="#141820", fg="#e0e0e0",
            activebackground="#1e2530", activeforeground="#00e5ff",
            font=("Consolas", 10), relief="flat", padx=10, pady=5,
            command=self._browse,
            state="normal" if saved_type=="file" else "disabled"
        )
        self._browse_btn.pack(pady=(0,6))

        # ── CCTV / RTSP ──────────────────────────────────────────────────
        tk.Radiobutton(frame,
                       text="  CCTV / IP Camera / RTSP Stream",
                       variable=self._src_var, value="rtsp",
                       bg="#0a0c12", fg="#e0e0e0", selectcolor="#141820",
                       activebackground="#0a0c12", activeforeground="#00e5ff",
                       font=("Consolas", 11),
                       command=self._on_radio).grid(row=2, column=0,
                                                    sticky="w", pady=6,
                                                    columnspan=3)

        saved_rtsp = self._saved.get("last_rtsp", "")
        self._rtsp_var = tk.StringVar(
            value=saved_rtsp if saved_rtsp else "rtsp://")
        self._rtsp_entry = tk.Entry(
            frame, textvariable=self._rtsp_var,
            bg="#141820", fg="#00e5ff",
            insertbackground="white",
            font=("Consolas", 9), width=38,
            state="normal" if saved_type=="rtsp" else "disabled",
            relief="flat", bd=4
        )
        self._rtsp_entry.grid(row=3, column=0, columnspan=3,
                              sticky="w", padx=(20,0))

        tk.Label(self.root,
                 text="   Format:  rtsp://USERNAME:PASSWORD@IP:554/stream1",
                 bg="#0a0c12", fg="#1a2a3a",
                 font=("Consolas", 8)).pack(anchor="w", padx=30)

        self._save_rtsp = tk.BooleanVar(value=True)
        tk.Checkbutton(self.root,
                       text="  Save RTSP link for next time",
                       variable=self._save_rtsp,
                       bg="#0a0c12", fg="#3a5a7a",
                       selectcolor="#141820",
                       activebackground="#0a0c12",
                       font=("Consolas", 9)).pack(anchor="w",
                                                   padx=30, pady=(2,2))

        # ── Webcam ───────────────────────────────────────────────────────
        tk.Radiobutton(frame,
                       text="  Webcam (index)",
                       variable=self._src_var, value="webcam",
                       bg="#0a0c12", fg="#e0e0e0", selectcolor="#141820",
                       activebackground="#0a0c12", activeforeground="#00e5ff",
                       font=("Consolas", 11),
                       command=self._on_radio).grid(row=4, column=0,
                                                    sticky="w", pady=6)

        self._cam_idx = tk.IntVar(value=self._saved.get("webcam_idx", 0))
        tk.Label(frame, text="  index:", bg="#0a0c12", fg="#3a5a7a",
                 font=("Consolas", 9)).grid(row=4, column=1, sticky="e")
        tk.Spinbox(frame, from_=0, to=10,
                   textvariable=self._cam_idx,
                   width=4, bg="#141820", fg="#e0e0e0",
                   insertbackground="white",
                   font=("Consolas", 10),
                   buttonbackground="#1e2530"
                   ).grid(row=4, column=2, padx=(4,0))

        tk.Label(self.root,
                 text="   Note: Webcam se driving detection nahi hoga — dashcam video use karo!",
                 bg="#0a0c12", fg="#8B0000",
                 font=("Consolas", 8)).pack(anchor="w", padx=30)

        ttk.Separator(self.root, orient="horizontal").pack(
            fill="x", padx=20, pady=8)

        # ── Options ───────────────────────────────────────────────────────
        opt_frame = tk.Frame(self.root, bg="#0a0c12")
        opt_frame.pack(anchor="w", padx=30)

        self._yolo_var = tk.BooleanVar(value=True)
        tk.Checkbutton(opt_frame,
                       text="  Enable YOLO detection (cars, pedestrians, trucks)",
                       variable=self._yolo_var,
                       bg="#0a0c12", fg="#5a7a9a",
                       selectcolor="#141820",
                       activebackground="#0a0c12",
                       font=("Consolas", 9)).pack(anchor="w")

        self._depth_var = tk.BooleanVar(value=False)
        tk.Checkbutton(opt_frame,
                       text="  Enable Depth Estimation — MiDaS (slow on CPU)",
                       variable=self._depth_var,
                       bg="#0a0c12", fg="#5a7a9a",
                       selectcolor="#141820",
                       activebackground="#0a0c12",
                       font=("Consolas", 9)).pack(anchor="w")

        # ── Start button ──────────────────────────────────────────────────
        tk.Button(
            self.root,
            text="   START ADAS DETECTION",
            bg="#00e5ff", fg="#000000",
            activebackground="#00b8cc", activeforeground="#000000",
            font=("Consolas", 13, "bold"),
            relief="flat", padx=20, pady=10,
            command=self._confirm
        ).pack(pady=12)

    def _on_radio(self):
        v = self._src_var.get()
        self._browse_btn.config(
            state="normal" if v=="file" else "disabled")
        self._rtsp_entry.config(
            state="normal" if v=="rtsp" else "disabled")

    def _browse(self):
        path = filedialog.askopenfilename(
            title="Driving Video Select Karo",
            filetypes=[
                ("Video files",
                 "*.mp4 *.avi *.mov *.mkv *.flv *.wmv *.webm *.ts"),
                ("All files", "*.*"),
            ]
        )
        if path:
            self._full_file_path = path
            self._file_path.set(os.path.basename(path))
            self._file_lbl.config(fg="#00e5ff")

    def _confirm(self):
        v = self._src_var.get()

        if v == "file":
            if not self._full_file_path:
                messagebox.showerror("No File",
                    "Pehle driving video select karo!\n\n"
                    "Dashcam footage ya highway driving video best rahegi.")
                return
            self.source = self._full_file_path

        elif v == "rtsp":
            url = self._rtsp_var.get().strip()
            if not url or url == "rtsp://":
                messagebox.showerror("No URL",
                    "RTSP URL daalo!\n\n"
                    "Format:\nrtsp://USERNAME:PASSWORD@IP:554/stream1")
                return
            self.source = url
            if self._save_rtsp.get():
                cfg = load_config()
                cfg["last_rtsp"] = url
                save_config(cfg)
                print("[CONFIG] RTSP saved!")

        elif v == "webcam":
            result = messagebox.askyesno(
                "Webcam Warning",
                "Webcam se sirf live camera feed aayegi.\n"
                "Driving detection ke liye dashcam video use karo.\n\n"
                "Phir bhi webcam se chalana hai?"
            )
            if not result:
                return
            self.source = str(self._cam_idx.get())

        # Save config
        cfg = load_config()
        cfg["last_source_type"] = v
        cfg["webcam_idx"] = self._cam_idx.get()
        save_config(cfg)

        self.use_yolo  = self._yolo_var.get()
        self.use_depth = self._depth_var.get()
        self.root.destroy()

    def run(self):
        self.root.mainloop()
        return self.source, self.use_yolo, self.use_depth


# ──────────────────────────────────────────────────────────────────────────────
#  UTILITIES
# ──────────────────────────────────────────────────────────────────────────────

class FPSCounter:
    def __init__(self, window=30):
        self._times = deque(maxlen=window)
        self._last  = time.perf_counter()
    def tick(self):
        now = time.perf_counter()
        self._times.append(now - self._last)
        self._last = now
    @property
    def fps(self):
        return 1.0/(sum(self._times)/len(self._times)) if self._times else 0.0
    @property
    def latency_ms(self):
        return self._times[-1]*1000.0 if self._times else 0.0

class ExpSmooth:
    def __init__(self, alpha=0.3):
        self.alpha=alpha; self._val=None
    def update(self, x):
        self._val = x if self._val is None else self.alpha*x+(1-self.alpha)*self._val
        return self._val
    @property
    def value(self): return self._val

# ──────────────────────────────────────────────────────────────────────────────
#  DETECTOR + TRACKER
# ──────────────────────────────────────────────────────────────────────────────

class ObjectDetectorTracker:
    def __init__(self):
        from ultralytics import YOLO
        print(f"[DETECTOR] Loading {CFG['yolo_model']} ...")
        self.model = YOLO(CFG["yolo_model"])
        self.model.to(DEVICE)
        self._trail = defaultdict(lambda: deque(maxlen=CFG["trail_len"]))
        self._smoothers = defaultdict(
            lambda: {"x":ExpSmooth(0.4),"y":ExpSmooth(0.4),
                     "w":ExpSmooth(0.4),"h":ExpSmooth(0.4)})
        self._prev_centers = {}
        self._speed_est = defaultdict(lambda: ExpSmooth(0.25))
        print("[DETECTOR] Ready.")

    def run(self, frame):
        results = self.model.track(
            frame, persist=True,
            conf=CFG["yolo_conf"], iou=CFG["yolo_iou"],
            classes=CFG["yolo_classes"],
            tracker="bytetrack.yaml",
            verbose=False, half=USE_FP16)
        tracks = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                if box.id is None: continue
                tid=int(box.id.item()); cls=int(box.cls.item())
                conf=float(box.conf.item())
                x1,y1,x2,y2=box.xyxy[0].cpu().numpy().astype(int)
                sm=self._smoothers[tid]
                sx1=int(sm["x"].update(x1)); sy1=int(sm["y"].update(y1))
                sx2=int(sm["w"].update(x2)); sy2=int(sm["h"].update(y2))
                cx=(sx1+sx2)//2; cy=(sy1+sy2)//2
                self._trail[tid].append((cx,cy))
                prev=self._prev_centers.get(tid)
                dist=math.hypot(cx-prev[0],cy-prev[1]) if prev else 0.0
                speed=self._speed_est[tid].update(dist)
                self._prev_centers[tid]=(cx,cy)
                tracks.append({"track_id":tid,"cls":cls,"conf":conf,
                                "box":(sx1,sy1,sx2,sy2),"center":(cx,cy),
                                "speed_px":speed,"trail":list(self._trail[tid])})
        return tracks

# ──────────────────────────────────────────────────────────────────────────────
#  DEPTH ESTIMATOR
# ──────────────────────────────────────────────────────────────────────────────

class DepthEstimator:
    def __init__(self):
        print(f"[DEPTH] Loading {CFG['depth_model']} ...")
        self.model = torch.hub.load(
            "isl-org/MiDaS", CFG["depth_model"],
            pretrained=True, trust_repo=True)
        self.model.to(DEVICE).eval()
        if USE_FP16: self.model = self.model.half()
        transforms = torch.hub.load("isl-org/MiDaS","transforms",trust_repo=True)
        self.transform = (transforms.dpt_transform
                          if CFG["depth_model"] in ("DPT_Large","DPT_Hybrid")
                          else transforms.small_transform)
        print("[DEPTH] Ready.")

    @torch.inference_mode()
    def run(self, frame_rgb):
        inp = self.transform(frame_rgb).to(DEVICE)
        if USE_FP16: inp = inp.half()
        pred = self.model(inp)
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=frame_rgb.shape[:2],
            mode="bicubic", align_corners=False).squeeze()
        depth = pred.float().cpu().numpy()
        mn,mx = depth.min(), depth.max()
        if mx-mn > 1e-5: depth = (depth-mn)/(mx-mn)
        return depth

    def false_color(self, depth):
        import matplotlib.cm as cm
        c = (cm.inferno(depth)[:,:,:3]*255).astype(np.uint8)
        return cv2.cvtColor(c, cv2.COLOR_RGB2BGR)

    def estimate_distance_m(self, depth_map, box, frame_h):
        x1,y1,x2,y2 = box
        mid_y = (y1+y2)//2
        roi = depth_map[mid_y:y2, x1:x2]
        if roi.size == 0: return 99.9
        med = float(np.median(roi))
        return round(2.0+(1.0-med)*78.0, 1)

# ──────────────────────────────────────────────────────────────────────────────
#  LANE DETECTOR
# ──────────────────────────────────────────────────────────────────────────────

class LaneDetector:
    def __init__(self, fh, fw):
        self.fh=fh; self.fw=fw
        self._lsm=[ExpSmooth(0.3) for _ in range(3)]
        self._rsm=[ExpSmooth(0.3) for _ in range(3)]
        self._dep="CENTERED"

    def _roi(self, edges):
        roi_y=int(self.fh*CFG["lane_roi_top"])
        pts=np.array([[(0,self.fh),(self.fw,self.fh),
                        (self.fw,roi_y),(0,roi_y)]],dtype=np.int32)
        mask=np.zeros_like(edges)
        cv2.fillPoly(mask,pts,255)
        return cv2.bitwise_and(edges,mask)

    def _fit(self, lines, side):
        if lines is None: return None
        xs,ys=[],[]
        for ln in lines:
            x1,y1,x2,y2=ln[0]
            slope=(y2-y1)/(x2-x1+1e-6)
            if side=="left" and slope<-0.3: xs+=[x1,x2]; ys+=[y1,y2]
            elif side=="right" and slope>0.3: xs+=[x1,x2]; ys+=[y1,y2]
        return np.polyfit(ys,xs,2) if len(xs)>=2 else None

    def run(self, gray):
        blur=cv2.GaussianBlur(gray,(7,7),0)
        edges=cv2.Canny(blur,CFG["lane_canny_lo"],CFG["lane_canny_hi"])
        roi=self._roi(edges)
        lines=cv2.HoughLinesP(roi,1,np.pi/180,40,minLineLength=60,maxLineGap=80)
        lp=self._fit(lines,"left"); rp=self._fit(lines,"right")
        if lp is not None:
            lp=np.array([s.update(v) for s,v in zip(self._lsm,lp)])
        elif all(s.value is not None for s in self._lsm):
            lp=np.array([s.value for s in self._lsm])
        if rp is not None:
            rp=np.array([s.update(v) for s,v in zip(self._rsm,rp)])
        elif all(s.value is not None for s in self._rsm):
            rp=np.array([s.value for s in self._rsm])
        if lp is not None and rp is not None:
            lx=np.polyval(lp,self.fh); rx=np.polyval(rp,self.fh)
            off=(lx+rx)/2-self.fw/2
            self._dep=("LEFT DEPARTURE" if off<-50
                       else "RIGHT DEPARTURE" if off>50 else "CENTERED")
        return lp, rp, self._dep

# ──────────────────────────────────────────────────────────────────────────────
#  SEGMENTATION
# ──────────────────────────────────────────────────────────────────────────────

class SegmentationEngine:
    def __init__(self, fh, fw): self.fh=fh; self.fw=fw

    def run(self, frame_bgr, depth_map, tracks):
        h,w=frame_bgr.shape[:2]
        seg=np.zeros((h,w),dtype=np.uint8)
        hsv=cv2.cvtColor(frame_bgr,cv2.COLOR_BGR2HSV)
        sky_z=int(h*0.45)
        sky_b=cv2.inRange(hsv[:sky_z],(90,20,100),(140,255,255))
        sky_g=cv2.inRange(hsv[:sky_z],(0,0,160),(180,40,255))
        sky_mask=np.zeros((h,w),dtype=np.uint8)
        sky_mask[:sky_z]=cv2.bitwise_or(sky_b,sky_g)
        seg[sky_mask>0]=2
        rz=int(h*0.55)
        road_g=cv2.inRange(hsv[rz:],(0,0,40),(180,60,200))
        road_mask=np.zeros((h,w),dtype=np.uint8)
        road_mask[rz:]=road_g; seg[road_mask>0]=1
        for t in tracks:
            x1,y1,x2,y2=t["box"]; seg[y1:y2,x1:x2]=3
        return seg

    def colour_overlay(self, frame_bgr, seg, alpha=0.28):
        ov=frame_bgr.copy()
        ov[seg==1]=(ov[seg==1]*0.5+np.array([80,60,10])*0.5).astype(np.uint8)
        ov[seg==2]=(ov[seg==2]*0.6+np.array([60,10,10])*0.4).astype(np.uint8)
        ov[seg==3]=(ov[seg==3]*0.65+np.array([60,0,80])*0.35).astype(np.uint8)
        return cv2.addWeighted(ov,alpha,frame_bgr,1-alpha,0)

# ──────────────────────────────────────────────────────────────────────────────
#  COLLISION RISK
# ──────────────────────────────────────────────────────────────────────────────

class CollisionRiskAssessor:
    def __init__(self):
        self._hist=defaultdict(lambda: deque(maxlen=8))

    def assess(self, tracks, depth_map, frame_h, depth_eng):
        results=[]
        for t in tracks:
            tid=t["track_id"]
            dist=depth_eng.estimate_distance_m(depth_map,t["box"],frame_h)
            self._hist[tid].append(dist)
            hist=list(self._hist[tid])
            v_avg=float(np.mean(np.diff(hist[-4:]))) if len(hist)>=3 else 0.0
            ttc=dist/abs(v_avg) if v_avg<-0.05 else 999.0
            if dist<CFG["danger_dist_m"] or ttc<CFG["ttc_warn_secs"]:
                risk="CRITICAL"
            elif ttc<CFG["ttc_caution_secs"] or dist<15.0: risk="WARNING"
            elif dist<25.0: risk="CAUTION"
            else: risk="SAFE"
            results.append({**t,"dist_m":dist,"ttc":round(ttc,1),
                            "v_avg":v_avg,"risk":risk})
        return results

    @staticmethod
    def risk_color(risk):
        return {"CRITICAL":COL["red"],"WARNING":COL["orange"],
                "CAUTION":COL["yellow"],"SAFE":COL["green"]}.get(risk,COL["white"])

# ──────────────────────────────────────────────────────────────────────────────
#  BEV RENDERER
# ──────────────────────────────────────────────────────────────────────────────

class BEVRenderer:
    def __init__(self): self.w=CFG["bev_w"]; self.h=CFG["bev_h"]

    def render(self, tracks, frame_w, frame_h):
        canvas=np.zeros((self.h,self.w,3),dtype=np.uint8)
        gs=int(CFG["bev_scale"]*5)
        for gx in range(0,self.w,gs):
            cv2.line(canvas,(gx,0),(gx,self.h),(22,28,36),1)
        for gy in range(0,self.h,gs):
            cv2.line(canvas,(0,gy),(self.w,gy),(22,28,36),1)
        cx_e=self.w//2; cy_e=self.h-20
        for r in [5,10,20,40]:
            rp=int(r*CFG["bev_scale"]*0.6)
            cv2.ellipse(canvas,(cx_e,cy_e),(rp,rp//3),0,180,360,(30,45,55),1)
            cv2.putText(canvas,f"{r}m",(cx_e+rp+2,cy_e),CFG["font"],0.3,(50,70,80),1)
        ego=np.array([[cx_e,cy_e-14],[cx_e-8,cy_e],[cx_e+8,cy_e]],np.int32)
        cv2.fillPoly(canvas,[ego],COL["lime"])
        cv2.putText(canvas,"EGO",(cx_e-12,cy_e+12),CFG["font"],0.28,COL["lime"],1)
        for t in tracks:
            dist=t.get("dist_m",50.0); box=t["box"]
            cls=t["cls"]; risk=t.get("risk","SAFE")
            color=CollisionRiskAssessor.risk_color(risk)
            bx=(box[0]+box[2])/2; rel_x=(bx/frame_w-0.5)*2.0
            bev_x=int(cx_e+rel_x*self.w*0.45)
            bev_y=max(5,int(cy_e-dist*CFG["bev_scale"]*0.6))
            hw=max(6,int(12*(1-dist/80.0))); hh=max(4,int(8*(1-dist/80.0)))
            cv2.rectangle(canvas,(bev_x-hw,bev_y-hh),(bev_x+hw,bev_y+hh),color,-1)
            cv2.putText(canvas,CLASS_LABELS.get(cls,"OBJ")[:3],
                        (bev_x-hw,bev_y-hh-2),CFG["font"],0.25,color,1)
        cv2.rectangle(canvas,(0,0),(self.w-1,self.h-1),COL["blue"],1)
        cv2.putText(canvas,"BEV  MAP",(4,12),CFG["font"],0.33,COL["blue"],1)
        return canvas

# ──────────────────────────────────────────────────────────────────────────────
#  POINT CLOUD
# ──────────────────────────────────────────────────────────────────────────────

class PointCloudRenderer:
    def __init__(self): self.pw=CFG["pc_panel_w"]; self.ph=CFG["pc_panel_h"]

    def render(self, depth_map, seg):
        import matplotlib.cm as cm
        canvas=np.zeros((self.ph,self.pw,3),dtype=np.uint8)
        h,w=depth_map.shape
        ys,xs=np.meshgrid(np.linspace(int(h*0.3),h-1,60,dtype=int),
                          np.linspace(0,w-1,60,dtype=int),indexing="ij")
        ys=ys.ravel(); xs=xs.ravel()
        if seg is not None:
            v=seg[ys,xs]!=2; ys=ys[v]; xs=xs[v]
        if len(ys)==0: return canvas
        idx=np.random.choice(len(ys),min(CFG["pc_points"],len(ys)),replace=False)
        ys=ys[idx]; xs=xs[idx]; ds=depth_map[ys,xs]
        px=((xs/w)*self.pw).astype(int)
        py=np.clip(((1.0-ds)*(self.ph*0.9)).astype(int)+int(self.ph*0.05),0,self.ph-1)
        px=np.clip(px,0,self.pw-1)
        colours=(cm.plasma(ds)[:,:3]*255).astype(np.uint8)[:,::-1]
        for i in range(len(px)):
            cv2.circle(canvas,(px[i],py[i]),1,tuple(int(c) for c in colours[i]),-1)
        cv2.rectangle(canvas,(0,0),(self.pw-1,self.ph-1),COL["blue"],1)
        cv2.putText(canvas,"3D POINT CLOUD",(4,11),CFG["font"],0.3,COL["blue"],1)
        return canvas

# ──────────────────────────────────────────────────────────────────────────────
#  HUD RENDERER
# ──────────────────────────────────────────────────────────────────────────────

class HUDRenderer:
    def __init__(self, fw, fh):
        self.fw=fw; self.fh=fh; self._fc=0

    @staticmethod
    def _ar(canvas,p1,p2,color,alpha,bc=None,bt=1):
        x1,y1=max(0,p1[0]),max(0,p1[1])
        x2=min(canvas.shape[1]-1,p2[0]); y2=min(canvas.shape[0]-1,p2[1])
        if x2<=x1 or y2<=y1: return
        roi=canvas[y1:y2,x1:x2]; fill=np.full_like(roi,color)
        canvas[y1:y2,x1:x2]=cv2.addWeighted(fill,alpha,roi,1-alpha,0)
        if bc: cv2.rectangle(canvas,(x1,y1),(x2,y2),bc,bt)

    @staticmethod
    def _txt(canvas,txt,pos,sc=0.45,col=COL["white"],th=1,font=None):
        f=font or CFG["font"]
        cv2.putText(canvas,txt,(pos[0]+1,pos[1]+1),f,sc,(0,0,0),th+1,cv2.LINE_AA)
        cv2.putText(canvas,txt,pos,f,sc,col,th,cv2.LINE_AA)

    def draw_lanes(self, canvas, lp, rp, dep):
        if lp is None and rp is None: return
        h,w=canvas.shape[:2]
        y_vals=np.linspace(int(h*CFG["lane_roi_top"]),h-1,60)
        def pts(coef):
            xs=np.polyval(coef,y_vals).astype(int); ys=y_vals.astype(int)
            v=(xs>=0)&(xs<w); return list(zip(xs[v],ys[v]))
        lpts=pts(lp) if lp is not None else []
        rpts=pts(rp) if rp is not None else []
        if lpts and rpts:
            fp=np.array(lpts+list(reversed(rpts)),np.int32)
            ov=canvas.copy(); cv2.fillPoly(ov,[fp],(0,180,60))
            cv2.addWeighted(ov,0.18,canvas,0.82,0,canvas)
        col=COL["yellow"] if "DEPARTURE" in dep else COL["lime"]
        for pts_list in [lpts,rpts]:
            for i in range(len(pts_list)-1):
                cv2.line(canvas,pts_list[i],pts_list[i+1],col,2,cv2.LINE_AA)
        dc=COL["red"] if "DEPARTURE" in dep else COL["green"]
        self._ar(canvas,(w//2-90,h-40),(w//2+90,h-14),COL["dark"],0.7,dc)
        self._txt(canvas,f"LANE: {dep}",(w//2-82,h-22),0.38,dc)

    def draw_tracks(self, canvas, tracks):
        for t in tracks:
            tid=t["track_id"]; cls=t["cls"]; conf=t["conf"]
            box=t["box"]; risk=t.get("risk","SAFE")
            dist=t.get("dist_m",0.0); ttc=t.get("ttc",999.0)
            trail=t.get("trail",[])
            x1,y1,x2,y2=box
            color=CLASS_COLORS.get(cls,COL["white"])
            rc=CollisionRiskAssessor.risk_color(risk)
            cl=12
            for (px,py),(dx,dy) in [((x1,y1),(cl,cl)),((x2,y1),(-cl,cl)),
                                     ((x1,y2),(cl,-cl)),((x2,y2),(-cl,-cl))]:
                cv2.line(canvas,(px,py),(px+dx,py),color,2)
                cv2.line(canvas,(px,py),(px,py+dy),color,2)
            cv2.rectangle(canvas,(x1,y1),(x2,y2),(*color[:3],),1)
            lbl=CLASS_LABELS.get(cls,"OBJ")
            self._ar(canvas,(x1,max(0,y1-72)),(x1+150,y1),COL["panel_bg"],0.78,rc)
            by=max(0,y1-72)+14
            for txt,col in [(f"{lbl} #{tid}  {conf:.0%}",color),
                            (f"Dist: {dist:.1f}m",COL["white"]),
                            (f"TTC:  {ttc if ttc<99 else '--'}s",rc),
                            (f"Risk: {risk}",rc)]:
                self._txt(canvas,txt,(x1+4,by),0.34,col); by+=15
            dtxt=f"{dist:.1f}m"
            tw,th_=cv2.getTextSize(dtxt,CFG["font"],0.45,1)[0]
            bx=(x1+x2)//2-tw//2
            self._ar(canvas,(bx-3,y2+2),(bx+tw+3,y2+th_+6),rc,0.6)
            self._txt(canvas,dtxt,(bx,y2+th_+2),0.45,COL["dark"])
            if len(trail)>1:
                for i in range(1,len(trail)):
                    a=i/len(trail)
                    c=tuple(int(v*a) for v in color)
                    cv2.line(canvas,trail[i-1],trail[i],c,2,cv2.LINE_AA)

    def draw_top_bar(self, canvas, fps, lat, fidx, obj_count, mode, src_label):
        self._ar(canvas,(0,0),(self.fw,30),COL["dark"],0.88,COL["blue"])
        self._txt(canvas,"ADAS PERCEPTION PIPELINE",
                  (8,20),0.48,COL["cyan"],font=CFG["font_mono"])
        self._txt(canvas,f"FPS:{fps:5.1f}",(300,20),0.42,COL["lime"])
        self._txt(canvas,f"LAT:{lat:5.1f}ms",(400,20),0.42,COL["lime"])
        self._txt(canvas,f"OBJ:{obj_count:02d}",(520,20),0.42,COL["yellow"])
        self._txt(canvas,f"FRAME:{fidx:05d}",(590,20),0.42,COL["white"])
        self._txt(canvas,f"[{src_label}]",(720,20),0.40,COL["cyan"])
        self._txt(canvas,mode,(self.fw-200,20),0.40,COL["orange"])
        self._txt(canvas,datetime.now().strftime("%H:%M:%S"),(self.fw-80,20),0.36,COL["white"])

    def draw_bottom_bar(self, canvas, dep, risk_counts, depth_ok):
        by=self.fh-24
        self._ar(canvas,(0,by),(self.fw,self.fh),COL["dark"],0.88,COL["blue"])
        items=[(f"LANE:{dep}",COL["red"] if "DEPARTURE" in dep else COL["green"]),
               (f"CRIT:{risk_counts.get('CRITICAL',0)}",COL["red"]),
               (f"WARN:{risk_counts.get('WARNING',0)}",COL["orange"]),
               (f"SAFE:{risk_counts.get('SAFE',0)}",COL["green"]),
               (f"DEPTH:{'ON' if depth_ok else 'OFF'}",COL["cyan"]),
               (f"MODE:{'FP16 GPU' if USE_FP16 else 'GPU' if USE_GPU else 'CPU'}",COL["magenta"])]
        x=8
        for txt,col in items:
            self._txt(canvas,txt,(x,self.fh-7),0.35,col); x+=len(txt)*8+12
        self._txt(canvas,"YOLOv8 + ByteTrack | MiDaS Depth | Lane Detection",
                  (self.fw-400,self.fh-7),0.30,(60,70,80))

    def draw_collision_banner(self, canvas, tracks):
        critical=[t for t in tracks if t.get("risk")=="CRITICAL"]
        if not critical: return
        self._fc+=1
        if (self._fc//15)%2==0:
            bw,bh=320,50; bx=(self.fw-bw)//2; by=36
            self._ar(canvas,(bx,by),(bx+bw,by+bh),COL["red"],0.85,COL["orange"],2)
            c=critical[0]
            self._txt(canvas,"!! COLLISION WARNING !!",(bx+45,by+18),0.60,COL["white"],2)
            dtxt=f"Dist:{c['dist_m']:.1f}m  TTC:{c['ttc']:.1f}s" if c['ttc']<99 else f"Dist:{c['dist_m']:.1f}m"
            self._txt(canvas,dtxt,(bx+65,by+38),0.42,COL["yellow"])

    def draw_depth_panel(self, canvas, depth_col):
        ph,pw=140,200; px=self.fw-pw-4; py=36
        canvas[py:py+ph,px:px+pw]=cv2.resize(depth_col,(pw,ph))
        cv2.rectangle(canvas,(px,py),(px+pw,py+ph),COL["blue"],1)
        self._txt(canvas,"DEPTH MAP",(px+4,py+11),0.3,COL["cyan"])

    def draw_side_panels(self, canvas, bev_img, pc_img):
        bh,bw=bev_img.shape[:2]
        by=self.fh-bh-30
        canvas[by:by+bh,4:4+bw]=bev_img
        ph,pw=pc_img.shape[:2]
        pcy=by-ph-4
        canvas[pcy:pcy+ph,4:4+pw]=pc_img

# ──────────────────────────────────────────────────────────────────────────────
#  VIDEO WRITER
# ──────────────────────────────────────────────────────────────────────────────

def build_writer(cap, path, dw, dh):
    fps=cap.get(cv2.CAP_PROP_FPS) or 25.0
    for fc,op in [("XVID",path.replace(".mp4",".avi")),("mp4v",path)]:
        try:
            w=cv2.VideoWriter(op,cv2.VideoWriter_fourcc(*fc),fps,(dw,dh))
            if w.isOpened():
                print(f"[WRITER] {fc} → {op}"); return w,op
        except: continue
    op=path.replace(".mp4","_out.avi")
    return cv2.VideoWriter(op,cv2.VideoWriter_fourcc(*"XVID"),fps,(dw,dh)),op

def get_src_label(src):
    s=str(src)
    if s.isdigit():           return "WEBCAM"
    if s.startswith("rtsp"): return "CCTV/RTSP"
    if s.startswith("http"): return "IP-CAM"
    return "VIDEO"

# ──────────────────────────────────────────────────────────────────────────────
#  MAIN PIPELINE
# ──────────────────────────────────────────────────────────────────────────────

def run_pipeline(source, use_yolo, use_depth):
    print("\n"+"="*56)
    print("  ADAS PERCEPTION PIPELINE")
    print("  REAL-TIME AUTONOMOUS DRIVING AI SYSTEM")
    print("  Dev/Creator : tubakhxn")
    print("="*56+"\n")

    detector   = ObjectDetectorTracker() if use_yolo else None
    depth_eng  = DepthEstimator()        if use_depth else None
    risk_eng   = CollisionRiskAssessor()
    bev_render = BEVRenderer()
    pc_render  = PointCloudRenderer()
    fps_ctr    = FPSCounter()

    src=str(source)
    cap=cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        messagebox.showerror("Error",f"Source nahi khula:\n{source}")
        return

    DW,DH=CFG["display_w"],CFG["display_h"]
    lane_det=LaneDetector(DH,DW)
    seg_eng=SegmentationEngine(DH,DW)
    hud=HUDRenderer(DW,DH)

    ts=datetime.now().strftime("%Y%m%d_%H%M%S")
    writer,actual_out=build_writer(cap,f"output_adas_{ts}.mp4",DW,DH)
    mode="GPU FP16" if USE_FP16 else ("GPU" if USE_GPU else "CPU")
    src_label=get_src_label(source)
    total_f=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[PIPELINE] Source  : {source} ({src_label})")
    print(f"[PIPELINE] Output  : {actual_out}")
    print(f"[PIPELINE] Mode    : {mode}")
    print(f"[PIPELINE] YOLO    : {'ON' if use_yolo else 'OFF'}")
    print(f"[PIPELINE] Depth   : {'ON' if use_depth else 'OFF'}")
    print(f"[PIPELINE] Q=quit  P=pause  S=screenshot\n")

    fidx=0; paused=False
    depth_map=None; depth_col=None; seg_map=None
    lp=rp=None; departure="CENTERED"
    tracks_r=[]; canvas_ref=None

    try:
        while True:
            key=cv2.waitKey(1)&0xFF
            if key==ord("q"): break
            if key==ord("p"):
                paused=not paused
                print(f"\n[{'PAUSED' if paused else 'RESUMED'}]")
            if key==ord("s") and canvas_ref is not None:
                fn=f"screenshot_{fidx:05d}.jpg"
                cv2.imwrite(fn,canvas_ref)
                print(f"\n[SS] {fn}")
            if paused: cv2.waitKey(50); continue

            ret,raw=cap.read()
            if not ret:
                if src_label=="VIDEO":
                    cap.set(cv2.CAP_PROP_POS_FRAMES,0); continue
                break

            fidx+=1; t0=time.perf_counter()
            frame=cv2.resize(raw,(DW,DH))
            frame_rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            frame_gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

            tracks=detector.run(frame) if detector else []

            if depth_eng and fidx%CFG["depth_interval"]==0:
                depth_map=depth_eng.run(frame_rgb)
                depth_col=depth_eng.false_color(depth_map)

            if fidx%CFG["seg_interval"]==0:
                seg_map=seg_eng.run(frame,depth_map,tracks)

            lp,rp,departure=lane_det.run(frame_gray)

            if depth_map is not None and depth_eng:
                tracks_r=risk_eng.assess(tracks,depth_map,DH,depth_eng)
            else:
                tracks_r=[{**t,"dist_m":99.9,"ttc":999.0,
                           "risk":"SAFE","v_avg":0.0} for t in tracks]

            bev_img=bev_render.render(tracks_r,DW,DH)
            pc_img=(pc_render.render(depth_map,seg_map)
                    if depth_map is not None
                    else np.zeros((CFG["pc_panel_h"],CFG["pc_panel_w"],3),dtype=np.uint8))

            canvas=frame.copy()
            if seg_map is not None:
                canvas=seg_eng.colour_overlay(canvas,seg_map)
            hud.draw_lanes(canvas,lp,rp,departure)
            hud.draw_tracks(canvas,tracks_r)
            hud.draw_side_panels(canvas,bev_img,pc_img)
            if depth_col is not None:
                hud.draw_depth_panel(canvas,depth_col)
            hud.draw_collision_banner(canvas,tracks_r)

            fps_ctr.tick()
            lat=(time.perf_counter()-t0)*1000.0
            risk_counts=defaultdict(int)
            for t in tracks_r: risk_counts[t["risk"]]+=1

            hud.draw_top_bar(canvas,fps_ctr.fps,lat,fidx,
                             len(tracks_r),mode,src_label)
            hud.draw_bottom_bar(canvas,departure,risk_counts,depth_map is not None)

            canvas_ref=canvas
            writer.write(canvas)
            cv2.imshow(f"ADAS Perception [{src_label}]  Q=Quit P=Pause S=Screenshot",canvas)

            if fidx%30==0:
                pct=(fidx/total_f*100) if total_f>0 else 0
                print(f"\r Frame:{fidx:05d} FPS:{fps_ctr.fps:5.1f}"
                      f" Lat:{lat:5.1f}ms Obj:{len(tracks_r):02d}"
                      f" {pct:.1f}%",end="",flush=True)

    except KeyboardInterrupt: print("\n[STOPPED]")
    finally:
        cap.release(); writer.release(); cv2.destroyAllWindows()
        print(f"\n[DONE] Saved: {actual_out} | Frames: {fidx}")

# ──────────────────────────────────────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv)>1:
        parser=argparse.ArgumentParser()
        parser.add_argument("source",nargs="?",default="0")
        parser.add_argument("--no-depth",action="store_true")
        parser.add_argument("--no-yolo",action="store_true")
        args=parser.parse_args()
        run_pipeline(args.source, not args.no_yolo, not args.no_depth)
    else:
        gui=LauncherGUI()
        source,use_yolo,use_depth=gui.run()
        if source is None: print("[INFO] Cancelled."); return
        run_pipeline(source, use_yolo, use_depth)

if __name__=="__main__":
    main()