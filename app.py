#!/usr/bin/env python3
"""
SignBridge - Real-Time Indian Sign Language (ISL) Recognition Web App
- Dual Modes: 📷 Live 60 FPS Webcam + 📁 Video File Upload (.mp4, .mov, .avi, .webm)
- True Widescreen 16:9 Landscape Viewport (Never blank, never small)
- Real-Time MediaPipe Skeleton + Bright Green Bounding Box + Notebook-style Status Banner
- Offline Full-Video Sequence Analysis (predict_video API)
- Recorded Signs Sentence Builder Box Beneath Video
- Web Speech Text-to-Speech (TTS) Voice Readout
- Backspace, Clear, Copy, and Sensitivity Threshold Controls
- Built-in Python ThreadingHTTPServer (Zero extra dependencies)
"""

import os, sys, json, base64, time, tempfile
from pathlib import Path
from collections import deque
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------- CONFIG & PATHS -----------------------------
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "signbridge_outputs"
MODEL_PATH = OUTPUT_DIR / "models" / "best_model.pt"
if not MODEL_PATH.exists():
    MODEL_PATH = OUTPUT_DIR / "models" / "bilstm_attention_best.pt"

TASK_PATH = OUTPUT_DIR / "hand_landmarker.task"
PORT = 8080

print("=" * 70)
print(f"[*] SignBridge Web Application Initializing...")
print(f"[*] Base Directory: {BASE_DIR}")
print(f"[*] Model Checkpoint: {MODEL_PATH}")
print(f"[*] Task Model Path: {TASK_PATH}")
print("=" * 70)

# ----------------------------- MODEL ARCHITECTURE -----------------------------
class SignLSTM(nn.Module):
    def __init__(self, in_dim=136, n_classes=25, proj_dim=128, hidden=64, layers=2, dropout=0.5,
                 head_dim=256, bidirectional=True, attention=True):
        super().__init__()
        self.bidirectional, self.attention, self.hidden = bidirectional, attention, hidden
        self.proj = nn.Sequential(nn.Linear(in_dim, proj_dim), nn.LayerNorm(proj_dim), nn.ReLU(), nn.Dropout(dropout))
        self.lstm = nn.LSTM(proj_dim, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0, bidirectional=bidirectional)
        out = hidden * (2 if bidirectional else 1)
        if attention: self.att = nn.Linear(out, 1)
        self.head = nn.Sequential(nn.Linear(out, head_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(head_dim, n_classes))

    def forward(self, x, mask=None):
        o, _ = self.lstm(self.proj(x))
        if self.attention:
            s = self.att(o).squeeze(-1)
            if mask is not None: s = s.masked_fill(~mask, -1e4)
            ctx = (F.softmax(s, dim=1).unsqueeze(-1) * o).sum(1)
        elif self.bidirectional:
            ctx = torch.cat([o[:, -1, :self.hidden], o[:, 0, self.hidden:]], dim=1)
        else:
            ctx = o[:, -1, :]
        return self.head(ctx)

# ----------------------------- LOAD TRAINED MODEL -----------------------------
def load_deployable_model(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    in_dim = ck.get("feature_dim", 136)
    n_classes = ck.get("n_classes", len(ck["class_names"]))
    kwargs = ck.get("model_kwargs", dict(proj_dim=128, hidden=64, layers=2, dropout=0.5, head_dim=256, bidirectional=True, attention=True))
    # Filter kwargs for SignLSTM
    valid_keys = {"proj_dim", "hidden", "layers", "dropout", "head_dim", "bidirectional", "attention"}
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_keys}
    model = SignLSTM(in_dim, n_classes, **filtered_kwargs)
    model.load_state_dict(ck["model_state"])
    model.to(device).eval()
    norm = dict(mean=np.array(ck["norm_mean"], np.float32), std=np.array(ck["norm_std"], np.float32))
    return model, norm, ck["class_names"]

DEVICE = torch.device("cpu")
live_model, live_norm, live_names = load_deployable_model(MODEL_PATH, device=DEVICE)
N_CLASSES = len(live_names)
print(f"[+] Loaded Trained Model ({N_CLASSES} ISL Classes)")

# ----------------------------- MEDIAPIPE HAND DETECTOR -----------------------------
import mediapipe as mp
USE_LEGACY = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")

if USE_LEGACY:
    print("[+] Using MediaPipe Legacy mp.solutions.hands")
    mp_hands = mp.solutions.hands.Hands(
        static_image_mode=False, max_num_hands=2, min_detection_confidence=0.45, min_tracking_confidence=0.45
    )
else:
    print("[+] Using MediaPipe Tasks HandLandmarker")
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision
    opts = vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(TASK_PATH)),
        running_mode=vision.RunningMode.IMAGE, num_hands=2,
        min_hand_detection_confidence=0.45, min_hand_presence_confidence=0.45, min_tracking_confidence=0.45)
    mp_landmarker = vision.HandLandmarker.create_from_options(opts)

def detect_hands(rgb):
    found = []
    if USE_LEGACY:
        res = mp_hands.process(rgb)
        if res.multi_hand_landmarks:
            for hl, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                c = hd.classification[0]
                pts = np.array([[p.x, p.y, p.z] for p in hl.landmark], np.float32)
                found.append((0 if c.label == "Left" else 1, c.score, pts))
    else:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = mp_landmarker.detect(mp_img)
        for hl, hd in zip(res.hand_landmarks, res.handedness):
            c = hd[0]
            pts = np.array([[p.x, p.y, p.z] for p in hl], np.float32)
            found.append((0 if c.category_name == "Left" else 1, c.score, pts))

    lm = np.zeros((2, 21, 3), np.float32)
    valid = np.zeros(2, bool)
    for slot, score, pts in sorted(found, key=lambda t: -t[1]):
        if valid[slot]: slot = 1 - slot
        if valid[slot]: continue
        lm[slot], valid[slot] = pts, True
    return lm, valid

# ----------------------------- PREPROCESSING -----------------------------
def fill_gaps(lm, valid, max_gap=5):
    lm, valid = lm.copy(), valid.copy()
    for h in range(2):
        idx = np.where(valid[:, h])[0]
        for a, b in zip(idx[:-1], idx[1:]):
            gap = b - a - 1
            if 0 < gap <= max_gap:
                for k in range(1, gap + 1):
                    w = k / (gap + 1)
                    lm[a + k, h] = (1 - w) * lm[a, h] + w * lm[b, h]
                    valid[a + k, h] = True
    return lm, valid

def build_features(lm, valid, aspect):
    T = lm.shape[0]
    iso = lm.copy(); iso[..., 0] *= aspect
    rel = iso - iso[:, :, 0:1, :]
    scale = np.linalg.norm(rel[:, :, 9, :2], axis=-1)
    shape = (rel / np.maximum(scale, 1e-3)[:, :, None, None]) * valid[:, :, None, None]
    wrist = lm[:, :, 0, :2] * valid[:, :, None]
    vel = np.zeros_like(wrist)
    both = valid[1:] & valid[:-1]
    vel[1:] = (wrist[1:] - wrist[:-1]) * both[:, :, None]
    feats = np.concatenate([shape.reshape(T, -1), wrist.reshape(T, -1), vel.reshape(T, -1), valid.astype(np.float32)], axis=1)
    return feats.astype(np.float32)

def prepare_sequence_eval(lm, valid, aspect, seq_len=32, norm=None):
    n = len(lm)
    idx = np.linspace(0, n - 1, seq_len).round().astype(int)
    lm_s, valid_s = lm[idx], valid[idx]
    x = build_features(lm_s, valid_s, aspect)
    if norm is not None:
        x = (x - norm["mean"]) / norm["std"]
    mask = valid_s.any(axis=1)
    if not mask.any(): mask[:] = True
    return x.astype(np.float32), mask

# ----------------------------- SLIDING SEQUENCE BUFFER -----------------------------
class LiveSequenceBuffer:
    def __init__(self, max_frames=40, min_frames=14):
        self.max_frames = max_frames
        self.min_frames = min_frames
        self.buffer = deque(maxlen=max_frames)
        self.streak_word = None
        self.streak_count = 0
        self.last_added_word = None
        self.empty_hand_count = 0

    def reset(self):
        self.buffer.clear()
        self.streak_word = None
        self.streak_count = 0
        self.last_added_word = None
        self.empty_hand_count = 0

    def update(self, lm, valid, aspect, threshold=0.45):
        self.buffer.append((lm, valid, aspect))

        prediction = None
        confidence = 0.0
        new_recorded_word = None

        has_hand = bool(valid.any())
        if has_hand:
            self.empty_hand_count = 0
        else:
            self.empty_hand_count += 1
            if self.empty_hand_count >= 10:
                self.last_added_word = None
                self.streak_word = None
                self.streak_count = 0

        if len(self.buffer) >= self.min_frames:
            vals = np.stack([b[1] for b in self.buffer])
            if vals.any():
                lms = np.stack([b[0] for b in self.buffer])
                lms, vals = fill_gaps(lms, vals, 5)
                x, mask = prepare_sequence_eval(lms, vals, aspect, seq_len=32, norm=live_norm)

                with torch.no_grad():
                    logits = live_model(torch.from_numpy(x)[None], torch.from_numpy(mask)[None])
                    probs = F.softmax(logits, dim=1)[0].numpy()

                top_idx = int(probs.argmax())
                top_conf = float(probs[top_idx])
                top_word = live_names[top_idx]

                if top_conf >= threshold:
                    prediction = top_word
                    confidence = top_conf

                    # Debounce
                    if top_word == self.streak_word:
                        self.streak_count += 1
                    else:
                        self.streak_word = top_word
                        self.streak_count = 1

                    if self.streak_count >= 3 and top_word != self.last_added_word:
                        new_recorded_word = top_word
                        self.last_added_word = top_word
                else:
                    self.streak_count = max(0, self.streak_count - 1)

        return prediction, confidence, new_recorded_word

BUFFER = LiveSequenceBuffer()

# ----------------------------- WIDESCREEN LANDSCAPE FRONTEND -----------------------------
INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>SignBridge – Indian Sign Language (ISL) Live Translator</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #07090e;
      --card-bg: rgba(18, 24, 38, 0.88);
      --card-border: rgba(255, 255, 255, 0.09);
      --accent: #06b6d4;
      --accent-green: #22c55e;
      --text: #f8fafc;
      --text-muted: #94a3b8;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: var(--bg);
      background-image: 
        radial-gradient(at 0% 0%, rgba(99, 102, 241, 0.15) 0px, transparent 50%),
        radial-gradient(at 100% 100%, rgba(6, 182, 212, 0.14) 0px, transparent 50%);
      color: var(--text);
      font-family: 'Plus Jakarta Sans', sans-serif;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      padding: 16px;
    }
    .main-wrapper {
      width: 100%;
      max-width: 980px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }

    /* Header */
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 12px 20px;
      background: var(--card-bg);
      backdrop-filter: blur(12px);
      border: 1px solid var(--card-border);
      border-radius: 14px;
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .brand-icon {
      width: 38px; height: 38px;
      background: linear-gradient(135deg, #6366f1, #06b6d4);
      border-radius: 10px;
      display: flex; align-items: center; justify-content: center;
      font-weight: 800; font-size: 16px; color: white;
    }
    .brand-title h1 { font-size: 17px; font-weight: 700; letter-spacing: -0.3px; }
    .brand-title p { font-size: 12px; color: var(--text-muted); }
    .status-badge {
      display: flex; align-items: center; gap: 8px;
      padding: 6px 14px;
      border-radius: 20px;
      background: rgba(34, 197, 94, 0.1);
      border: 1px solid rgba(34, 197, 94, 0.3);
      color: #22c55e;
      font-size: 12px; font-weight: 600;
    }
    .dot { width: 8px; height: 8px; background: #22c55e; border-radius: 50%; box-shadow: 0 0 10px #22c55e; }

    /* Mode Selector (Live Webcam vs Upload Video) */
    .mode-bar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      background: rgba(18, 24, 38, 0.6);
      padding: 6px;
      border-radius: 12px;
      border: 1px solid var(--card-border);
    }
    .mode-tabs { display: flex; gap: 8px; }
    .mode-btn {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 8px 16px;
      border-radius: 9px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      border: 1px solid transparent;
      background: transparent;
      color: var(--text-muted);
      transition: all 0.2s ease;
    }
    .mode-btn.active {
      background: rgba(6, 182, 212, 0.15);
      border-color: rgba(6, 182, 212, 0.4);
      color: #38bdf8;
    }
    .upload-tools {
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .file-name-label {
      font-size: 12px;
      color: var(--accent);
      max-width: 200px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-weight: 500;
    }

    /* Widescreen 16:9 Landscape Viewport */
    .viewport-container {
      position: relative;
      width: 100%;
      max-width: 980px;
      aspect-ratio: 16 / 9;
      min-height: 480px;
      background: #000;
      border: 2px solid rgba(255, 255, 255, 0.12);
      border-radius: 18px;
      overflow: hidden;
      box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.7);
      margin: 0 auto;
    }
    #webcam-video {
      position: absolute;
      top: 0; left: 0;
      width: 100%; height: 100%;
      object-fit: cover;
      transform: scaleX(-1); /* Mirrored for webcam */
      background: #000;
      z-index: 1;
    }
    #overlay-canvas {
      position: absolute;
      top: 0; left: 0;
      width: 100%; height: 100%;
      object-fit: cover;
      pointer-events: none;
      z-index: 2;
    }
    .camera-loader {
      position: absolute;
      top: 50%; left: 50%;
      transform: translate(-50%, -50%);
      color: var(--text-muted);
      font-size: 14px;
      display: flex; flex-direction: column; align-items: center; gap: 12px;
      z-index: 10;
      text-align: center;
      background: rgba(10, 15, 28, 0.88);
      padding: 24px 32px;
      border-radius: 16px;
      border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .camera-btn {
      background: #06b6d4;
      color: #000;
      font-weight: 700;
      padding: 8px 16px;
      border-radius: 8px;
      border: none;
      cursor: pointer;
    }

    /* Upload Drop Overlay */
    .upload-overlay {
      position: absolute;
      top: 0; left: 0;
      width: 100%; height: 100%;
      background: rgba(7, 9, 14, 0.92);
      z-index: 5;
      display: none;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 16px;
      cursor: pointer;
      border: 2px dashed rgba(6, 182, 212, 0.4);
      border-radius: 16px;
    }
    .upload-overlay.active { display: flex; }
    .upload-overlay:hover { border-color: var(--accent); background: rgba(7, 9, 14, 0.85); }

    /* Recorded Signs Sentence Section */
    .recorded-card {
      background: var(--card-bg);
      backdrop-filter: blur(12px);
      border: 1px solid var(--card-border);
      border-radius: 16px;
      padding: 16px 20px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .card-top {
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .card-title {
      font-size: 13px;
      font-weight: 700;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.6px;
    }
    .word-badge {
      font-size: 12px;
      background: rgba(255, 255, 255, 0.08);
      padding: 3px 12px;
      border-radius: 12px;
      color: var(--accent);
      font-weight: 600;
    }
    #sentence-box {
      width: 100%;
      min-height: 85px;
      background: rgba(11, 15, 25, 0.85);
      border: 1px solid rgba(255, 255, 255, 0.12);
      border-radius: 12px;
      color: #fff;
      font-size: 20px;
      font-weight: 500;
      line-height: 1.5;
      padding: 14px;
      outline: none;
      font-family: inherit;
      resize: vertical;
      transition: border-color 0.2s;
    }
    #sentence-box:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 2px rgba(6, 182, 212, 0.2);
    }

    /* Controls Bar */
    .actions-bar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
    }
    .btn-row { display: flex; gap: 8px; flex-wrap: wrap; }
    button {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 9px 15px;
      border-radius: 9px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      border: none;
      transition: all 0.15s ease;
      font-family: inherit;
    }
    button:active { transform: scale(0.97); }
    .btn-read {
      background: linear-gradient(135deg, #4f46e5, #06b6d4);
      color: white;
      box-shadow: 0 4px 14px -3px rgba(79, 70, 229, 0.4);
    }
    .btn-read:hover { opacity: 0.95; }
    .btn-sec {
      background: rgba(255, 255, 255, 0.08);
      color: var(--text);
      border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .btn-sec:hover { background: rgba(255, 255, 255, 0.14); }
    .btn-clear {
      background: rgba(244, 63, 94, 0.12);
      color: #f43f5e;
      border: 1px solid rgba(244, 63, 94, 0.25);
    }
    .btn-clear:hover { background: rgba(244, 63, 94, 0.2); }
    .btn-analyze {
      background: linear-gradient(135deg, #059669, #10b981);
      color: white;
      box-shadow: 0 4px 14px -3px rgba(16, 185, 129, 0.4);
    }

    .threshold-setting {
      display: flex;
      align-items: center;
      gap: 10px;
      font-size: 13px;
      color: var(--text-muted);
    }
    .threshold-setting input { accent-color: var(--accent); cursor: pointer; }

    #toast {
      position: fixed;
      bottom: 24px;
      background: #1e293b;
      color: #38bdf8;
      border: 1px solid rgba(56, 189, 248, 0.3);
      padding: 8px 18px;
      border-radius: 20px;
      font-size: 13px;
      font-weight: 600;
      opacity: 0;
      transform: translateY(15px);
      transition: all 0.25s ease;
      pointer-events: none;
      z-index: 100;
    }
    #toast.show { opacity: 1; transform: translateY(0); }
  </style>
</head>
<body>
  <div class="main-wrapper">
    <header>
      <div class="brand">
        <div class="brand-icon">SB</div>
        <div class="brand-title">
          <h1>SignBridge – ISL Live Translator</h1>
          <p>Widescreen 16:9 Landscape • 25 ISL Gestures</p>
        </div>
      </div>
      <div class="status-badge" id="status-badge">
        <div class="dot"></div>
        <span id="status-label">Starting Camera...</span>
      </div>
    </header>

    <!-- Mode Selector: Live Camera vs Video File Upload -->
    <div class="mode-bar">
      <div class="mode-tabs">
        <button class="mode-btn active" id="tab-webcam" onclick="switchMode('webcam')">
          <svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M4 6h8a2 2 0 012 2v8a2 2 0 01-2 2H4a2 2 0 01-2-2V8a2 2 0 012-2z"/></svg>
          Live Camera
        </button>
        <button class="mode-btn" id="tab-upload" onclick="switchMode('upload')">
          <svg width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12"/></svg>
          Upload Video File
        </button>
      </div>

      <!-- Upload Controls (Visible only in upload mode) -->
      <div class="upload-tools" id="upload-tools" style="display: none;">
        <input type="file" id="video-file-input" accept="video/mp4,video/quicktime,video/webm,video/avi" style="display: none;" onchange="handleFileSelected(event)">
        <button class="btn-sec" onclick="document.getElementById('video-file-input').click()">
          <svg width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M12 4v16m8-8H4"/></svg>
          Select Video
        </button>
        <button class="btn-sec" id="play-pause-btn" onclick="togglePlayPause()">
          ⏸ Pause
        </button>
        <button class="btn-analyze" id="analyze-btn" onclick="analyzeFullUploadedVideo()">
          ⚡ Analyze Whole Video
        </button>
        <span class="file-name-label" id="file-name-label"></span>
      </div>
    </div>

    <!-- Widescreen 16:9 Landscape Viewport -->
    <div class="viewport-container" id="viewport-box">
      <!-- 1. Video Element (Plays either live webcam stream or uploaded video file) -->
      <video id="webcam-video" autoplay playsinline muted loop></video>
      <!-- 2. Transparent Canvas for MediaPipe Skeleton + Green Bounding Box + Notebook Overlay -->
      <canvas id="overlay-canvas"></canvas>

      <!-- Camera Loader / Permission Prompt -->
      <div class="camera-loader" id="loader-msg">
        <svg width="40" height="40" fill="none" stroke="currentColor" stroke-width="1.5" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M15.75 10.5l4.72-4.72a.75.75 0 011.28.53v11.38a.75.75 0 01-1.28.53l-4.72-4.72M4.5 18.75h9a2.25 2.25 0 002.25-2.25v-9a2.25 2.25 0 00-2.25-2.25h-9A2.25 2.25 0 002.25 7.5v9a2.25 2.25 0 002.25 2.25z"/></svg>
        <span id="loader-text">Connecting webcam... Please allow camera access</span>
        <button class="camera-btn" id="start-cam-btn" onclick="initWebcam()">Start Camera</button>
      </div>

      <!-- Drag & Drop Upload Zone Overlay -->
      <div class="upload-overlay" id="upload-overlay" onclick="document.getElementById('video-file-input').click()">
        <svg width="48" height="48" fill="none" stroke="#06b6d4" stroke-width="1.5" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M12 16.5V9.75m0 0l3 3m-3-3l-3 3M6.75 19.5a4.5 4.5 0 01-1.41-8.775 5.25 5.25 0 0110.233-2.33 3 3 0 013.758 3.848A3.752 3.752 0 0118 19.5H6.75z"/></svg>
        <div style="font-size: 16px; font-weight: 700; color: #fff;">Drop an ISL Video File Here</div>
        <div style="font-size: 13px; color: var(--text-muted);">Supports MP4, MOV, AVI, WEBM • Click to Browse</div>
      </div>
    </div>

    <!-- Recorded Signs Section -->
    <div class="recorded-card">
      <div class="card-top">
        <div class="card-title">📝 Recorded Signs (Sentence Translation)</div>
        <div class="word-badge" id="word-count-badge">0 words</div>
      </div>

      <textarea id="sentence-box" placeholder="Recognized words will automatically be recorded here..." rows="3"></textarea>

      <div class="actions-bar">
        <div class="btn-row">
          <!-- Text to Speech -->
          <button class="btn-read" onclick="speakText()">
            <svg width="17" height="17" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M15.536 8.464a5 5 0 010 7.072m2.828-9.9a9 9 0 010 12.728M5.586 15H4a1 1 0 01-1-1v-4a1 1 0 011-1h1.586l4.707-4.707C10.923 3.663 12 4.109 12 5v14c0 .891-1.077 1.337-1.707.707L5.586 15z"/></svg>
            Read Text (Speak)
          </button>

          <!-- Backspace / Delete last word -->
          <button class="btn-sec" onclick="backspaceWord()">
            <svg width="17" height="17" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M12 14l2-2m0 0l2-2m-2 2l-2-2m2 2l2 2M3 12l7-7 12 0 0 14 -12 0 -7-7z"/></svg>
            Backspace
          </button>

          <!-- Clear -->
          <button class="btn-clear" onclick="clearText()">
            <svg width="17" height="17" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16"/></svg>
            Clear
          </button>

          <!-- Copy -->
          <button class="btn-sec" onclick="copyText()">
            <svg width="17" height="17" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M8 5H6a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2v-1M8 5a2 2 0 002 2h2a2 2 0 002-2M8 5a2 2 0 012-2h2a2 2 0 012 2m0 0h2a2 2 0 012 2v3m2 4H10m0 0l3-3m-3 3l3 3"/></svg>
            Copy
          </button>
        </div>

        <div class="threshold-setting">
          <label for="threshold-range">Sensitivity (Threshold):</label>
          <input type="range" id="threshold-range" min="30" max="85" value="45" oninput="document.getElementById('thresh-val').innerText = this.value + '%'">
          <span id="thresh-val" style="font-family: 'JetBrains Mono', monospace; font-weight: 700; color: #fff;">45%</span>
        </div>
      </div>
    </div>
  </div>

  <div id="toast">Copied to clipboard!</div>

  <script>
    const video = document.getElementById('webcam-video');
    const canvas = document.getElementById('overlay-canvas');
    const ctx = canvas.getContext('2d');
    const loaderMsg = document.getElementById('loader-msg');
    const loaderText = document.getElementById('loader-text');
    const startCamBtn = document.getElementById('start-cam-btn');
    const statusLabel = document.getElementById('status-label');
    const statusBadge = document.getElementById('status-badge');
    const sentenceBox = document.getElementById('sentence-box');
    const wordCountBadge = document.getElementById('word-count-badge');
    const thresholdRange = document.getElementById('threshold-range');
    const toast = document.getElementById('toast');
    const uploadOverlay = document.getElementById('upload-overlay');
    const uploadTools = document.getElementById('upload-tools');
    const fileNameLabel = document.getElementById('file-name-label');
    const playPauseBtn = document.getElementById('play-pause-btn');

    let currentMode = 'webcam'; // 'webcam' or 'upload'
    let isMirrored = true; // Webcam is mirrored; uploaded video is unmirrored
    let cameraStream = null;
    let selectedVideoFile = null;

    // 21 MediaPipe Hand Topological Connections
    const HAND_CONNECTIONS = [
      [0, 1], [1, 2], [2, 3], [3, 4],       // Thumb
      [0, 5], [5, 6], [6, 7], [7, 8],       // Index
      [9, 10], [10, 11], [11, 12],          // Middle
      [13, 14], [14, 15], [15, 16],         // Ring
      [0, 17], [17, 18], [18, 19], [19, 20],// Pinky
      [5, 9], [9, 13], [13, 17]             // Palm base
    ];

    let offscreenCanvas = document.createElement('canvas');
    let offscreenCtx = offscreenCanvas.getContext('2d');
    let isRequestBusy = false;
    let latestDetection = null;
    let streamActive = false;

    // Switch between Webcam and Video Upload Mode
    function switchMode(mode) {
      currentMode = mode;
      document.getElementById('tab-webcam').classList.toggle('active', mode === 'webcam');
      document.getElementById('tab-upload').classList.toggle('active', mode === 'upload');

      if (mode === 'webcam') {
        uploadOverlay.classList.remove('active');
        uploadTools.style.display = 'none';
        isMirrored = true;
        video.style.transform = 'scaleX(-1)';
        video.loop = false;
        if (cameraStream) {
          video.src = "";
          video.srcObject = cameraStream;
          video.play();
          loaderMsg.style.display = 'none';
          statusLabel.innerText = "Camera Active & Tracking";
        } else {
          initWebcam();
        }
      } else {
        // Upload Mode
        if (cameraStream) {
          cameraStream.getTracks().forEach(t => t.stop());
          cameraStream = null;
        }
        video.srcObject = null;
        isMirrored = false;
        video.style.transform = 'scaleX(1)';
        video.loop = true;
        uploadTools.style.display = 'flex';
        loaderMsg.style.display = 'none';

        if (!selectedVideoFile) {
          uploadOverlay.classList.add('active');
          statusLabel.innerText = "Select or Drop Video File";
          statusBadge.style.color = "#06b6d4";
          statusBadge.style.borderColor = "rgba(6, 182, 212, 0.4)";
        } else {
          statusLabel.innerText = "Video Playing & Tracking";
        }
      }
    }

    // Start Webcam
    async function initWebcam() {
      loaderText.innerText = "Requesting camera permission...";
      startCamBtn.style.display = 'none';
      loaderMsg.style.display = 'flex';

      try {
        const constraints = {
          video: { width: { ideal: 1280, min: 640 }, height: { ideal: 720, min: 360 }, facingMode: "user" },
          audio: false
        };

        try {
          cameraStream = await navigator.mediaDevices.getUserMedia(constraints);
        } catch (e1) {
          cameraStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        }

        video.src = "";
        video.srcObject = cameraStream;

        const onReady = () => {
          if (streamActive && currentMode === 'webcam') return;
          streamActive = true;
          canvas.width = video.videoWidth || 640;
          canvas.height = video.videoHeight || 360;
          offscreenCanvas.width = 640;
          offscreenCanvas.height = 360;
          loaderMsg.style.display = 'none';
          statusLabel.innerText = "Camera Active & Tracking";
          statusBadge.style.borderColor = "rgba(34, 197, 94, 0.4)";
          statusBadge.style.color = "#22c55e";

          if (!window._loopsStarted) {
            window._loopsStarted = true;
            requestAnimationFrame(renderOverlayLoop);
            setInterval(sendFrameForPrediction, 90);
          }
        };

        video.onloadedmetadata = onReady;
        video.oncanplay = onReady;
        await video.play().catch(e => console.warn("Video play error:", e));

        setTimeout(onReady, 250);
        setTimeout(onReady, 700);

      } catch (err) {
        console.error("Camera access error:", err);
        loaderText.innerHTML = '<span style="color:#f43f5e">Camera access denied. Please click the camera icon in browser bar, or switch to "Upload Video File" mode above!</span>';
        startCamBtn.style.display = 'inline-block';
        startCamBtn.innerText = 'Retry Camera';
        statusLabel.innerText = "Camera Blocked";
        statusLabel.style.color = "#f43f5e";
      }
    }

    // Handle Uploaded File Selection
    function handleFileSelected(event) {
      const file = event.target.files[0];
      if (!file) return;
      loadVideoFile(file);
    }

    function loadVideoFile(file) {
      selectedVideoFile = file;
      fileNameLabel.innerText = file.name;
      uploadOverlay.classList.remove('active');
      loaderMsg.style.display = 'none';

      const fileUrl = URL.createObjectURL(file);
      video.srcObject = null;
      video.src = fileUrl;
      video.loop = true;
      video.muted = true;
      video.play();
      playPauseBtn.innerText = "⏸ Pause";

      video.onloadedmetadata = () => {
        canvas.width = video.videoWidth || 640;
        canvas.height = video.videoHeight || 360;
        offscreenCanvas.width = 640;
        offscreenCanvas.height = 360;
        statusLabel.innerText = `Tracking: ${file.name}`;
        statusBadge.style.color = "#22c55e";
        statusBadge.style.borderColor = "rgba(34, 197, 94, 0.4)";

        if (!window._loopsStarted) {
          window._loopsStarted = true;
          requestAnimationFrame(renderOverlayLoop);
          setInterval(sendFrameForPrediction, 90);
        }
      };

      showToast(`Loaded: ${file.name}`);
    }

    // Play / Pause Toggle for Video
    function togglePlayPause() {
      if (video.paused) {
        video.play();
        playPauseBtn.innerText = "⏸ Pause";
      } else {
        video.pause();
        playPauseBtn.innerText = "▶ Play";
      }
    }

    // Deep Sequence Analysis on Full Video File
    async function analyzeFullUploadedVideo() {
      if (!selectedVideoFile) {
        showToast("Please select a video file first!");
        return;
      }
      showToast("Analyzing full video sequence...");
      statusLabel.innerText = "Analyzing full sequence...";

      try {
        const formData = new FormData();
        formData.append("video", selectedVideoFile);

        const res = await fetch('/predict_video', {
          method: 'POST',
          body: selectedVideoFile
        });

        if (res.ok) {
          const data = await res.json();
          if (data.status === "ok") {
            const word = data.prediction;
            const confPct = (data.confidence * 100).toFixed(1);
            appendWord(word);
            showToast(`Recognized: "${word}" (${confPct}%)`);
            statusLabel.innerText = `Detected: ${word} (${confPct}%)`;

            // Speak out
            speakText();
          } else {
            showToast("Analysis error: " + (data.message || "Unknown"));
          }
        }
      } catch (e) {
        console.error("Full video analysis failed:", e);
        showToast("Error during video analysis");
      }
    }

    // Drag and Drop Listeners
    const vpBox = document.getElementById('viewport-box');
    vpBox.addEventListener('dragover', (e) => {
      e.preventDefault();
      if (currentMode === 'upload') uploadOverlay.style.background = 'rgba(6, 182, 212, 0.2)';
    });
    vpBox.addEventListener('dragleave', (e) => {
      e.preventDefault();
      if (currentMode === 'upload') uploadOverlay.style.background = '';
    });
    vpBox.addEventListener('drop', (e) => {
      e.preventDefault();
      if (currentMode === 'upload' && e.dataTransfer.files.length > 0) {
        loadVideoFile(e.dataTransfer.files[0]);
      }
    });

    // Capture Frame & Send to Python Server
    async function sendFrameForPrediction() {
      if (isRequestBusy || video.paused || video.ended) return;
      isRequestBusy = true;

      try {
        offscreenCtx.drawImage(video, 0, 0, offscreenCanvas.width, offscreenCanvas.height);
        const dataUrl = offscreenCanvas.toDataURL('image/jpeg', 0.70);
        const b64 = dataUrl.split(',')[1];
        const thresh = parseFloat(thresholdRange.value) / 100.0;

        const res = await fetch('/predict_frame', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ image: b64, threshold: thresh, time: Date.now() / 1000.0 })
        });

        if (res.ok) {
          const data = await res.json();
          latestDetection = data;

          if (data.new_word) {
            appendWord(data.new_word);
          }
        }
      } catch (e) {
        // Silent catch for smooth frame stream
      } finally {
        isRequestBusy = false;
      }
    }

    // Render Overlay Loop
    function renderOverlayLoop() {
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const hasHands = latestDetection && latestDetection.hands && latestDetection.hands.length > 0;

      if (hasHands) {
        for (const hand of latestDetection.hands) {
          // In webcam mode, video is mirrored with scaleX(-1) -> mirror x
          // In upload video mode, video is normal -> do not mirror x
          const pts = hand.points.map(p => ({
            x: isMirrored ? (1.0 - p[0]) * canvas.width : p[0] * canvas.width,
            y: p[1] * canvas.height
          }));

          // 1. Draw Skeleton Lines
          ctx.lineWidth = 3.5;
          ctx.lineCap = 'round';
          ctx.strokeStyle = hand.slot === 0 ? '#f59e0b' : '#06b6d4';

          for (const [a, b] of HAND_CONNECTIONS) {
            if (pts[a] && pts[b]) {
              ctx.beginPath();
              ctx.moveTo(pts[a].x, pts[a].y);
              ctx.lineTo(pts[b].x, pts[b].y);
              ctx.stroke();
            }
          }

          // 2. Draw Landmark Joint Dots
          for (let i = 0; i < pts.length; i++) {
            ctx.beginPath();
            ctx.arc(pts[i].x, pts[i].y, i === 0 ? 5 : 3.5, 0, 2 * Math.PI);
            ctx.fillStyle = i === 0 ? '#a855f7' : (i % 4 === 0 ? '#ffffff' : '#ef4444');
            ctx.fill();
            ctx.strokeStyle = '#000000';
            ctx.lineWidth = 1;
            ctx.stroke();
          }

          // 3. Compute Hand Bounding Box (Exact MediaPipe Style)
          const xs = pts.map(p => p.x);
          const ys = pts.map(p => p.y);
          const minX = Math.max(8, Math.min(...xs) - 18);
          const maxX = Math.min(canvas.width - 8, Math.max(...xs) + 18);
          const minY = Math.max(8, Math.min(...ys) - 18);
          const maxY = Math.min(canvas.height - 8, Math.max(...ys) + 18);
          const boxW = maxX - minX;
          const boxH = maxY - minY;

          // Bright Green Bounding Box
          ctx.strokeStyle = '#22c55e';
          ctx.lineWidth = 2.5;
          ctx.strokeRect(minX, minY, boxW, boxH);

          // Hand Slot Tag
          const tag = hand.slot === 0 ? "Left Hand" : "Right Hand";
          ctx.font = 'bold 12px "Plus Jakarta Sans", sans-serif';
          const tagMetrics = ctx.measureText(tag);
          ctx.fillStyle = '#22c55e';
          ctx.fillRect(minX, Math.max(0, minY - 20), tagMetrics.width + 12, 20);
          ctx.fillStyle = '#000';
          ctx.fillText(tag, minX + 6, Math.max(14, minY - 5));
        }
      }

      // 4. Notebook-Style High-Contrast Status Banner (Top-Left Corner)
      const bannerX = 14;
      const bannerY = 14;
      const bannerW = 340;
      const bannerH = 58;

      ctx.fillStyle = 'rgba(10, 15, 28, 0.82)';
      ctx.beginPath();
      ctx.roundRect(bannerX, bannerY, bannerW, bannerH, 10);
      ctx.fill();
      ctx.strokeStyle = (latestDetection && latestDetection.prediction) ? '#22c55e' : 'rgba(255, 255, 255, 0.15)';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      if (latestDetection && latestDetection.prediction) {
        const confPct = (latestDetection.confidence * 100).toFixed(1);
        ctx.fillStyle = '#22c55e';
        ctx.font = 'bold 20px "Plus Jakarta Sans", sans-serif';
        ctx.fillText(`● ${latestDetection.prediction} (${confPct}%)`, bannerX + 14, bannerY + 34);

        ctx.fillStyle = 'rgba(255, 255, 255, 0.12)';
        ctx.fillRect(bannerX + 14, bannerY + 44, bannerW - 28, 4);
        ctx.fillStyle = '#22c55e';
        ctx.fillRect(bannerX + 14, bannerY + 44, (bannerW - 28) * Math.min(1.0, latestDetection.confidence), 4);
      } else {
        ctx.fillStyle = hasHands ? '#f8fafc' : '#94a3b8';
        ctx.font = '500 17px "Plus Jakarta Sans", sans-serif';
        ctx.fillText(hasHands ? "Recognizing sign..." : "Waiting for sign...", bannerX + 14, bannerY + 35);
      }

      requestAnimationFrame(renderOverlayLoop);
    }

    // Append word to sentence box
    function appendWord(word) {
      let current = sentenceBox.value.trim();
      sentenceBox.value = current ? current + " " + word : word;
      sentenceBox.scrollTop = sentenceBox.scrollHeight;
      updateWordCount();
      showToast(`Added sign: "${word}"`);
    }

    // Backspace
    function backspaceWord() {
      let words = sentenceBox.value.trim().split(/\\s+/);
      if (words.length > 0 && words[0] !== "") {
        words.pop();
        sentenceBox.value = words.join(" ");
        updateWordCount();
      }
    }

    // Clear All
    async function clearText() {
      sentenceBox.value = "";
      updateWordCount();
      try {
        await fetch('/reset_buffer', { method: 'POST' });
      } catch (e) {}
      showToast("Cleared recorded signs");
    }

    function updateWordCount() {
      let text = sentenceBox.value.trim();
      let count = text ? text.split(/\\s+/).length : 0;
      wordCountBadge.innerText = `${count} word${count === 1 ? '' : 's'}`;
    }

    // Text-to-Speech (TTS)
    function speakText() {
      const text = sentenceBox.value.trim();
      if (!text) {
        showToast("Nothing to read! Perform or analyze a sign first.");
        return;
      }
      if ('speechSynthesis' in window) {
        window.speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance(text);
        utterance.rate = 0.95;
        utterance.lang = 'en-US';
        window.speechSynthesis.speak(utterance);
        showToast("Reading aloud 🔊");
      }
    }

    // Copy to clipboard
    function copyText() {
      const text = sentenceBox.value.trim();
      if (!text) {
        showToast("Nothing to copy!");
        return;
      }
      navigator.clipboard.writeText(text).then(() => showToast("Copied to clipboard!"));
    }

    function showToast(msg) {
      toast.innerText = msg;
      toast.classList.add('show');
      setTimeout(() => toast.classList.remove('show'), 2200);
    }

    window.addEventListener('DOMContentLoaded', () => {
      initWebcam();
    });
  </script>
</body>
</html>
"""

# ----------------------------- HTTP HANDLER -----------------------------
class WebHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/index"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(INDEX_HTML.encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/predict_frame":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            try:
                data = json.loads(body.decode("utf-8"))
                b64 = data.get("image", "")
                thresh = float(data.get("threshold", 0.45))

                img_bytes = base64.b64decode(b64)
                np_arr = np.frombuffer(img_bytes, np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

                if frame is None:
                    res = {"status": "error", "error": "Invalid frame"}
                else:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    lm, valid = detect_hands(rgb)
                    h, w = frame.shape[:2]

                    # Predict
                    pred, conf, new_word = BUFFER.update(lm, valid, w / h, threshold=thresh)

                    # Export normalized hand landmarks for frontend skeleton & green box rendering
                    hands_data = []
                    for s in range(2):
                        if valid[s]:
                            hands_data.append({
                                "slot": s,
                                "points": lm[s, :, :2].tolist()
                            })

                    res = {
                        "status": "ok",
                        "hand_detected": bool(valid.any()),
                        "hands": hands_data,
                        "prediction": pred,
                        "confidence": float(conf),
                        "new_word": new_word
                    }

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(res).encode("utf-8"))

            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"status": "error", "message": str(e)}).encode("utf-8"))

        elif self.path == "/predict_video":
            # Deep offline sequence evaluation on entire uploaded video file
            length = int(self.headers.get("Content-Length", 0))
            video_bytes = self.rfile.read(length)

            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
                tmp.write(video_bytes)
                tmp_path = tmp.name

            try:
                cap = cv2.VideoCapture(tmp_path)
                lms, vals = [], []
                aspect = 16.0 / 9.0
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                step = max(1, frame_count // 45) if frame_count > 60 else 1
                idx = 0

                while True:
                    ok, frame = cap.read()
                    if not ok: break
                    if idx % step == 0:
                        h, w = frame.shape[:2]
                        aspect = w / h
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        lm, valid = detect_hands(rgb)
                        lms.append(lm)
                        vals.append(valid)
                    idx += 1
                cap.release()

                if len(lms) >= 4:
                    lms_arr = np.stack(lms)
                    vals_arr = np.stack(vals)
                    lms_arr, vals_arr = fill_gaps(lms_arr, vals_arr, 5)
                    x, mask = prepare_sequence_eval(lms_arr, vals_arr, aspect, seq_len=32, norm=live_norm)

                    with torch.no_grad():
                        logits = live_model(torch.from_numpy(x)[None], torch.from_numpy(mask)[None])
                        probs = F.softmax(logits, dim=1)[0].numpy()

                    top_idx = int(probs.argmax())
                    pred_word = live_names[top_idx]
                    conf = float(probs[top_idx])

                    res = {
                        "status": "ok",
                        "prediction": pred_word,
                        "confidence": conf,
                        "frames_processed": len(lms)
                    }
                else:
                    res = {"status": "error", "message": "No hands detected in the uploaded video."}

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(res).encode("utf-8"))

            except Exception as e:
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"status": "error", "message": str(e)}).encode("utf-8"))
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        elif self.path == "/reset_buffer":
            BUFFER.reset()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
        else:
            self.send_response(404)
            self.end_headers()

def run_server():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), WebHandler)
    print("=" * 70)
    print(f"🚀 SignBridge Dual-Mode Web App is READY!")
    print(f"👉 Open in your browser: http://localhost:{PORT}")
    print(f"Features: 📷 Live Camera + 📁 Video File Upload & Sequence Analysis")
    print(f"Press Ctrl+C in terminal to stop.")
    print("=" * 70)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Server stopped.")
        server.server_close()

if __name__ == "__main__":
    run_server()
