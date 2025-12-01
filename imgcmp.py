#!/usr/bin/env python3
import os
import sys
import argparse
import cv2
import numpy as np
import torch
import lpips
from skimage.metrics import structural_similarity as ssim

# ===== Helper to find bundled data when PyInstaller is used =====
def resource_path(relative_path):
    """Get absolute path to resource, works for PyInstaller --onefile"""
    try:
        # PyInstaller stores temp folder in _MEIPASS
        base_path = sys._MEIPASS
    except AttributeError:
        base_path = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_path, relative_path)

# ===== LPIPS weights monkey patch =====
weights_file = resource_path("weights/squeeze.pth")

orig_torch_load = torch.load

def torch_load_override(f, *args, **kwargs):
    if f.endswith("squeeze.pth"):
        f = weights_file
    return orig_torch_load(f, *args, **kwargs)

torch.load = torch_load_override

# ===== Device Detection =====
def get_device():
    """Get the best available device for computation"""
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using MPS (Metal Performance Shaders) for GPU acceleration", file=sys.stderr)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA for GPU acceleration", file=sys.stderr)
    else:
        device = torch.device("cpu")
        print("Using CPU (no GPU acceleration available)", file=sys.stderr)
    return device

# ===== Lazy LPIPS initialization =====
_loss_fn = None
_device = None

def get_lpips_model():
    """Lazy initialization of LPIPS model"""
    global _loss_fn, _device
    if _loss_fn is None:
        _device = get_device()
        print("Initializing LPIPS model...", file=sys.stderr)
        _loss_fn = lpips.LPIPS(net='squeeze').to(_device)
        print("LPIPS model initialized.", file=sys.stderr)
    return _loss_fn, _device

# ===== Image loading and processing =====
def load_and_resize(path, size=(512,512)):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return img

def to_lpips_tensor(img, device):
    t = torch.from_numpy(img).permute(2,0,1).unsqueeze(0).float() / 255.0
    t = (t - 0.5) * 2.0
    return t.to(device)

def compute_lpips(imgA, imgB):
    loss_fn, device = get_lpips_model()
    a = to_lpips_tensor(imgA, device)
    b = to_lpips_tensor(imgB, device)
    with torch.no_grad():
        d = loss_fn(a, b)
    return float(d.item())

def compute_ssim(imgA, imgB):
    gA = cv2.cvtColor(imgA, cv2.COLOR_RGB2GRAY)
    gB = cv2.cvtColor(imgB, cv2.COLOR_RGB2GRAY)
    return float(ssim(gA, gB, data_range=255))

def color_hist_dist(imgA, imgB, bins=32):
    hA = cv2.cvtColor(imgA, cv2.COLOR_RGB2HSV)
    hB = cv2.cvtColor(imgB, cv2.COLOR_RGB2HSV)
    histA = cv2.calcHist([hA],[0,1,2],None,[bins,bins,bins],[0,180,0,256,0,256]).flatten()
    histB = cv2.calcHist([hB],[0,1,2],None,[bins,bins,bins],[0,180,0,256,0,256]).flatten()
    histA /= (np.sum(histA)+1e-9)
    histB /= (np.sum(histB)+1e-9)
    return float(np.linalg.norm(histA - histB))

def combined_score(lpips_v, ssim_v, hist_v):
    return 0.6*(1-ssim_v) + 0.35*lpips_v + 0.05*(hist_v/2.0)

# ===== Main CLI =====
def main():
    parser = argparse.ArgumentParser(description="Compare two images using LPIPS + SSIM + color histogram.")
    parser.add_argument("answer", help="Path to reference image")
    parser.add_argument("candidate", help="Path to candidate image")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    imgA = load_and_resize(args.answer)
    imgB = load_and_resize(args.candidate)

    lp = compute_lpips(imgA, imgB)
    ss = compute_ssim(imgA, imgB)
    hd = color_hist_dist(imgA, imgB)
    score = combined_score(lp, ss, hd)

    result = "PASS" if score <= 0.04 else ("PARTIAL" if score <= 0.10 else "FAIL")

    if args.json:
        import json
        print(json.dumps({
            "lpips": lp,
            "ssim": ss,
            "hist_dist": hd,
            "final_score": score,
            "result": result
        }))
    else:
        print(f"LPIPS: {lp:.4f}")
        print(f"SSIM: {ss:.4f}")
        print(f"HistDist: {hd:.6f}")
        print(f"FinalScore: {score:.4f}")
        print(result)

if __name__ == "__main__":
    main()