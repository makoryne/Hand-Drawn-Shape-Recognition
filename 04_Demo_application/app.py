import base64
import io
import os
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
from ultralytics import YOLO

CLASSES = ["circle", "square", "triangle", "star"]
NUM_CLASSES = len(CLASSES)
IMG_SIZE = 32

BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "02_Model_training" / "weights"
BASELINE_CKPT = WEIGHTS_DIR / "baseline_cnn_real_only.pt"
AUG_CKPT = WEIGHTS_DIR / "aug_cnn_real_plus_cvae.pt"
YOLO_CKPT = WEIGHTS_DIR / "yolo_shapes_best.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ShapeCNN(nn.Module):
    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def load_cnn(path: Path) -> ShapeCNN:
    model = ShapeCNN(num_classes=NUM_CLASSES).to(device)
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


baseline_model = load_cnn(BASELINE_CKPT)
aug_model = load_cnn(AUG_CKPT)
yolo_model = YOLO(str(YOLO_CKPT))


def preprocess_bw_32(pil_img: Image.Image, size: int = 32) -> Image.Image:
    """Identical 32x32 preprocessing used during Baseline CNN, CVAE, and Augmented CNN training."""
    gray = np.asarray(ImageOps.grayscale(pil_img.convert("RGB")), dtype=np.float32)
    h, w = gray.shape

    blur_radius = max(12.0, min(h, w) * 0.16)
    bg = np.asarray(
        Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(radius=blur_radius)
        ),
        dtype=np.float32,
    )
    bg = np.maximum(bg, 1.0)
    norm = np.clip((gray / bg) * 255.0, 0.0, 255.0)

    ys, xs = np.where(norm < 228.0)
    if ys.size >= 8:
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        pad = int(max(x1 - x0 + 1, y1 - y0 + 1) * 0.12) + 2
        x0 = max(0, x0 - pad)
        y0 = max(0, y0 - pad)
        x1 = min(w - 1, x1 + pad)
        y1 = min(h - 1, y1 + pad)
        crop = norm[y0 : y1 + 1, x0 : x1 + 1]
    else:
        crop = norm

    p_low = np.percentile(crop, 2.0)
    p_high = np.percentile(crop, 92.0)
    if p_high - p_low > 5.0:
        stretched = np.clip((crop - p_low) / (p_high - p_low) * 255.0, 0.0, 255.0)
    else:
        stretched = crop

    stroke_pil = Image.fromarray(stretched.astype(np.uint8))
    cw, ch = stroke_pil.size
    side = max(cw, ch)
    sq_pil = Image.new("L", (side, side), 255)
    sq_pil.paste(stroke_pil, ((side - cw) // 2, (side - ch) // 2))

    resized = sq_pil.resize((size, size), Image.Resampling.BILINEAR)
    enhanced = ImageEnhance.Contrast(ImageOps.autocontrast(resized, cutoff=1)).enhance(1.6)
    return enhanced.convert("RGB")


def img_to_html(pil_img: Image.Image, caption: str = "", max_w: int = 440, pixelated: bool = False) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    px = "image-rendering:pixelated;" if pixelated else ""
    cap = f'<div style="font-size:12px;opacity:0.85;margin-top:4px;">{caption}</div>' if caption else ""
    return (
        f'<div style="text-align:center;">'
        f'<img src="data:image/png;base64,{b64}" style="max-width:{max_w}px;width:100%;border:1px solid #555;border-radius:6px;{px}" />'
        f'{cap}'
        f'</div>'
    )


def to_rgb(image_input) -> Image.Image:
    if image_input is None:
        raise gr.Error("Please upload an image or draw a shape first.")
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    if isinstance(image_input, np.ndarray) and image_input.size > 0:
        arr = image_input.astype(np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 4:
            rgba = Image.fromarray(arr, mode="RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return Image.alpha_composite(bg, rgba).convert("RGB")
        return Image.fromarray(arr).convert("RGB")
    if isinstance(image_input, dict):
        img = image_input.get("composite")
        if isinstance(img, Image.Image):
            if img.mode == "RGBA":
                bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
                return Image.alpha_composite(bg, img).convert("RGB")
            return img.convert("RGB")
        if isinstance(img, np.ndarray) and img.size > 0:
            arr = img.astype(np.uint8)
            if arr.ndim == 3 and arr.shape[2] == 4:
                rgba = Image.fromarray(arr, mode="RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                return Image.alpha_composite(bg, rgba).convert("RGB")
            return Image.fromarray(arr).convert("RGB")
    raise gr.Error("Unsupported image format.")


def compute_iou(b1, b2) -> float:
    ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    a1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / float(a1 + a2 - inter)


def filter_duplicate_boxes(dets, iou_thresh: float = 0.45):
    dets_sorted = sorted(dets, key=lambda d: d["conf"], reverse=True)
    kept = []
    for cand in dets_sorted:
        if all(compute_iou(cand["box"], prev["box"]) < iou_thresh for prev in kept):
            kept.append(cand)
    return kept


def predict_cnns(proc_32: Image.Image):
    arr = np.asarray(proc_32, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    tensor = ((tensor - 0.5) / 0.5).unsqueeze(0).to(device)

    with torch.no_grad():
        base_p = F.softmax(baseline_model(tensor), dim=1).squeeze(0).cpu().numpy()
        aug_p = F.softmax(aug_model(tensor), dim=1).squeeze(0).cpu().numpy()

    base_scores = {cls: float(base_p[i]) for i, cls in enumerate(CLASSES)}
    aug_scores = {cls: float(aug_p[i]) for i, cls in enumerate(CLASSES)}
    return base_p, aug_p, base_scores, aug_scores


def analyze_with_yolo(image_input, conf_val: float = 0.30, skip_yolo: bool = False):
    pil_img = to_rgb(image_input)
    w, h = pil_img.size

    if skip_yolo:
        dets = [{
            "idx": 1,
            "label": "full-image (YOLO skipped)",
            "conf": 1.0,
            "box": (0, 0, w, h),
            "is_fallback": True,
        }]
        yolo_html = img_to_html(pil_img, caption="YOLO Skipped — Direct Single-Shape Mode", max_w=460)
        state = {"img": pil_img, "dets": dets}
        choices = ["#1: Full Image (Direct CNN Mode)"]
        bw_html, info_md, b_scores, a_scores = show_selected(state, choices[0])
        header_md = "**Direct Single-Shape Mode** — bypassed YOLO and classified the full image directly."
        return (
            state,
            yolo_html,
            header_md,
            gr.update(choices=choices, value=choices[0], interactive=False),
            bw_html + f"<br>{info_md}",
            b_scores,
            a_scores,
        )

    res = yolo_model.predict(
        source=np.asarray(pil_img),
        conf=float(conf_val),
        iou=0.45,
        imgsz=416,
        verbose=False,
    )[0]

    raw_dets = []
    if res.boxes is not None and len(res.boxes) > 0:
        for i in range(len(res.boxes)):
            cls_id = int(res.boxes.cls[i].item())
            conf = float(res.boxes.conf[i].item())
            x1, y1, x2, y2 = [int(round(v)) for v in res.boxes.xyxy[i].cpu().numpy().tolist()]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, max(x1 + 1, x2)), min(h, max(y1 + 1, y2))
            raw_dets.append({
                "label": CLASSES[cls_id] if 0 <= cls_id < len(CLASSES) else str(cls_id),
                "conf": conf,
                "box": (x1, y1, x2, y2),
                "is_fallback": False,
            })

    dets = filter_duplicate_boxes(raw_dets, iou_thresh=0.45)
    dets.sort(key=lambda d: (d["box"][0], d["box"][1]))
    for idx, d in enumerate(dets, start=1):
        d["idx"] = idx

    if len(dets) == 0:
        dets = [{
            "idx": 1,
            "label": "full-image fallback",
            "conf": 1.0,
            "box": (0, 0, w, h),
            "is_fallback": True,
        }]
        yolo_html = img_to_html(pil_img, caption="YOLO found 0 boxes — Full-Image Fallback Active", max_w=460)
        state = {"img": pil_img, "dets": dets}
        choices = ["#1: Full Image (YOLO Fallback)"]
        bw_html, info_md, b_scores, a_scores = show_selected(state, choices[0])
        header_md = (
            "**YOLO detected 0 objects** — automatically fell back to classifying the full image "
            "with Baseline CNN vs. CVAE CNN."
        )
        return (
            state,
            yolo_html,
            header_md,
            gr.update(choices=choices, value=choices[0], interactive=False),
            bw_html + f"<br>{info_md}",
            b_scores,
            a_scores,
        )

    vis = pil_img.copy()
    draw = ImageDraw.Draw(vis)
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        draw.rectangle([x1, y1, x2, y2], outline=(0, 200, 110), width=3)
        draw.text((x1 + 4, max(2, y1 - 14)), f"#{d['idx']} {d['label']} ({d['conf']*100:.0f}%)", fill=(0, 160, 85))

    yolo_html = img_to_html(vis, caption=f"YOLO Detected: {len(dets)} object(s)", max_w=460)
    state = {"img": pil_img, "dets": dets}
    choices = [f"#{d['idx']}: {d['label']} ({d['conf']*100:.1f}%)" for d in dets]

    first = choices[0]
    bw_html, info_md, b_scores, a_scores = show_selected(state, first)
    if len(dets) == 1:
        header_md = f"**1 object detected (`{dets[0]['label']}`)** — showing Baseline CNN vs. CVAE CNN."
    else:
        header_md = (
            f"**Warning: {len(dets)} objects detected.** Single-shape CNNs evaluate **1 shape** at a time; "
            f"select an object below to inspect its 32x32 input and CNN predictions."
        )

    return (
        state,
        yolo_html,
        header_md,
        gr.update(choices=choices, value=first, interactive=True),
        bw_html + f"<br>{info_md}",
        b_scores,
        a_scores,
    )


def show_selected(state, choice: str):
    if not state or not choice:
        return "<p>No object selected.</p>", "", None, None
    dets = state["dets"]
    try:
        idx = int(choice.split(":")[0].replace("#", "").strip())
    except Exception:
        idx = 1
    det = next((d for d in dets if d["idx"] == idx), dets[0])

    x1, y1, x2, y2 = det["box"]
    w, h = state["img"].size
    if det.get("is_fallback"):
        crop = state["img"]
    else:
        pad = int(max(x2 - x1, y2 - y1) * 0.08) + 2
        crop = state["img"].crop((max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)))

    proc_32 = preprocess_bw_32(crop, size=IMG_SIZE)
    base_p, aug_p, b_scores, a_scores = predict_cnns(proc_32)

    b_lbl = CLASSES[int(np.argmax(base_p))]
    a_lbl = CLASSES[int(np.argmax(aug_p))]
    bw_html = img_to_html(
        proc_32.resize((160, 160), Image.Resampling.NEAREST),
        caption=f"Object #{det['idx']} — Preprocessed 32x32 Input",
        max_w=160,
        pixelated=True,
    )
    yolo_part = (
        f"**Mode:** `{det['label']}` | "
        if det.get("is_fallback")
        else f"**YOLO:** `{det['label']}` ({det['conf']*100:.1f}%) | "
    )
    info_md = (
        f"{yolo_part}"
        f"**Baseline CNN:** `{b_lbl}` ({np.max(base_p)*100:.1f}%) | "
        f"**CVAE CNN:** `{a_lbl}` ({np.max(aug_p)*100:.1f}%)"
    )
    return bw_html, info_md, b_scores, a_scores


def on_select_change(state, choice: str):
    bw_html, info_md, b_scores, a_scores = show_selected(state, choice)
    return bw_html + (f"<br>{info_md}" if info_md else ""), b_scores, a_scores


def make_tab(is_paint: bool):
    state = gr.State(value=None)
    with gr.Row(equal_height=False):
        with gr.Column(scale=3):
            if is_paint:
                inp = gr.Sketchpad(
                    label="Draw Shapes (Wide Canvas)",
                    type="pil",
                    canvas_size=(760, 420),
                    height=460,
                    brush=gr.Brush(default_size=7, colors=["#000000"], color_mode="fixed"),
                )
            else:
                inp = gr.Image(label="Upload Image", type="pil", height=420)

            with gr.Row():
                conf = gr.Slider(0.10, 0.90, value=0.30, step=0.05, label="YOLO Confidence Threshold")
                skip_yolo = gr.Checkbox(value=False, label="Skip YOLO (Single-Shape Mode)")
            btn = gr.Button("Analyze", variant="primary")
            yolo_view = gr.HTML("<p>YOLO bounding boxes will appear here.</p>")

        with gr.Column(scale=2):
            status_md = gr.Markdown("Click **Analyze** to run.")
            selector = gr.Dropdown(choices=[], value=None, interactive=False, label="Detected Objects")
            bw_info_view = gr.HTML("<p>Preprocessed 32x32 input will appear here.</p>")
            base_lbl = gr.Label(num_top_classes=4, label="Real-Only Baseline CNN")
            aug_lbl = gr.Label(num_top_classes=4, label="Real + CVAE Augmented CNN")

    outs = [state, yolo_view, status_md, selector, bw_info_view, base_lbl, aug_lbl]
    btn.click(fn=analyze_with_yolo, inputs=[inp, conf, skip_yolo], outputs=outs)
    selector.change(fn=on_select_change, inputs=[state, selector], outputs=[bw_info_view, base_lbl, aug_lbl])


with gr.Blocks(title="Hand-Drawn Shape Classifier Demo") as demo:
    gr.Markdown("# Hand-Drawn Shape Recognition Demo")
    with gr.Tabs():
        with gr.TabItem("1. Upload Image"):
            make_tab(is_paint=False)
        with gr.TabItem("2. Draw on Screen (Paint)"):
            make_tab(is_paint=True)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        share=True,
    )
