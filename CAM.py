#!/usr/bin/env python
# -*- coding: utf-8 -*-

import warnings
warnings.filterwarnings('ignore')
warnings.simplefilter('ignore')

import os, cv2, torch, argparse
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

from ultralytics import YOLO
from ultralytics.utils.ops import xywh2xyxy

from pytorch_grad_cam import GradCAMPlusPlus, GradCAM, XGradCAM, EigenCAM, HiResCAM, LayerCAM, RandomCAM, EigenGradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image, scale_cam_image

np.random.seed(0)

# ===== 数据路径与选图规则 =====
CLEAN_IMG_DIR = Path("dataset/test/images")
CLEAN_LBL_DIR = Path("dataset/test/labels")
AUG_DIR       = Path("dataset/fpn_augmented")
FPN_LEVELS    = ['fpn_s3', 'fpn_s5', 'fpn_s7']   # 保证三种增强下均存在

# ===== 画框样式 =====
TEXT_ALPHA = 0.85   # 文字透明度
BOX_ALPHA  = 0.30   # 文字背景透明度
LABEL_FONT_SIZE = 16

CLASS_MAP = {0: "Diseased", 1: "Dry", 2: "Overripe", 3: "Ripe", 4: "Semi-ripe", 5: "Unripe"}  # 咖啡果成熟度类别

def color_for_class(cls_id):
    palette = [
        (0.95, 0.35, 0.35),  # 红
        (0.35, 0.70, 0.95),  # 蓝
        (0.35, 0.85, 0.45),  # 绿
        (0.90, 0.60, 0.20),  # 橙
        (0.60, 0.45, 0.95),  # 紫
    ]
    c = palette[cls_id % len(palette)]
    return int(c[0]*255), int(c[1]*255), int(c[2]*255)  # BGR (for OpenCV rect); convert to RGB when needed

def linewidth_from_size(img_w, img_h):
    base = max(img_w, img_h)
    return 3 if base >= 2000 else (2 if base >= 1200 else 2)

# ===== letterbox（与你之前一致）=====
def letterbox(im, new_shape=(640, 640), color=(114,114,114), auto=False, scaleFill=True, scaleup=True, stride=32):
    shape = im.shape[:2]  # h,w
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:
        r = min(r, 1.0)
    ratio = r, r
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    elif scaleFill:
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]
    dw /= 2; dh /= 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh-0.1)), int(round(dh+0.1))
    left, right = int(round(dw-0.1)), int(round(dw+0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, ratio, (dw, dh)

# ===== 字体加载（Liberation Serif）=====
def load_font(font_path: str | None, size: int = LABEL_FONT_SIZE) -> ImageFont.FreeTypeFont:
    candidates = []
    if font_path:
        candidates.append(font_path)
    candidates += [
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "LiberationSerif-Regular.ttf",
    ]
    for p in candidates:
        try:
            return ImageFont.truetype(p, size=size)
        except Exception:
            continue
    return ImageFont.load_default()

# ===== 在 RGB 上画 bbox + 半透明标签（PIL 确保字体一致）=====
def draw_box_label(img_rgb: np.ndarray, box_xyxy, label_str: str, color_bgr, thickness=2,
                   font: ImageFont.ImageFont | None = None):
    x1,y1,x2,y2 = list(map(int, box_xyxy))
    h, w = img_rgb.shape[:2]
    x1 = max(0, min(w-1, x1)); x2 = max(0, min(w-1, x2))
    y1 = max(0, min(h-1, y1)); y2 = max(0, min(h-1, y2))
    if x2 <= x1 or y2 <= y1:
        return img_rgb

    color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
    cv2.rectangle(img_rgb, (x1,y1), (x2,y2), color_rgb, thickness)

    if not label_str:
        return img_rgb

    pil_img = Image.fromarray(img_rgb)
    overlay = Image.new("RGBA", pil_img.size, (0,0,0,0))
    draw = ImageDraw.Draw(overlay)
    if font is None:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0,0), label_str, font=font)
    tw, th = bbox[2]-bbox[0], bbox[3]-bbox[1]
    pad = 6
    bx1, by1 = x1, max(0, y1 - th - pad - 2)
    bx2, by2 = x1 + tw + 2*pad, y1

    bg_col = (color_rgb[0], color_rgb[1], color_rgb[2], int(255*BOX_ALPHA))
    draw.rectangle([bx1, by1, bx2, by2], fill=bg_col, outline=None)

    txt_col = (255, 255, 255, int(255*TEXT_ALPHA))
    draw.text((bx1 + pad, by2 - th - (pad//2)), label_str, font=font, fill=txt_col)

    pil_img = Image.alpha_composite(pil_img.convert("RGBA"), overlay).convert("RGB")
    return np.array(pil_img)

# ===== 读取 GT 标签（bbox 或 poly -> 外接矩形）=====
def parse_gt_line(line: str):
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    cls_id = int(float(parts[0]))
    rest = [float(x) for x in parts[1:]]
    if len(rest) >= 6 and len(rest) % 2 == 0:
        vals = np.array(rest, dtype=np.float32)
        norm = bool(np.all((vals >= 0) & (vals <= 1)))
        poly = [(rest[i], rest[i+1]) for i in range(0, len(rest), 2)]
        return {"cls": cls_id, "poly": poly, "norm": norm}
    if len(rest) == 4:
        xc, yc, w, h = rest
        if 0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1.2 and 0 < h <= 1.2:
            return {"cls": cls_id, "bbox_norm": (xc, yc, w, h)}
    return None

def bbox_from_norm(xc, yc, w, h, img_w, img_h):
    x_c, y_c = xc * img_w, yc * img_h
    bw, bh = w * img_w, h * img_h
    x1, y1 = x_c - bw/2, y_c - bh/2
    x2, y2 = x_c + bw/2, y_c + bh/2
    x1 = max(0, min(x1, img_w-1)); y1 = max(0, min(y1, img_h-1))
    x2 = max(0, min(x2, img_w-1)); y2 = max(0, min(y2, img_h-1))
    return x1, y1, x2, y2

def poly_to_pixels(poly, img_w, img_h, norm=True):
    pts = np.array(poly, dtype=np.float32)
    if norm:
        pts[:, 0] *= img_w
        pts[:, 1] *= img_h
    pts[:, 0] = np.clip(pts[:, 0], 0, img_w-1)
    pts[:, 1] = np.clip(pts[:, 1], 0, img_h-1)
    return pts

def bbox_from_poly_pixels(pts):
    x1, y1 = float(pts[:,0].min()), float(pts[:,1].min())
    x2, y2 = float(pts[:,0].max()), float(pts[:,1].max())
    return x1, y1, x2, y2

def load_gt_bboxes(img_path: Path, lbl_dir: Path):
    stem = img_path.stem
    txt = lbl_dir / f"{stem}.txt"
    if not txt.exists():
        return []
    with Image.open(img_path) as im:
        img_w, img_h = im.size
    out = []
    with open(txt, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            obj = parse_gt_line(ln)
            if not obj:
                continue
            cls_id = obj["cls"]
            if "bbox_norm" in obj:
                x1, y1, x2, y2 = bbox_from_norm(*obj["bbox_norm"], img_w, img_h)
            elif "poly" in obj:
                pts = poly_to_pixels(obj["poly"], img_w, img_h, norm=obj.get("norm", True))
                if len(pts) < 3:
                    continue
                x1, y1, x2, y2 = bbox_from_poly_pixels(pts)
            else:
                continue
            if x2 > x1 and y2 > y1:
                out.append((cls_id, x1, y1, x2, y2))
    return out

# ===== 选 3 张图（保证增强版本存在）=====
def find_three_unique_images(clean_dir: Path, aug_dir: Path, fpn_levels):
    selected, used = [], set()
    base_dir = aug_dir / fpn_levels[0] / "images"
    candidates = sorted(
        [p.name for p in base_dir.glob("*.jpg")] +
        [p.name for p in base_dir.glob("*.png")] +
        [p.name for p in base_dir.glob("*.jpeg")]
    )
    for name in candidates:
        if name in used:
            continue
        paths = [clean_dir / name] + [aug_dir / lvl / "images" / name for lvl in fpn_levels]
        if all(p.exists() for p in paths):
            selected.append(name)
            used.add(name)
            if len(selected) == 3:
                break
    return selected

# ===== YOLO & CAM =====
def _decode_boxes_auto(boxes: torch.Tensor, shape_hw):
    H, W = shape_hw
    b = boxes.clone()
    if b.numel() == 0:
        return b
    mx = float(b.max().detach().cpu())
    if mx <= 1.5:
        b = xywh2xyxy(b)
        b[:, [0,2]] *= W
        b[:, [1,3]] *= H
    else:
        b_try = xywh2xyxy(b)
        frac_bad = ((b_try[:, 2] < b_try[:, 0]) | (b_try[:, 3] < b_try[:, 1])).float().mean().item() if b_try.numel() else 0.0
        b = b if frac_bad < 0.1 else b_try
    b[:, [0, 2]] = b[:, [0, 2]].clamp(0, W - 1)
    b[:, [1, 3]] = b[:, [1, 3]].clamp(0, H - 1)
    return b

class YoloV8Target(torch.nn.Module):
    def __init__(self, output_type='all', conf=0.25, top_ratio=1.0):
        super().__init__()
        self.output_type = output_type
        self.conf = conf
        self.top_ratio = top_ratio

    def forward(self, model_outputs):
        out = model_outputs
        if isinstance(out, (list, tuple)):
            out = out[0]
        preds = out[0] if out.dim() == 3 else out
        if preds.ndim != 2 or preds.size(1) < 6:
            return preds.sum() * 0.0
        boxes = preds[:, 0:4]
        obj = preds[:, 4:5]
        cls = preds[:, 5:]
        cls_max, _ = cls.max(dim=1, keepdim=True)
        score = (obj * cls_max).squeeze(1)

        keep = score > self.conf
        if keep.sum() == 0:
            return (score.sum() + cls_max.sum())

        score_sorted, idx = torch.sort(score[keep], descending=True)
        k = max(1, int(len(score_sorted) * self.top_ratio))
        idx_sel = keep.nonzero(as_tuple=False).squeeze(1)[idx[:k]]

        terms = []
        if self.output_type in ('class', 'all'):
            terms.append(cls_max[idx_sel].sum())
        if self.output_type in ('box', 'all'):
            terms.append(boxes[idx_sel].sum())
        return sum(terms) if len(terms) else score_sorted[:k].sum()

class YoloV8Heatmap:
    def __init__(self, weight, device, method, layer_idx_list, backward_type, conf_threshold, ratio):
        self.device = torch.device(device)
        self.yolo = YOLO(weight)
        self.model = self.yolo.model.to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(True)

        self.names = self.yolo.names if hasattr(self.yolo, 'names') else {i: str(i) for i in range(1000)}
        self.target_layers = [self.model.model[i] for i in layer_idx_list]

        cam_cls = eval(method)
        self.cam = cam_cls(self.model, target_layers=self.target_layers)

        self.target = YoloV8Target(output_type=backward_type, conf=conf_threshold, top_ratio=ratio)
        self.conf_threshold = conf_threshold

    def get_cam_on_original(self, img_path, img_size=640, cam_mask_boxes=None, renorm_in_boxes=False):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(f"read fail: {img_path}")
        oh, ow = bgr.shape[:2]
        lb, _, _ = letterbox(bgr.copy(), (img_size, img_size), auto=False, scaleFill=True)
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        rgb_f = (rgb.astype(np.float32) / 255.0)
        tensor = torch.from_numpy(np.transpose(rgb_f, (2,0,1))).unsqueeze(0).to(self.device)

        with torch.set_grad_enabled(True):
            grayscale_cam = self.cam(input_tensor=tensor, targets=[self.target])[0]

        cam_up = cv2.resize(grayscale_cam, (ow, oh), interpolation=cv2.INTER_LINEAR)
        cam_up = np.clip(cam_up, 0, None).astype(np.float32)

        if cam_mask_boxes is not None and len(cam_mask_boxes) > 0:
            mask = np.zeros((oh, ow), dtype=np.float32)
            for (x1,y1,x2,y2) in cam_mask_boxes:
                xi1, yi1 = max(0,int(x1)), max(0,int(y1))
                xi2, yi2 = min(ow-1,int(x2)), min(oh-1,int(y2))
                if xi2 > xi1 and yi2 > yi1:
                    mask[yi1:yi2, xi1:xi2] = 1.0
            if renorm_in_boxes:
                cam_box = np.zeros_like(cam_up, dtype=np.float32)
                for (x1,y1,x2,y2) in cam_mask_boxes:
                    xi1, yi1 = max(0,int(x1)), max(0,int(y1))
                    xi2, yi2 = min(ow-1,int(x2)), min(oh-1,int(y2))
                    if xi2 > xi1 and yi2 > yi1:
                        patch = cam_up[yi1:yi2, xi1:xi2].copy()
                        cam_box[yi1:yi2, xi1:xi2] = scale_cam_image(patch)
                cam_up = cam_box * mask
            else:
                cam_up *= mask

        cam_up = scale_cam_image(cam_up)
        rgb_orig = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        vis_img = show_cam_on_image(rgb_orig, cam_up, use_rgb=True)
        return vis_img  # uint8 RGB

# ===== 生成每行的三张图 =====
def make_row_gt_images(selected_names, font):
    outs = []
    for name in selected_names:
        img_path = CLEAN_IMG_DIR / name
        rgb = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        gt = load_gt_bboxes(img_path, CLEAN_LBL_DIR)
        lw = linewidth_from_size(rgb.shape[1], rgb.shape[0])
        for (cls_id, x1, y1, x2, y2) in gt:
            label = CLASS_MAP.get(cls_id, str(cls_id))
            bgr = color_for_class(cls_id)
            rgb = draw_box_label(rgb, (x1,y1,x2,y2), label, bgr, thickness=lw, font=font)
        outs.append(rgb)
    return outs

def make_row_cam_images(selected_names, cam_model: YoloV8Heatmap, imgsz, cam_in_bbox, renorm_in_bbox, font):
    outs = []
    for name in selected_names:
        img_path = CLEAN_IMG_DIR / name
        gt = load_gt_bboxes(img_path, CLEAN_LBL_DIR)
        gt_boxes = [(x1,y1,x2,y2) for (cls_id,x1,y1,x2,y2) in gt]
        vis = cam_model.get_cam_on_original(
            str(img_path),
            img_size=imgsz,
            cam_mask_boxes=(gt_boxes if cam_in_bbox else None),
            renorm_in_boxes=renorm_in_bbox
        )
        lw = linewidth_from_size(vis.shape[1], vis.shape[0])
        for (cls_id, x1, y1, x2, y2) in gt:
            label = CLASS_MAP.get(cls_id, str(cls_id))
            bgr = color_for_class(cls_id)
            vis = draw_box_label(vis, (x1,y1,x2,y2), label, bgr, thickness=lw, font=font)
        outs.append(vis)
    return outs

# ===== 主程序 =====
def main():
    ap = argparse.ArgumentParser("4-row montage: Row1 GT-only; Row2 CAM(weights); Row3/Row4 CAM(other weights)")
    ap.add_argument("--weights", required=True, type=str, help="Row2 model (.pt)")
    ap.add_argument("--weights_row3", type=str, default=None, help="Row3 model (.pt), optional")
    ap.add_argument("--weights_row4", type=str, default=None, help="Row4 model (.pt), optional")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--method", type=str, default="EigenCAM", help="EigenCAM / GradCAMPlusPlus / LayerCAM / ...")
    ap.add_argument("--layers", type=int, nargs="+", default=[16,19,22], help="target layer indices")
    ap.add_argument("--backward_type", type=str, default="all", choices=["all","class","box"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--ratio", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--save_dir", type=str, default="result_cam_montage")
    ap.add_argument("--montage_png", type=str, default="cam_montage.png")
    ap.add_argument("--cam_in_bbox", action="store_true", default=True, help="show CAM only inside GT bboxes")
    ap.add_argument("--renorm_in_bbox", action="store_true", default=False, help="normalize CAM per bbox")
    ap.add_argument("--font", type=str, default=None, help="LiberationSerif .ttf path")
    args = ap.parse_args()

    # 统一 matplotlib 字体
    plt.rcParams.update({
        'font.family': 'Liberation Serif',
        'font.size': 12,
        'figure.dpi': 300
    })
    # PIL 字体（bbox 标签）
    label_font = load_font(args.font, size=LABEL_FONT_SIZE)

    # 选 3 张
    selected = find_three_unique_images(CLEAN_IMG_DIR, AUG_DIR, FPN_LEVELS)
    if len(selected) < 3:
        raise RuntimeError("❌ 未能选出 3 张在 clean 与 fpn_s3/fpn_s5/fpn_s7 都存在的图像。")
    print("✅ 选取的 3 张图片：", selected)

    save_dir = Path(args.save_dir); save_dir.mkdir(parents=True, exist_ok=True)

    # Row 1: GT-only
    row1 = make_row_gt_images(selected, font=label_font)
    for i, im in enumerate(row1, 1):
        Image.fromarray(im).save(save_dir / f"row1_gt_case{i}.png")

    # Row 2: CAM using weights
    cam_row2 = YoloV8Heatmap(args.weights, args.device, args.method, args.layers, args.backward_type, args.conf, args.ratio)
    row2 = make_row_cam_images(selected, cam_row2, args.imgsz, args.cam_in_bbox, args.renorm_in_bbox, font=label_font)
    for i, im in enumerate(row2, 1):
        Image.fromarray(im).save(save_dir / f"row2_cam_case{i}.png")

    # Row 3 (optional)
    row3 = []
    if args.weights_row3:
        cam_row3 = YoloV8Heatmap(args.weights_row3, args.device, args.method, args.layers, args.backward_type, args.conf, args.ratio)
        row3 = make_row_cam_images(selected, cam_row3, args.imgsz, args.cam_in_bbox, args.renorm_in_bbox, font=label_font)
        for i, im in enumerate(row3, 1):
            Image.fromarray(im).save(save_dir / f"row3_cam_case{i}.png")

    # Row 4 (optional)
    row4 = []
    if args.weights_row4:
        cam_row4 = YoloV8Heatmap(args.weights_row4, args.device, args.method, args.layers, args.backward_type, args.conf, args.ratio)
        row4 = make_row_cam_images(selected, cam_row4, args.imgsz, args.cam_in_bbox, args.renorm_in_bbox, font=label_font)
        for i, im in enumerate(row4, 1):
            Image.fromarray(im).save(save_dir / f"row4_cam_case{i}.png")

    # —— 拼图：行数按是否提供 row3/row4 动态 —— #
    rows_data = [row1, row2]
    row_names = ["GT boxes", "CAM + GT (w1)"]
    if row3:
        rows_data.append(row3); row_names.append("CAM + GT (w2)")
    if row4:
        rows_data.append(row4); row_names.append("CAM + GT (w3)")
    n_rows = len(rows_data); n_cols = 3

    # 面板序号 (a)(b)... 按行列生成
    total_panels = n_rows * n_cols
    panel_labels = [f"({chr(ord('a') + i)})" for i in range(total_panels)]
    case_titles = ["Case 1", "Case 2", "Case 3"]

    fig, axs = plt.subplots(n_rows, n_cols, figsize=(18, 5.2*n_rows))
    if n_rows == 1:
        axs = np.array([axs])  # 保证2D

    for r in range(n_rows):
        for c in range(n_cols):
            ax = axs[r, c]
            ax.imshow(rows_data[r][c])
            ax.axis('off')
            # 序号
            ax.text(
                0.01, 0.985, panel_labels[r*n_cols + c],
                transform=ax.transAxes,
                fontsize=16, fontweight='bold',
                ha='left', va='top',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=1)
            )
            # 仅第一行显示 Case1/2/3
            if r == 0:
                ax.set_title(case_titles[c], fontsize=16, fontweight='bold')

    # 在每行最左图左上角加一行标签（Row tag）
    for r in range(n_rows):
        axs[r,0].text(
            -0.02, 1.08, row_names[r],
            transform=axs[r,0].transAxes,
            fontsize=16, fontweight='bold',
            ha='left', va='bottom'
        )

    plt.subplots_adjust(wspace=0.02, hspace=0.15)
    plt.tight_layout(rect=[0, 0, 1, 1])

    montage_path = Path(args.montage_png)
    fig.savefig(montage_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"✅ 单图已保存到: {save_dir.resolve()}")
    print(f"✅ 拼图已保存为: {montage_path.resolve()}")
    if args.cam_in_bbox:
        print("ℹ️ 已启用：只显示 bbox 内 CAM")
    if args.renorm_in_bbox:
        print("ℹ️ 已启用：每个 bbox 内独立归一化 CAM")

if __name__ == "__main__":
    main()
