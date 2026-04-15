import os
import time
import cv2
import numpy as np
from rknnlite.api import RKNNLite

RKNN_MODEL = 'YOLO11-BCS.rknn'
IMG_DIR = 'dataset320_img'
SAVE_DIR = 'results'
INPUT_SIZE = 320

CLASS_MAP = {0: "Diseased", 1: "Dry", 2: "Overripe", 3: "Ripe", 4: "Semi-ripe", 5: "Unripe"}

# -----------------------------
# 功耗传感器查找 + 读取
# -----------------------------
def find_power_sensor():
    base = "/sys/class/hwmon"
    for root, dirs, files in os.walk(base):
        for f in files:
            if f == "power1_input":
                return os.path.join(root, f)
    return None

def read_power_W(power_file):
    try:
        with open(power_file, "r") as f:
            microwatt = int(f.read().strip())
            return microwatt / 1e6   # µW → W
    except:
        return None


# -----------------------------
# 图像预处理
# -----------------------------
def letterbox(img, new_shape=320):
    h, w = img.shape[:2]
    s = new_shape / max(h, w)
    new_w, new_h = int(w * s), int(h * s)

    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = new_shape - new_w
    pad_h = new_shape - new_h
    pad_left = pad_w // 2
    pad_top = pad_h // 2

    img_padded = cv2.copyMakeBorder(
        img_resized, pad_top, pad_h - pad_top,
        pad_left, pad_w - pad_left,
        cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return img_padded, s, (pad_left, pad_top)

def preprocess(path):
    img0 = cv2.imread(path)
    if img0 is None:
        raise FileNotFoundError(f"Cannot load image: {path}")
    img, ratio, (dw, dh) = letterbox(img0, INPUT_SIZE)
    img = img[:, :, ::-1]  
    img = img.astype(np.float32)
    img = np.expand_dims(img, 0)
    return img, img0, ratio, (dw, dh)

# -----------------------------
# NMS + IOU
# -----------------------------
def iou(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area1 = (box[2] - box[0]) * (box[3] - box[1])
    area2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area1 + area2 - inter + 1e-6)

def nms(boxes, scores, th=0.5):
    idxs = scores.argsort()[::-1]
    keep = []
    while len(idxs):
        i = idxs[0]
        keep.append(i)
        if len(idxs) == 1:
            break
        ious = iou(boxes[i], boxes[idxs[1:]])
        idxs = idxs[1:][ious < th]
    return keep

# -----------------------------
# YOLO 后处理
# -----------------------------
def decode(pred, ratio, dwdh):
    pred = np.squeeze(pred)

    if pred.shape[0] < pred.shape[1]:
        pred = pred.transpose(1, 0)

    nc = pred.shape[1] - 5
    boxes = pred[:, :4]
    scores = np.max(pred[:, 4:], axis=1)
    classes = np.argmax(pred[:, 4:], axis=1)
    mask = scores > 0.25
    boxes, scores, classes = boxes[mask], scores[mask], classes[mask]

    xyxy = np.zeros_like(boxes)
    xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2

    dw, dh = dwdh
    xyxy[:, [0, 2]] -= dw
    xyxy[:, [1, 3]] -= dh
    xyxy /= ratio

    keep = nms(xyxy, scores, 0.5)
    return xyxy[keep], scores[keep], classes[keep]


# -----------------------------
# 主流程
# -----------------------------
def main():
    if not os.path.exists(SAVE_DIR):
        os.makedirs(SAVE_DIR)

    # 功耗文件
    power_file = find_power_sensor()
    if power_file:
        print(f"[POWER] Sensor found: {power_file}")
    else:
        print("[POWER] No power sensor found, Efficiency will be unavailable.")

    print("=> Load RKNN model...")
    rknn = RKNNLite()
    rknn.load_rknn(RKNN_MODEL)
    rknn.init_runtime()

    imgs = [f for f in os.listdir(IMG_DIR)
            if f.lower().endswith((".jpg", ".png", ".jpeg"))]

    total_time = 0
    total_power = 0
    count = 0
    power_count = 0

    for name in imgs:
        path = os.path.join(IMG_DIR, name)
        img, img0, ratio, dwdh = preprocess(path)

        # --------------------
        # FPS 计时（推理时间）
        # --------------------
        t0 = time.time()
        pred = rknn.inference(inputs=[img])[0]
        infer_time = time.time() - t0
        total_time += infer_time
        count += 1

        # --------------------
        # 功耗读取
        # --------------------
        if power_file:
            p = read_power_W(power_file)
            if p is not None:
                total_power += p
                power_count += 1

        print(f"{name} infer time: {infer_time*1000:.2f} ms")

        boxes, scores, classes = decode(pred, ratio, dwdh)

        # 保存带框结果
        for (x1, y1, x2, y2), sc, cls in zip(boxes, scores, classes):
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
            label = CLASS_MAP.get(int(cls), str(cls))
            cv2.rectangle(img0, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img0, f"{label}:{sc:.2f}", (x1, y1 - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imwrite(os.path.join(SAVE_DIR, name), img0)

    # -------------------------
    # 输出 FPS + Efficiency
    # -------------------------
    avg_time = total_time / count
    fps = 1.0 / avg_time

    print("\n========================")
    print(f"Processed {count} images")
    print(f"Avg inference time: {avg_time*1000:.2f} ms")
    print(f"FPS (inference only): {fps:.2f}")

    if power_count > 0:
        avg_power = total_power / power_count
        efficiency = fps / avg_power
        print(f"Avg Power: {avg_power:.3f} W")
        print(f"Efficiency (FPS/W): {efficiency:.2f}")
    else:
        print("Power sensor unavailable → Efficiency skipped.")

    print("========================")

    rknn.release()


if __name__ == "__main__":
    main()
