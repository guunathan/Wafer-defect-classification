# Score-CAM: ดูว่าโมเดลมองตรงไหนของรูป
import io
import os
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import ScoreCAM, score_cam
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from model.common import GPU, crop_border, to_tensor

# จำนวน channel ที่ใช้ (ครบทุกตัวจะช้ามาก)
CHANNELS = 48
# ซ่อนแถบความคืบหน้า
score_cam.tqdm = SimpleNamespace(tqdm=lambda steps: steps)
# ใช้ CPU เต็มที่
if not GPU:
    torch.set_num_threads(os.cpu_count())


# Score-CAM แบบเร็ว และลบค่าเฉลี่ยเพราะ ViT มีค่าติดลบ
class FastScoreCAM(ScoreCAM):
    channels = CHANNELS
    batch_size = 16

    def get_cam_weights(self, input_tensor, target_layer, targets, activations, grads):
        # เลือก channel ที่ค่าต่างกันมากที่สุด
        top = np.argsort(-activations[0].var(axis=(1, 2)))[:self.channels]
        weights = np.zeros(activations.shape[:2], np.float32)
        softmax = super().get_cam_weights(input_tensor, target_layer, targets, activations[:, top], grads)
        # แปลงกลับเป็นคะแนนก่อนลบค่าเฉลี่ย
        score = np.log(softmax + 1e-30)
        weights[:, top] = score - score.mean(axis=1, keepdims=True)
        return weights

    def get_cam_image(self, input_tensor, target_layer, targets, activations, grads, eigen_smooth=False):
        # ลบค่าเฉลี่ยของแต่ละ channel
        centered = activations - activations.mean(axis=(2, 3), keepdims=True)
        return super().get_cam_image(input_tensor, target_layer, targets, centered, grads, eigen_smooth)


# เรียง patch ของ ViT กลับเป็นตาราง
def patch_grid(tokens, prefix):
    tokens = tokens[:, prefix:]
    side = int(tokens.shape[1] ** 0.5)
    return tokens.transpose(1, 2).reshape(len(tokens), -1, side, side)


# สร้าง heat-map ค่า 0-1
def compute(cam_model, img, label, layer=None, channels=CHANNELS):
    x = to_tensor(img, cam_model["size"], cam_model["norm"])[None]
    prefix = cam_model.get("prefix")
    reshape = None if prefix is None else lambda t: patch_grid(t, prefix)
    target_layer = cam_model["layers"][layer or cam_model["default"]]
    with torch.no_grad(), FastScoreCAM(cam_model["model"], [target_layer], reshape) as cam:
        cam.channels = channels
        return cam(x, [ClassifierOutputTarget(label - 1)])[0]


# วาง heat-map ทับรูป (แดง = สำคัญ)
def overlay(img, heat):
    out = np.array(img.convert("RGB"))
    w, h = crop_border(img).size
    heat = cv2.resize(np.float32(heat), (w, h), interpolation=cv2.INTER_LINEAR)
    color = cv2.applyColorMap(np.uint8(255 * heat.clip(0, 1)), cv2.COLORMAP_JET)[:, :, ::-1]
    out[:h, :w] = np.uint8(0.55 * out[:h, :w] + 0.45 * color)
    return Image.fromarray(out)


# แปลงรูปเป็น PNG
def to_png(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()
