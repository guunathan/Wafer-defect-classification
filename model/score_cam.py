"""Score-CAM: ดูว่าโมเดลให้ความสำคัญกับบริเวณไหนของรูป (ใช้ไลบรารี grad-cam)

หลักการ: ดึงแผนที่ของแต่ละ channel ใน layer ที่สนใจ เอาไปบังรูปทีละ channel แล้วให้โมเดลทำนายใหม่
channel ไหนบังแล้วโมเดลยังให้คะแนน label เดิมสูง แปลว่าบริเวณที่ channel นั้นเปิดไว้สำคัญ

ปรับจาก ScoreCAM ของไลบรารี 2 อย่าง
- ใช้เฉพาะ channel ที่ค่าต่างกันมากที่สุดในรูป (แนวคิดของ Faster Score-CAM)
  เพราะแบบเต็มต้องรันโมเดล 1 รอบต่อ channel (ViT-S มี 384) ซึ่งช้ามากบน CPU
- ลบค่าเฉลี่ยออกจากทั้งค่าของ channel และคะแนน เพราะสูตรเดิมทำมาสำหรับ CNN ที่ค่าไม่ติดลบ
  แต่ ViT มีค่าติดลบ ถ้าไม่ลบ heat-map จะตรงกับการตัดสินใจของโมเดลไม่ต่างจากการสุ่ม
"""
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

CHANNELS = 48
score_cam.tqdm = SimpleNamespace(tqdm=lambda steps: steps)  # ไม่พิมพ์แถบความคืบหน้าลง terminal
if not GPU:
    torch.set_num_threads(os.cpu_count())  # เร็วกว่าค่าเริ่มต้นที่ใช้แค่จำนวน core จริง


class FastScoreCAM(ScoreCAM):
    channels = CHANNELS
    batch_size = 16

    def get_cam_weights(self, input_tensor, target_layer, targets, activations, grads):
        top = np.argsort(-activations[0].var(axis=(1, 2)))[:self.channels]
        weights = np.zeros(activations.shape[:2], np.float32)
        softmax = super().get_cam_weights(input_tensor, target_layer, targets, activations[:, top], grads)
        score = np.log(softmax + 1e-30)  # log ของ softmax คือคะแนนเดิมบวกค่าคงที่ ซึ่งหายไปเมื่อลบค่าเฉลี่ย
        weights[:, top] = score - score.mean(axis=1, keepdims=True)
        return weights

    def get_cam_image(self, input_tensor, target_layer, targets, activations, grads, eigen_smooth=False):
        centered = activations - activations.mean(axis=(2, 3), keepdims=True)
        return super().get_cam_image(input_tensor, target_layer, targets, centered, grads, eigen_smooth)


def patch_grid(tokens, prefix):
    """ViT ให้ค่าเป็นแถวของ patch จึงเรียงกลับเป็นตาราง [channel, แถว, คอลัมน์]"""
    tokens = tokens[:, prefix:]
    side = int(tokens.shape[1] ** 0.5)
    return tokens.transpose(1, 2).reshape(len(tokens), -1, side, side)


def compute(cam_model, img, label, layer=None, channels=CHANNELS):
    """คืน heat-map ขนาด [size, size] ค่า 0-1 ของ label (1-6) ที่ layer นั้น

    cam_model: ค่าใน predict.cam ที่ได้จาก load() ของไฟล์โมเดล
    """
    x = to_tensor(img, cam_model["size"], cam_model["norm"])[None]
    prefix = cam_model.get("prefix")
    reshape = None if prefix is None else lambda t: patch_grid(t, prefix)
    target_layer = cam_model["layers"][layer or cam_model["default"]]
    with torch.no_grad(), FastScoreCAM(cam_model["model"], [target_layer], reshape) as cam:
        cam.channels = channels
        return cam(x, [ClassifierOutputTarget(label - 1)])[0]


def overlay(img, heat):
    """วาง heat-map สีทับรูปเดิม (แดง = สำคัญมาก น้ำเงิน = แทบไม่สำคัญ) ขนาดเท่ารูปเดิม"""
    out = np.array(img.convert("RGB"))
    w, h = crop_border(img).size
    heat = cv2.resize(np.float32(heat), (w, h), interpolation=cv2.INTER_LINEAR)
    color = cv2.applyColorMap(np.uint8(255 * heat.clip(0, 1)), cv2.COLORMAP_JET)[:, :, ::-1]
    out[:h, :w] = np.uint8(0.55 * out[:h, :w] + 0.45 * color)
    return Image.fromarray(out)


def to_png(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()
