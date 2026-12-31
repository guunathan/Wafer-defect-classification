# DINOv3: ตัวหลักคงเดิม เทรนเฉพาะ head
import timm
import torch
from torch import nn

from model.common import (DEVICE, IMAGENET, Run, SemDataset, balanced_sampler, compute_metrics, count_params, load_split,
                          make_loader, parse_args, seed_all, to_tensor)

NAME = "dinov3"
ARCH = "vit_small_patch16_dinov3.lvd1689m"
# จำนวนรอบ augment ต่อรูป
VIEWS = 2


# ตัวสกัด feature
def build_backbone():
    return timm.create_model(ARCH, pretrained=True, num_classes=0).to(DEVICE).eval()


# ตัวจำแนก label
def build_head(dim):
    return nn.Sequential(nn.BatchNorm1d(dim), nn.Dropout(0.2), nn.Linear(dim, 6)).to(DEVICE)


# สกัด feature ของรูป
@torch.inference_mode()
def features(backbone, x):
    tokens = backbone.forward_features(x.to(DEVICE))
    return torch.cat([tokens[:, 0], tokens[:, backbone.num_prefix_tokens:].mean(1)], 1).float()


# รวมตัวหลักกับ head ไว้ใช้กับ Score-CAM
class Classifier(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head = backbone, head

    def forward(self, x):
        return self.head(features(self.backbone, x))


# สกัด feature ทั้งชุดเก็บไว้
def extract(backbone, df, args, train, run, done, total):
    feats, labels = [], []
    for x, y in make_loader(SemDataset(df, args.size, train=train), args.batch):
        feats.append(features(backbone, x).cpu())
        labels.append(y)
        done += len(y)
        run.step(0, done, total, phase="features")
    return torch.cat(feats), torch.cat(labels), done


# เทรน head จาก feature ที่เก็บไว้
def train(args):
    seed_all()
    run = Run(NAME, args.epochs)
    try:
        backbone = build_backbone()
        train_df, val_df = load_split("train"), load_split("val", args.limit)
        if args.limit:
            train_df = load_split("train", args.limit)
        total, done = len(train_df) * (1 + VIEWS) + len(val_df), 0
        xs, ys = [], []
        for view in range(1 + VIEWS):
            x, y, done = extract(backbone, train_df, args, view > 0, run, done, total)
            xs.append(x), ys.append(y)
        x_val, y_val, _ = extract(backbone, val_df, args, False, run, done, total)
        xs = torch.stack(xs)
        y_train = ys[0]

        head = build_head(xs.shape[-1])
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.05)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
        loss_fn = nn.CrossEntropyLoss()
        for epoch in range(1, args.epochs + 1):
            head.train()
            order = torch.tensor(list(balanced_sampler(train_df, len(train_df))))
            losses = []
            for idx in order.split(64):
                if len(idx) < 2:
                    continue
                view = torch.randint(0, 1 + VIEWS, (len(idx),))
                loss = loss_fn(head(xs[view, idx].to(DEVICE)), y_train[idx].to(DEVICE))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            scheduler.step()
            head.eval()
            with torch.inference_mode():
                pred = head(x_val.to(DEVICE)).argmax(1).cpu()
            if run.log_epoch(epoch, sum(losses) / len(losses), compute_metrics(y_val.numpy(), pred.numpy())):
                torch.save({"state": head.state_dict(), "size": args.size}, run.dir / "best.pt")

        run.finish(load(run.dir), count_params(backbone) + count_params(head), args.limit)
    except BaseException as e:
        run.status("error", message=f"{type(e).__name__}: {e}"[:300])
        raise


# โหลดโมเดลที่เทรนแล้ว
def load(run_dir):
    saved = torch.load(run_dir / "best.pt", map_location=DEVICE)
    backbone = build_backbone()
    head = build_head(saved["state"]["0.weight"].numel())
    head.load_state_dict(saved["state"])
    head.eval()

    @torch.inference_mode()
    def predict(img):
        x = to_tensor(img, saved["size"])[None]
        return head(features(backbone, x)).softmax(1)[0].cpu().numpy()

    # layer ที่ดู Score-CAM ได้
    predict.cam = {"model": Classifier(backbone, head), "size": saved["size"], "norm": IMAGENET,
                   "prefix": backbone.num_prefix_tokens,
                   "layers": {str(n): backbone.blocks[n - 1].norm1 for n in (4, 8, 12)}, "default": "8"}
    return predict


if __name__ == "__main__":
    train(parse_args(epochs=(40, 40), batch=(16, 64)))
