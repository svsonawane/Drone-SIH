import os, glob, cv2, numpy as np, matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image
import albumentations as A
import torch, torch.nn as nn
from torchvision import transforms as T
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────
# Point this at the folder you get after extracting the Kaggle dataset (the
# "archive" folder). Actual layout on this Kaggle mirror is double-nested:
#   archive/Train/Train/{Urban,Rural}/images_png|masks_png
#   archive/Val/Val/{Urban,Rural}/images_png|masks_png
#   archive/Test/Test/{Urban,Rural}/images_png            (no masks — held-out)
DATA_ROOT = "archive"                 # <-- change to your extracted dataset path
SCENES    = ["Urban", "Rural"]        # use both domains combined for training
IMG_SIZE  = 512
BATCH     = 4
EPOCHS    = 20
GSD       = 0.3                       # LoveDA ground sampling distance (m/px)
IGNORE_INDEX = 255                    # "no-data" pixels (raw mask value 0)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["Background", "Building", "Road", "Water", "Barren", "Forest", "Agriculture"]
CLASS_COLORS = np.array([
    [255, 255, 255],  # Background
    [255,   0,   0],  # Building
    [255, 255,   0],  # Road
    [  0,   0, 255],  # Water
    [159, 129, 183],  # Barren
    [  0, 255,   0],  # Forest
    [255, 195, 128],  # Agriculture
], dtype=np.uint8)
NUM_CLASSES = len(CLASS_NAMES)

# ── Build (image, mask) path list for a split ────────────────────────────────
def collect_pairs(split):
    """split = 'Train' or 'Val'. Returns list of (image_path, mask_path).
    Layout is double-nested: DATA_ROOT/split/split/scene/images_png|masks_png"""
    pairs = []
    for scene in SCENES:
        img_dir  = os.path.join(DATA_ROOT, split, split, scene, "images_png")
        mask_dir = os.path.join(DATA_ROOT, split, split, scene, "masks_png")
        if not os.path.isdir(img_dir):
            continue
        for img_path in sorted(glob.glob(os.path.join(img_dir, "*.png"))):
            fname = os.path.basename(img_path)
            mask_path = os.path.join(mask_dir, fname)
            if os.path.exists(mask_path):
                pairs.append((img_path, mask_path))
    return pairs

train_pairs = collect_pairs("Train")
val_pairs   = collect_pairs("Val")

print(f"Train images: {len(train_pairs)} | Val images: {len(val_pairs)}")
if len(train_pairs) == 0:
    raise FileNotFoundError(
        f"No training pairs found under '{DATA_ROOT}/Train/Train/<Urban|Rural>/images_png'. "
        f"Check DATA_ROOT points to the extracted 'archive' folder."
    )

# ── Dataset ───────────────────────────────────────────────────────────────────
class LoveDADataset(Dataset):
    def __init__(self, pairs, transform=None):
        self.pairs = pairs
        self.transform = transform
        self.norm = T.Compose([
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        img_path, mask_path = self.pairs[i]
        img  = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)  # raw values 0-7

        if self.transform:
            aug = self.transform(image=img, mask=mask)
            img, mask = aug["image"], aug["mask"]

        img = self.norm(Image.fromarray(img))

        mask = mask.astype(np.int64)
        nodata = mask == 0                 # 0 = no-data in LoveDA
        mask = mask - 1                    # shift 1..7 -> 0..6
        mask[nodata] = IGNORE_INDEX
        mask = torch.from_numpy(mask).long()
        return img, mask

train_tf = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
])
val_tf = A.Compose([A.Resize(IMG_SIZE, IMG_SIZE)])

train_loader = DataLoader(LoveDADataset(train_pairs, train_tf), batch_size=BATCH, shuffle=True,  num_workers=0)
val_loader   = DataLoader(LoveDADataset(val_pairs,   val_tf),   batch_size=BATCH, shuffle=False, num_workers=0)

# ── Model ─────────────────────────────────────────────────────────────────────
model     = smp.Unet(encoder_name="resnet34", encoder_weights="imagenet",
                     in_channels=3, classes=NUM_CLASSES).to(DEVICE)
criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

os.makedirs("models",  exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ── Training ──────────────────────────────────────────────────────────────────
best_val = float("inf")
train_losses, val_losses = [], []

for epoch in range(1, EPOCHS + 1):
    model.train()
    t_loss = 0
    for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        loss = criterion(model(imgs), masks)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        t_loss += loss.item()
    t_loss /= len(train_loader)

    model.eval()
    v_loss = 0
    with torch.no_grad():
        for imgs, masks in val_loader:
            v_loss += criterion(model(imgs.to(DEVICE)), masks.to(DEVICE)).item()
    v_loss /= len(val_loader)

    train_losses.append(t_loss)
    val_losses.append(v_loss)
    print(f"  Train Loss: {t_loss:.4f}  |  Val Loss: {v_loss:.4f}")

    if v_loss < best_val:
        best_val = v_loss
        torch.save(model.state_dict(), "models/best.pth")
        print("  💾 Model saved")

plt.figure(figsize=(8, 4))
plt.plot(train_losses, label="Train"); plt.plot(val_losses, label="Val")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend(); plt.grid()
plt.savefig("outputs/loss.png"); plt.show()
print("✅ Training done! Loss curve saved to outputs/loss.png")

# ── Predict + Area Report (uses Val split — LoveDA's Test split has no public masks) ──
model.load_state_dict(torch.load("models/best.pth", map_location=DEVICE))
model.eval()

demo_loader = DataLoader(LoveDADataset(val_pairs, val_tf), batch_size=1, shuffle=False, num_workers=0)

for i, (imgs, _) in enumerate(demo_loader):
    with torch.no_grad():
        pred = model(imgs.to(DEVICE)).squeeze(0).argmax(0).cpu().numpy()

    orig = imgs.squeeze(0).permute(1, 2, 0).numpy()
    orig = (orig * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])).clip(0, 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    ax1.imshow(orig);                ax1.set_title("Satellite Image"); ax1.axis("off")
    ax2.imshow(CLASS_COLORS[pred]);  ax2.set_title("Predicted Mask");  ax2.axis("off")

    patches = [mpatches.Patch(color=CLASS_COLORS[j]/255, label=CLASS_NAMES[j]) for j in range(NUM_CLASSES)]
    fig.legend(handles=patches, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.05), fontsize=10)
    plt.tight_layout()
    plt.savefig(f"outputs/pred_{i}.png", bbox_inches="tight")
    plt.show()

    total_px = pred.size
    print(f"\n📐 Area Report — Image {i}")
    print(f"{'Class':<14} {'Pixels':>8} {'Area (m²)':>12} {'Area (ha)':>10} {'% of image':>10}")
    print("-" * 58)
    for cls_i, name in enumerate(CLASS_NAMES):
        px = int((pred == cls_i).sum())
        if px > 0:
            m2  = px * GSD ** 2
            pct = px / total_px * 100
            print(f"{name:<14} {px:>8,} {m2:>12,.1f} {m2/10000:>10.4f} {pct:>9.1f}%")
    print("-" * 58)

    if i >= 4:
        break

print("\n✅ All predictions saved to outputs/")
