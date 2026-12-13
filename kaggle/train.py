"""Food-101 training on Kaggle T4 x2 (DistributedDataParallel).
No model.pt in the inputs -> first run (ImageNet weights, all of train.txt).
model.pt found           -> retrain (5 epochs: new batch + 30,000 train images)."""
import os
os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")  # keeps fork() safe

import csv, hashlib, json, random, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Subset
from torchvision import models, transforms

# ---- Jenkins rewrites these three lines before each push ----
BATCH_NAME = "none"
BATCH_SHA = ""
MODEL_VERSION = "build-0"

# ---- your config (same values as config/FA23-BCS-137.json) ----
STUDENT_ID = "FA23-BCS-137"
SEED = 1422528874
TRAIN_FRAC, TEST_FRAC = 0.7, 0.2

SMOKE = os.environ.get("SMOKE_TEST") == "1"  # tiny CPU test only
INPUT = Path(os.environ.get("INPUT_DIR", "/kaggle/input"))
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working"))
BATCH_PER_GPU = 4 if SMOKE else 96
RETRAIN_EPOCHS = 1 if SMOKE else 5
RETRAIN_EXTRA = 8 if SMOKE else 30000
RUN_BENCHMARK = True  # 1-GPU vs 2-GPU epoch, first run only

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TRAIN_TF = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.35, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.TrivialAugmentWide(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
# must stay identical to the transform in app/main.py
EVAL_TF = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def find_inputs():
    """Return (food_dir, {file name: [paths]}) without listing the 101k images."""
    food, files = None, {}
    for root, dirs, names in os.walk(INPUT):
        if "meta" in dirs and "images" in dirs:
            food = Path(root)
        dirs[:] = [d for d in dirs if d != "images"]
        for n in names:
            files.setdefault(n, []).append(Path(root) / n)
    if food is None:
        raise SystemExit("Food-101 not found: add dansbecker/food-101 to dataset_sources")
    return food, files


def make_split(food):
    """Same logic as split.py."""
    meta = food / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip():
                per[l.strip().split("/")[0]].append(l.strip())
    train, test = [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(SEED * 1000 + ci).shuffle(ids)
        a = round(len(ids) * TRAIN_FRAC)
        b = round(len(ids) * (TRAIN_FRAC + TEST_FRAC))
        train += ids[:a]
        test += ids[a:b]
    return sorted(classes), train, test


class Food(Dataset):
    def __init__(self, food, items, tf, train):
        self.food, self.items, self.tf, self.train = food, items, tf, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        image_id, label = self.items[i]
        img = Image.open(self.food / "images" / f"{image_id}.jpg")
        if self.train:
            img.draft("RGB", (256, 256))  # faster JPEG decoding
        return self.tf(img.convert("RGB")), label


def worker(rank, world, job):
    cuda = torch.cuda.device_count() > 0
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(job["port"])
    dist.init_process_group("nccl" if cuda else "gloo", rank=rank, world_size=world)
    device = torch.device(f"cuda:{rank}" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(rank)
    torch.manual_seed(1234 + rank)

    food = Path(job["food"])
    n_workers = 0 if SMOKE else max(2, 4 // world)  # same total CPU for 1 and 2 GPUs
    train_ds = Food(food, job["train"], TRAIN_TF, True)
    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True)
    train_dl = DataLoader(train_ds, BATCH_PER_GPU, sampler=sampler, num_workers=n_workers,
                          pin_memory=cuda, drop_last=True, persistent_workers=n_workers > 0)

    net = models.resnet50(weights=None)
    if job["pretrained"] and not job["resume"]:
        net.load_state_dict(torch.load(job["pretrained"], map_location="cpu"))
    net.fc = nn.Linear(net.fc.in_features, job["num_classes"])
    if job["resume"]:
        net.load_state_dict(torch.load(job["resume"], map_location="cpu")["state_dict"])
    net.to(device)
    model = nn.parallel.DistributedDataParallel(net, device_ids=[rank] if cuda else None)

    head = list(net.fc.parameters())
    body = [p for n, p in net.named_parameters() if not n.startswith("fc.")]
    lrs = [3e-5, 3e-4] if job["resume"] else [3e-4, 3e-3]
    opt = torch.optim.AdamW([{"params": body, "lr": lrs[0]}, {"params": head, "lr": lrs[1]}],
                            weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lrs, total_steps=job["epochs"] * len(train_dl), pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    epoch_seconds = []
    for epoch in range(job["epochs"]):
        sampler.set_epoch(epoch)
        model.train()
        t0 = time.time()
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=cuda):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        dist.barrier()
        epoch_seconds.append(time.time() - t0)
        if rank == 0:
            print(f"[{world} GPU] epoch {epoch + 1}/{job['epochs']} loss={loss.item():.3f} "
                  f"time={epoch_seconds[-1]:.0f}s", flush=True)

    acc = None
    if job["test"]:
        test_ds = Food(food, job["test"], EVAL_TF, False)
        shard = Subset(test_ds, range(rank, len(test_ds), world))  # no duplicated images
        net.eval()
        correct = torch.zeros(1, device=device)
        with torch.no_grad():
            for x, y in DataLoader(shard, BATCH_PER_GPU, num_workers=n_workers):
                correct += (net(x.to(device)).argmax(1).cpu() == y).sum().item()
        dist.all_reduce(correct)
        acc = correct.item() / len(test_ds)

    if rank == 0:
        Path(job["result"]).write_text(json.dumps({"accuracy": acc, "epoch_seconds": epoch_seconds}))
        if job["save"]:
            torch.save({"state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                        "classes": job["classes"], "first_gpus": job["first_gpus"],
                        "first_minutes": 0.0},
                       job["save"], _use_new_zipfile_serialization=False)
    dist.destroy_process_group()


def run(world, **job):
    job["port"] = 29500 + random.randint(0, 400)
    job["result"] = str(Path(tempfile.gettempdir()) / f"result_{job['port']}.json")
    mp.start_processes(worker, args=(world, job), nprocs=world, start_method="fork")
    return json.loads(Path(job["result"]).read_text())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gpus = torch.cuda.device_count()
    print(f"GPU count: {gpus}", flush=True)
    if gpus != 2 and not SMOKE:
        raise SystemExit("Need GPU T4 x2 (push with --accelerator NvidiaTeslaT4)")
    world = gpus if gpus else 2

    food, files = find_inputs()
    classes, train_ids, test_ids = make_split(food)
    for name, ids in (("train", train_ids), ("test", test_ids)):
        print(f"{name}: {len(ids)} sha256={hashlib.sha256(chr(10).join(ids).encode()).hexdigest()}")
    index = {c: i for i, c in enumerate(classes)}
    pair = lambda image_id: (image_id, index[image_id.split("/")[0]])
    train = [pair(i) for i in train_ids]
    test = [pair(i) for i in test_ids]

    resume = str(files["model.pt"][0]) if "model.pt" in files else None
    job = dict(food=str(food), classes=classes, num_classes=len(classes), test=test,
               resume=resume, pretrained=None, save=str(OUT / "model.pt"), first_gpus=world)

    if resume is None:
        print("FIRST RUN: ImageNet weights, training on all of train.txt")
        if BATCH_NAME != "none":
            raise SystemExit("Retrain requested but no model.pt in the checkpoint dataset")
        if not SMOKE:
            weights = models.ResNet50_Weights.IMAGENET1K_V2
            weights.get_state_dict(progress=False)  # download once, before forking
            job["pretrained"] = str(Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name)
        job["train"] = train
        epochs = 1 if SMOKE else 16
        if RUN_BENCHMARK:
            print("Warming the file cache so both benchmark epochs are comparable ...")
            with ThreadPoolExecutor(16) as ex:
                list(ex.map(lambda it: len((food / "images" / f"{it[0]}.jpg").read_bytes()), train))
            bench = dict(job, test=None, save=None, epochs=1)
            one = run(1, **bench)["epoch_seconds"][0]
            two = run(world, **bench)["epoch_seconds"][0]
            print(f"BENCHMARK 1 GPU: {one:.1f}s | {world} GPUs: {two:.1f}s | speedup {one / two:.2f}x")
            if not SMOKE:
                epochs = max(15, min(20, round(55 * 60 / two)))  # aim at about an hour
        print(f"Full training: {epochs} epochs")
        t0 = time.time()
        res = run(world, epochs=epochs, **job)
        minutes = round((time.time() - t0) / 60, 1)
        first_gpus, first_minutes, trained_on = world, minutes, "none"
    else:
        print(f"RETRAIN from {resume} with batch {BATCH_NAME}")
        old = torch.load(resume, map_location="cpu")
        first_gpus, first_minutes = old["first_gpus"], old["first_minutes"]
        matches = [p for p in files.get(f"{BATCH_NAME}.csv", [])
                   if hashlib.sha256(p.read_bytes()).hexdigest() == BATCH_SHA]
        if not matches:
            raise SystemExit(f"{BATCH_NAME}.csv (this exact version) is not mounted; "
                             "the Kaggle batch dataset is stale. Rebuild in Jenkins.")
        banned = set(test_ids)  # never train on test images
        with open(matches[0], newline="", encoding="utf-8-sig") as f:
            batch = [(r["image_id"].strip(), index[r["label"].strip()])
                     for r in csv.DictReader(f) if r["image_id"].strip() not in banned]
        extra = random.Random(MODEL_VERSION).sample(train, min(RETRAIN_EXTRA, len(train)))
        print(f"batch rows: {len(batch)} + train.txt images: {len(extra)}")
        job["train"] = batch + extra
        job["first_gpus"] = first_gpus
        t0 = time.time()
        res = run(world, epochs=RETRAIN_EPOCHS, **job)
        minutes = round((time.time() - t0) / 60, 1)
        trained_on = BATCH_NAME

    # remember the first run's numbers inside the checkpoint
    ck = torch.load(OUT / "model.pt", map_location="cpu")
    ck["first_gpus"], ck["first_minutes"] = first_gpus, first_minutes
    torch.save(ck, OUT / "model.pt", _use_new_zipfile_serialization=False)

    metrics = {"accuracy": round(res["accuracy"], 4), "model_version": MODEL_VERSION,
               "trained_on_batch": trained_on, "gpus": first_gpus,
               "train_minutes": first_minutes, "student_id": STUDENT_ID}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"This run took {minutes} min")
    print("METRICS", json.dumps(metrics))


if __name__ == "__main__":
    main()
