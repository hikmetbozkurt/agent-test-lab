"""Official UCI HAR ingestion, normalization, and deterministic matching episodes."""

from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import torch

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
MODALITIES = ("total_acc", "body_gyro")
ACTIVITIES = ("Walking", "Walking upstairs", "Walking downstairs", "Sitting", "Standing", "Laying")
ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
DATA = CACHE / "har.npz"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def json_write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def fetch_archive(path):
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    with urlopen(URL, timeout=45) as response, temporary.open("wb") as out:
        while chunk := response.read(1024 * 1024):
            out.write(chunk)
    temporary.replace(path)


def original_tables(path):
    partition = {}
    with ZipFile(path) as outer:
        nested = next((n for n in outer.namelist() if n.lower().endswith(".zip")), None)
        with (ZipFile(BytesIO(outer.read(nested))) if nested else ZipFile(path)) as archive:
            names = archive.namelist()

            def read(suffix, dtype):
                name = next(n for n in names if n.replace("\\", "/").endswith(suffix))
                return np.loadtxt(BytesIO(archive.read(name)), dtype=dtype)

            for split, expected in (("train", 7352), ("test", 2947)):
                subject = read(f"{split}/subject_{split}.txt", np.int16)
                activity = read(f"{split}/y_{split}.txt", np.int16) - 1
                signals = np.stack([
                    np.stack([read(f"{split}/Inertial Signals/{modality}_{axis}_{split}.txt", np.float32)
                              for axis in "xyz"], axis=1) for modality in MODALITIES
                ], axis=1)
                assert signals.shape == (expected, 2, 3, 128)
                assert subject.shape == activity.shape == (expected,) and np.isfinite(signals).all()
                assert np.unique(activity).tolist() == list(range(6))
                partition[split] = (signals, subject, activity)
    return partition


def nonoverlapping(signals, subjects):
    # Source windows advance by 64 samples. Alternating within each subject removes
    # adjacent windows even if recording starts are not annotated.
    used = defaultdict(set)
    offsets = defaultdict(int)
    keep = []
    repeat = 0
    for i, (window, subject) in enumerate(zip(signals, subjects)):
        offsets[subject] += 1
        if offsets[subject] % 2 == 0:
            continue
        # Also exclude exact duplicates or exact shared 64-step halves anywhere in the partition.
        halves = {sha256(window[..., start:start+64].tobytes()).digest() for start in (0,64)}
        if used[0] & halves:
            repeat += 1
            continue
        used[0].update(halves)
        keep.append(i)
    return np.asarray(keep), repeat


def prepare(config, archive, output=DATA):
    fetch_archive(archive)
    partition = original_tables(archive)
    assert not set(partition["train"][1]) & set(partition["test"][1])
    fields = defaultdict(list)
    dropped = {}
    validation = np.asarray(config["validation_subjects"])
    for source in ("train", "test"):
        signals, subject, activity = partition[source]
        keep, collisions = nonoverlapping(signals, subject)
        split = np.where(np.isin(subject[keep], validation), 1, 0) if source=="train" else np.full(len(keep), 2)
        for key, value in (("signals",signals[keep]),("subjects",subject[keep]),("activities",activity[keep]),
                           ("splits",split),("row",keep+1)):
            fields[key].append(value)
        dropped[source] = {"original":len(subject),"retained":len(keep),"exact_half_conflicts":collisions}
    data = {k:np.concatenate(v) for k,v in fields.items()}
    split = data["splits"]
    memberships = [set(data["subjects"][split==i]) for i in range(3)]
    assert not any(memberships[i] & memberships[j] for i,j in ((0,1),(0,2),(1,2)))
    train_signals = data["signals"][split==0]
    mean = train_signals.mean(axis=(0,3),dtype=np.float64).astype(np.float32)
    scale = train_signals.std(axis=(0,3),dtype=np.float64).astype(np.float32)
    signals = data["signals"]
    signals -= mean[None,:,:,None]
    signals /= scale[None,:,:,None]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output,**data)
    meta = {"archive_sha256":digest(archive),"prepared_sha256":digest(output),"source_url":URL,
            "sampling_hz":50,"window_steps":128,"modalities":list(MODALITIES),"partitions":dropped,
            "subjects":{k:sorted(map(int,s)) for k,s in zip(("train","val","test"),memberships)},
            "counts":{k:int((split==i).sum()) for i,k in enumerate(("train","val","test"))},
            "mean":mean.tolist(),"std":scale.tolist()}
    json_write(output.with_suffix(".json"),meta)
    return meta


class MatchingData:
    def __init__(self, path=DATA, device="cpu"):
        arrays = np.load(path)
        for key in ("subjects","activities","splits","row"):
            setattr(self,key,arrays[key])
        self.signals = torch.from_numpy(arrays["signals"]).to(device)
        self.device = device
        self.groups = {}
        for subject in np.unique(self.subjects):
            self.groups[int(subject)] = {
                int(label):np.flatnonzero((self.subjects==subject)&(self.activities==label))
                for label in np.unique(self.activities[self.subjects==subject])
            }

    def episodes(self, split, hard, seed):
        rng = np.random.default_rng(seed)
        targets = np.flatnonzero(self.splits==split)
        rng.shuffle(targets)
        slots = np.arange(len(targets))%4
        rng.shuffle(slots)
        candidates = np.empty((len(targets),4), dtype=np.int64)
        for i,target in enumerate(targets):
            person,label = self.subjects[target],self.activities[target]
            by_label = self.groups[person]
            if hard:
                options = by_label[label]
                distractors = rng.choice(options[options!=target],3,replace=False)
            else:
                labels = rng.choice([other for other in sorted(by_label) if other!=label],3,replace=False)
                distractors = [rng.choice(by_label[other]) for other in labels]
            candidates[i] = np.insert(distractors,slots[i],target)
        return targets,candidates,slots

    def input(self, rows, modality):
        indexes = torch.from_numpy(np.ascontiguousarray(rows,dtype=np.int64))
        return self.signals[indexes.to(self.device),modality]
