"""Train, resume, and evaluate the two-role experiment."""

import csv
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .data import DATA, ROOT, MatchingData, digest, json_write
from .models import Team

RUNS = ROOT/"runs"
DIRECTIONS = ("acc-to-gyro","gyro-to-acc")
DIFFICULTIES = ("easy","hard")


def setup(config,seed,device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.set_num_threads(config["cpu_threads"])
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    selected = "cuda" if device=="auto" and torch.cuda.is_available() else "cpu" if device=="auto" else device
    if selected=="cpu":
        # The portable convolution path also avoids oneDNN backward crashes in the Windows 2.4 CPU build.
        torch.backends.mkldnn.enabled = False
    return selected


def atomic_save(value,path):
    temporary = path.with_suffix(".tmp")
    torch.save(value,temporary)
    temporary.replace(path)


def pool(data,split,episode_seed):
    return [data.episodes(split,hard,episode_seed+split*1000+i*19) for i,hard in enumerate((False,True))]


def score_batches(team,data,rows,direction,enabled):
    target,candidates,_ = rows
    sender,receiver = team[direction],team[1-direction]
    for start in range(0,len(target),256):
        take = slice(start,start+256)
        candidate = receiver.encode(data.input(candidates[take],1-direction))
        if enabled:
            _,ids = sender.emit(sender.encode(data.input(target[take],direction)))
        else:
            ids = None
        yield candidate,ids


@torch.inference_mode()
def validation(team,data,episodes,enabled):
    team.eval()
    hit = count = total_loss = 0.
    for direction in (0,1):
        for rows in episodes:
            start = 0
            for encoded,ids in score_batches(team,data,rows,direction,enabled):
                n = len(encoded)
                truth = torch.tensor(rows[2][start:start+n].tolist(),device=data.device)
                tokens = F.one_hot(ids,team[direction].vocabulary).float() if enabled else None
                logits = team[1-direction].choose(encoded,tokens)
                total_loss += F.cross_entropy(logits,truth,reduction="sum").item()
                hit += (logits.argmax(1)==truth).sum().item()
                count += n
                start += n
    return total_loss/count,hit/count


def train(config,channel,seed,device="auto",resume=False,run_dir=None,until_epoch=None):
    device = setup(config,seed,device)
    mode = channel if channel!="no-message" else "main"
    vocabulary,length = config["channels"][mode]
    target = run_dir or RUNS/f"{channel}-{seed}"
    target.mkdir(parents=True,exist_ok=True)
    signature = {"channel":channel,"vocabulary":vocabulary,"length":length,"seed":seed,"config":config,
                 "prepared_sha256":digest(DATA),"device":device,"torch":str(torch.__version__)}
    model = Team(vocabulary,length).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=config["lr"])
    earliest,best_score,best_epoch,records = 0,-1.,0,[]
    last = target/"last.pt"
    if last.exists():
        if not resume:
            raise FileExistsError(f"{last} exists. Use --resume to continue.")
        saved = torch.load(last,map_location="cpu",weights_only=True)
        if saved["signature"]!=signature:
            raise ValueError("Run configuration, data or device differs from the checkpoint")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.random.set_rng_state(saved["rng"])
        if device=="cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        earliest,best_score,best_epoch,records = saved["epoch"],saved["best_score"],saved["best_epoch"],saved["records"]
    json_write(target/"run.json",signature)
    data = MatchingData(device=device)
    enabled = channel!="no-message"
    valid_episodes = pool(data,1,config["episode_seed"])
    for epoch in range(earliest,min(until_epoch or config["epochs"],config["epochs"])):
        if epoch-best_epoch>=config["patience"] and records:
            break
        started = perf_counter()
        model.train()
        rng = np.random.default_rng(seed*1009+epoch)
        turns = [data.episodes(0,hard,int(rng.integers(2**31))) for hard in (False,True)]
        target_rows,candidates,truth = (np.concatenate(arrays) for arrays in zip(*turns))
        order = rng.permutation(len(truth))
        loss_sum = correct = count = 0.
        tau = max(.55,1.25-epoch*.06)
        for offset in range(0,len(order),config["batch_size"]):
            batch = order[offset:offset+config["batch_size"]]
            y = torch.tensor(truth[batch].tolist(),device=device)
            errors = []
            optimizer.zero_grad(set_to_none=True)
            for direction in (0,1):
                x = data.input(target_rows[batch],direction)
                z = data.input(candidates[batch],1-direction)
                logits = model.scores(x,z,direction,tau,enabled)
                errors.append(F.cross_entropy(logits,y))
                correct += (logits.argmax(1)==y).sum().item()
            loss = (errors[0]+errors[1])/2
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in {channel}/{seed}, epoch {epoch+1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step()
            loss_sum += loss.item()*2*len(batch)
            count += 2*len(batch)
        val_loss,val_accuracy = validation(model,data,valid_episodes,enabled)
        row = {"epoch":epoch+1,"train_loss":loss_sum/count,"train_accuracy":correct/count,
               "val_loss":val_loss,"val_accuracy":val_accuracy,"temperature":tau,
               "seconds":round(perf_counter()-started,3)}
        records.append(row)
        if val_accuracy>best_score:
            best_score,best_epoch = val_accuracy,epoch+1
            atomic_save({"model":model.state_dict(),"signature":signature,"epoch":epoch+1},target/"best.pt")
        atomic_save({"model":model.state_dict(),"optimizer":optimizer.state_dict(),"signature":signature,
                     "epoch":epoch+1,"best_score":best_score,"best_epoch":best_epoch,"records":records,
                     "rng":torch.random.get_rng_state(),
                     "cuda_rng":torch.cuda.get_rng_state_all() if device=="cuda" else []},last)
        print(f"{channel} seed={seed}: {row}",flush=True)
    with (target/"learning.csv").open("w",newline="",encoding="utf-8") as out:
        writer = csv.DictWriter(out,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    json_write(target/"status.json",{"epochs":len(records),"best_epoch":best_epoch,"best_val_accuracy":best_score,
                                    "checkpoint_sha256":digest(target/"best.pt")})


def load_model(path,device):
    checkpoint = torch.load(path,map_location=device,weights_only=True)
    args = checkpoint["signature"]
    if args["prepared_sha256"]!=digest(DATA):
        raise ValueError(f"Prepared dataset does not match {path}")
    model = Team(args["vocabulary"],args["length"]).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


@torch.inference_mode()
def evaluate(config,channel,seed,device="auto"):
    device = setup(config,seed,device)
    data = MatchingData(device=device)
    target = RUNS/f"{channel}-{seed}"
    checkpoint = target/"best.pt"
    model = load_model(checkpoint,device)
    no_message = load_model(RUNS/f"no-message-{seed}"/"best.pt",device) if channel!="no-message" else model
    vocabulary,length = model[0].vocabulary,model[0].length
    rows_out, controls_out = {}, {}
    for direction,label in enumerate(DIRECTIONS):
        for difficulty,rows in zip(DIFFICULTIES,pool(data,2,config["episode_seed"])):
            index = f"{direction}-{difficulty}"
            targets,candidates,truth = rows
            rows_out[f"{index}-targets"],rows_out[f"{index}-candidates"],rows_out[f"{index}-truth"] = rows
            batches = list(score_batches(model,data,rows,direction,True))
            features = torch.cat([encoded for encoded,_ in batches])
            tokens = torch.cat([ids for _,ids in batches])
            tokens_np = np.asarray(tokens.tolist())
            rows_out[f"{index}-tokens"] = tokens_np
            rng = np.random.default_rng(config["episode_seed"]+3721+direction*11+(difficulty=="hard")*31)
            receiver = model[1-direction]

            def score(ids):
                return receiver.choose(features,F.one_hot(ids,vocabulary).float())

            logits = score(tokens)
            prediction = np.asarray(logits.argmax(1).tolist())
            rows_out[f"{index}-prediction"] = prediction
            rows_out[f"{index}-scores"] = np.asarray(logits.softmax(-1).tolist(),dtype=np.float32)
            controls_out[f"{index}-learned"] = (prediction==truth).astype(float)

            def array(t):
                return torch.tensor(t.tolist(),device=device)

            trials = {name:[] for name in ("random","shuffle","within_subject_shuffle","corrupt")}
            for _ in range(config["control_replicates"]):
                order = rng.permutation(len(tokens_np))
                within = np.arange(len(tokens_np))
                subjects = data.subjects[targets]
                for subject in np.unique(subjects):
                    ids = np.flatnonzero(subjects==subject)
                    within[ids] = rng.permutation(ids)
                corrupt = tokens_np.copy()
                slot = rng.integers(length,size=len(tokens_np))
                ix = np.arange(len(tokens_np))
                corrupt[ix,slot] = (corrupt[ix,slot]+rng.integers(1,vocabulary,size=len(ix)))%vocabulary
                for name,ids in (("random",rng.integers(vocabulary,size=tokens_np.shape)),("shuffle",tokens_np[order]),
                                 ("within_subject_shuffle",tokens_np[within]),("corrupt",corrupt)):
                    trials[name].append(np.asarray(score(array(ids)).argmax(1).tolist())==truth)
            for name,values in trials.items():
                controls_out[f"{index}-{name}"] = np.mean(values,axis=0)
            no = torch.cat([no_message[1-direction].choose(x,None)
                            for x,_ in score_batches(no_message,data,rows,direction,False)])
            controls_out[f"{index}-no_message"] = (np.asarray(no.argmax(1).tolist())==truth).astype(float)
            print(channel,seed,label,difficulty,
                  {name:round(float(val.mean()),4) for name,val in controls_out.items() if name.startswith(index)},flush=True)
    np.savez_compressed(target/"heldout.npz",**rows_out,**controls_out)
    json_write(target/"evaluation.json",{"checkpoint_sha256":digest(checkpoint),
               "no_message_sha256":digest(RUNS/f"no-message-{seed}"/"best.pt"),
               "episode_seed":config["episode_seed"],"control_replicates":config["control_replicates"],
               "artifact_sha256":digest(target/"heldout.npz")})


def configuration(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
