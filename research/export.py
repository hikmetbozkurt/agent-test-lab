"""Publish measured tables, figures and a validated replay of held-out predictions."""

import csv
import json
from collections import Counter
from itertools import product
from math import log2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import ACTIVITIES, DATA, ROOT, digest, json_write
from .experiment import DIRECTIONS, DIFFICULTIES, RUNS

RESULTS = ROOT/"results"
WEB = ROOT.parent/"web/public"
CONTROLS = ("learned","no_message","random","shuffle","within_subject_shuffle","corrupt")
GROUPS = [(d,h) for d,h in product(range(2),DIFFICULTIES)]


def table(path,rows):
    with path.open("w",newline="",encoding="utf-8") as out:
        writer = csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def study_rows(config,data):
    metrics, subjects, messages, confusion, provenance = [],[],[],[],[]
    for channel,seed in product(config["channels"],config["main_seeds"]):
        run = RUNS/f"{channel}-{seed}"
        vocabulary,length = config["channels"][channel]
        with np.load(run/"heldout.npz") as held:
            for direction,hardness in GROUPS:
                key = f"{direction}-{hardness}"
                target,candidate,y,pred,token = (held[f"{key}-{name}"] for name in
                                                ("targets","candidates","truth","prediction","tokens"))
                person = data["subjects"][target]
                block = {"channel":channel,"seed":seed,"direction":DIRECTIONS[direction],
                         "distractors":hardness,"examples":len(y)}
                for mode in CONTROLS:
                    values = held[f"{key}-{mode}"]
                    metrics.append(block|{"condition":mode,"accuracy":float(values.mean())})
                    for subject in np.unique(person):
                        keep = person==subject
                        subjects.append(block|{"condition":mode,"subject":int(subject),
                                               "examples":int(keep.sum()),"accuracy":float(values[keep].mean())})
                sequence = Counter(map(tuple,token.tolist()))
                entropy = -sum((count/len(token))*log2(count/len(token)) for count in sequence.values())
                symbol_count = np.bincount(token.ravel(),minlength=vocabulary)
                messages.append(block|{"message_length":length,"vocabulary":vocabulary,
                                       "vocabulary_used":int(np.count_nonzero(symbol_count)),
                                       "unique_messages":len(sequence),"message_entropy_bits":entropy,
                                       "symbol_counts":symbol_count.tolist(),
                                       "counts_by_position":[np.bincount(t,minlength=vocabulary).tolist() for t in token.T]})
                for name,x,z,count in (
                    ("candidate_slot",y,pred,4),
                    ("activity",data["activities"][target],data["activities"][candidate[np.arange(len(pred)),pred]],6),
                ):
                    matrix = np.zeros((count,count),dtype=int)
                    np.add.at(matrix,(x,z),1)
                    confusion.append(block|{"type":name,"counts":matrix.tolist()})
        provenance.append({"channel":channel,"seed":seed,
                           "run":json.loads((run/"run.json").read_text()),
                           "training":json.loads((run/"status.json").read_text()),
                           "evaluation":json.loads((run/"evaluation.json").read_text()),
                           "no_message_training":json.loads((RUNS/f"no-message-{seed}"/"status.json").read_text())})
    return metrics,subjects,messages,confusion,provenance


def summarize(config,by_subject):
    rows = []
    rng = np.random.default_rng(21680)
    for channel in config["channels"]:
        for axis,selection in [("all",None),*(("direction",d) for d in DIRECTIONS),
                              *(("distractors",h) for h in DIFFICULTIES)]:
            match = [r for r in by_subject if r["channel"]==channel and
                     (selection is None or r[axis]==selection)]
            keys = sorted({r["subject"] for r in match})
            seeds = config["main_seeds"]
            masks = {}
            for mode in CONTROLS:
                masks[mode] = np.array([
                    [np.mean([r["accuracy"] for r in match if r["condition"]==mode and r["subject"]==p and r["seed"]==s])
                     for p in keys] for s in seeds
                ])
            reps = config["bootstrap_replicates"]
            seeded = rng.integers(len(seeds),size=(reps,len(seeds),1))
            people = rng.integers(len(keys),size=(reps,1,len(keys)))
            for mode in CONTROLS:
                value = masks[mode]
                residual = masks["learned"]-value
                simulated = residual[seeded,people].mean(axis=(1,2))
                rows.append({"channel":channel,"group":selection or "all","condition":mode,
                             "accuracy_subject_macro":float(value.mean()),
                             "seed_sd":float(value.mean(axis=1).std(ddof=1)),
                             "learned_minus_condition":float(residual.mean()),
                             "difference_ci_low":float(np.quantile(simulated,.025)),
                             "difference_ci_high":float(np.quantile(simulated,.975)),
                             "participants":len(keys),"seeds":len(seeds)})
    return rows


def plots(config,messages):
    fig,axs = plt.subplots(1,2,figsize=(9.2,3.5),layout="constrained")
    for channel, color in (("main","#087c91"),("restricted","#b16324"),("no-message","#696265")):
        for i,seed in enumerate(config["main_seeds"]):
            data = np.genfromtxt(RUNS/f"{channel}-{seed}"/"learning.csv",delimiter=",",names=True)
            for ax,field in zip(axs,("val_accuracy","val_loss")):
                ax.plot(data["epoch"],data[field],color=color,alpha=.75,label=channel if i==0 else None)
    axs[0].axhline(.25,color="#777",linestyle=":",label="25% chance")
    axs[0].set(ylabel="Accuracy",title="Validation accuracy")
    axs[1].set(ylabel="Cross-entropy",title="Validation loss")
    for ax in axs:
        ax.set(xlabel="Epoch")
        ax.legend(fontsize=8,frameon=False)
    fig.savefig(RESULTS/"learning-curves.png",dpi=175)
    plt.close(fig)
    fig,axs = plt.subplots(2,2,figsize=(9.2,6),layout="constrained")
    for ax,(channel,direction) in zip(axs.flat,product(config["channels"],DIRECTIONS)):
        values = np.array([row["symbol_counts"] for row in messages if row["channel"]==channel and
                           row["direction"]==direction]).sum(axis=0)
        ax.bar(np.arange(len(values)),values / values.sum(),color="#087c91" if channel=="main" else "#b16324")
        ax.set(title=f"{channel} · {direction}",xlabel="Token ID",ylabel="Held-out fraction",xticks=np.arange(len(values)))
    fig.savefig(RESULTS/"symbol-frequency.png",dpi=175)
    plt.close(fig)


def publish_replay(config,data,metrics):
    seed = config["main_seeds"][0]
    run_id = f"har-main-{seed}"
    run = RUNS/f"main-{seed}"
    sources = json.loads((run/"evaluation.json").read_text())
    anchors = {}
    for address,number in (("sender","01"),("receiver","02")):
        path = WEB/f"assets/agent_{number}/agent_{number}.graph.json"
        graph = json.loads(path.read_text())
        anchors[address] = {"name":graph["anchor"]["name"],"nodeId":graph["nodes"][graph["anchor"]["node"]][0]}
    episodes = []
    with np.load(run/"heldout.npz") as held:
        for direction,hardness in GROUPS:
            key = f"{direction}-{hardness}"
            rows, candidates, truth, pred, tokens, scores = (
                held[f"{key}-{name}"] for name in ("targets","candidates","truth","prediction","tokens","scores"))
            roles = ("sender","receiver") if direction==0 else ("receiver","sender")
            good = np.flatnonzero(truth==pred)[:2]
            bad = np.flatnonzero(truth!=pred)[:2]
            for i in (*good,*bad):
                identity = f"{key}-r{int(data['row'][rows[i]])}"
                options = [{"id":f"test-window-{int(data['row'][j])}","activity":ACTIVITIES[data["activities"][j]]}
                           for j in candidates[i]]
                assert len({v["id"] for v in options})==4
                episodes.append({"id":identity,"participant":int(data["subjects"][rows[i]]),
                                 "difficulty":hardness,"candidates":options,"correctIndex":int(truth[i]),
                                 "predictedIndex":int(pred[i]),"confidence":float(scores[i,pred[i]]),
                                 "outcome":"success" if truth[i]==pred[i] else "failure",
                                 "event":{"id":identity,"timestamp":0,"duration":4,
                                          "sourceAgentId":roles[0],"targetAgentId":roles[1],
                                          "sourceRegion":"temple","targetRegion":"cheek","tokenIds":tokens[i].tolist()}})
    def result(mode):
        return float(np.mean([r["accuracy"] for r in metrics if r["channel"]=="main" and r["seed"]==seed and
                              r["condition"]==mode]))
    payload = {"schemaVersion":1,"experiment":"har-cross-modal","runId":run_id,
               "provenance":{"kind":"recorded","split":"official-test","seed":seed,
                             "checkpointId":"sha256:"+sources["checkpoint_sha256"],
                             "artifactDigest":"sha256:"+sources["artifact_sha256"]},
               "config":dict(zip(("vocabularySize","messageLength"),config["channels"]["main"])),
               "metrics":{"learned":result("learned"),"noMessage":result("no_message"),
                          "random":result("random"),"shuffled":result("shuffle"),
                          "episodes":sum(r["examples"] for r in metrics if r["channel"]=="main" and r["seed"]==seed and
                                         r["condition"]=="learned")},
               "anchors":anchors,"episodes":episodes}
    json_write(WEB/"research/har-replay.json",payload)


def publish(config):
    RESULTS.mkdir(parents=True,exist_ok=True)
    with np.load(DATA) as data:
        metrics,subjects,messages,confusion,provenance = study_rows(config,data)
        result = summarize(config,subjects)
        table(RESULTS/"accuracy.csv",metrics)
        table(RESULTS/"participant-accuracy.csv",subjects)
        table(RESULTS/"paired-effects.csv",result)
        json_write(RESULTS/"analysis.json",{"source":json.loads(DATA.with_suffix(".json").read_text()),
                                          "protocol_source_sha256":{f.name:digest(f) for f in sorted(ROOT.glob("*.py"))},
                                          "bootstrap_replicates":config["bootstrap_replicates"],"effects":result,
                                          "confusion":confusion,"symbols":messages,"runs":provenance})
        table(RESULTS/"learning.csv",[
            {"channel":channel,"seed":seed,**row}
            for channel,seed in product((*config["channels"],"no-message"),config["main_seeds"])
            for row in learning_rows(RUNS/f"{channel}-{seed}"/"learning.csv")
        ])
        plots(config,messages)
        publish_replay(config,data,metrics)


def learning_rows(path):
    with path.open(newline="",encoding="utf-8") as source:
        yield from csv.DictReader(source)
