"""Use `python -m research.cli --help` from the Agent Test Lab root."""

import argparse
from pathlib import Path

from .data import CACHE, ROOT, prepare
from .experiment import RUNS, configuration, evaluate, train


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config",type=Path,default=ROOT/"configs/har.json")
    cli.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    tasks = cli.add_subparsers(dest="task",required=True)
    ingest = tasks.add_parser("prepare")
    ingest.add_argument("--archive",type=Path,default=CACHE/"uci-har.zip")
    for task in ("train","evaluate"):
        parser = tasks.add_parser(task)
        parser.add_argument("--channel",choices=("main","restricted","no-message"),default="main")
        parser.add_argument("--seed",type=int,default=17)
        if task=="train":
            parser.add_argument("--resume",action="store_true")
            parser.add_argument("--until-epoch",type=int)
    smoke = tasks.add_parser("smoke")
    smoke.add_argument("--seed",type=int,default=17)
    tasks.add_parser("suite").add_argument("--seed",type=int,action="append")
    tasks.add_parser("export")
    args = cli.parse_args()
    config = configuration(args.config)
    if args.task=="prepare":
        print(prepare(config,args.archive))
    elif args.task=="smoke":
        train(config|{"epochs":1},"main",args.seed,args.device,run_dir=RUNS/"smoke")
    elif args.task=="train":
        if args.until_epoch is not None and not 1<=args.until_epoch<=config["epochs"]:
            cli.error("--until-epoch must be within the configured training budget")
        train(config,args.channel,args.seed,args.device,args.resume,until_epoch=args.until_epoch)
    elif args.task=="evaluate":
        evaluate(config,args.channel,args.seed,args.device)
    elif args.task=="suite":
        for seed in args.seed or config["main_seeds"]:
            for channel in ("main","restricted","no-message"):
                train(config,channel,seed,args.device,resume=True)
            for channel in ("main","restricted"):
                evaluate(config,channel,seed,args.device)
    else:
        from .export import publish
        publish(config)


if __name__=="__main__":
    main()
