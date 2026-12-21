"""Freeze an exact completed-epoch PNAP checkpoint without interrupting training."""

import argparse
import time

from common import RUN, read, sha, write
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epoch", type=int, required=True)
    args = parser.parse_args()
    source = RUN/"whitebox"
    while True:
        path = source/"training_state.pt"
        if path.exists():
            state = torch.load(path, map_location="cpu", weights_only=False)
            completed = state["epoch"]+1
            if args.epoch == 0:
                args.epoch = completed
            output = RUN/f"interim_e{args.epoch:03d}"
            output.mkdir(parents=True, exist_ok=True)
            if completed > args.epoch:
                raise RuntimeError(f"Requested epoch {args.epoch} already passed; current={completed}")
            if completed == args.epoch:
                assert state["steps"] == args.epoch*77
                for name in ["best", "final"]:
                    path = source/"patches"/(name+".pt")
                    patch = torch.load(path, map_location="cpu", weights_only=False)
                    assert patch["epoch"] <= args.epoch
                    if name == "final":
                        assert patch["epoch"] == args.epoch and patch["steps"] == args.epoch*77
                    target = output/"patches"/(name+".pt")
                    target.parent.mkdir(exist_ok=True)
                    torch.save(patch, target)
                write(output/"snapshot.json", {"passed": True, "training_epochs": args.epoch,
                                               "training_steps": args.epoch*77, "formal_training_complete": False,
                                               "selection": "best from completed epochs by training loss; final at requested epoch",
                                               "best_sha256": sha(output/"patches/best.pt"),
                                               "final_sha256": sha(output/"patches/final.pt")})
                print(output, flush=True)
                return
        time.sleep(2)


if __name__ == "__main__":
    main()
