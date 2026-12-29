"""Check a Strata control JSON or prepare an isolated local benchmark arm."""

import argparse
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ROOT / "profiles/rtx4070-12gb"


def validate(rule, cfg):
    exe = Path(cfg["exe"])
    if (
        cfg["model_name"] != rule["model_name"]
        or exe.name != rule["executable"]
        or rule.get("package", "") not in str(exe)
    ):
        raise ValueError("incompatible model or executable")
    args = {arg.split("=", 1)[0] for arg in cfg["args"]}
    bad = (set(rule.get("required_args", [])) - args) | (
        args & set(rule.get("forbidden_args", []))
    )
    bad.update(k for k in rule.get("required_fields", []) if not cfg.get(k))
    env = {**os.environ, **cfg.get("env", {})}
    bad.update(k for k, v in rule.get("required_env", {}).items() if env.get(k) != v)
    bad.update(k for k in rule.get("forbidden_env", []) if env.get(k, "0") != "0")
    if bad:
        raise ValueError("check " + ", ".join(sorted(bad)))


def prepare(rule, cfg, folder, candidate, experiment=None):
    validate(rule, cfg)
    if candidate:
        if not rule["target"]:
            raise ValueError("external package only")
        exe = ROOT / rule["target"]
        if not os.access(exe, os.X_OK):
            raise ValueError(f"build {exe} first")
        cfg.update(exe=str(exe), cwd=str(exe.parent))
    if experiment:
        cfg.setdefault("env", {}).update(rule["experiments"][experiment])
    folder.mkdir()
    args = cfg["args"]
    for i, arg in enumerate(args):
        if arg.split("=", 1)[0] == "--expert-profile":
            path = folder / f"experts-{i}.bin"
            source = Path(arg.split("=", 1)[1] if "=" in arg else args[i + 1])
            if not source.is_absolute():
                raise ValueError("expected an absolute expert profile path")
            if source.exists():
                shutil.copyfile(source, path)
            if "=" in arg:
                args[i] = "--expert-profile=" + str(path)
            else:
                args[i + 1] = str(path)
    cfg.update(
        log=str(folder / "engine.log"),
        port=18089,
        allowed_hosts=["127.0.0.1", "localhost"],
    )
    with (folder / "engine.json").open("x") as output:
        json.dump(cfg, output, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "profile",
        choices=sorted(p.stem for p in PROFILES.glob("*.json") if p.stem != "common"),
    )
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--arm", type=Path, help="new directory for private control JSON"
    )
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument("--experiment")
    opts = parser.parse_args()
    rule = json.loads((PROFILES / (opts.profile + ".json")).read_text())
    cfg = json.loads(opts.config.read_text())
    if opts.arm:
        prepare(rule, cfg, opts.arm.resolve(), opts.candidate, opts.experiment)
    elif opts.candidate or opts.experiment:
        parser.error("specify --arm for a benchmark")
    else:
        validate(rule, cfg)
        print(opts.profile, "compatible")
