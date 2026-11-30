import sys, pathlib, platform, inspect
import importlib.metadata as md

import simglucose
import pandas as pd

print("python", sys.version)
print("executable", sys.executable)
print("platform", platform.platform())
print("simglucose", md.version("simglucose"))
pkg = pathlib.Path(simglucose.__file__).parent
print("pkg", pkg)

params = pkg / "params"
print("params files", sorted(p.name for p in params.iterdir()))
df = pd.read_csv(params / "vpatient_params.csv")
print("n patients", len(df))
print(df["Name"].tolist())

ctrl = pkg / "controller" / "basal_bolus_ctrller.py"
print("controller file exists", ctrl.exists())

import simglucose.envs as senv
print("simglucose.envs exports", [n for n in dir(senv) if not n.startswith("_")])

import gymnasium
print("gymnasium", gymnasium.__version__)
print("registered simglucose ids", [k for k in getattr(gymnasium, "registry", {}) if "simglucose" in k])

for name in ("T1DSimGymnasiumEnv", "T1DSimEnv"):
    cls = getattr(senv, name, None)
    if cls is not None:
        print(name, "__init__", inspect.signature(cls.__init__))
        for m in ("reset", "step"):
            if hasattr(cls, m):
                print(name, m, inspect.signature(getattr(cls, m)))