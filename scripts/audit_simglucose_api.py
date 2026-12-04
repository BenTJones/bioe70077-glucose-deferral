import inspect, pathlib
import simglucose
import simglucose.envs as senv

pkg = pathlib.Path(simglucose.__file__).parent
out = pathlib.Path("scratch/upstream_src")
out.mkdir(parents=True, exist_ok=True)

print("py files:")
for p in sorted(pkg.rglob("*.py")):
    print(" ", p.relative_to(pkg))

for rel in ("__init__.py", "envs/__init__.py", "envs/simglucose_gym_env.py",
            "controller/basal_bolus_ctrller.py", "controller/base.py"):
    p = pkg / rel
    if p.exists():
        (out / rel.replace("/", "__")).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
        print("saved", rel)
    else:
        print("missing", rel)

cls = senv.T1DSimGymnaisumEnv
print("init", inspect.signature(cls.__init__))
for m in ("reset", "step"):
    print(m, inspect.signature(getattr(cls, m)))