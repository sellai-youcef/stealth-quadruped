"""Print training curves: curves.py RUN_DIR [filter ...]"""
import sys, glob
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as EA
e = EA(sys.argv[1], size_guidance={"scalars": 0}); e.Reload(); keys = sys.argv[2:]
for t in e.Tags()["scalars"]:
    if t.endswith("/time") or (keys and not any(k in t for k in keys)): continue
    s = e.Scalars(t); k = max(1, len(s) // 12)
    print("%-44s last it %4d: %s" % (t[-44:], s[-1].step, " ".join("%.3g" % (sum(x.value for x in s[i:i+k]) / len(s[i:i+k])) for i in range(0, len(s), k))))
