"""Check tie boundaries, rejection rules and target selection inside slurm_py.sh."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval_r27 import Truth, evaluate, metrics, validate
from summarize_r27 import fastest

with tempfile.TemporaryDirectory() as name:
    folder = Path(name)
    x = np.arange(52, dtype=np.float32)
    x[50] = -49
    x.tofile(folder/"base.bin")
    np.zeros(100, np.float32).tofile(folder/"queries.bin")
    gt = np.empty((100, 50), dtype=[("d", "<f4"), ("i", "<u4")])
    gt["d"] = gt["i"] = np.arange(50)
    gt.tofile(folder/"ground_truth.bin")
    (folder/"metadata.json").write_text(json.dumps(dict(num_points_in_base=52, num_dimensions=1,
                                                       num_queries=100, k=50)))
    truth = Truth(folder, Path("out/r27/bin/score.so"))
    h = dict(method="test", source_commit="test", setting={"k": 50}, dataset="test", k=50,
             threads=1, build_s=0, index_bytes=0, peak_rss_bytes=100, index_storage="memory",
             physical_cpus=list(range(8)), cpus=[0], smt_siblings_used=False)
    rows = [dict(qid=i, ids=list(range(50)), ms=i+1) for i in range(100)]
    rows[0]["ids"][-1] = 50
    rows[1]["ids"][-1] = 51
    validate(h, rows, 52)
    evaluate([(None, h, rows)], truth, True)
    evaluate([(None, h, rows)], truth)
    stats = metrics(rows)
    assert stats["recall"] == .9996 and stats["recall_t"] == .9998
    assert stats["exact"] == .98 and stats["below_099_t"] == .01
    assert stats["median_ms"] == 50.5 and stats["p95_ms"] == 95 and stats["p99_ms"] == 99
    for bad in (list(range(49)), [0]*50, [*range(49), -1], [*range(49), 52]):
        try:
            validate(h, [{**rows[0], "ids": bad}, *rows[1:]], 52)
        except ValueError:
            pass
        else:
            raise RuntimeError("rejected IDs accepted")
    runs = [dict(stats, file="a"), dict(stats, file="b", ms=1, exact=.90, recall=.99)]
    assert fastest(runs, .99, 0)["file"] == "b"
    assert fastest(runs, .99, .95)["file"] == "a"
    assert fastest(runs, .9997, .99, ties=True)["file"] == "b"
    assert fastest(runs, 1, 0) is None
    print("PASS tie boundary, exact shares, ID rejection, latency and thresholds")
