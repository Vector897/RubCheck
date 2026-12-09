"""抽取所有样本的 1000 维特征，存成 npy，供电脑端训练判别式分类器。

用法：python3 extract_feats.py <轮次,逗号分隔>
输出：/root/rubcheck/feats/<轮次>_X.npy  <轮次>_y.npy
"""
import os, sys, time
import numpy as np
from maix import nn, image

ROUNDS = (sys.argv[1] if len(sys.argv) > 1 else "train,train2,test").split(",")
BASE   = "/root/rubcheck/samples"
OUT    = "/root/rubcheck/feats"
NCLS   = 8
os.makedirs(OUT, exist_ok=True)

net = nn.NN("/root/models/mobilenet_v2_no_top.mud")

for r in ROUNDS:
    X, y, names = [], [], []
    t0 = time.time()
    keep = None
    kp = "%s/%s/keep.txt" % (BASE, r)
    if os.path.exists(kp):
        keep = set(open(kp).read().split())
    for c in range(NCLS):
        d = "%s/%s/cls%d" % (BASE, r, c)
        if not os.path.isdir(d):
            continue
        for f in sorted(x for x in os.listdir(d) if x.endswith(".jpg")):
            if keep is not None and "cls%d/%s" % (c, f) not in keep:
                continue
            p = os.path.join(d, f)
            o = net.forward_image(image.load(p), [], [], image.Fit.FIT_COVER)
            v = np.array(o[o.keys()[0]].to_float_list(), dtype=np.float32)
            X.append(v); y.append(c); names.append("cls%d/%s" % (c, f))
    if not X:
        print("skip", r, flush=True); continue
    X = np.stack(X).astype(np.float16); y = np.array(y, dtype=np.int64)
    np.save("%s/%s_X.npy" % (OUT, r), X)
    np.save("%s/%s_y.npy" % (OUT, r), y)
    with open("%s/%s_files.txt" % (OUT, r), "w") as fh:
        fh.write("\n".join(names))
    print("%s  X=%s  y=%s  %.1fs" % (r, X.shape, y.shape, time.time() - t0), flush=True)
print("DONE", flush=True)
