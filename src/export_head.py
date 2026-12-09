# -*- coding: utf-8 -*-
"""把 StandardScaler + LDA 折叠成一个线性层，导出成 npz 给板子用。

为什么可以这样：特征是板上 NPU 跑冻结 MobileNetV2 得到的 1000 维向量，
分类头只是 1000->8 的线性变换。标准化也是线性的，所以两者能合并成一个矩阵。

    scores = ((x - mean) / scale) @ coef.T + intercept
           = x @ W + b,   W = (coef / scale).T,  b = intercept - (mean/scale) @ coef.T

于是板上只要一次 1000x8 的矩阵乘，用 numpy 就够了 ——
**不需要 Pulsar2，不需要 MaixHub 转换，没有任何工具链风险。**
"""
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

D = r"D:/RubCheck/data/feats/feats"
TR = "train_c_aug"
NAMES = ["NOHAND", "PALM", "BACKHAND", "INTERLACE", "KNUCKLE", "THUMB", "TIPS", "OTHER"]


def load(r):
    return (np.load("%s/%s_X.npy" % (D, r)).astype(np.float32),
            np.load("%s/%s_y.npy" % (D, r)))


Xtr, ytr = load(TR)
sc = StandardScaler().fit(Xtr)
lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc.transform(Xtr), ytr)

W = (lda.coef_ / sc.scale_).T.astype(np.float32)                      # (1000, 8)
b = (lda.intercept_ - (sc.mean_ / sc.scale_) @ lda.coef_.T).astype(np.float32)
print("W", W.shape, " b", b.shape)

# 验证折叠没出错：和 sklearn 的预测必须完全一致
for te in ("test_c", "test_n"):
    Xte, yte = load(te)
    ref = lda.predict(sc.transform(Xte))
    ours = (Xte @ W + b).argmax(1)
    same = (ref == ours).mean()
    print("%-7s 折叠一致率 %.4f   准确率 %.1f%%" % (te, same, 100 * (ours == yte).mean()))
    assert same == 1.0, "折叠有误"

np.savez("D:/RubCheck/data/head_lda.npz", W=W, b=b, names=np.array(NAMES))
print("已导出 D:/RubCheck/data/head_lda.npz  共 %d 个参数，约 %.0f KB"
      % (W.size + b.size, (W.nbytes + b.nbytes) / 1024.0))
