# -*- coding: utf-8 -*-
"""电脑端：在板上抽好的 1000 维特征上训练判别式分类头。

三个对照：
  train_c     -> test_c   干净标签、同协议同场景，这是上限
  train_c_aug -> test_c   增强有没有用
  train_c_aug -> test_n   约束训练能不能迁移到真实洗手动作

每个都同时报 8 类和把第 4、6 步合并后的 7 类两套数字 ——
那两步的判别性接触面被双手包住，外部相机原则上拍不到。
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix

D = r"D:/RubCheck/data/feats/feats"
NAMES = ["NOHAND", "PALM", "BACKHAND", "INTERLACE", "KNUCKLE", "THUMB", "TIPS", "OTHER"]
MERGE = {6: 4}          # 第 6 步并入第 4 步


def load(r):
    X = np.load("%s/%s_X.npy" % (D, r)).astype(np.float32)
    y = np.load("%s/%s_y.npy" % (D, r))
    return X, y


def merged(y):
    return np.array([MERGE.get(v, v) for v in y])


def nn1(Xtr, ytr, Xte, chunk=256):
    out = np.empty(len(Xte), dtype=np.int64)
    tn = (Xtr ** 2).sum(1)
    for i in range(0, len(Xte), chunk):
        B = Xte[i:i + chunk]
        d = tn[None, :] - 2.0 * B.dot(Xtr.T)
        out[i:i + chunk] = ytr[d.argmin(1)]
    return out


def run(tr, te):
    Xtr, ytr = load(tr)
    Xte, yte = load(te)
    print("\n" + "=" * 62)
    print("%s -> %s    训练 %d  测试 %d" % (tr, te, len(ytr), len(yte)))
    models = [
        ("1-NN 最近原型", None),
        ("LDA 收缩", make_pipeline(StandardScaler(),
            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))),
        ("逻辑回归 C=0.1", make_pipeline(StandardScaler(),
            LogisticRegression(C=0.1, max_iter=3000))),
        ("LinearSVC C=0.01", make_pipeline(StandardScaler(), LinearSVC(C=0.01))),
        ("LinearSVC C=0.1", make_pipeline(StandardScaler(), LinearSVC(C=0.1))),
    ]
    best = (-1, None, None)
    for name, m in models:
        p = nn1(Xtr, ytr, Xte) if m is None else m.fit(Xtr, ytr).predict(Xte)
        a8 = (p == yte).mean()
        a7 = (merged(p) == merged(yte)).mean()
        hand = yte != 0
        print("  %-17s 8类 %5.1f%%   并4/6后 %5.1f%%   七个手部类 %5.1f%%"
              % (name, 100 * a8, 100 * a7, 100 * (p[hand] == yte[hand]).mean()))
        if a8 > best[0]:
            best = (a8, name, p)
    print("  最好：%s" % best[1])
    cm = confusion_matrix(yte, best[2], labels=list(range(8)))
    print("\n  真实\预测 " + " ".join("%5s" % n[:5] for n in NAMES) + "   召回")
    for i in range(8):
        print("  %-9s " % NAMES[i][:9] + " ".join("%5d" % cm[i][j] for j in range(8))
              + "   %5.1f%%" % (100.0 * cm[i][i] / max(cm[i].sum(), 1)))


run("train_c", "test_c")
run("train_c_aug", "test_c")
run("train_c_aug", "test_n")
