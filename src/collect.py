"""六步法样本采集。板子屏幕实时引导，人看着板子做动作。

用法（板上，先 systemctl stop launcher）：
    python3 collect.py aim                  # 对准模式：只看画面，不录，用来架机位
    python3 collect.py all  <round>         # 整轮 8 类连着录
    python3 collect.py one  <round> <cls>   # 只录某一类（屏幕看不见时用）

录完记得 systemctl start launcher
"""
import os, sys, time
from maix import camera, display, image, nn

CAP_W, CAP_H = 640, 480 # 采集分辨率。不要用模型输入尺寸采集，否则拍的那一刻就丢光了分辨率
REC_S   = 24.0          # 每类录制时长（秒）
FPS_DT  = 0.2           # 采样间隔 -> 5Hz
READY_S = 8             # 倒计时秒数，留出换姿势和挪位置的时间
BASE    = "/root/rubcheck/samples"

CLASSES = [
    (0, "NO HANDS",     "move hands away"),
    (1, "PALM TO PALM", "palms together, rub"),
    (2, "BACK OF HAND", "palm over back, rub"),
    (3, "INTERLACED",   "fingers interlaced"),
    (4, "FINGER BACKS", "knuckles in palm"),
    (5, "THUMBS",       "grip thumb, twist"),
    (6, "FINGERTIPS",   "tips in palm, circle"),
    (7, "OTHER",        "hands moving, no step"),
]
# 24 秒里轮换提示，逼出位置与角度的多样性
VARY = ["MOVE LEFT", "MOVE RIGHT", "MOVE UP", "MOVE DOWN",
        "CLOSER", "FURTHER", "TILT A BIT", "KEEP GOING"]

mode  = sys.argv[1] if len(sys.argv) > 1 else "aim"
rnd   = sys.argv[2] if len(sys.argv) > 2 else "train"
only  = int(sys.argv[3]) if len(sys.argv) > 3 else None

clf = nn.SelfLearnClassifier(model="/root/models/mobilenet_v2_no_top.mud")
S = clf.input_width()
print("mode=%s round=%s 采集 %dx%d 模型输入 %d" % (mode, rnd, CAP_W, CAP_H, S), flush=True)

disp = display.Display()
DW, DH = disp.width(), disp.height()
cam = camera.Camera(CAP_W, CAP_H, clf.input_format())
time.sleep(1.0)
for _ in range(4):
    cam.read()


def paint(frame, l1, l2, big, color, bar=None):
    v = frame.resize(DW, DH)
    v.draw_rect(0, 0, DW, 92, image.COLOR_BLACK, -1)
    v.draw_string(12, 4,  l1, color, 2.4)
    v.draw_string(12, 50, l2, image.COLOR_WHITE, 1.4)
    if big:
        v.draw_string(DW - 210, 4, big, color, 4.0)
    if bar is not None:
        v.draw_rect(0, DH - 14, int(DW * bar), 14, color, -1)
    # 取景参考框：希望双手占到这个范围
    v.draw_rect(int(DW * .12), 100, int(DW * .76), DH - 130, image.COLOR_GREEN, 2)
    disp.show(v)


def countdown(l1, l2):
    t_end = time.time() + READY_S
    while True:
        left = t_end - time.time()
        if left <= 0:
            return
        paint(cam.read(), l1, l2, str(int(left) + 1), image.COLOR_YELLOW)


def record(cid, name, how):
    outdir = "%s/%s/cls%d" % (BASE, rnd, cid)       # 224 缩略图，给本地分类器
    hidir  = "%s/%s/hi/cls%d" % (BASE, rnd, cid)    # 高清原图，给云端视觉模型
    for d in (outdir, hidir):
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))

    countdown("%d %s" % (cid, name), how)
    t0 = time.time()
    i = 0
    while True:
        el = time.time() - t0
        if el >= REC_S:
            break
        img = cam.read()
        img.save("%s/s%03d.jpg" % (hidir, i))
        img.resize(S, S, image.Fit.FIT_COVER).save("%s/s%03d.jpg" % (outdir, i))
        i += 1
        paint(img, "%d %s  REC %2ds" % (cid, name, int(REC_S - el)),
              VARY[int(el / 3) % len(VARY)], None, image.COLOR_RED, el / REC_S)
        time.sleep(FPS_DT)
    print("cls%d %s  saved %d" % (cid, name, i), flush=True)
    return i


if mode == "aim":
    print("对准模式，60 秒。绿框内应装满双手。", flush=True)
    t_end = time.time() + 60
    while time.time() < t_end:
        paint(cam.read(), "AIM", "fill the green box with both hands",
              str(int(t_end - time.time())), image.COLOR_GREEN)
elif mode == "one":
    cid, name, how = CLASSES[only]
    record(cid, name, how)
    paint(cam.read(), "DONE", "cls%d" % cid, None, image.COLOR_GREEN)
    time.sleep(1.5)
else:
    total = 0
    for cid, name, how in CLASSES:
        total += record(cid, name, how)
    paint(cam.read(), "DONE", "%s  %d imgs" % (rnd, total), None, image.COLOR_GREEN)
    time.sleep(2.0)
    print("TOTAL", total, flush=True)

del cam
print("ALLDONE", flush=True)
