"""六步法样本采集。板子屏幕实时引导，人看着板子做动作。

用法（板上，先 systemctl stop launcher）：
    python3 collect.py aim                  # 对准模式：只看画面，不录，用来架机位
    python3 collect.py all  <round>         # 整轮 8 类连着录
    python3 collect.py one  <round> <cls>   # 只录某一类（屏幕看不见时用）

录完记得 systemctl start launcher
"""
import os, sys, time, json
from maix import audio, camera, display, image, nn

try:
    import cloud_verify            # 参考姿势的云端核验，拿不到就降级为不核验
except Exception as _e:
    cloud_verify = None
    print("云端核验不可用：%s" % _e, flush=True)

CAP_W, CAP_H = 640, 480 # 采集分辨率。不要用模型输入尺寸采集，否则拍的那一刻就丢光了分辨率
REC_S   = 24.0          # 每类录制时长（秒）
FPS_DT  = 0.2           # 采样间隔 -> 5Hz
READY_S = 8             # 倒计时秒数，留出换姿势和挪位置的时间
BASE    = "/root/rubcheck/samples"
VOICE   = "/root/rubcheck/voice"
REFDIR  = "/root/rubcheck/ref"
MAX_TRY = 2        # 核验不过给一次重拍机会；再不过就放行并记录。
                   # 核验是提示不是闸门 —— MiniCPM-V 零样本判步骤实测只有 37.5%，
                   # 做成硬闸门会因为它自己判错而把现场卡住。
THUMB_W, THUMB_H = 176, 132
VOLUME  = 85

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
# 轮次名里带 _n 表示自然版，否则是约束版（只保持接触形态做小幅动作）
PROTO = "natural" if rnd.endswith("_n") else "small"

# 云端探测必须放在摄像头和 NPU 实例化之前。实测：先初始化多媒体再发第一次 HTTPS 请求，
# 会稳定失败在 SSLCertVerificationError；而初始化之前先成功发过一次，之后就一直正常。
CLOUD_OK, CLOUD_ERR = (False, "未启用")
if mode == "ref" and cloud_verify is not None:
    CLOUD_OK, CLOUD_ERR = cloud_verify.probe_isolated()
    print("云端核验 %s %s" % ("就绪" if CLOUD_OK else "不可用", CLOUD_ERR or ""), flush=True)

clf = nn.SelfLearnClassifier(model="/root/models/mobilenet_v2_no_top.mud")
S = clf.input_width()
print("mode=%s round=%s 采集 %dx%d 模型输入 %d" % (mode, rnd, CAP_W, CAP_H, S), flush=True)

disp = display.Display()
DW, DH = disp.width(), disp.height()
cam = camera.Camera(CAP_W, CAP_H, clf.input_format())

# ---- 语音提示：只能有一个音频输出实例，所以单例 + 分块喂数据，不阻塞画面 ----
_pcm, _queue, _player = {}, bytearray(), None


def _load_wav(path):
    b = open(path, "rb").read()
    i = b.find(b"data")
    return b[i + 8:] if i > 0 else b[44:]


def voice_init():
    global _player
    if not os.path.isdir(VOICE):
        print("没有语音目录，跳过语音", flush=True)
        return
    for f in os.listdir(VOICE):
        if f.endswith(".wav"):
            _pcm[f[:-4]] = _load_wav(os.path.join(VOICE, f))
    try:
        os.system("amixer -c 0 sset 'RX LEFT DIG GAIN' 75 >/dev/null 2>&1")
        os.system("amixer -c 0 sset 'RX RIGHT DIG GAIN' 75 >/dev/null 2>&1")
        os.system("amixer -c 0 sset 'DAC MUTE' on >/dev/null 2>&1")
        _player = audio.Player("", 48000, audio.Format.FMT_S16_LE, 1, False)
        print("语音就绪 %d 段，音量 %d" % (len(_pcm), _player.volume(VOLUME)), flush=True)
    except Exception as e:
        print("音频初始化失败：%s" % e, flush=True)
        _player = None


def say(key, append=False):
    """排入一段提示音；默认新提示打断旧提示，append 则接在后面连播。"""
    global _queue
    if _player is None or key not in _pcm:
        return
    if append:
        _queue += _pcm[key]
    else:
        _queue = bytearray(_pcm[key])


def pump():
    """每次刷新画面时喂一点音频数据过去。"""
    global _queue
    if _player is None or not _queue:
        return
    try:
        free = _player.get_remaining_frames()
        if free <= 0:
            return
        n = min(len(_queue), _player.frame_size(free))
        if n > 0:
            _player.play(bytes(_queue[:n]))
            del _queue[:n]
    except Exception:
        _queue = bytearray()


voice_init()


def load_ref(cid):
    """参考图：标准姿势的示范照，倒计时时显示在角落。"""
    p = "%s/cls%d.jpg" % (REFDIR, cid)
    if not os.path.exists(p):
        return None
    try:
        return image.load(p).resize(THUMB_W, THUMB_H)
    except Exception:
        return None


def paint(frame, l1, l2, big, color, bar=None, thumb=None):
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
    if thumb is not None:
        tx, ty = DW - THUMB_W - 8, DH - THUMB_H - 8
        v.draw_rect(tx - 3, ty - 3, THUMB_W + 6, THUMB_H + 6, image.COLOR_BLACK, -1)
        v.draw_image(tx, ty, thumb)
        v.draw_rect(tx - 3, ty - 3, THUMB_W + 6, THUMB_H + 6, image.COLOR_WHITE, 2)
    disp.show(v)
    pump()


def countdown(l1, l2, key=None, thumb=None, extra=None):
    if key:
        say(key)
    if extra:
        say(extra, append=True)
    t_end = time.time() + READY_S
    while True:
        left = t_end - time.time()
        if left <= 0:
            return
        paint(cam.read(), l1, l2, str(int(left) + 1), image.COLOR_YELLOW, None, thumb)


def record(cid, name, how):
    outdir = "%s/%s/cls%d" % (BASE, rnd, cid)       # 224 缩略图，给本地分类器
    hidir  = "%s/%s/hi/cls%d" % (BASE, rnd, cid)    # 高清原图，给云端视觉模型
    for d in (outdir, hidir):
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))

    countdown("%d %s" % (cid, name), how, "cls%d" % cid, load_ref(cid), PROTO)
    say("start")
    t0 = time.time()
    last_v = -1
    i = 0
    while True:
        el = time.time() - t0
        if el >= REC_S:
            break
        img = cam.read()
        img.save("%s/s%03d.jpg" % (hidir, i))
        img.resize(S, S, image.Fit.FIT_COVER).save("%s/s%03d.jpg" % (outdir, i))
        i += 1
        vi = int(el / 3) % len(VARY) if PROTO == "natural" else 7
        if vi != last_v:
            last_v = vi
            say("v%d" % vi)
        paint(img, "%d %s  REC %2ds" % (cid, name, int(REC_S - el)),
              VARY[vi], None, image.COLOR_RED, el / REC_S)
        t_s = time.time()
        while time.time() - t_s < FPS_DT:
            pump()
            time.sleep(0.01)
    say("done")
    print("cls%d %s  saved %d" % (cid, name, i), flush=True)
    return i


AIM_S = 150.0
if mode == "aim":
    try:
        AIM_S = float(sys.argv[2])
    except Exception:
        pass

if mode == "ref":
    # 参考姿势是现场录入标准动作的依据。一旦录错，后面整个模型会被静默污染，
    # 而且没人会发现 —— 所以每拍一张就请 MiniCPM-V 核验，不过关就不让往下走。
    os.makedirs(REFDIR, exist_ok=True)
    # 先把云端连接建起来：有问题要在开头就暴露，不要等拍完第一张才发现
    if not CLOUD_OK:
        # 可达性在开头已经判过一次。连不上就整轮不核验，不要每一步都让人等着撞墙
        say("verify_skip")
        t_s = time.time()
        while time.time() - t_s < 3.0:
            paint(cam.read(), "NO CLOUD", "enrollment will not be verified",
                  None, image.COLOR_YELLOW)
        cloud_verify = None
    todo = CLASSES if only is None else [CLASSES[only]]
    report = []
    for cid, name, how in todo:
        if cid in (0, 7):          # 空场景和「乱动」没有标准姿势，不参与核验
            continue
        path = "%s/cls%d.jpg" % (REFDIR, cid)
        for attempt in range(1, MAX_TRY + 1):
            tag = "REF %d %s" % (cid, name) if attempt == 1 else                   "RETRY %d/%d  %d %s" % (attempt, MAX_TRY, cid, name)
            countdown(tag, how, "cls%d" % cid, None, PROTO)
            img = cam.read()
            img.save(path)

            if cloud_verify is None:
                res = {"ok": None, "answer": -1, "text": "", "error": "模块不可用"}
            else:
                say("checking")
                paint(img, "CHECKING cls%d" % cid, "asking MiniCPM-V...",
                      None, image.COLOR_YELLOW)
                res = cloud_verify.verify_isolated(path, cid)

            if res["ok"] is True:
                say("verify_ok")
                col, line = image.COLOR_GREEN, "verified as step %d" % res["answer"]
            elif res["ok"] is None:
                say("verify_skip")
                col, line = image.COLOR_YELLOW, "not verified: %s" % (res["error"] or "")
            else:
                say("verify_bad")
                col, line = image.COLOR_RED, "looks like step %d, not %d" % (res["answer"], cid)

            t_s = time.time()
            while time.time() - t_s < 3.0:
                paint(cam.read(), "cls%d %s" % (cid, "OK" if res["ok"] else "MISMATCH"),
                      line, None, col)
            print("ref cls%d 第%d次  ok=%s 云端答%s  %s"
                  % (cid, attempt, res["ok"], res["answer"],
                     res.get("text", "").replace(chr(10), " ")[:70]), flush=True)
            report.append({"类": cid, "尝试": attempt, "通过": res["ok"],
                           "云端判为": res["answer"], "描述": res.get("text", ""),
                           "错误": res.get("error")})
            if res["ok"] is not False:
                break

        # 核验要高清细节，留存不要。无论过没过，拍完立刻降成屏幕引导用的缩略图，
        # 板上不保留任何高分辨率手部影像。
        try:
            image.load(path).resize(THUMB_W, THUMB_H).save(path)
        except Exception as e:
            print("参考图降采样失败：%s" % e, flush=True)

    with open("%s/verify.json" % REFDIR, "w") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    passed = sorted({r["类"] for r in report if r["通过"] is True})
    unconfirmed = sorted({r["类"] for r in report} - set(passed))
    ok = len(passed)
    print("参考姿势核验：通过 %s" % (passed or "无"), flush=True)
    if unconfirmed:
        print("未获确认，请人工复核：%s" % unconfirmed, flush=True)
        print("（核验只是提示。MiniCPM-V 零样本判步骤实测 37.5%，第六步尤其容易被误读）",
              flush=True)
    say("all")
    t_s = time.time()
    while time.time() - t_s < 3.0:
        paint(cam.read(), "REF DONE", "%d verified" % ok, None, image.COLOR_GREEN)
elif mode == "aim":
    print("对准模式，%.0f 秒。绿框内应装满双手，并转镜筒直到纹理清晰。" % AIM_S, flush=True)
    t_end = time.time() + AIM_S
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
    say("all")
    t_s = time.time()
    while time.time() - t_s < 4.0:
        paint(cam.read(), "DONE", "%s  %d imgs" % (rnd, total), None, image.COLOR_GREEN)
    print("TOTAL", total, flush=True)

del cam
print("ALLDONE", flush=True)
