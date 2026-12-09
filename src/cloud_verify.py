# -*- coding: utf-8 -*-
"""用 MiniCPM-V 核验一张参考姿势图拍得对不对。

为什么需要这一步：新站点部署时要先录自己的参考姿势，一旦姿势做错，
整个模型会被静默污染，而且没人会发现。我们自己就为此报废过一轮数据 ——
第五步做成了两拳相碰，第四步做成了双掌摊开，两次都是人眼没看出来、
MiniCPM-V 先指出来的。

这里只让它做它被实测证明擅长的事：描述画面里双手的姿态与接触部位。
不让它做它不擅长的事 —— 在本地分类器拿不准的帧上做仲裁，实测它 3/16、本地 6/16。
"""
import sys, os, json, time, base64

sys.path.insert(0, "/maixapp/apps/map_vision_cam2")
from map_demos import config, environment, devsig, map_http

MODEL = os.environ.get("RUBCHECK_VERIFY_MODEL", "MiniCPM-V-4.7-35B-A3B")

STEPS = {
    1: "两个手掌掌心相对、手指并拢，整个手掌互相搓",
    2: "一只手的掌心盖在另一只手的手背上，沿着手背的指缝搓",
    3: "两个手掌掌心相对，十个手指张开、指缝交叉插入",
    4: "手指弯曲成半握，用手指背面的关节在另一只手的掌心里转",
    5: "一只手整个包住另一只手伸直的大拇指，握着转",
    6: "五个指尖并拢，在另一只手的掌心里打转",
}

PROMPT = """这是手卫生核查设备拍下的一张参考姿势照片，用来给现场录入标准动作。
请先用一句话描述双手此刻的相对姿态：谁在上、手指是张开还是弯曲、接触部位在哪里。
然后在最后单独一行输出 答案：N
0 画面里看不到手
1 掌心对掌心，整掌互搓
2 掌心盖在对方手背上，沿指缝搓
3 掌心相对，十指张开交叉插入
4 手指弯曲成半握，指背关节在对方掌心里转
5 一只手包住对方伸直的拇指，握着转
6 五个指尖并拢，在对方掌心里打转
7 有手，但不属于上面任何一种"""

_env = _creds = None


def _init():
    global _env, _creds
    if _env is None:
        _env, _creds = environment.current(), config.credentials()
    return _env, _creds


def probe(timeout=15):
    """开工前先探一次云端。可达与否只判断一次，不要每一步都去撞墙。"""
    try:
        env, creds = _init()
        payload = {"model": MODEL,
                   "messages": [{"role": "user", "content": "回答一个字：好"}],
                   "max_tokens": 5, "temperature": 0.0}
        req = devsig.build(creds.signer, "POST", env.api_origin + "/v1/chat/completions",
                           payload=payload, api_key=creds.api_key)
        st, _ = map_http.send(req, env.hosts, timeout=timeout)
        return st == 200, None
    except Exception as e:
        return False, "%s: %s" % (type(e).__name__, str(e)[:70])


def verify(path, step, retries=3, timeout=60):
    """-> dict(ok, answer, text, latency, tokens, error)"""
    env, creds = _init()
    b64 = base64.b64encode(open(path, "rb").read()).decode()
    payload = {"model": MODEL, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
        {"type": "text", "text": PROMPT}]}],
        "max_tokens": 200, "temperature": 0.0}
    last = ""
    for _ in range(retries + 1):
        try:
            req = devsig.build(creds.signer, "POST",
                               env.api_origin + "/v1/chat/completions",
                               payload=payload, api_key=creds.api_key)
            t0 = time.time()
            st, body = map_http.send(req, env.hosts, timeout=timeout)
            dt = time.time() - t0
            if st != 200:
                last = "HTTP %s" % st
                continue
            j = json.loads(body) if isinstance(body, (str, bytes)) else body
            txt = j["choices"][0]["message"]["content"].strip()
            tail = txt.split("答案")[-1] if "答案" in txt else txt[-12:]
            d = "".join(c for c in tail if c.isdigit())
            ans = int(d[0]) if d else -1
            return {"ok": ans == step, "answer": ans, "text": txt, "latency": dt,
                    "tokens": j.get("usage", {}).get("total_tokens", 0), "error": None}
        except Exception as e:
            last = "%s: %s" % (type(e).__name__, str(e)[:60])
            # 退避重试。现场网络不稳时 DNS 会连续失败几秒，固定 1 秒间隔撞不过去
            time.sleep(2 ** _)
    # 网络不通时不要卡住现场：放行，但如实记下来
    return {"ok": None, "answer": -1, "text": "", "latency": 0.0,
            "tokens": 0, "error": last}


def verify_isolated(path, step, timeout=90):
    """在子进程里做云端核验。

    为什么不在主进程直接调：主程序加载了摄像头、NPU、显示、音频之后，
    第一次 HTTPS 请求会稳定失败在 SSLCertVerificationError，而同样的调用
    在独立进程里从未失败过。逐项排除了摄像头、NPU、显示、音频播放、内存压力、
    文件描述符、调用顺序，都不是原因。与其继续猜，不如把网络调用隔离出去 ——
    这本身也是更稳的结构。代价是每次多约 0.5 秒进程启动，整轮只调六次。
    """
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        r = subprocess.run([sys.executable, os.path.join(here, "cloud_verify.py"),
                            path, str(step)],
                           capture_output=True, text=True, timeout=timeout)
        out = r.stdout or ""
        i, j_ = out.find("{"), out.rfind("}")
        if i >= 0 and j_ > i:
            return json.loads(out[i:j_ + 1])
        return {"ok": None, "answer": -1, "text": "", "latency": 0.0,
                "tokens": 0, "error": "子进程无输出 rc=%s" % r.returncode}
    except Exception as e:
        return {"ok": None, "answer": -1, "text": "", "latency": 0.0,
                "tokens": 0, "error": "%s: %s" % (type(e).__name__, str(e)[:60])}


def probe_isolated(timeout=30):
    r = verify_isolated.__globals__  # 仅为保持模块自洽
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        p = subprocess.run([sys.executable, os.path.join(here, "cloud_verify.py"), "--probe"],
                           capture_output=True, text=True, timeout=timeout)
        return "PROBE_OK" in (p.stdout or ""), (p.stdout or p.stderr or "").strip()[-80:]
    except Exception as e:
        return False, "%s: %s" % (type(e).__name__, str(e)[:60])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--probe":
        ok, err = probe()
        print("PROBE_OK" if ok else "PROBE_FAIL %s" % err)
        sys.exit(0 if ok else 1)
    p, st = sys.argv[1], int(sys.argv[2])
    r = verify(p, st)
    print(json.dumps(r, ensure_ascii=False, indent=1))
