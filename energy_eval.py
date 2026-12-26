#!/usr/bin/env python3
"""
energy_eval.py  --  per-query latency + GPU energy harness for the USW FAQ chatbot.

Runs every question in a test CSV through several answering modes and logs, per call:
  latency_ms, mean GPU power (W), net energy (J = integral of (P - idle) dt), tokens (local LLM only).

Modes
  keyword      -> POST /chat {"mode":"keyword"}          (retrieval only, your Flask app)
  hybrid       -> POST /chat {"mode":"hybrid"}           (retrieval + OpenAI fallback, your app)
  gptonly      -> POST /chat {"mode":"gptonly"}          (OpenAI only, your app)
  local_only   -> Ollama directly, no retrieval          (LLM on the RTX 3070)
  hybrid_local -> /chat keyword first; if it is not an FAQ hit, Ollama answers (the "green" design)

IMPORTANT (be honest in the paper):
  * For cloud modes (hybrid fallback, gptonly) the GPU in your PC is idle, so the measured local
    energy is NOT the energy of the OpenAI call. Cloud energy must be reported as an ESTIMATE from
    token counts and a cited per-token/per-query figure. Log tokens in app.py (see README).
  * Energy is net of an idle baseline measured at the start of the run.

Usage
  python energy_eval.py --questions test_set.csv --server http://127.0.0.1:5000/chat \
      --modes keyword hybrid_local local_only --ollama-model <your-pulled-model> --repeats 3 --out results_energy.csv
"""
import argparse, csv, json, random, subprocess, sys, threading, time, statistics, urllib.request, urllib.error

# ---------------- GPU power sampling ----------------
class PowerSampler:
    """Samples GPU board power at ~hz via NVML (pynvml) or nvidia-smi fallback."""
    def __init__(self, hz=10, gpu_index=0):
        self.dt = 1.0 / hz
        self.gpu_index = gpu_index
        self.samples = []            # (t, watts)
        self._stop = threading.Event()
        self._thr = None
        self._read = self._make_reader()

    def _make_reader(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            return lambda: pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0   # mW -> W
        except Exception:
            def smi():
                out = subprocess.check_output(
                    ["nvidia-smi", f"--id={self.gpu_index}",
                     "--query-gpu=power.draw", "--format=csv,noheader,nounits"], text=True)
                return float(out.strip().splitlines()[0])
            smi()  # raise early if nvidia-smi is unavailable
            return smi

    def _loop(self):
        while not self._stop.is_set():
            t = time.perf_counter()
            try:
                self.samples.append((t, self._read()))
            except Exception:
                pass
            time.sleep(max(0.0, self.dt - (time.perf_counter() - t)))

    def start(self):
        self._thr = threading.Thread(target=self._loop, daemon=True); self._thr.start()

    def stop(self):
        self._stop.set(); self._thr.join()

    def window(self, t0, t1):
        return [(t, w) for (t, w) in self.samples if t0 <= t <= t1]

def integrate(samples, t0, t1, idle_w):
    """Trapezoid integral of (P - idle) over [t0,t1], in joules; also mean power."""
    pts = [(t0, None)] + samples + [(t1, None)]
    if not samples:
        return 0.0, idle_w
    pts[0] = (t0, samples[0][1]); pts[-1] = (t1, samples[-1][1])
    e = 0.0
    for (ta, wa), (tb, wb) in zip(pts, pts[1:]):
        e += ((wa + wb) / 2.0 - idle_w) * (tb - ta)
    mean_w = statistics.fmean(w for _, w in samples)
    return max(e, 0.0), mean_w

# ---------------- model calls ----------------
def post_json(url, payload, timeout=120):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def call_app(server, q, mode):
    d = post_json(server, {"message": q, "mode": mode})
    return d.get("reply", ""), d.get("source", ""), {}

SYSTEM = ("You are a helpful assistant for University of South Wales students. "
          "Answer briefly and accurately. If you do not know, say so and suggest contacting USW.")

def call_ollama(host, model, q, context=None):
    prompt = q if not context else f"Context:\n{context}\n\nQuestion: {q}"
    d = post_json(host.rstrip("/") + "/api/generate",
                  {"model": model, "system": SYSTEM, "prompt": prompt, "stream": False,
                   "options": {"temperature": 0, "seed": 0}})
    toks = {"prompt_tokens": d.get("prompt_eval_count"), "output_tokens": d.get("eval_count")}
    return d.get("response", ""), f"ollama ({model})", toks

def answer(mode, q, a):
    if mode in ("keyword", "hybrid", "gptonly"):
        return call_app(a.server, q, mode)
    if mode == "local_only":
        return call_ollama(a.ollama_host, a.ollama_model, q)
    if mode == "hybrid_local":
        reply, src, _ = call_app(a.server, q, "keyword")
        if src.lower().startswith("faq"):
            return reply, src, {}
        return call_ollama(a.ollama_host, a.ollama_model, q)
    raise ValueError(mode)

# ---------------- main ----------------
def read_questions(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("question") or "").strip()]
    need = {"id", "question"}
    if not rows or not need <= set(rows[0].keys()):
        sys.exit("CSV needs at least columns: id, question (see test_set_template.csv)")
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--server", default="http://127.0.0.1:5000/chat")
    ap.add_argument("--modes", nargs="+", default=["keyword", "hybrid_local", "local_only"])
    ap.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    ap.add_argument("--ollama-model", default=None)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--hz", type=float, default=20)
    ap.add_argument("--idle-seconds", type=float, default=30)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--batch", action="store_true",
                    help="run all questions back-to-back per mode/repeat and log per-query AVERAGES "
                         "(needed for fast modes like keyword retrieval: GPU power counters update only "
                         "~10 times/s, so a 28 ms call cannot be measured alone)")
    ap.add_argument("--settle", type=float, default=2.0, help="seconds of rest between calls")
    ap.add_argument("--seed", type=int, default=1, help="seed for the per-question mode-order shuffle")
    ap.add_argument("--out", default="results_energy.csv")
    a = ap.parse_args()
    if any(m in ("local_only", "hybrid_local") for m in a.modes) and not a.ollama_model:
        sys.exit("--ollama-model is required for local_only / hybrid_local")

    rows = read_questions(a.questions)
    rng = random.Random(a.seed)
    s = PowerSampler(hz=a.hz); s.start()
    print(f"Measuring idle baseline for {a.idle_seconds:.0f}s (close other GPU apps)...")
    time.sleep(a.idle_seconds)
    idle_w = statistics.fmean(w for _, w in s.samples)
    print(f"Idle GPU power: {idle_w:.1f} W")

    for m in a.modes:                       # warm-up so model load is not counted
        for r in rows[:a.warmup]:
            try: answer(m, r["question"], a)
            except Exception as e: print("warmup error", m, e)

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id","category","origin","mode","repeat","source","latency_ms","mean_gpu_w",
                    "net_energy_j","idle_w","prompt_tokens","output_tokens","reply"])
        for rep in range(a.repeats):
            if a.batch:
                for m in a.modes:
                    time.sleep(3.0)
                    srcs = []; tp = to = 0; ok = 0
                    t0 = time.perf_counter()
                    for r in rows:
                        try:
                            _, src, toks = answer(m, r["question"], a); ok += 1
                        except (urllib.error.URLError, TimeoutError, ValueError):
                            src, toks = "error", {}
                        srcs.append(src); tp += toks.get("prompt_tokens") or 0; to += toks.get("output_tokens") or 0
                    t1 = time.perf_counter(); n = max(ok, 1)
                    ej, mw = integrate(s.window(t0, t1), t0, t1, idle_w)
                    hits = sum(x.lower().startswith("faq") for x in srcs)
                    w.writerow(["BATCH","","",m,rep,f"faq_hits={hits}/{len(rows)}",round((t1-t0)*1000/n),
                                round(mw,1),round(ej/n,4),round(idle_w,1),round(tp/n,1),round(to/n,1),""])
                    f.flush()
                continue
            for r in rows:
                order = list(a.modes); rng.shuffle(order)   # random mode order removes order/clock-ramp bias
                for m in order:
                    time.sleep(a.settle)    # let power settle between calls
                    t0 = time.perf_counter()
                    try:
                        reply, src, toks = answer(m, r["question"], a)
                    except (urllib.error.URLError, TimeoutError, ValueError) as e:
                        reply, src, toks = f"<error: {e}>", "error", {}
                    t1 = time.perf_counter()
                    ej, mw = integrate(s.window(t0, t1), t0, t1, idle_w)
                    w.writerow([r["id"], r.get("category",""), r.get("origin",""), m, rep, src,
                                round((t1-t0)*1000), round(mw,1), round(ej,3), round(idle_w,1),
                                toks.get("prompt_tokens"), toks.get("output_tokens"),
                                reply.replace("\n"," ")[:500]])
                    f.flush()
    s.stop()
    print("Saved", a.out)

if __name__ == "__main__":
    main()
