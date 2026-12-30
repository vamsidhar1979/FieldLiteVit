"""Cost counting, ONNX export, INT8 quantisation, ONNX accuracy and on-device latency (Tables 7, 13, 20, 21).

Sub-commands
  cost      params + GMACs of a checkpoint/model at a given resolution
  export    checkpoint -> FP32 ONNX
  quant     FP32 ONNX -> INT8 ONNX (full or partial), calibrated on SOURCE training images (L6)
  evalonnx  accuracy of an ONNX model on a split CSV (writes preds/metrics like evaluate.py)
  bench     latency (median, p90) and peak RSS of an ONNX model - run this ON the device

  python export_bench.py export --ckpt runs/fieldlitevit/seed0/best.pt --out fl.onnx
  python export_bench.py quant --onnx fl.onnx --out fl_int8p.onnx --mode partial --method entropy --n_calib 512
  python export_bench.py bench --onnx fl_int8p.onnx --threads 4      # on Raspberry Pi 5
Jetson:  trtexec --onnx=fl.onnx --fp16   |   trtexec --onnx=fl_int8p.onnx --int8
Android: push onnxruntime_perf_test and the model with adb, run with -e xnnpack -x 4 -r 300.
"""
import argparse, json, os, resource, time

import numpy as np


def cmd_cost(a):
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    from models import Net
    if a.ckpt:
        ck = torch.load(a.ckpt, map_location="cpu"); name, k = ck["args"]["model"], ck["args"]["num_classes"]
    else:
        name, k = a.model, a.num_classes
    m = Net(name, k, pretrained=False).eval()
    x = torch.randn(1, 3, a.img_size, a.img_size)
    with FlopCounterMode(display=False) as fc:
        m(x)
    res = dict(model=name, params_M=sum(p.numel() for p in m.parameters()) / 1e6,
               GMACs=fc.get_total_flops() / 2e9, img_size=a.img_size)
    print(json.dumps(res))
    if a.json:
        json.dump(res, open(a.json, "w"))


def cmd_export(a):
    import torch
    from models import Net
    ck = torch.load(a.ckpt, map_location="cpu")
    m = Net(ck["args"]["model"], ck["args"]["num_classes"], pretrained=False).eval()
    m.load_state_dict(ck["model"])
    x = torch.randn(1, 3, a.img_size, a.img_size)
    torch.onnx.export(m, x, a.out, input_names=["input"], output_names=["logits"], opset_version=17,
                      dynamic_axes={"input": {0: "b"}, "logits": {0: "b"}}, dynamo=False)
    print("wrote", a.out, os.path.getsize(a.out) / 1e6, "MB")


def _load_tensor(path, size):
    from PIL import Image
    from config import IMAGENET_MEAN, IMAGENET_STD
    im = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    x = np.asarray(im, np.float32) / 255.0
    x = (x - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def cmd_quant(a):
    import pandas as pd
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    calib_csv = os.path.join(a.splits, "pv27_train.csv")
    assert "pv" in os.path.basename(calib_csv), "L6: calibration data must be source training data"
    paths = pd.read_csv(calib_csv).sample(a.n_calib, random_state=0).path.tolist()

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(paths)

        def get_next(self):
            p = next(self.it, None)
            return None if p is None else {"input": _load_tensor(p, a.img_size)}

    pre = a.onnx.replace(".onnx", "_pre.onnx")
    quant_pre_process(a.onnx, pre)
    method = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy,
              "percentile": CalibrationMethod.Percentile}[a.method]
    ops = ["Conv", "MatMul", "Gemm"] if a.mode == "partial" else None
    quantize_static(pre, a.out, Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=method, op_types_to_quantize=ops,
                    extra_options={"CalibMaxIntermediateOutputs": 15})   # flush every 15 images (not a divisor of n_calib: ORT bug)
    print("wrote", a.out, os.path.getsize(a.out) / 1e6, "MB")


def cmd_evalonnx(a):
    import onnxruntime as ort
    import pandas as pd
    from metrics import classification, ece
    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    df = pd.read_csv(a.csv)
    T = a.temperature
    probs = []
    for p in df.path:
        z = sess.run(None, {"input": _load_tensor(p, a.img_size)})[0][0] / T
        e = np.exp(z - z.max()); probs.append(e / e.sum())
    probs, y = np.stack(probs), df.label.values
    met = classification(y, probs, np.unique(y)); met["ece"] = ece(y, probs)
    os.makedirs(a.out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(a.out_dir, f"preds_{a.name}.npz"), probs=probs, labels=y, paths=df.path.values.astype(str))
    json.dump(met, open(os.path.join(a.out_dir, f"metrics_{a.name}.json"), "w"), indent=1)
    print({k: v for k, v in met.items() if k != "per_class_f1"})


def cmd_bench(a):
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(a.onnx, so, providers=a.providers.split(","))
    x = np.random.randn(1, 3, a.img_size, a.img_size).astype(np.float32)
    for _ in range(a.warmup):
        sess.run(None, {"input": x})
    t = []
    for _ in range(a.runs):
        s = time.perf_counter(); sess.run(None, {"input": x}); t.append((time.perf_counter() - s) * 1e3)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / 1024 if os.uname().sysname == "Linux" else rss / 1e6
    res = dict(onnx=os.path.basename(a.onnx), size_MB=os.path.getsize(a.onnx) / 1e6,
               median_ms=float(np.median(t)), p90_ms=float(np.percentile(t, 90)), peak_rss_MB=rss_mb,
               threads=a.threads, device=a.device)
    print(json.dumps(res))
    if a.json:
        json.dump(res, open(a.json, "w"))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("cost"); c.add_argument("--ckpt"); c.add_argument("--model", default="mobilevit_s")
    c.add_argument("--num_classes", type=int, default=27); c.add_argument("--img_size", type=int, default=224)
    c.add_argument("--json")
    e = sp.add_parser("export"); e.add_argument("--ckpt", required=True); e.add_argument("--out", required=True)
    e.add_argument("--img_size", type=int, default=224)
    q = sp.add_parser("quant"); q.add_argument("--onnx", required=True); q.add_argument("--out", required=True)
    q.add_argument("--mode", choices=["full", "partial"], default="partial")
    q.add_argument("--method", choices=["minmax", "entropy", "percentile"], default="entropy")
    q.add_argument("--n_calib", type=int, default=512); q.add_argument("--splits", default="splits")
    q.add_argument("--img_size", type=int, default=224)
    v = sp.add_parser("evalonnx"); v.add_argument("--onnx", required=True); v.add_argument("--csv", required=True)
    v.add_argument("--name", required=True); v.add_argument("--out_dir", required=True)
    v.add_argument("--temperature", type=float, default=1.0); v.add_argument("--img_size", type=int, default=224)
    b = sp.add_parser("bench"); b.add_argument("--onnx", required=True); b.add_argument("--threads", type=int, default=4)
    b.add_argument("--runs", type=int, default=300); b.add_argument("--warmup", type=int, default=30)
    b.add_argument("--providers", default="CPUExecutionProvider"); b.add_argument("--img_size", type=int, default=224)
    b.add_argument("--device", default="rpi5"); b.add_argument("--json")
    a = ap.parse_args()
    {"cost": cmd_cost, "export": cmd_export, "quant": cmd_quant, "evalonnx": cmd_evalonnx, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    main()
