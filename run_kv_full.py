"""用 qwen_env 在 VS Code 直接运行，先续测全量准确率，再独立测时。
--status 只核对断点；--smoke 只用 4 题检查 KV 推理，不启动全量任务。
"""
from pathlib import Path
import sys
import subprocess
import argparse
import json
import hashlib
import os

ROOT = Path(__file__).resolve().parent
FULL = ROOT / "kv_results" / "kv2_g32_11582"
PYTHON = ROOT.parent / "modle" / "qwen_env" / "Scripts" / "python.exe"


def status():
    config = FULL/"config.json"
    if not config.exists():
        print("没有全量断点，将从头开始。", flush=True)
        return
    cfg = json.loads(config.read_text("utf-8"))
    for name, digest in cfg["code"].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} 与断点版本不同，不混用结果。")
    seen = set()
    for p in (FULL/"batches").glob("*.json"):
        for row in json.loads(p.read_text("utf-8")):
            i = row["i"]
            if i in seen or not 0 <= i < cfg["total"] or set(row["probs"]) != {"int4_cache","kivi","ott0","ott"}:
                raise ValueError(f"断点异常：{p}")
            seen.add(i)
    print(f"已完成 {len(seen)}/{cfg['total']} 题，剩余 {cfg['total']-len(seen)} 题。", flush=True)


def run(script, *args):
    env = os.environ.copy()
    env.pop("QWEN_KV_PROJECT", None)
    env.update(HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([str(PYTHON if PYTHON.exists() else sys.executable),"-B","-u",str(ROOT/script),*args],
                   cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status",action="store_true")
    mode.add_argument("--smoke",action="store_true")
    parser.add_argument("--tokens",type=int,default=4096,help="显存不足时可调至 2048")
    a = parser.parse_args()
    if a.smoke:
        run("test_kv_methods.py")
        run("kv_cmmlu.py","--limit","4","--check","--output",str(ROOT/"kv_results"/"smoke4"))
        return
    status()
    if a.status:
        return
    print("第一阶段：CMMLU 全量续测，保留已有完整批次。",flush=True)
    run("kv_cmmlu.py","--full","--tokens",str(a.tokens),"--output",str(FULL))
    print("第二阶段：各模式独立进程，预热 2 次，使用相同的前 12 道题计时。",flush=True)
    run("kv_profile.py",str(FULL),"--count","12","--warmup","2","--gpu","4")
    print("已完成。",FULL/"comparison.csv",FULL/"pairwise.csv",sep="\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("已中断。重新运行本文件即可续测。")
    except subprocess.CalledProcessError as exc:
        sys.exit(f"子程序停止，退出码 {exc.returncode}。已保存的完整批次可继续使用。")
