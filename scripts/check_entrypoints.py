"""Import and parse each active CLI in the configured environment."""
import contextlib
import glob
import os
import runpy
import sys


def main():
    for path in sorted(glob.glob("part_?/part_?.py") + glob.glob("exp/exp_*.py") + [
        "part_1/judge_eval.py", "eval/eval_fp16_stochastic.py", "eval_rounding_complete.py",
        "judge_phase3_stochastic.py", "unify_phase1_ppl.py", "part_5/paired_qat.py"
    ]):
        sys.path[0] = os.path.abspath(os.path.dirname(path))
        sys.argv = [path, "--help"]
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            try:
                runpy.run_path(path, run_name="__main__")
            except SystemExit as exc:
                if exc.code != 0:
                    raise
            else:
                raise RuntimeError(f"{path} did not parse --help")
        print("OK", path)


if __name__ == "__main__":
    main()
