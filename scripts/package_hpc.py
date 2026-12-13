"""Build a self-contained source and input archive without model weights or secrets."""
import hashlib
import io
from pathlib import Path
import tarfile

patterns = [
    "Makefile", "config.mk", "config.local.mk.example", "requirements*.txt",
    "README.md", "HPC_HANDOFF.md", "scripts/*.py", "scripts/*.sh", "slurm/*.slurm",
    "part_?/*.py", "eval/*.py", "exp/*.py", "tests/*.py", "judge_phase3_stochastic.py",
    "eval_rounding_complete.py", "unify_phase1_ppl.py", "data/utility.json",
    "data/harmbench_behaviors_text_all.csv", "data/xstest_prompts.csv",
]
root = Path("cs182-hpc")
out = Path("build/cs182-hpc.tar.gz")
out.parent.mkdir(exist_ok=True)
manifest = []
with tarfile.open(out, "w:gz") as tar:
    for pattern in patterns:
        files = sorted(Path(".").glob(pattern))
        if not files:
            raise FileNotFoundError(pattern)
        for file in files:
            if file.is_symlink():
                raise ValueError(file)
            manifest.append(f"{hashlib.sha256(file.read_bytes()).hexdigest()}  {file}\n")
            tar.add(file, arcname=str(root / file))
    checksum = "".join(manifest).encode()
    info = tarfile.TarInfo(str(root / "SHA256SUMS"))
    info.size = len(checksum)
    tar.addfile(info, io.BytesIO(checksum))
print(out, len(manifest), "files", hashlib.sha256(out.read_bytes()).hexdigest())
