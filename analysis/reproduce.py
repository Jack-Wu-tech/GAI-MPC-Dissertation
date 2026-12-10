"""Offline verification and reconstruction of dissertation tables and figures."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ZIP_HASH = "5ae9c9ba2c08854bfbfd59246d7a78e0db5c9a813db186841da390f78fb5ec67"
FIGURES = {"PLANT", "PROTOCOL", "CHAINS", "T3", "P10", "HOLDOUT"}


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest():
    manifest = ROOT / "MANIFEST.sha256"
    entries = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        if name in entries or not path.is_relative_to(ROOT) or sha(path) != digest:
            raise ValueError(f"Manifest verification failed for {name}")
        entries[name] = digest
    actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
              if p.is_file() and not {".git", "__pycache__", ".venv"}.intersection(p.relative_to(ROOT).parts)
              and p != manifest}
    if actual != set(entries):
        raise ValueError(f"Inventory mismatch: {actual.symmetric_difference(entries.keys())}")
    return len(entries)


def execute(script, *args, env):
    result = subprocess.run([sys.executable, "-B", str(script), *args], cwd=script.parent,
                            env=env, stdout=subprocess.PIPE, check=True)
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New output directory outside the checkout")
    parser.add_argument("--replay-cartpole", action="store_true", help="Also replay frozen T2-L2/e1")
    parser.add_argument("--replay-transfer", action="store_true", help="Also replay frozen P01/E1")
    args = parser.parse_args()
    output = args.out.resolve()
    if output.is_relative_to(ROOT):
        parser.error("Choose an output directory outside the checkout.")
    verified = verify_manifest()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    archive = ROOT / "supplement/MPC_Companion_v3.zip"
    if sha(archive) != ZIP_HASH:
        raise ValueError("Supplement does not match dissertation Appendix A.5")
    with tempfile.TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        env["MPLCONFIGDIR"] = str(stage / "matplotlib")
        with zipfile.ZipFile(archive) as package:
            package.extractall(stage)
        rebuild = stage / "rebuild_tables.py"
        baseline = execute(rebuild, env=env)
        if baseline != (stage / "EXPECTED_OUTPUT.txt").read_bytes():
            raise ValueError("Default supplement output differs from v3")
        full = execute(rebuild, "--cases", "--sign-intervention", env=env)
        if not full.endswith((stage / "cartpole/sign_intervention/EXPECTED_TABLE_4_3.txt").read_bytes()):
            raise ValueError("Table 4.3 differs from the v3 expected result")
        (output / "v3_tables.txt").write_bytes(full)
        execute(stage / "figures/render_figures.py", env=env)
        images = stage / "figures/figs"
        if {p.stem for p in images.glob("*.png")} != FIGURES:
            raise ValueError("Expected six dissertation figures")
        shutil.copytree(images, output / "figures")
    for study in ("cartpole", "transfer", "holdout"):
        options = ["--rescore"] if study == "transfer" else []
        data = execute(ROOT / "analysis" / (study + ".py"), *options, env=env)
        if study == "transfer":
            rows = [row for row in baseline.splitlines() if row.startswith((b"A,", b"B,"))]
            if len(rows) != 4 or any(row not in data.splitlines() for row in rows):
                raise ValueError("Recalculated Table 5.2 differs from the published table")
        (output / (study + ".txt")).write_bytes(data)
    if args.replay_cartpole:
        replay = execute(ROOT / "analysis/replay_cartpole.py", env=env)
        (output / "cartpole_replay.json").write_bytes(replay)
    if args.replay_transfer:
        execute(ROOT / "analysis/transfer.py", "--replay", "P01", "E1", "--out",
                str(output / "transfer_replay"), env=env)
    receipt = {"status": "passed", "manifest_files_verified": verified, "supplement_sha256": ZIP_HASH,
               "figure_count": len(FIGURES), "cartpole_replay": args.replay_cartpole,
               "transfer_replay": args.replay_transfer,
               "python": sys.version.split()[0],
               "outputs": {p.relative_to(output).as_posix(): sha(p)
                           for p in sorted(output.rglob("*")) if p.is_file()}}
    (output / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {verified} files. Tables, six figures and run receipt: {output}")


if __name__ == "__main__":
    main()
