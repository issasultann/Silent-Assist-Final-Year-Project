"""Build cloud/silentassist_cloud.zip + cloud/silentassist_kaggle.ipynb (user-approved
cloud GPU, 2026-12-05). Only research code + the public dataset's SHA-256 list go in;
no data, caches, runs, docs, POC or personal files.  Run from the project root:
    research/.venv/Scripts/python.exe research/scripts/make_cloud_bundle.py
"""
import glob
import json
import os
import zipfile

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
FILES = (sorted(glob.glob(os.path.join(ROOT, "research", "sfegat", "*.py")))
         + [os.path.join(ROOT, "research", p) for p in (
             "scripts/improve_results.py", "scripts/cloud_pipeline.sh", "scripts/improve_report.py",
             "configs/improve.yaml", "data/bnci2014_001/SHA256SUMS.txt", "tests/test_plus.py")])


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t}


CELLS = [
    md("# SilentAssist — SFE-GAT+ training on a free GPU\n"
       "Runs `research/scripts/cloud_pipeline.sh`: download BCI IV-2a (public) → T-CV selection (4 folds) → "
       "SD T→E (5 seeds) → LOSO → LOSO-pretrain+fine-tune → ablations. Pre-registered rules are in the "
       "script header. Resumable: re-run and finished stages are skipped.\n\n"
       "**Kaggle:** Settings → Accelerator = GPU (T4 x2 or P100), Internet = ON. Add the dataset holding "
       "`silentassist_cloud.zip`, then *Save Version → Save & Run All* (background, up to 12 h).\n\n"
       "**Colab:** Runtime → Change runtime type → GPU; upload `silentassist_cloud.zip` in the Files panel; Run all."),
    code("# 1) find the code (a .zip, or a folder if Kaggle unpacked the upload), 2) check GPU and internet\n"
         "import glob, os, shutil, zipfile, urllib.request\n"
         "WORK = '/kaggle/working' if os.path.isdir('/kaggle/working') else '/content'\n"
         "if not os.path.isdir(WORK + '/research/sfegat'):\n"
         "    zips = glob.glob('/kaggle/input/**/silentassist_cloud.zip', recursive=True) + glob.glob(WORK + '/silentassist_cloud.zip')\n"
         "    trees = glob.glob('/kaggle/input/**/research/sfegat/plus_nets.py', recursive=True)\n"
         "    if zips:\n"
         "        zipfile.ZipFile(zips[0]).extractall(WORK)\n"
         "    elif trees:  # Kaggle unpacked the zip: copy the read-only folder to the writable working dir\n"
         "        shutil.copytree(os.path.dirname(os.path.dirname(trees[0])), WORK + '/research')\n"
         "        os.system('chmod -R u+w ' + WORK + '/research')\n"
         "    else:\n"
         "        raise FileNotFoundError('Code not found. Kaggle: Add Input -> your silentassist-code dataset. '\n"
         "                                'Colab: upload silentassist_cloud.zip to ' + WORK)\n"
         "os.chdir(WORK + '/research'); print('code in', os.getcwd())\n"
         "import torch\n"
         "print('torch', torch.__version__, '| GPUs:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])\n"
         "assert torch.cuda.is_available(), ('NO GPU. Kaggle: Settings -> Accelerator -> GPU T4 x2. '\n"
         "                                   'Colab: Runtime -> Change runtime type -> T4 GPU.')\n"
         "try:\n"
         "    urllib.request.urlopen(urllib.request.Request('https://lampx.tugraz.at/~bci/database/001-2014/A01T.mat',\n"
         "                                                  method='HEAD'), timeout=60).close()\n"
         "    print('internet OK')\n"
         "except Exception as e:\n"
         "    print('WARNING: cannot reach the BCI IV-2a mirror. Kaggle: Settings -> Internet ON.', e)"),
    code("# 2) full pipeline (several hours); progress is printed and appended to runs/cloud_pipeline.log\n"
         "!mkdir -p runs && bash scripts/cloud_pipeline.sh 2>&1 | tee -a runs/cloud_pipeline.log"),
    code("# 3) report + ONE zip to download (Kaggle: Output tab; Colab: Files panel). Runs even if step 2 stopped early.\n"
         "!python scripts/improve_report.py --out runs/improve_report.md | tail -40\n"
         "out = shutil.make_archive(WORK + '/silentassist_results', 'zip', root_dir=WORK + '/research', base_dir='runs')\n"
         "print(out, os.path.getsize(out) // 1024, 'KB')"),
]


def cells_v2():
    """v2 notebook (calibration-free / few-shot run): same cells with the v2 names, so a v2 session
    can never pick up the v1 code or overwrite the v1 results."""
    rep = [("silentassist_cloud.zip", "silentassist_cloud_v2.zip"),
           ("'/kaggle/input/**/research/sfegat/plus_nets.py'", "'/kaggle/input/**/research/scripts/cloud_pipeline_v2.sh'"),
           ("scripts/cloud_pipeline.sh", "scripts/cloud_pipeline_v2.sh"),
           ("runs/cloud_pipeline.log", "runs/cloud_pipeline_v2.log"),
           ("'/silentassist_results'", "'/silentassist_results_v2'"),
           ("runs/improve_report.md", "runs/improve_report_v2.md"),
           ("# SilentAssist — SFE-GAT+ training on a free GPU",
            "# SilentAssist v2 — calibration-free (LOSO) and few-shot decoding on a free GPU"),
           ("download BCI IV-2a (public) → T-CV selection (4 folds) → SD T→E (5 seeds) → LOSO → "
            "LOSO-pretrain+fine-tune → ablations.",
            "download BCI IV-2a (public) → LOSO (4 models x 3 seeds, + label-free AdaBN) → few-shot "
            "calibration (k = 5/10/20/72 trials per class).")]
    out = []
    for c in CELLS:
        c = json.loads(json.dumps(c))
        for a, b in rep:
            c["source"] = c["source"].replace(a, b)
        out.append(c)
    return out


def main():
    import sys
    v2 = "--v2" in sys.argv
    out = os.path.join(ROOT, "cloud")
    os.makedirs(out, exist_ok=True)
    files = FILES + ([os.path.join(ROOT, "research", "scripts", "cloud_pipeline_v2.sh"),
                      os.path.join(ROOT, "research", "tests", "test_v2.py")] if v2 else [])
    zpath = os.path.join(out, "silentassist_cloud_v2.zip" if v2 else "silentassist_cloud.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            data = open(f, "rb").read()
            if f.endswith((".sh", ".py", ".yaml", ".txt")):
                data = data.replace(b"\r\n", b"\n")              # Linux line endings
            z.writestr(os.path.relpath(f, ROOT).replace("\\", "/"), data)
    nb = {"cells": cells_v2() if v2 else CELLS,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                      "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    with open(os.path.join(out, "silentassist_kaggle_v2.ipynb" if v2 else "silentassist_kaggle.ipynb"), "w") as f:
        json.dump(nb, f, indent=1)
    print(f"{len(files)} files -> {zpath} ({os.path.getsize(zpath)} bytes); notebook written")


if __name__ == "__main__":
    main()
