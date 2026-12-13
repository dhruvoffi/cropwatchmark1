"""Download HarvestStat Africa (yields + boundaries) into data/."""
import shutil
import subprocess
import tempfile
from pathlib import Path

FILES = ["hvstat_africa_data_v1.2.csv", "hvstat_africa_boundary_v1.2.gpkg"]
REPO = "https://github.com/HarvestStat/HarvestStat-Africa.git"


def main(dest="data"):
    dest = Path(dest)
    dest.mkdir(exist_ok=True)
    if all((dest / f).exists() for f in FILES):
        print("data already present")
        return
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", REPO, tmp], check=True)
        subprocess.run(["git", "sparse-checkout", "set", "public"], cwd=tmp, check=True)
        for f in FILES:
            shutil.copy(Path(tmp, "public", f), dest / f)
    print("downloaded", ", ".join(FILES))


if __name__ == "__main__":
    main()
