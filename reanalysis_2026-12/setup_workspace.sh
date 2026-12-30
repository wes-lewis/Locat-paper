#!/bin/bash
# Recreate the working directory used for the reanalysis: repos at the commits used, scripts, dermis data,
# and the Python/R environments. Written from what was run; not itself run end to end.
# usage: bash setup_workspace.sh [workspace_dir]   (default ~/locat_reeval)
set -euo pipefail
WS=${1:-$HOME/locat_reeval}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WS/out" "$WS/data/dermis"
cd "$WS"

# repositories at the commits used (see envs/repo_commits.txt)
[ -d Locat-paper ] || git clone -q https://github.com/KlugerLab/Locat-paper.git
git -C Locat-paper checkout -q 815394e46da611764a2b9316e628065966ef1a7e
[ -d locat-0.1 ] || git clone -q https://github.com/KlugerLab/Locat.git locat-0.1
git -C locat-0.1 checkout -q 7b3bf2bbc594e2b66f2535e2dc7556f0ced73d77

# scripts run from the workspace root
cp "$HERE"/code/*.py "$HERE"/code/*.sh "$WS"/

# murine dermis E14.5 control counts (GEO GSE255534, sample GSM8074015)
for f in barcodes.tsv.gz features.tsv.gz matrix.mtx.gz; do
  [ -s data/dermis/GSM8074015_E14.5CTL_$f ] || curl -sSfL -o data/dermis/GSM8074015_E14.5CTL_$f \
    https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM8074nnn/GSM8074015/suppl/GSM8074015_E14.5CTL_$f
done

# Python environments (uv); exact versions in envs/*_requirements.txt
command -v uv >/dev/null || { echo "install uv first: https://docs.astral.sh/uv/"; exit 1; }
uv venv -q --python 3.11 .venv          && uv pip install -q --python .venv/bin/python -r "$HERE/envs/venv_requirements.txt"
uv venv -q --python 3.11 .venv_methods  && uv pip install -q --python .venv_methods/bin/python -r "$HERE/envs/venv_methods_requirements.txt"
uv venv -q --python 3.10 .venv_gspa     && uv pip install -q --python .venv_gspa/bin/python -r "$HERE/envs/venv_gspa_requirements.txt"

# R environment for LMD (micromamba), then LocalizedMarkerDetector at the commit used with one build change
cat <<'MSG'
For LMD:
  micromamba create -p <prefix>/lmd -f envs/lmd_conda_env.yml
  git clone https://github.com/KlugerLab/LocalizedMarkerDetector.git LMD_src
  git -C LMD_src checkout f3f9469c12b3bc75ffe7619a0143b4bc553564c7
  sed -i 's/CXX_STD = CXX11/CXX_STD = CXX17/' LMD_src/src/Makevars    # see envs/lmd_source_patch.txt
  PATH=<prefix>/lmd/bin:$PATH R CMD INSTALL LMD_src
  then set PATH and R_HOME to that environment when running bench_ext.py <dataset> lmd (see lmd_queue.sh)
MSG
echo "workspace ready: $WS"
