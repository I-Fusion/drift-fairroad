# Shared Python resolver for SITL collect scripts (source from bash).
# Prefers a Linux project venv; never silently uses Windows Scripts/python.exe.
resolve_project_python() {
  local root="$1"
  if [[ -x "${root}/acfl_env/bin/python" ]]; then
    printf '%s\n' "${root}/acfl_env/bin/python"
  elif [[ -x "${root}/fl_env/bin/python" ]]; then
    printf '%s\n' "${root}/fl_env/bin/python"
  else
    printf '%s\n' "${PYTHON:-python3}"
  fi
}

preflight_python() {
  local py="$1"
  echo ">>> Using Python: ${py}"
  if ! "${py}" -c "import sys; print(sys.version)" >/dev/null; then
    echo "ERROR: cannot execute ${py}" >&2
    exit 1
  fi
  if ! "${py}" -c "import numpy, pandas" 2>/dev/null; then
    cat >&2 <<'EOF'
ERROR: this Python cannot import numpy/pandas (missing or ABI mismatch).
Your Windows fl_env/Scripts/python.exe is not used from WSL/Linux.

Create a Linux venv in the repo root, then re-run:
  python3 -m venv acfl_env
  ./acfl_env/bin/pip install -U pip
  ./acfl_env/bin/pip install -r requirements.txt -r requirements-acfl.txt
  # optional SITL extras:
  ./acfl_env/bin/pip install 'pymavlink>=2.4.40' 'MAVProxy>=1.8.70'
EOF
    exit 1
  fi
}
