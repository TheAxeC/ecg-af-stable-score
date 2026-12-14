# The Python a packed environment carries, so no job depends on the Python a cluster has. The environment build unpacks
# the python-build-standalone build of the CPython version the environment was made with into the environment folder
# as python/; the jobs run <env>/python/bin/python3 with PYTHONPATH at the environment's site-packages. Each build is
# fetched from its fixed release URL and checked against its SHA-256 before it is unpacked.
#   source hpc/python.sh; fetch_python <version> <environment folder>
fetch_python() {
  local v="$1" d="$2" rel sha url f
  case "$v" in
    3.10.12) rel=20230726; sha=a476dbca9184df9fc69fe6309cda5ebaf031d27ca9e529852437c94ec1bc43d3 ;;
    3.10.20) rel=20260303; sha=c830fc25bc6e318e7ad4961caadee6cc79c041c122884c90ecfad4fe02e20344 ;;
    3.12.3)  rel=20240415; sha=a73ba777b5d55ca89edef709e6b8521e3f3d4289581f174c8699adfb608d09d6 ;;
    3.13.5)  rel=20250612; sha=f50dc28cfe99eccdadd4e74c2384607f7d5f50fc47447a39a4e24a793c07a9eb ;;
    *) echo "ERROR: hpc/python.sh lists no python-build-standalone build for Python $v" >&2; return 1 ;;
  esac
  url="https://github.com/astral-sh/python-build-standalone/releases/download/$rel/cpython-$v%2B$rel-x86_64-unknown-linux-gnu-install_only.tar.gz"
  mkdir -p "$d"; f="$d/.python-$v.tar.gz"
  curl -fsSL "$url" -o "$f" || { echo "ERROR: could not download $url" >&2; return 1; }
  echo "$sha  $f" | sha256sum -c --quiet - || { echo "ERROR: the SHA-256 of $url does not match" >&2; rm -f "$f"; return 1; }
  rm -rf "$d/python"; tar xzf "$f" -C "$d"; rm -f "$f"
  [ -x "$d/python/bin/python3" ] || { echo "ERROR: $f holds no python/bin/python3" >&2; return 1; }
}
