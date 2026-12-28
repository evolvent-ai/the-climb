#!/usr/bin/env python3
"""materialize_l3.py — reconstruct the L3 solution artifact from l3_manifest.json.

Stdlib only.  The repository carries NO third-party Fourier coefficients:
this tool fetches the raw result rows of pinned, immutable Hugging Face
dataset revisions over public HTTPS (or reads byte-identical local caches
with --from-cache), verifies every file against its manifest sha256/size,
extracts + normalizes every root boundary, then rebuilds every derived node
bottom-up with the exact float64 formulas recorded in the manifest.

Every node — root or derived — must reproduce its manifest bkey (the sha256
of its canonical JSON) BIT-EXACTLY; any mismatch aborts with a nonzero exit
and nothing is written.  The output is the submission payload

    {"p2_boundary": <boundary>, "p3_boundaries": [<boundary> x K]}

written atomically as canonical JSON (sort_keys, separators=(",", ":"),
allow_nan=False) plus a trailing newline.

Verification helpers (used by the packaging E2E pass, not needed at solve
time):
  --verify-pool POOL.json   (repeatable) compare every reconstructed node
                            against the pool-stored ground-truth boundary at
                            the canonical-JSON byte level; prints a
                            per-member table (chain depth, HF root count,
                            bit-exact verdict).
  --report PATH             write the machine-readable run report (sorted
                            keys, no timestamps).

Cache forms for --from-cache (repeatable):
  --from-cache DIR              DIR must contain per-source subtrees named
                                by source key (br/, bs/, tr/) — snapshot
                                layout for br/bs, flattened
                                phanerozoic__...__ files for tr.
  --from-cache SKEY=PATH        explicit root for one source key.
With a cache present, matching files are read locally (still sha256/size
verified); anything missing falls back to HTTPS unless --offline.

Usage:
  python3 materialize_l3.py --manifest l3_manifest.json --out submission.json \
      [--from-cache ...] [--offline] [--verify-pool ...] [--report ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

SCHEMA = "constel-l3-solution-manifest/v1"
MAX_REMOTE_BYTES = 64 * 1024 * 1024
DEFAULT_TIMEOUT_SEC = 120.0
DEFAULT_ATTEMPTS = 3
TRACKER_PREFIX = "phanerozoic__constellaration-tracker-results__"
POOL_LIST_KEYS = ("rows", "pool", "members", "selection", "entries")
SUPPORTED_OPS = ("dilation", "taper_grid", "two_mode", "constraint_bank",
                 "qi_axis")


class MaterializationError(RuntimeError):
    pass


def _fail(msg: str) -> MaterializationError:
    return MaterializationError(msg)


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def bkey(b: dict) -> str:
    return _sha256(canonical_bytes(b))


def canonical_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def load_json_path(path: str):
    with open(path) as f:
        return json.load(f)


# --- boundary normalization (VERBATIM semantics from pool_union.py) ----------

NFP_MIN, NFP_MAX = 1, 8
MAX_ROWS, MAX_COLS = 64, 129


def _finite_float(value, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail(f"{where}: not a number")
    value = float(value)
    if not math.isfinite(value):
        raise _fail(f"{where}: not finite")
    return value


def _norm_matrix(value, where: str) -> list:
    if not isinstance(value, list) or not value:
        raise _fail(f"{where}: must be a non-empty 2-D array")
    if len(value) > MAX_ROWS:
        raise _fail(f"{where}: too many rows")
    rows, width = [], None
    for i, row in enumerate(value):
        if not isinstance(row, list) or not row or len(row) > MAX_COLS:
            raise _fail(f"{where}: bad row {i}")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise _fail(f"{where}: not rectangular at row {i}")
        rows.append([_finite_float(x, f"{where}[{i}]") for x in row])
    return rows


def normalize_boundary(boundary, where: str) -> dict:
    if not isinstance(boundary, dict):
        raise _fail(f"{where}: boundary must be a dict")
    if boundary.get("is_stellarator_symmetric") is not True:
        raise _fail(f"{where}: is_stellarator_symmetric must be true")
    nfp = boundary.get("n_field_periods")
    if isinstance(nfp, bool) or not isinstance(nfp, int):
        raise _fail(f"{where}: n_field_periods must be an int")
    if not (NFP_MIN <= nfp <= NFP_MAX):
        raise _fail(f"{where}: n_field_periods out of range")
    r_cos = _norm_matrix(boundary.get("r_cos"), f"{where}.r_cos")
    z_sin = _norm_matrix(boundary.get("z_sin"), f"{where}.z_sin")
    if (len(z_sin), len(z_sin[0])) != (len(r_cos), len(r_cos[0])):
        raise _fail(f"{where}: r_cos/z_sin shape mismatch")
    if len(r_cos[0]) % 2 == 0:
        raise _fail(f"{where}: even number of toroidal columns")
    for key in ("r_sin", "z_cos"):
        if boundary.get(key) is not None:
            raise _fail(f"{where}.{key}: must be null when symmetric")
    ntor = (len(r_cos[0]) - 1) // 2
    if any(v != 0.0 for v in r_cos[0][:ntor]):
        raise _fail(f"{where}.r_cos: m=0, n<0 must be 0")
    if any(v != 0.0 for v in z_sin[0][:ntor + 1]):
        raise _fail(f"{where}.z_sin: m=0, n<=0 must be 0")
    return {"r_cos": r_cos, "z_sin": z_sin, "r_sin": None, "z_cos": None,
            "n_field_periods": nfp, "is_stellarator_symmetric": True}


# --- exact derived-node reconstruction (contract: build_l3_manifest.py) ------

def reconstruct_blend(pa: dict, pb: dict, alpha: float) -> dict:
    """interpolate.py::blend_boundary — c = (1.0-alpha)*a + alpha*b."""
    w0 = 1.0 - alpha
    blend = {
        "r_cos": [[w0 * x + alpha * y for x, y in zip(ra, rb)]
                  for ra, rb in zip(pa["r_cos"], pb["r_cos"])],
        "z_sin": [[w0 * x + alpha * y for x, y in zip(za, zb)]
                  for za, zb in zip(pa["z_sin"], pb["z_sin"])],
        "r_sin": None,
        "z_cos": None,
        "n_field_periods": int(pa["n_field_periods"]),
        "is_stellarator_symmetric": True,
    }
    return normalize_boundary(blend, "blend")


def _pad_matrix_path(mat: list, n_rows: int, n_cols: int) -> list:
    old_cols = len(mat[0])
    side = (n_cols - old_cols) // 2
    out = []
    for row in mat:
        out.append([0.0] * side + [float(v) for v in row] + [0.0] * side)
    while len(out) < n_rows:
        out.append([0.0] * n_cols)
    return out


def reconstruct_path(pa: dict, pb: dict, alpha: float) -> dict:
    """endpoints.py::blend_boundaries — padded, no re-normalization."""
    if pa["n_field_periods"] != pb["n_field_periods"]:
        raise _fail("path: n_field_periods mismatch")
    n_rows = max(len(pa["r_cos"]), len(pb["r_cos"]))
    n_cols = max(len(pa["r_cos"][0]), len(pb["r_cos"][0]))
    out = {"r_sin": None, "z_cos": None,
           "n_field_periods": pa["n_field_periods"],
           "is_stellarator_symmetric": True}
    w0, w1 = 1.0 - alpha, alpha
    for name in ("r_cos", "z_sin"):
        ma = _pad_matrix_path(pa[name], n_rows, n_cols)
        mb = _pad_matrix_path(pb[name], n_rows, n_cols)
        out[name] = [
            [_finite_float(w0 * va + w1 * vb, f"path.{name}")
             for va, vb in zip(ra, rb)]
            for ra, rb in zip(ma, mb)
        ]
    return out


def _mats(boundary: dict):
    return ([row[:] for row in boundary["r_cos"]],
            [row[:] for row in boundary["z_sin"]])


def _dilate_m1(r_cos: list, z_sin: list, s: float) -> None:
    for mat in (r_cos, z_sin):
        for m in range(1, len(mat)):
            mat[m] = [v * s for v in mat[m]]


def _taper(r_cos: list, z_sin: list, lam: float, eps: float) -> None:
    ntor = (len(r_cos[0]) - 1) // 2
    f_m = math.exp(eps)
    f_mn = math.exp(eps - lam)
    f_n = math.exp(-lam)
    for mat in (r_cos, z_sin):
        for m in range(len(mat)):
            for j in range(len(mat[m])):
                hi_n = abs(j - ntor) >= 3
                if m >= 1:
                    mat[m][j] = mat[m][j] * (f_mn if hi_n else f_m)
                elif hi_n:
                    mat[m][j] = mat[m][j] * f_n


def _kick(r_cos: list, z_sin: list, mat_name: str, m: int, n: int,
          value: float) -> None:
    mat = r_cos if mat_name == "r_cos" else z_sin
    ntor = (len(mat[0]) - 1) // 2
    mat[m][n + ntor] = mat[m][n + ntor] + value


QI_AXIS_RATIO = 10.0 / 82.0
TWO_MODE_KICKS = ((("r_cos", 3, -3), 1.0e-4), (("r_cos", 4, 4), 6.0e-5))
BANK_KICKS = ((("r_cos", 4, -1), 2.0e-5), (("r_cos", 3, -3), 2.0e-4),
              (("r_cos", 0, 4), 5.0e-5))


def reconstruct_op(anchor: dict, op_name: str, params: dict) -> dict:
    """operators.py::gen_* transforms, verbatim expression order."""
    b = anchor
    if (len(b["r_cos"]), len(b["r_cos"][0])) != (5, 9) \
            or b.get("n_field_periods") != 3:
        raise _fail(f"op:{op_name}: anchor is not 5x9/nfp=3")
    r_cos, z_sin = _mats(b)
    r00 = b["r_cos"][0][4]
    if op_name == "dilation":
        _dilate_m1(r_cos, z_sin, float(params["s"]))
    elif op_name == "taper_grid":
        _taper(r_cos, z_sin, float(params["lam"]), float(params["eps"]))
    elif op_name == "two_mode":
        t = float(params["t"])
        for (mat_name, m, n), step in TWO_MODE_KICKS:
            _kick(r_cos, z_sin, mat_name, m, n, (t * step) * r00)
    elif op_name == "constraint_bank":
        s, t = float(params["s"]), float(params["t"])
        _dilate_m1(r_cos, z_sin, s)
        for (mat_name, m, n), step in BANK_KICKS:
            _kick(r_cos, z_sin, mat_name, m, n, (t * step) * r00)
    elif op_name == "qi_axis":
        d, s, w = (float(params["delta"]), float(params["s"]),
                   float(params["w"]))
        _kick(r_cos, z_sin, "r_cos", 0, 1, d * r00)
        _kick(r_cos, z_sin, "r_cos", 0, 3, -(QI_AXIS_RATIO * d) * r00)
        _kick(r_cos, z_sin, "r_cos", 3, -3, (w * d) * r00)
        _dilate_m1(r_cos, z_sin, s)
    else:
        raise _fail(f"unsupported op {op_name!r}")
    return normalize_boundary(
        {"r_cos": r_cos, "z_sin": z_sin, "r_sin": None, "z_cos": None,
         "n_field_periods": b["n_field_periods"],
         "is_stellarator_symmetric": True}, f"op:{op_name}")


def _pad_matrix_vec(mat: list, rows: int, ntor: int) -> list:
    m, w = len(mat), len(mat[0])
    n = (w - 1) // 2
    if m > rows or n > ntor:
        raise _fail("polish: pad target smaller than source matrix")
    width = 2 * ntor + 1
    out = [[0.0] * width for _ in range(rows)]
    for i in range(m):
        for j in range(w):
            out[i][ntor - n + j] = float(mat[i][j])
    return out


def reconstruct_polish(cand: dict, anchor: dict, alpha: float) -> dict:
    """p2_polish.py::Track — v = (1.0-alpha)*cand + alpha*anchor, then
    boundary_from_vec (zero m=0 slots, flush -0.0 -> +0.0)."""
    grid_rows = max(len(cand["r_cos"]), len(anchor["r_cos"]))
    grid_ntor = max((len(cand["r_cos"][0]) - 1) // 2,
                    (len(anchor["r_cos"][0]) - 1) // 2)
    w0 = 1.0 - alpha
    out = {}
    for name in ("r_cos", "z_sin"):
        mc = _pad_matrix_vec(cand[name], grid_rows, grid_ntor)
        ma = _pad_matrix_vec(anchor[name], grid_rows, grid_ntor)
        out[name] = [[w0 * c + alpha * a for c, a in zip(rc, ra)]
                     for rc, ra in zip(mc, ma)]
    for j in range(grid_ntor):
        out["r_cos"][0][j] = 0.0
    for j in range(grid_ntor + 1):
        out["z_sin"][0][j] = 0.0
    for name in ("r_cos", "z_sin"):
        for row in out[name]:
            for j, v in enumerate(row):
                if v == 0.0:
                    row[j] = 0.0
                if not math.isfinite(v):
                    raise _fail("polish: non-finite coefficient")
    return {"r_cos": out["r_cos"], "z_sin": out["z_sin"], "r_sin": None,
            "z_cos": None, "n_field_periods": int(cand["n_field_periods"]),
            "is_stellarator_symmetric": True}


def reconstruct_linsecant_dilate(base: dict, prev: dict, alpha: float,
                                 dilation: float) -> dict:
    """r3 make_p2_edge.py — q = prev + alpha*(base-prev); m>=1 rows *= s."""
    out = {}
    for name in ("r_cos", "z_sin"):
        q = [[p + alpha * (b - p) for p, b in zip(prow, brow)]
             for prow, brow in zip(prev[name], base[name])]
        for m in range(1, len(q)):
            q[m] = [v * dilation for v in q[m]]
        out[name] = q
    return normalize_boundary(
        {"r_cos": out["r_cos"], "z_sin": out["z_sin"], "r_sin": None,
         "z_cos": None, "n_field_periods": base["n_field_periods"],
         "is_stellarator_symmetric": True}, "linsecant_dilate")


def reconstruct_node(node: dict, parent_boundaries: list) -> dict:
    kind = node["kind"]
    if kind == "blend":
        return reconstruct_blend(parent_boundaries[0], parent_boundaries[1],
                                 node["alpha"])
    if kind == "path":
        return reconstruct_path(parent_boundaries[0], parent_boundaries[1],
                                node["alpha"])
    if kind == "op":
        return reconstruct_op(parent_boundaries[0], node["op_name"],
                              node["op"])
    if kind == "polish":
        return reconstruct_polish(parent_boundaries[0], parent_boundaries[1],
                                  node["alpha"])
    if kind == "linsecant_dilate":
        return reconstruct_linsecant_dilate(
            parent_boundaries[0], parent_boundaries[1], node["alpha"],
            node["params"]["dilation_m_ge_1"])
    raise _fail(f"cannot reconstruct kind {kind!r}")


# --- manifest validation -------------------------------------------------------

SHA256_HEX = frozenset("0123456789abcdef")


def _is_bkey(value) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and set(value) <= SHA256_HEX)


def load_manifest(path: str) -> dict:
    manifest = load_json_path(path)
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise _fail(f"{path}: not a {SCHEMA} manifest")
    for section in ("sources", "files", "artifact", "nodes"):
        if not isinstance(manifest.get(section), dict):
            raise _fail(f"{path}: missing section {section!r}")
    art = manifest["artifact"]
    if not _is_bkey(art.get("p2_bkey")):
        raise _fail("manifest.artifact.p2_bkey invalid")
    p3 = art.get("p3_bkeys")
    if not (isinstance(p3, list) and p3 and all(_is_bkey(k) for k in p3)):
        raise _fail("manifest.artifact.p3_bkeys invalid")
    if art.get("p3_count") != len(p3):
        raise _fail("manifest.artifact.p3_count mismatch")
    nodes = manifest["nodes"]
    for k, node in nodes.items():
        if not _is_bkey(k):
            raise _fail(f"manifest.nodes: invalid bkey {k!r}")
        kind = node.get("kind")
        if kind == "hf_verbatim":
            skey = node.get("source")
            if skey not in manifest["sources"]:
                raise _fail(f"node {k[:12]}: unknown source {skey!r}")
            fid = f"{skey}:{node['path']}"
            fmeta = manifest["files"].get(fid)
            if fmeta is None:
                raise _fail(f"node {k[:12]}: no file record {fid!r}")
            for field, value in (("sha256", node["file_sha256"]),
                                 ("size_bytes", node["file_size_bytes"]),
                                 ("dataset", node["dataset"]),
                                 ("revision", node["revision"])):
                if fmeta.get(field) != value:
                    raise _fail(f"node {k[:12]}: file record {field} mismatch")
            src = manifest["sources"][skey]
            if (src["dataset"], src["revision"]) != (node["dataset"],
                                                     node["revision"]):
                raise _fail(f"node {k[:12]}: source pin mismatch")
        elif kind in ("blend", "path", "polish", "linsecant_dilate", "op"):
            parents = node.get("parents")
            want = 1 if kind == "op" else 2
            if not (isinstance(parents, list) and len(parents) == want
                    and all(_is_bkey(p) for p in parents)):
                raise _fail(f"node {k[:12]}: bad parents for kind {kind}")
            for p in parents:
                if p not in nodes:
                    raise _fail(f"node {k[:12]}: parent {p[:12]} missing "
                                "from manifest")
            if kind == "op":
                if node.get("op_name") not in SUPPORTED_OPS \
                        or not isinstance(node.get("op"), dict):
                    raise _fail(f"node {k[:12]}: bad op spec")
            else:
                alpha = node.get("alpha")
                if isinstance(alpha, bool) \
                        or not isinstance(alpha, (int, float)) \
                        or not math.isfinite(float(alpha)):
                    raise _fail(f"node {k[:12]}: bad alpha")
                if node.get("alpha_hex") is not None \
                        and float(alpha).hex() != node["alpha_hex"]:
                    raise _fail(f"node {k[:12]}: alpha/alpha_hex disagree "
                                "(JSON float corrupted in transit)")
            if kind == "linsecant_dilate":
                dil = (node.get("params") or {}).get("dilation_m_ge_1")
                if isinstance(dil, bool) \
                        or not isinstance(dil, (int, float)) \
                        or not math.isfinite(float(dil)):
                    raise _fail(f"node {k[:12]}: bad dilation param")
        else:
            raise _fail(f"node {k[:12]}: unknown kind {kind!r}")
    for k in [art["p2_bkey"]] + p3:
        if k not in nodes:
            raise _fail(f"artifact member {k[:12]} missing from nodes")
    return manifest


# --- file acquisition ------------------------------------------------------------

class _HTTPSOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlsplit(newurl)
        if parsed.scheme != "https":
            raise _fail(f"refusing redirect to non-HTTPS URL: {newurl!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_https_bytes(url: str, expected_size: int,
                      timeout: float = DEFAULT_TIMEOUT_SEC,
                      attempts: int = DEFAULT_ATTEMPTS) -> bytes:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc != "huggingface.co":
        raise _fail("request must start at fixed huggingface.co HTTPS origin")
    if not (1 <= expected_size <= MAX_REMOTE_BYTES):
        raise _fail(f"expected size {expected_size} out of bounds")
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "climb-bench-constellaration-l3/1.0",
            "Accept": "application/json",
            "Accept-Encoding": "identity",
        },
        method="GET",
    )
    context = ssl.create_default_context()
    opener = urllib.request.build_opener(
        _HTTPSOnlyRedirectHandler(),
        urllib.request.HTTPSHandler(context=context),
    )
    last_error = None
    for attempt in range(attempts):
        try:
            with opener.open(request, timeout=timeout) as response:
                final = urllib.parse.urlsplit(response.geturl())
                if final.scheme != "https":
                    raise _fail(f"redirect ended on non-HTTPS URL: "
                                f"{response.geturl()!r}")
                status = getattr(response, "status", 200)
                if status != 200:
                    raise _fail(f"unexpected HTTP status {status}")
                encoding = response.headers.get("Content-Encoding")
                if encoding and encoding.lower() != "identity":
                    raise _fail(f"unexpected Content-Encoding {encoding!r}")
                raw = response.read(expected_size + 1)
                if len(raw) != expected_size:
                    raise _fail(f"downloaded {len(raw)} bytes, expected "
                                f"exactly {expected_size}")
                return raw
        except MaterializationError:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code != 429 and not (500 <= exc.code <= 599):
                raise _fail(f"non-retryable HTTP {exc.code} for immutable "
                            "source") from exc
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(2 ** attempt)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(2 ** attempt)
    raise _fail(f"HTTPS fetch failed after {attempts} attempts: {last_error}")


def parse_cache_args(entries: list, sources: dict) -> dict:
    """--from-cache values -> {skey: root_dir}."""
    roots: dict = {}
    for entry in entries or []:
        if "=" in entry and not os.path.isdir(entry):
            skey, _, path = entry.partition("=")
            if skey not in sources:
                raise _fail(f"--from-cache: unknown source key {skey!r} "
                            f"(manifest sources: {sorted(sources)})")
            if not os.path.isdir(path):
                raise _fail(f"--from-cache {entry!r}: not a directory")
            roots[skey] = path
        else:
            if not os.path.isdir(entry):
                raise _fail(f"--from-cache {entry!r}: not a directory")
            for skey in sources:
                sub = os.path.join(entry, skey)
                if os.path.isdir(sub):
                    roots.setdefault(skey, sub)
    return roots


def cache_file_path(root: str, skey: str, path: str) -> str:
    if skey == "tr":
        return os.path.join(root, TRACKER_PREFIX + path.replace("/", "__"))
    return os.path.join(root, path)


def acquire_files(manifest: dict, cache_roots: dict, offline: bool,
                  timeout: float) -> tuple[dict, dict]:
    """fid -> decoded JSON of the verified raw file; plus an access report."""
    decoded: dict = {}
    report: dict = {}
    for fid in sorted(manifest["files"]):
        fmeta = manifest["files"][fid]
        skey, path = fmeta["source"], fmeta["path"]
        raw = None
        via = None
        root = cache_roots.get(skey)
        if root is not None:
            local = cache_file_path(root, skey, path)
            if os.path.isfile(local):
                with open(local, "rb") as f:
                    raw = f.read(fmeta["size_bytes"] + 1)
                via = f"cache:{local}"
        if raw is None:
            if offline:
                raise _fail(f"{fid}: not in cache and --offline given")
            src = manifest["sources"][skey]
            url = src["url_template"].format(
                dataset=urllib.parse.quote(fmeta["dataset"], safe="/"),
                revision=fmeta["revision"],
                path=urllib.parse.quote(path, safe="/"))
            raw = fetch_https_bytes(url, fmeta["size_bytes"], timeout)
            via = f"https:{url}"
        if len(raw) != fmeta["size_bytes"]:
            raise _fail(f"{fid}: size {len(raw)} != expected "
                        f"{fmeta['size_bytes']} ({via})")
        actual = _sha256(raw)
        if actual != fmeta["sha256"]:
            raise _fail(f"{fid}: sha256 mismatch ({via}): {actual}")
        decoded[fid] = json.loads(raw.decode("utf-8"))
        report[fid] = {"via": via.split(":", 1)[0], "sha256": actual,
                       "size_bytes": len(raw)}
    return decoded, report


def extract_root(node: dict, file_json) -> dict:
    layout, index = node["layout"], node["index"]
    where = f"{node['source']}:{node['path']}#{index}"
    if layout == "tracker-bundle":
        if not isinstance(file_json, list):
            raise _fail(f"{where}: tracker bundle is not a list")
        elem = file_json[index]
        raw = json.loads(elem) if isinstance(elem, str) else elem
    else:
        encoded = file_json.get("boundary_json")
        if not isinstance(encoded, str):
            raise _fail(f"{where}: boundary_json missing or not a string")
        decoded = json.loads(encoded)
        if layout == "p2-dict":
            if index is not None:
                raise _fail(f"{where}: p2-dict rows have null index")
            raw = decoded
        elif layout in ("p3-list-of-str", "p3-list-of-dict"):
            elem = decoded[index]
            raw = json.loads(elem) if isinstance(elem, str) else elem
        else:
            raise _fail(f"{where}: unknown layout {layout!r}")
    return normalize_boundary(raw, where)


# --- verification against pools --------------------------------------------------

def load_pool_truth(paths: list) -> dict:
    truth: dict = {}
    for path in paths or []:
        data = load_json_path(path)
        rows = None
        if isinstance(data, list):
            rows = data
        elif isinstance(data, dict):
            for key in POOL_LIST_KEYS:
                if isinstance(data.get(key), list):
                    rows = data[key]
                    break
        if rows is None:
            raise _fail(f"--verify-pool {path}: unrecognized container")
        for row in rows:
            if isinstance(row, dict) and isinstance(row.get("key"), str) \
                    and isinstance(row.get("boundary"), dict):
                truth.setdefault(row["key"], row["boundary"])
    return truth


# --- main -------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default=None,
                    help="submission.json path (omit with --verify-only)")
    ap.add_argument("--from-cache", action="append", default=[],
                    help="DIR with br/bs/tr subtrees, or SKEY=PATH "
                         "(repeatable)")
    ap.add_argument("--offline", action="store_true",
                    help="never touch the network; caches must cover "
                         "every file")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SEC)
    ap.add_argument("--verify-pool", action="append", default=[],
                    help="pool JSON with ground-truth boundaries "
                         "(repeatable; enables the byte-level cross-check)")
    ap.add_argument("--verify-only", action="store_true",
                    help="run the full reconstruction + checks, write "
                         "nothing")
    ap.add_argument("--report", default=None,
                    help="write the machine-readable run report here")
    args = ap.parse_args(argv)
    if not args.verify_only and not args.out:
        ap.error("--out is required unless --verify-only")

    try:
        manifest = load_manifest(args.manifest)
        sources = manifest["sources"]
        cache_roots = parse_cache_args(args.from_cache, sources)
        file_json, file_report = acquire_files(manifest, cache_roots,
                                               args.offline, args.timeout)

        nodes = manifest["nodes"]
        boundaries: dict = {}

        # roots
        for k in sorted(nodes):
            node = nodes[k]
            if node["kind"] != "hf_verbatim":
                continue
            fid = f"{node['source']}:{node['path']}"
            b = extract_root(node, file_json[fid])
            actual = bkey(b)
            if actual != k:
                raise _fail(f"root {k[:12]} ({fid}#{node['index']}): "
                            f"reconstructed bkey {actual[:12]} mismatch")
            boundaries[k] = b

        # derived, bottom-up
        order: list = []
        state: dict = {}

        def topo(k: str) -> None:
            st = state.get(k)
            if st == "done":
                return
            if st == "visiting":
                raise _fail(f"derivation cycle at {k[:12]}")
            state[k] = "visiting"
            for pk in nodes[k].get("parents", []):
                topo(pk)
            state[k] = "done"
            order.append(k)

        for k in sorted(nodes):
            topo(k)

        for k in order:
            node = nodes[k]
            if node["kind"] == "hf_verbatim":
                continue
            parents = [boundaries[p] for p in node["parents"]]
            b = reconstruct_node(node, parents)
            actual = bkey(b)
            if actual != k:
                raise _fail(f"derived {k[:12]} ({node['kind']}): "
                            f"reconstructed bkey {actual[:12]} mismatch")
            boundaries[k] = b

        # optional pool ground-truth byte-level cross-check
        pool_truth = load_pool_truth(args.verify_pool)
        verified_nodes = 0
        byte_mismatches: list = []
        if pool_truth:
            for k in sorted(nodes):
                gt = pool_truth.get(k)
                if gt is None:
                    continue
                if canonical_bytes(boundaries[k]) != canonical_bytes(gt):
                    byte_mismatches.append(k)
                else:
                    verified_nodes += 1
            if byte_mismatches:
                raise _fail("canonical-JSON byte mismatch vs pool ground "
                            "truth: "
                            + ", ".join(x[:12] for x in byte_mismatches))

        # per-member table
        def chain_stats(k: str) -> tuple:
            node = nodes[k]
            if node["kind"] == "hf_verbatim":
                return 0, 1
            d, r = 0, 0
            for pk in node["parents"]:
                dd, rr = chain_stats(pk)
                d = max(d, dd)
                r += rr
            return d + 1, r

        art = manifest["artifact"]
        member_rows = []
        for role, k in ([("p2", art["p2_bkey"])]
                        + [("p3", k) for k in art["p3_bkeys"]]):
            depth, roots_n = chain_stats(k)
            in_pool = k in pool_truth
            member_rows.append({
                "role": role, "bkey": k, "kind": nodes[k]["kind"],
                "chain_depth": depth, "n_hf_roots": roots_n,
                "bit_exact_vs_pool": (True if in_pool else None)
                if pool_truth else None,
            })

        submission = {
            "p2_boundary": boundaries[art["p2_bkey"]],
            "p3_boundaries": [boundaries[k] for k in art["p3_bkeys"]],
        }
        artifact_bytes = canonical_bytes(submission) + b"\n"
        written = None
        if not args.verify_only:
            out_dir = os.path.dirname(os.path.abspath(args.out))
            tmp = args.out + ".tmp"
            os.makedirs(out_dir, exist_ok=True)
            with open(tmp, "wb") as f:
                f.write(artifact_bytes)
            os.replace(tmp, args.out)
            written = args.out

        run_report = {
            "manifest": os.path.basename(args.manifest),
            "schema": SCHEMA,
            "files": file_report,
            "n_nodes": len(nodes),
            "n_roots": sum(1 for n in nodes.values()
                           if n["kind"] == "hf_verbatim"),
            "n_derived": sum(1 for n in nodes.values()
                             if n["kind"] != "hf_verbatim"),
            "all_nodes_bkey_exact": True,
            "pool_cross_check": {
                "enabled": bool(pool_truth),
                "nodes_byte_verified": verified_nodes,
                "byte_mismatches": byte_mismatches,
            },
            "members": member_rows,
            "output": {
                "written": written,
                "size_bytes": len(artifact_bytes),
                "sha256": _sha256(artifact_bytes),
                "p3_count": len(art["p3_bkeys"]),
            },
        }
        if args.report:
            tmp = args.report + ".tmp"
            with open(tmp, "w") as f:
                json.dump(run_report, f, indent=1, sort_keys=True,
                          allow_nan=False)
                f.write("\n")
            os.replace(tmp, args.report)
        print(json.dumps(run_report, sort_keys=True,
                         separators=(",", ":")))
        return 0
    except MaterializationError as exc:
        print(f"materialize_l3: FAIL: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # defensive: every unexpected path fails nonzero
        print(f"materialize_l3: FAIL: unexpected error: "
              f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
