"""Run the native CUDA RI-K CLI regression with explicit binaries and device."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import time


WATER_DIMER = """\
[geom]
name = "water_dimer"
unit = "angstrom"
position = '''
O  0.0000000   0.0000000  0.0
H  0.9572000   0.0000000  0.0
H -0.2399870   0.9272970  0.0
O  2.9100000   0.0000000  0.0
H  3.4958000   0.7572000  0.0
H  3.4958000  -0.7572000  0.0
'''
"""
MPI_RANK_INPUT = """\
#!/bin/sh
rank=${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-${PMIX_RANK:-${SLURM_PROCID:-}}}}
case "$rank" in
    0) input=peer.in ;;
    1) input=ctrl.in ;;
    *) echo "Expected MPI rank 0 or 1, got '${rank}'" >&2; exit 2 ;;
esac
exec "$1" -i "$input"
"""
METHODS = ("hf", "b3lypg", "xyg3")
FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
RESIDUAL = re.compile(
    rf"^SCF Change: DM ({FLOAT}); eev ({FLOAT}) Ha; etot ({FLOAT}) Ha; grad ({FLOAT}) Ha",
    re.M,
)
UPLOAD = re.compile(r"^\[ri-k-cuda\] upload (.*)$", re.M)
EVALUATE = re.compile(r"^\[ri-k-cuda\] evaluate (.*)$", re.M)
PREPARE = re.compile(r"^\[scf-prepare-time\] rank=0 iter=(\d+) .+ fock_calls=(\d+)$", re.M)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def deck(method, basis, threads, *, cuda=False, algorithm="ri-incore",
         incremental=False, screen=0.0, batch=8, memory=None, smear=False, use_dm_only=False):
    lines = [
        "[ctrl]", "print_level = 2", f"num_threads = {threads}",
        "grid_generation_level = 3", f'xc = "{method}"', f'algorithm_jk = "{algorithm}"',
        f"basis_path = {json.dumps(str(basis / 'def2-svp'))}",
        f"auxbas_path = {json.dumps(str(basis / 'def2-universal-jkfit'))}",
        'eri_type = "ri-v"', "use_ri_symm = true", f"incremental_fock = {str(incremental).lower()}",
        "charge = 0.0", "spin = 1.0", "spin_polarization = false", "max_scf_cycle = 60",
    ]
    if smear:
        lines += ['smear = "fermi"', "smear_sigma = 0.01"]
    if use_dm_only:
        lines.append("use_dm_only = true")
    lines += ["", "[ctrl.ri_jk]", f"pair_screen_threshold = {screen}", "c3_screen_threshold = 0.0"]
    if cuda:
        lines += ["cuda_device = 0", f"cuda_batch_size = {batch}"]
    if memory is not None:
        lines.append(f"cuda_memory_mb = {memory}")
    lines += ["", "[ctrl.ri_pt2]", 'engine = "cpu"', 'fp_mode = "FP64"',
              "new_driver = true", "", WATER_DIMER]
    return "\n".join(lines)


def launch(directory, cmd, control, env, timeout, *, extra_inputs=None):
    directory.mkdir()
    (directory / "ctrl.in").write_text(control)
    for name, content in (extra_inputs or {}).items():
        (directory / name).write_text(content)
    started = time.monotonic()
    with (directory / "rest.log").open("w") as log:
        result = subprocess.run(
            [*cmd, "-i", "ctrl.in"], cwd=directory, env=env, stdout=log,
            stderr=subprocess.STDOUT, timeout=timeout, check=False,
        )
    write_json(directory / "process.json", {
        "command": [*cmd, "-i", "ctrl.in"], "exit": result.returncode,
        "wall_s": time.monotonic() - started,
    })
    return result.returncode, (directory / "rest.log").read_text()


def reject(directory, cmd, control, env, timeout, patterns, *, extra_inputs=None, preflight=False):
    code, text = launch(directory, cmd, control, env, timeout, extra_inputs=extra_inputs)
    require(code > 0, f"{directory}: expected a normal nonzero exit, got {code}")
    require(not (directory / "rest_results.json").exists(),
            f"{directory}: invalid request wrote a result")
    for pattern in patterns:
        require(re.search(pattern, text, re.I), f"{directory}: expected {pattern!r} in error")
    if preflight:
        require("[ri-build-time]" not in text and "[ri-k-cuda] upload" not in text,
                f"{directory}: a rank started integral preparation after input rejection")
    return code


def values(directory, text, method):
    require("Mission accomplished" in text, f"{directory}: missing REST completion marker")
    molecular = text.rsplit(" by the initial guess", 1)[-1]
    count = re.findall(r"SCF is converged after\s+(\d+) iterations\.", molecular)
    residuals = RESIDUAL.findall(molecular)
    require(len(count) == 1 and residuals, f"{directory}: missing molecular convergence")
    data = json.loads((directory / "rest_results.json").read_text())
    energies = {name: data[name] for name in ("scf_energy", "total_energy")}
    if method == "xyg3":
        for name in ("x_hf", "xc_energy_scf", "xc_energy_xdh", "xdh_energy"):
            energies[name], = data["energies"][name]
        energies["pt2"], energies["os"], energies["ss"] = data["energies"]["pt2"]
    residual = dict(zip(("dm", "eval_ha", "energy_ha", "grad_ha"), map(float, residuals[-1])))
    require(all(math.isfinite(value) for value in [*energies.values(), *residual.values()]),
            f"{directory}: non-finite energy or SCF residual")
    return {"iterations": int(count[0]), "residual": residual, "energy": energies}


def key_values(line):
    return dict(token.split("=", 1) for token in line.split())


def cuda_calls(directory, text, method, iterations):
    uploads = [key_values(line) for line in UPLOAD.findall(text)]
    evaluations = [key_values(line) for line in EVALUATE.findall(text)]
    require(len(uploads) == 1, f"{directory}: expected exactly one RI upload")
    expected = {"device": "0", "nao": "48", "naux": "226", "nocc": "10",
                "batch": "8", "upload_count": "1"}
    require(all(uploads[0].get(k) == v for k, v in expected.items()),
            f"{directory}: unexpected molecular RI upload {uploads[0]}")
    for record in [*uploads, *evaluations]:
        wall = float(record["wall_s"])
        require(record.get("upload_count") == "1" and math.isfinite(wall) and wall >= 0,
                f"{directory}: invalid upload reuse or timing")
    # PAO is prepared by the CPU. Each variational iteration must use CUDA K.
    init = text.index("PAO guess:")
    first_gpu = text.index("[ri-k-cuda] upload ")
    guess_energy = text.index(" by the initial guess", first_gpu)
    converged = text.rindex("SCF is converged")
    require(init < first_gpu < guess_energy < converged,
            f"{directory}: CUDA used an unexpected SCF stage")
    require(len(EVALUATE.findall(text[first_gpu:guess_energy])) == 1,
            f"{directory}: initial molecular Fock did not use CUDA")
    cursor = guess_energy
    nscf = 0
    steps = list(PREPARE.finditer(text, guess_energy, converged))
    require(len(steps) == iterations, f"{directory}: missing SCF prepare steps")
    for step, prepare in enumerate(steps, 1):
        count = len(EVALUATE.findall(text, cursor, prepare.start()))
        require(int(prepare[1]) == step and count == int(prepare[2]) and count > 0,
                f"{directory}: CUDA K calls do not match Fock calls at iteration {step}")
        nscf += count
        cursor = prepare.end()
    final = len(EVALUATE.findall(text, converged))
    if method == "xyg3":
        post = text.index("Now evaluate", converged)
        post_end = text.index("[xdh-time]", post)
        require(len(EVALUATE.findall(text[post:post_end])) == 1,
                f"{directory}: xDH exchange did not reuse the CUDA K cache")
        final = len(EVALUATE.findall(text[converged:post]))
    require(final == 1, f"{directory}: final SCF Fock did not use CUDA")
    return {"uploads": uploads, "evaluations": len(evaluations), "scf_evaluations": nscf}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rest", type=Path, required=True, help="CUDA-enabled REST executable")
    parser.add_argument("--cpu-only-rest", type=Path, required=True, help="REST without CUDA feature")
    parser.add_argument("--basis", type=Path, required=True, help="directory containing both basis sets")
    parser.add_argument("--output", type=Path, required=True, help="new run artifact directory")
    parser.add_argument("--mpi-launcher", default="mpirun -n 2")
    parser.add_argument("--expected-revision", help="exact REST git commit line for both binaries")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=90.0)
    args = parser.parse_args()
    rest = str(args.rest.resolve(strict=True))
    cpu_only = str(args.cpu_only_rest.resolve(strict=True))
    basis = args.basis.resolve(strict=True)
    for name in ("def2-svp", "def2-universal-jkfit"):
        for element in ("H", "O"):
            path = basis / name / f"{element}.json"
            require(path.is_file(), f"missing basis {path}")
    require(args.threads > 0 and args.timeout > 0, "threads and timeout must be positive")
    run = args.output.resolve()
    run.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, REST_XC_TIME="1", REST_BASIS_DIR=str(basis), PYTHONNOUSERSITE="1")
    for name in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = str(args.threads)
    binaries = {}
    for binary in (rest, cpu_only):
        version = subprocess.run([binary, "--version"], env=env, text=True,
                                 capture_output=True, check=True, timeout=args.timeout).stdout
        stamp = re.search(r"^REST git commit: (.+)$", version, re.M)
        require(stamp is not None, f"{binary}: missing git commit stamp")
        if args.expected_revision is not None:
            require(stamp[1] == args.expected_revision, f"{binary}: revision is {stamp[1]}")
        binaries[binary] = {"sha256": hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
                            "version": version.strip(), "revision": stamp[1]}
    require(binaries[rest]["revision"] == binaries[cpu_only]["revision"],
            "CUDA and CPU-only binaries must use the same source revision")
    write_json(run / "binaries.json", binaries)
    common = {"basis": basis, "threads": args.threads}
    valid_cuda = deck("xyg3", **common, cuda=True)
    # Check feature-off first so a binary that ignores the new keywords fails the regression.
    rejects = {}
    rejects["no-feature"] = reject(
        run / "reject-no-feature", [cpu_only], valid_cuda, env, args.timeout,
        ["this build lacks feature experimental-cuda-ri-k", "input preflight on rank 0"],
        preflight=True,
    )
    for method in METHODS:
        data = {}
        for backend in ("cpu", "cuda"):
            directory = run / f"{method}-{backend}"
            code, log = launch(directory, [rest], deck(method, **common, cuda=(backend == "cuda")),
                               env, args.timeout)
            require(code == 0, f"{directory}: exit {code}")
            data[backend] = values(directory, log, method)
            if backend == "cuda":
                data[backend]["ri_k"] = cuda_calls(directory, log, method, data[backend]["iterations"])
            else:
                require("[ri-k-cuda]" not in log, f"{directory}: default CPU request used CUDA")
        cpu, cuda = data["cpu"], data["cuda"]
        require(cpu["iterations"] == cuda["iterations"], f"{method}: SCF iteration count differs")
        if method == "xyg3":
            require(cpu["iterations"] == 7, "XYG3 water dimer did not converge in 7 iterations")
        differences = {k: abs(cpu["energy"][k] - cuda["energy"][k]) for k in cpu["energy"]}
        for key, difference in differences.items():
            limit = 1e-8 if key in ("total_energy", "scf_energy", "xdh_energy") else 1e-9
            require(difference < limit, f"{method} {key}: {difference:.3e} Ha exceeds {limit:.0e} Ha")
        for key, value in cpu["residual"].items():
            require(math.isclose(value, cuda["residual"][key], rel_tol=1e-3, abs_tol=1e-9),
                    f"{method}: SCF residual {key} changed")
        data["absolute_energy_errors_ha"] = differences
        write_json(run / f"{method}.json", data)
    cases = [
        ("incremental", [rest], deck("xyg3", **common, cuda=True, incremental=True), env,
         [r"incremental[ _]Fock"]),
        ("density-only", [rest], deck("xyg3", **common, cuda=True, use_dm_only=True), env,
         [r"disable use_dm_only"]),
        ("screening", [rest], deck("xyg3", **common, cuda=True, screen=1e-12), env,
         ["screen"]),
        ("no-exchange", [rest], deck("pbe", **common, cuda=True), env,
         [r"neither SCF nor post-SCF requires exact exchange"]),
        ("smearing", [rest], deck("xyg3", **common, cuda=True, smear=True), env,
         [r"integer occupations without smearing"]),
        ("direct", [rest], deck("xyg3", **common, cuda=True, algorithm="ri-direct"), env,
         [r"CUDA RI-K requires an in-core RI-K algorithm"]),
        ("batch", [rest], deck("xyg3", **common, cuda=True, batch=0), env,
         [r"CUDA RI-K batch size must be positive"]),
        ("budget", [rest], deck("xyg3", **common, cuda=True, memory=0), env,
         [r"CUDA RI-K setup on rank 0", r"memory budget exceeded", r"required \d+ bytes, available 0 bytes"]),
        ("no-device", [rest], valid_cuda, dict(env, CUDA_VISIBLE_DEVICES=""), ["CUDA device 0"]),
        ("mpi", [*shlex.split(args.mpi_launcher), rest], valid_cuda, env,
         [r"CUDA RI-K requires one rank; this MPI run has 2 ranks",
          r"input preflight on rank 0", r"input preflight on rank 1"]),
    ]
    for label, cmd, control, case_env, patterns in cases:
        rejects[label] = reject(run / f"reject-{label}", cmd, control, case_env, args.timeout,
                                patterns, preflight=(label == "mpi"))
    rejects["mpi-one-rank"] = reject(
        run / "reject-mpi-one-rank",
        [*shlex.split(args.mpi_launcher), "/bin/sh", "choose-input.sh", rest],
        valid_cuda, env, args.timeout,
        [r"CUDA RI-K requires one rank; this MPI run has 2 ranks", r"input preflight on rank 1",
         r"input preflight on rank 0 stopped because another rank rejected its input"],
        extra_inputs={"choose-input.sh": MPI_RANK_INPUT, "peer.in": deck("xyg3", **common)},
        preflight=True,
    )
    write_json(run / "rejections.json", rejects)
    print(f"CUDA RI-K CLI regression passed: {run}")


if __name__ == "__main__":
    main()
