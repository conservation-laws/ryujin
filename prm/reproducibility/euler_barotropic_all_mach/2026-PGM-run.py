#!/usr/bin/env python3
"""Run the numerical tests of Section 5 of [2026-PGM] and write the data
files of the figures.

usage: python3 2026-PGM-run.py [options] <group>...

with <group> one of vortex, riemann, 2d_riemann, degond, time_step, acoustic,
implosion, all.
The script

 1. writes one parameter file per run (derived from the parameter files in
    this directory) into its own directory under --rundir,
 2. runs them with concurrent mpiruns; every run is pinned (taskset) to its
    own set of ranks * threads cores, the largest run that fits
    into the free cores starts first,
 3. collects the results into text files in --output (one file per curve,
    tab separated with a header line), and the time step table.

Finished runs (marker file "done") are skipped, so the script can simply be
restarted. With --postprocess the runs are skipped and only the result
files are written.

Example (node with 256 cores):

  python3 2026-PGM-run.py --ryujin /path/to/build/run/ryujin \\
      --cores 256 --rundir runs --output results all

Schemes (key: time stepping scheme, spatial discretization):
  imex11      imex 11                 low order (first-order graph viscosity)
  gsaimex22   gsa imex 22             limited high order
  imex33      imex 33                 limited high order
All schemes are run with dG Q1.

Result files:
  vortex_rates_<scheme>_dg.txt          a_max  L1  Linf   (rates between the
                                        two finest meshes)
  riemann_<scheme>_dg.txt               x  rho  m
  riemann_reference.txt                 x  rho  m
  2d_riemann_<scheme>_dg.txt            density, 201 x 201 lattice
  2d_riemann_reference.txt              density, 401 x 401 lattice
  degond_eps<eps>_<scheme>_dg.txt       x  rho  m
  degond_eps<eps>_reference.txt         x  rho  m
  time_step_dg.txt                      eps  tau_ref  tau  ratio
  acoustic_vortex_dg.txt                eps  a_max  scheme  e_omega_1
                                        amplitude_1  e_omega_10  amplitude_10
    (relative l2 vorticity error and retained pulse amplitude after 1 and
    10 acoustic periods)
  acoustic_snapshot_v1_t<0|0.3>.txt     velocity v_1 at t = 0 and 0.3 acoustic
                                        periods (eps = 0.01, a_max = 1.5,
                                        GSA-IMEX(2,2)), 256 x 128 lattice
  acoustic_snapshot_omega_error_eps<eps>_a<a_max>_<scheme>_dg.txt
                                        vorticity error after 10 periods,
                                        256 x 128 lattice
  radial_implosion_<rho|m_mag>_<scheme>_dg-eps<eps>.txt
                                        density and momentum magnitude,
                                        200 x 200 lattice
  radial_implosion-reference-<rho|m_mag>_eps<eps>.txt
                                        same, 400 x 400 lattice

Lattice files are matrices with a first line "# lattice <nx> <ny>" and rows
from top to bottom. The number of time steps of the radial implosion is
found in the output of the runs, for the explicit scheme in
radial_implosion-reference-time_steps-eps<eps>.
"""
import argparse, glob, math, os, re, shlex, shutil, subprocess, sys
import threading, time

PRMDIR = os.path.dirname(os.path.abspath(__file__))

SCHEMES = {
    "imex11": {"time stepping scheme": "imex 11", "iterations": 0},
    "gsaimex22": {"time stepping scheme": "gsa imex 22", "iterations": 2},
    "imex33": {"time stepping scheme": "imex 33", "iterations": 2},
}

A_MAX = ["%.2f" % (0.05 * k) for k in range(31)]  # 0, 0.05, ..., 1.5
VORTEX_LEVELS = (0, 1, 2, 3)
EPS_DEGOND = ["0.8", "0.3", "0.05", "0.001"]
EPS_TAU = ["1e-1", "1e-2", "1e-3", "1e-4"]
# Mach number and cutoff a_max:
ACOUSTIC = [("0.1", "1.5"), ("0.01", "1.5"), ("0.01", "15"), ("0.001", "1.5")]
ACOUSTIC_SNAPSHOTS = ACOUSTIC[1:]
EPS_IMPLOSION = ["1.0", "0.01"]
SNAPSHOT_EPS = "0.01"


class Job:
    def __init__(self, prm, name, settings, dofs, cost):
        self.prm, self.name, self.settings = prm, name, settings
        self.dofs, self.cost = dofs, cost


def acoustic_name(key, eps, a):
    return "acoustic-%s-dG-eps%s-a%s" % (key, eps, a)


def jobs(group):
    J = []
    if group in ("vortex", "all"):
        for level in VORTEX_LEVELS:
            n = 32 * 2**level
            dofs = 4 * n * n
            for key, scheme in SCHEMES.items():
                for a in A_MAX:
                    J.append(Job("2026-PGM-5.1-isentropic_vortex.prm",
                                 "vortex-%s-dG-a%s-l%d" % (key, a, level),
                                 dict(scheme, **{"a max": a,
                                                 "mesh refinement": level}),
                                 dofs, dofs * n))
    if group in ("riemann", "all"):
        for key, scheme in SCHEMES.items():
            J.append(Job("2026-PGM-5.2-riemann_problem.prm",
                         "riemann-%s-dG" % key, scheme, 400, 400 * 200))
        J.append(Job("2026-PGM-5.2-riemann_problem-reference.prm",
                     "riemann-reference", {}, 20000, 20000 * 10000))
    if group in ("2d_riemann", "all"):
        dofs = 4 * 200 * 200
        for key, scheme in SCHEMES.items():
            J.append(Job("2026-PGM-5.3-2d_riemann_problem.prm",
                         "2d_riemann-%s-dG" % key, scheme, dofs, dofs * 1000))
        J.append(Job("2026-PGM-5.3-2d_riemann_problem-reference.prm",
                     "2d_riemann-reference", {}, 4 * 400 * 400, 4 * 400 * 400 * 1000))
    if group in ("degond", "all"):
        for eps in EPS_DEGOND:
            J.append(Job("2026-PGM-5.4-degond_riemann-reference.prm",
                         "degond-reference-eps%s" % eps,
                         {"k": "%.15g" % (1. / float(eps) ** 2),
                          "mach number": eps},
                         10000, 10000 * 10000 / float(eps)))
            for key, scheme in SCHEMES.items():
                J.append(Job("2026-PGM-5.4-degond_riemann.prm",
                             "degond-%s-dG-eps%s" % (key, eps),
                             dict(scheme, **{"mach number": eps}),
                             2000, 2000 * 1000))
    if group in ("time_step", "all"):
        for eps in EPS_TAU:
            J.append(Job("2026-PGM-5.4-degond_riemann-time_step.prm",
                         "tau-dG-eps%s" % eps, {"mach number": eps}, 400, 400))
            J.append(Job("2026-PGM-5.4-degond_riemann-reference.prm",
                         "tau-reference-dG-eps%s" % eps,
                         {"finite element ansatz": "dG Q1",
                          "subdivisions x": 200,
                          "k": "%.15g" % (1. / float(eps) ** 2),
                          "mach number": eps, "tasks": "",
                          "time stepping scheme": "erk 11",
                          "max cycles": 1}, 400, 400))
    if group in ("acoustic", "all"):
        dofs = 4 * 256 * 128
        for eps, a in ACOUSTIC:
            period = math.sqrt(2.) * float(eps)
            for key, scheme in SCHEMES.items():
                J.append(Job("2026-PGM-5.5-acoustic_vortex.prm",
                             acoustic_name(key, eps, a),
                             dict(scheme, **{"mach number": eps,
                                             "a max": a,
                                             "final time": "%.15g" % (10 * period),
                                             "timer granularity": "%.15g" % period}),
                             dofs, dofs * 1000))
        # Snapshot of the pulse crossing the vortex (pulse at x = 0):
        period = math.sqrt(2.) * float(SNAPSHOT_EPS)
        J.append(Job("2026-PGM-5.5-acoustic_vortex.prm", "acoustic-snapshot",
                     dict(SCHEMES["gsaimex22"],
                          **{"mach number": SNAPSHOT_EPS,
                             "final time": "%.15g" % (0.3 * period),
                             "timer granularity": "%.15g" % (0.3 * period)}),
                     dofs, dofs * 30))
    if group in ("implosion", "all"):
        for eps in EPS_IMPLOSION:
            final_time = "0.3" if eps == "1.0" else "0.1"
            times = {"final time": final_time, "timer granularity": final_time}
            reference = dict(times, **{"k": "%.15g" % (1. / float(eps) ** 2),
                                       "mach number": eps})
            J.append(Job("2026-PGM-5.6-radial_implosion-reference.prm",
                         "radial_implosion-reference-eps%s" % eps, reference,
                         4 * 400 * 400, 4 * 400 * 400 / float(eps)))
            J.append(Job("2026-PGM-5.6-radial_implosion-reference-time_steps.prm",
                         "radial_implosion-reference-time_steps-eps%s" % eps,
                         reference, 4 * 200 * 200, 4 * 200 * 200 / float(eps)))
            dofs = 4 * 200 * 200
            for key, scheme in SCHEMES.items():
                J.append(Job("2026-PGM-5.6-radial_implosion.prm",
                             "radial_implosion-%s-dG-eps%s" % (key, eps),
                             dict(scheme, **dict(times, **{"mach number": eps})),
                             dofs, dofs * 1000))
    return J


#
# Running
#


def configure(job):
    s = open(os.path.join(PRMDIR, job.prm)).read()
    s = re.sub(r"(set basename\s*=).*", r"\1 " + job.name, s)
    for key, value in job.settings.items():
        if key == "max cycles":
            s = s.replace("subsection A - Scheduler\n",
                          "subsection A - Scheduler\n  set max cycles = %s\n"
                          % value, 1)
            continue
        pattern = r"(set %s\s*=).*" % re.escape(key)
        assert re.search(pattern, s), (job.prm, key)
        s = re.sub(pattern, lambda m: m.group(1) + " " + str(value), s)
    return s


class CorePool:
    """Hands out disjoint sets of core ids."""

    def __init__(self, cores):
        self.free = list(cores)
        self.cv = threading.Condition()

    def acquire(self, todo, size):
        """Remove and return the first job of todo that fits into the free
        cores (wait until one fits) and its cores."""
        with self.cv:
            fits = lambda: [j for j in todo if size(j) <= len(self.free)]
            self.cv.wait_for(fits)
            j = fits()[0]
            todo.remove(j)
            taken, self.free = self.free[:size(j)], self.free[size(j):]
            return j, taken

    def release(self, taken):
        with self.cv:
            self.free = sorted(self.free + taken)
            self.cv.notify_all()


def ranks(job, args):
    return max(1, min(args.max_ranks, job.dofs // args.dofs_per_rank))


def run(job, args, cores, log):
    d = os.path.join(args.rundir, job.name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    with open(os.path.join(d, job.name + ".prm"), "w") as f:
        f.write(configure(job))
    command = shlex.split(args.mpirun) + ["-np", str(ranks(job, args)),
                                          args.ryujin, job.name + ".prm"]
    if not args.no_pin:
        command = ["taskset", "-c", ",".join(map(str, cores))] + command
    env = dict(os.environ, DEAL_II_NUM_THREADS=str(args.threads),
               OMP_NUM_THREADS="1", OMP_PROC_BIND="false")
    start = time.time()
    with open(os.path.join(d, "out"), "w") as out:
        r = subprocess.run(command, cwd=d, env=env, stdout=out,
                           stderr=subprocess.STDOUT)
    if r.returncode == 0:
        open(os.path.join(d, "done"), "w").close()
    status = "ok" if r.returncode == 0 else "FAILED (%d)" % r.returncode
    log("%-45s %-12s %3d ranks %8.0fs" % (job.name, status,
                                          ranks(job, args), time.time() - start))


def run_all(J, args):
    todo = [j for j in J
            if not os.path.exists(os.path.join(args.rundir, j.name, "done"))]
    todo.sort(key=lambda j: -j.cost)
    print("%d runs, %d already done" % (len(J), len(J) - len(todo)), flush=True)
    if args.dry_run:
        for j in todo:
            print("  %-45s %3d ranks" % (j.name, ranks(j, args)))
        return

    pool = CorePool(range(args.first_core, args.first_core + args.cores))
    lock = threading.Lock()

    def log(line):
        with lock:
            print(line, flush=True)

    size = lambda j: min(ranks(j, args) * args.threads, args.cores)
    threads = []
    while todo:
        j, cores = pool.acquire(todo, size)

        def work(j=j, cores=cores):
            try:
                run(j, args, cores, log)
            finally:
                pool.release(cores)

        t = threading.Thread(target=work)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()


#
# Postprocessing
#


def write(args, target, header, rows):
    with open(os.path.join(args.output, target), "w") as f:
        f.write("\t".join(header) + "\n")
        f.writelines("\t".join(r) + "\n" for r in rows)


def done(args, name):
    return os.path.exists(os.path.join(args.rundir, name, "done"))


def quantities(args, name, target, periodic, stride=1):
    """Join the point positions and the final instantaneous values of the
    Quantities task into a table "x rho m" sorted by x. The sort is stable,
    so that the two values of a dG function at a vertex keep their order.
    For periodic cG the point x = 1 is constrained; repeat the value at
    x = 0."""
    if not done(args, name):
        print("  missing:", name)
        return
    d = os.path.join(args.rundir, name)
    points = sorted(glob.glob(os.path.join(d, "*-interior-R*-points.dat")))[0]
    values = sorted(glob.glob(os.path.join(d, "*-interior-R*-instantaneous.dat")))[-1]
    read = lambda f: [l.split() for l in open(f) if l.strip() and l[0] != "#"]
    rows = sorted(([float(p[0]), float(v[0]), float(v[1])]
                   for p, v in zip(read(points), read(values))),
                  key=lambda r: r[0])
    if periodic and rows[-1][0] < 1.:
        rows.append([1.] + rows[0][1:])
    rows = rows[::stride] + ([rows[-1]] if (len(rows) - 1) % stride else [])
    write(args, target, ("x", "rho", "m"),
          [("%.8g" % x, "%.15g" % r, "%.15g" % m) for x, r, m in rows])


def dt(args, name):
    out = open(os.path.join(args.rundir, name, "out")).read()
    return float(re.findall(r"dt = ([0-9.e+-]+)", out)[-1])


def errors(args, name):
    """Final L1 and Linf errors (the error log lists t, Linf, L1, L2)."""
    if not done(args, name):
        raise FileNotFoundError(name)
    f = os.path.join(args.rundir, name, name + "-error.log")
    line = [l for l in open(f) if l.strip() and l[0] != "#"][-1]
    t, linf, l1, l2 = map(float, line.split())
    return l1, linf

def riemann_2d_lattice(args, name, files, reference):
    """Read the point values of the Quantities task of a run on the vertices
    of the uniform 200 x 200 (reference: 400 x 400) mesh of [0, 1] x [0, 1],
    including both ends of the non-periodic domain (values of dG degrees of
    freedom at the same vertex are averaged) and return a list of arrays
    (rho, m_1, m_2) per output time."""
    import numpy as np
    d = os.path.join(args.rundir, name)
    read = lambda f: np.array([l.split() for l in open(f)
                               if l.strip() and l[0] != "#"], dtype=float)
    p = read(sorted(glob.glob(os.path.join(d, "*-interior-R*-points.dat")))[0])
    nx = 200 if reference == 1 else 400
    ny = 200 if reference == 1 else 400
    i = np.rint(p[:, 0] * nx).astype(int)
    j = np.rint(p[:, 1] * ny).astype(int)
    count = np.zeros((nx + 1, ny + 1))
    np.add.at(count, (i, j), 1.)
    result = []
    for f in files:
        v = read(f)
        fields = []
        for c in range(3):
            a = np.zeros((nx + 1, ny + 1))
            np.add.at(a, (i, j), v[:, c])
            fields.append(a / count)
        result.append(fields)
    return result

def riemann_2d_snapshot(args):
    for key in SCHEMES:
        name = "2d_riemann-%s-dG" % key
        if not done(args, name):
            print(" missing:",name)
            continue
        files = sorted(glob.glob(os.path.join(
            args.rundir, name, "*-interior-R*-instantaneous.dat")))
        state = riemann_2d_lattice(args, name, files[-1:], 1)[0]
        write_lattice(args, "2d_riemann_%s_dg.txt" % key, state[0])
    name = "2d_riemann-reference"
    if not done(args, name):
        print(" missing:",name)
        return
    files = sorted(glob.glob(os.path.join(
        args.rundir, name, "*-interior-R*-instantaneous.dat")))
    state = riemann_2d_lattice(args, name, files[-1:], 2)[0]
    write_lattice(args, "2d_riemann_reference.txt", state[0])

def lattice(args, name, files):
    """Read the point values of the Quantities task of a run on the uniform
    256 x 128 lattice of [-1, 1] x [-0.5, 0.5] (values of dG degrees of
    freedom at the same vertex are averaged) and return a list of arrays
    (rho, m_1, m_2) per output time."""
    import numpy as np
    d = os.path.join(args.rundir, name)
    read = lambda f: np.array([l.split() for l in open(f)
                               if l.strip() and l[0] != "#"], dtype=float)
    p = read(sorted(glob.glob(os.path.join(d, "*-interior-R*-points.dat")))[0])
    nx, ny = 256, 128
    i = np.rint((p[:, 0] + 1.) * nx / 2.).astype(int) % nx
    j = np.rint((p[:, 1] + 0.5) * ny).astype(int) % ny
    count = np.zeros((nx, ny))
    np.add.at(count, (i, j), 1.)
    result = []
    for f in files:
        v = read(f)
        fields = []
        for c in range(3):
            a = np.zeros((nx, ny))
            np.add.at(a, (i, j), v[:, c])
            fields.append(a / count)
        result.append(fields)
    return result


def vorticity(rho, m1, m2):
    """Vorticity on the lattice (central differences)."""
    import numpy as np
    h = 2. / 256  
    u, v = m1 / rho, m2 / rho
    return ((np.roll(v, -1, 0) - np.roll(v, 1, 0)) -
            (np.roll(u, -1, 1) - np.roll(u, 1, 1))) / (2. * h)

def momentum_mag(rho, m1, m2):
    """Vorticity on the lattice (central differences)."""
    import numpy as np
    return np.sqrt(m1*m1 + m2*m2)

def acoustic_measures(args, name):
    """Relative l2 error of the vorticity and retained pulse amplitude after
    1 and 10 acoustic periods."""
    import numpy as np
    d = os.path.join(args.rundir, name)
    files = sorted(glob.glob(os.path.join(d, "*-interior-R*-instantaneous.dat")))
    states = lattice(args, name, [files[0], files[1], files[-1]])
    amplitude = lambda rho, m1, m2: (m1 / rho).mean(axis=1).max()
    w0, a0 = vorticity(*states[0]), amplitude(*states[0])
    out = []
    for s in states[1:]:
        out.append(np.linalg.norm(vorticity(*s) - w0) / np.linalg.norm(w0))
        out.append(amplitude(*s) / a0)
    return out


def write_lattice(args, target, field):
    """Write a lattice field as a matrix (rows: y from top to bottom)."""
    with open(os.path.join(args.output, target), "w") as f:
        f.write("# lattice %d %d\n" % field.shape)
        for j in reversed(range(field.shape[1])):
            f.write("\t".join("%.8g" % v for v in field[:, j]) + "\n")


def acoustic_snapshots(args):
    """Velocity v_1 at t = 0 and with the pulse on the vortex, and the
    vorticity error after 10 periods."""
    name = "acoustic-snapshot"
    if not done(args, name):
        print("  missing:", name)
    else:
        files = sorted(glob.glob(os.path.join(
            args.rundir, name, "*-interior-R*-instantaneous.dat")))
        for (rho, m1, m2), t in zip(lattice(args, name, files[:2]), ("0", "0.3")):
            write_lattice(args, "acoustic_snapshot_v1_t%s.txt" % t, m1 / rho)
    for eps, a in ACOUSTIC_SNAPSHOTS:
        for key in SCHEMES:
            name = acoustic_name(key, eps, a)
            if not done(args, name):
                continue
            files = sorted(glob.glob(os.path.join(
                args.rundir, name, "*-interior-R*-instantaneous.dat")))
            first, last = lattice(args, name, [files[0], files[-1]])
            write_lattice(args, "acoustic_snapshot_omega_error_eps%s_a%s_%s_dg.txt" %
                          (eps, a, key), vorticity(*last) - vorticity(*first))

def implosion_lattice(args, name, files,reference):
    """Read the point values of the Quantities task of a run on the uniform
    200 x 200 lattice of [-1, 1] x [-1, 1] (values of dG degrees of
    freedom at the same vertex are averaged) and return a list of arrays
    (rho, m_1, m_2) per output time."""
    print(name)
    import numpy as np
    d = os.path.join(args.rundir, name)
    read = lambda f: np.array([l.split() for l in open(f)
                               if l.strip() and l[0] != "#"], dtype=float)
    p = read(sorted(glob.glob(os.path.join(d, "*-interior-R*-points.dat")))[0])
    nx = 200 if reference == 1 else 400
    ny = 200 if reference == 1 else 400
    i = np.rint((p[:, 0] + 1.) * (nx/2.)).astype(int) % nx
    j = np.rint((p[:, 1] + 1.) * (ny/2.)).astype(int) % ny
    count = np.zeros((nx, ny))
    np.add.at(count, (i, j), 1.)
    result = []
    for f in files:
        v = read(f)
        fields = []
        for c in range(3):
            a = np.zeros((nx, ny))
            np.add.at(a, (i, j), v[:, c])
            fields.append(a / count)
        result.append(fields)
    return result

def implosion_snapshot(args):
    for eps in EPS_IMPLOSION:
        for key in SCHEMES:
            name = "radial_implosion-%s-dG-eps%s" % (key, eps)
            if not done(args, name):
                print(" missing:",name)
                continue
            files = sorted(glob.glob(os.path.join(
                args.rundir, name, "*-interior-R*-instantaneous.dat")))
            state = implosion_lattice(args, name, files[-1:],1)[0]
            write_lattice(args, "radial_implosion_rho_%s_dg-eps%s.txt" %
                          (key, eps), state[0])
            write_lattice(args, "radial_implosion_m_mag_%s_dg-eps%s.txt" %
                          (key, eps), momentum_mag(*state))

        name = "radial_implosion-reference-eps%s" % eps
        if not done(args, name):
            print(" missing:",name)
            continue
        files = sorted(glob.glob(os.path.join(
                args.rundir, name, "*-interior-R*-instantaneous.dat")))
        state = implosion_lattice(args, name, files[-1:],2)[0]
        write_lattice(args, "radial_implosion-reference-rho_eps%s.txt" % eps,state[0])
        write_lattice(args, "radial_implosion-reference-m_mag_eps%s.txt" % eps,momentum_mag(*state))

def postprocess(groups, args):
    os.makedirs(args.output, exist_ok=True)
    a = lambda g: g in groups or "all" in groups
    if a("vortex"):
        for key in SCHEMES:
            rows = []
            for am in A_MAX:
                try:
                    coarse, fine = [errors(args, "vortex-%s-dG-a%s-l%d" % (key, am, l))
                                    for l in VORTEX_LEVELS[-2:]]
                except (FileNotFoundError, IndexError, ValueError):
                    print("  missing: vortex-%s-dG-a%s" % (key, am))
                    continue
                rows.append([am] + ["%.4f" % math.log2(c / f)
                                    for c, f in zip(coarse, fine)])
            write(args, "vortex_rates_%s_dg.txt" % key,
                  ("a_max", "L1", "Linf"), rows)
    if a("riemann"):
        for key in SCHEMES:
            quantities(args, "riemann-%s-dG" % key,
                       "riemann_%s_dg.txt" % key, False)
        quantities(args, "riemann-reference", "riemann_reference.txt",
                   False, 10)
    if a("2d_riemann"):
        riemann_2d_snapshot(args)
    if a("degond"):
        for eps in EPS_DEGOND:
            for key in SCHEMES:
                quantities(args, "degond-%s-dG-eps%s" % (key, eps),
                           "degond_eps%s_%s_dg.txt" % (eps, key), True)
            quantities(args, "degond-reference-eps" + eps,
                       "degond_eps%s_reference.txt" % eps, True, 5)
    if a("time_step"):
        rows = []
        for eps in EPS_TAU:
            try:
                tr = dt(args, "tau-reference-dG-eps%s" % eps)
                ti = dt(args, "tau-dG-eps%s" % eps)
            except (FileNotFoundError, IndexError):
                print("  missing: tau-dG-eps%s" % eps)
                continue
            rows.append((eps, "%.3e" % tr, "%.3e" % ti, "%.4g" % (ti / tr)))
        write(args, "time_step_dg.txt", ("eps", "tau_ref", "tau", "ratio"), rows)
    if a("acoustic"):
        rows = []
        for eps, am in ACOUSTIC:
            for key in SCHEMES:
                name = acoustic_name(key, eps, am)
                if not done(args, name):
                    print("  missing:", name)
                    continue
                rows.append([eps, am, key] + ["%.3e" % q for q in
                                              acoustic_measures(args, name)])
        write(args, "acoustic_vortex_dg.txt",
              ("eps", "a_max", "scheme", "e_omega_1", "amplitude_1",
               "e_omega_10", "amplitude_10"), rows)
        acoustic_snapshots(args)
    if a("implosion"):
        implosion_snapshot(args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("groups", nargs="+",
                   choices=("vortex", "riemann", "2d_riemann", "degond", "time_step",
                            "acoustic", "implosion", "all"))
    p.add_argument("--ryujin", default=shutil.which("ryujin") or "ryujin",
                   help="ryujin executable")
    p.add_argument("--mpirun", default="mpirun --bind-to none",
                   help="MPI launcher with options (default: %(default)s)")
    p.add_argument("--cores", type=int, default=os.cpu_count(),
                   help="number of cores to use (default: all)")
    p.add_argument("--first-core", type=int, default=0,
                   help="first core id of the pool (default: 0)")
    p.add_argument("--threads", type=int, default=1,
                   help="threads per MPI rank (default: 1)")
    p.add_argument("--dofs-per-rank", type=int, default=20000,
                   help="MPI ranks of a run: dofs per component / this "
                        "value (default: %(default)s)")
    p.add_argument("--max-ranks", type=int, default=32,
                   help="maximal number of MPI ranks of a run")
    p.add_argument("--rundir", default="runs")
    p.add_argument("--output", default="results")
    p.add_argument("--filter", default=None,
                   help="only runs whose name matches this regex")
    p.add_argument("--no-pin", action="store_true",
                   help="do not pin runs to disjoint cores with taskset")
    p.add_argument("--dry-run", action="store_true",
                   help="list the runs that would be started")
    p.add_argument("--postprocess", action="store_true",
                   help="only write the result files")
    args = p.parse_args()
    args.rundir = os.path.abspath(args.rundir)
    args.output = os.path.abspath(args.output)
    args.ryujin = os.path.abspath(args.ryujin) if os.sep in args.ryujin \
        else args.ryujin

    groups = set(args.groups)
    if not args.postprocess:
        J = [j for g in sorted(groups) for j in jobs(g)]
        J = list({j.name: j for j in J}.values())
        if args.filter:
            J = [j for j in J if re.search(args.filter, j.name)]
        if not args.dry_run:
            os.makedirs(args.rundir, exist_ok=True)
        run_all(J, args)
    if not args.dry_run:
        postprocess(groups, args)
