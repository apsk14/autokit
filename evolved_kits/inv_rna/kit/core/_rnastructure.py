"""RNAstructure (Mathews lab) programs for the rnastructure_* tools in core.api. Private.

Every call runs the programs in a temporary directory (they read and write files) with DATAPATH set
to the installed parameter tables; the multithreaded (-smp) builds are used where they exist, with
OMP_NUM_THREADS = the requested thread count.
"""
import os
import re
import subprocess
import tempfile

ROOT = os.path.join(os.path.dirname(__file__), "..", "third_party", "RNAstructure")
EXE = os.path.join(ROOT, "exe")
SMP = {"Fold", "partition", "MaxExpect", "ProbKnot", "stochastic", "bifold", "DuplexFold", "design"}  # not efn2: its -smp build omits the uncertainty
BRACKETS = ["()", "[]", "{}", "<>"]


def run(prog, args, threads=1, cwd=None, timeout=600):
    exe = os.path.join(EXE, prog + "-smp" if prog in SMP and os.path.exists(os.path.join(EXE, prog + "-smp")) else prog)
    env = dict(os.environ, DATAPATH=os.path.join(ROOT, "data_tables"), OMP_NUM_THREADS=str(int(threads)))
    r = subprocess.run([exe, *args], capture_output=True, text=True, cwd=cwd, env=env, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"RNAstructure {prog} failed: {(r.stdout + r.stderr)[-400:]}")
    return r.stdout + r.stderr


def write_fasta(path, name, seq):
    with open(path, "w") as f:
        f.write(f">{name}\n{seq}\n")


def read_ct(path):
    """[(pairs [(i, j) 0-based, i < j], energy or None, sequence)] for every structure in a CT file."""
    lines = open(path).read().splitlines()
    out, k = [], 0
    while k < len(lines):
        head = lines[k].split()
        if not head or not head[0].isdigit():
            k += 1
            continue
        n = int(head[0])
        m = re.search(r"ENERGY\s*=\s*(-?[\d.]+)", lines[k])
        rows = [l.split() for l in lines[k + 1:k + 1 + n]]
        pairs = sorted({(int(r[0]) - 1, int(r[4]) - 1) for r in rows if int(r[4]) > int(r[0])})
        out.append((pairs, float(m.group(1)) if m else None, "".join(r[1] for r in rows)))
        k += n + 1
    return out


def write_ct(path, seq, pairs, name="s"):
    partner = {}
    for i, j in pairs:
        partner[i], partner[j] = j, i
    n = len(seq)
    with open(path, "w") as f:
        f.write(f"{n} {name}\n")
        for k in range(n):
            f.write(f"{k + 1} {seq[k]} {k} {k + 2 if k + 1 < n else 0} {partner[k] + 1 if k in partner else 0} {k + 1}\n")


def to_brackets(n, pairs):
    """Dot-bracket with () for a nested set of pairs and [] {} <> for pairs that cross earlier ones."""
    levels = []  # pairs per bracket type
    s = ["."] * n
    for i, j in sorted(pairs):
        for lv, group in enumerate(levels):
            if all(not (a < i < b < j or i < a < j < b) for a, b in group):
                group.append((i, j))
                break
        else:
            levels.append([(i, j)])
            lv = len(levels) - 1
        if lv >= len(BRACKETS):
            raise ValueError("too many crossing pair levels to write in bracket notation")
        s[i], s[j] = BRACKETS[lv][0], BRACKETS[lv][1]
    return "".join(s)


def from_brackets(st):
    """Pairs of a structure in ()[]{}<> notation (pseudoknots allowed)."""
    stacks = {b[0]: [] for b in BRACKETS}
    close = {b[1]: b[0] for b in BRACKETS}
    pairs = []
    for k, c in enumerate(st):
        if c in stacks:
            stacks[c].append(k)
        elif c in close:
            if not stacks[close[c]]:
                raise ValueError(f"unbalanced {c!r} at {k}")
            pairs.append((stacks[close[c]].pop(), k))
        elif c != ".":
            raise ValueError(f"unexpected character {c!r}")
    if any(stacks.values()):
        raise ValueError("unbalanced structure")
    return sorted(pairs)


class Workdir:
    def __enter__(self):
        self._t = tempfile.TemporaryDirectory()
        return self._t.name

    def __exit__(self, *exc):
        self._t.cleanup()
