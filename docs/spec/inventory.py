import ast, hashlib, os, re
from collections import defaultdict
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SKIP = {".git", "__pycache__", "rl_boss_sessions_latest"}
ENTRY = ["env/boss_env_phase6.py", "env/boss_fight_parallel_env.py",
         "policy/melee_policy.py", "deploy/export_onnx.py"]

RNG = re.compile(r"\brandom\.|rng|np_random|\.(random|randint|uniform|choices?|shuffle|sample|normal|integers)\(")
ENV = re.compile(r"os\.environ|getenv")

def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8-sig") as f:
        return f.read()

files = []
for d, dirs, names in os.walk(ROOT):
    dirs[:] = [x for x in dirs if x not in SKIP]
    files += [os.path.relpath(os.path.join(d, n), ROOT).replace("\\", "/")
              for n in names if n.endswith(".py")]

stems, bases = defaultdict(list), defaultdict(list)
for f in files:
    stems[os.path.basename(f)[:-3]].append(f)
    bases[os.path.basename(f)].append(f)

todo, seen = [e for e in ENTRY if e in files], []
while todo:
    f = todo.pop(0)
    if f in seen:
        continue
    seen.append(f)
    for n in ast.walk(ast.parse(read(f))):
        mods = []
        if isinstance(n, ast.Import):
            mods = [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            mods = [n.module or ""] + [a.name for a in n.names]
        for m in mods:
            for part in m.split("."):
                todo += stems.get(part, [])

out = ["# Inventory", "", "Missing entry files: %s" % [e for e in ENTRY if e not in files], "", "## Duplicate basenames"]
out += ["- %s: %s" % (k, v) for k, v in sorted(bases.items()) if len(v) > 1]
for f in seen:
    src = read(f)
    lines = src.splitlines()
    sha = hashlib.sha1(src.encode()).hexdigest()[:10]
    out += ["", "## %s (%d lines, sha1 %s)" % (f, len(lines), sha)]
    for n in ast.parse(src).body:
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            out.append("- const L%d: %s" % (n.lineno, lines[n.lineno - 1].strip()[:100]))
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out.append("- %s L%d-%d" % (n.name, n.lineno, n.end_lineno))
            if isinstance(n, ast.ClassDef):
                out += ["  - %s L%d-%d" % (m.name, m.lineno, m.end_lineno)
                        for m in n.body if isinstance(m, ast.FunctionDef)]
    for tag, rx in (("RNG", RNG), ("ENV", ENV)):
        out += ["- %s L%d: %s" % (tag, i, s.strip()[:120])
                for i, s in enumerate(lines, 1) if rx.search(s)]

with open(os.path.join(ROOT, "docs", "spec", "INVENTORY.md"), "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(out) + "\n")
print("files in closure:", len(seen), "lines:", len(out))