"""page_cross.html + numbers/cross.json + code_cross/ -> site/cross.html and site/cross-data.js.   python3 build_cross.py"""
import hashlib, json, re, subprocess
from pathlib import Path
import citation
H = Path(__file__).resolve().parent
D = json.loads((H / "numbers/cross.json").read_text()); P = H / "code_cross"
FILES = {"plan.c": "controller", "estimator.c": "controller", "controller.py": "controller", "robot.h": "controller", "make_robot.py": "tools"}
NAME = D["names"]; MOTION = D["motions"]; EXAM = D["unseen"]; kg = {r: round(v) for r, v in D["mass"].items()}; kg_min, kg_max = min(kg.values()), max(kg.values())
cell, cell0 = D["scaled"], D["x2_gains"]   # robot -> motion -> finished runs of five
rate = {r: (sum(c.values()), D["seeds"] * len(c)) for r, c in cell.items()}; rate0 = {r: (sum(c.values()), D["seeds"] * len(c)) for r, c in cell0.items()}
add = lambda q, who: tuple(sum(q[r][k] for r in who) for k in (0, 1))
tot, tot0, ex, ex0 = add(rate, rate), add(rate0, rate0), add(rate, EXAM), add(rate0, EXAM)
pc = lambda q: f"{100 * q[0] / q[1]:.0f}"
lines = lambda x: f"{len((P / FILES[x] / x).read_text().rstrip().splitlines()):,}"
kb = f"{sum((P / 'controller' / x).stat().st_size for x in ('plan.c', 'estimator.c', 'controller.py', 'robot.h')) / 1000:.0f}"
lam_min, lam_max = (f"{v:.2f}" for v in (min(D["leg_ratio"].values()), max(D["leg_ratio"].values()))); dof_min, dof_max = min(D["joints"].values()), max(D["joints"].values())
TEX = []


def same(x):   # share of lines that are identical to the X2 program of 30 December, from which this one was made; the X2 program has changed since
    return {"plan.c": "76", "estimator.c": "87"}[x]


def tex(s, display=False):
    TEX.append((s, display)); return f"\0{len(TEX) - 1}\0"


eq = lambda s: '<div class="equation">' + "".join(tex(part, True) for part in s.split(r"\qquad")) + "</div>"


def heat():
    order = sorted((r for r in cell if r not in EXAM), key=lambda r: -rate[r][0]) + sorted(EXAM, key=lambda r: -rate[r][0]); n = D["seeds"]
    head = "".join(f'<th scope="col"><span>{MOTION[m]}</span></th>' for m in MOTION); out = []
    for k, r in enumerate(order):
        if k in (0, len(order) - len(EXAM)):
            out.append(f'<tr class="group"><th colspan="{len(MOTION) + 2}">{"Looked at during the development" if not k else "Kept away until the program was frozen"}</th></tr>')
        out.append(f'<tr><th scope="row">{NAME[r]} <small>{kg[r]} kg</small></th>' + "".join(f'<td style="--p:{cell[r][m] / n:.2f}"{" class=low" if cell[r][m] / n < .7 else ""}>{cell[r][m]}</td>' for m in MOTION) + f'<td class="sum">{pc(rate[r])}%</td></tr>')
    share = "".join(f'<td class="sum">{100 * sum(cell[r][m] for r in cell) / n / len(cell):.0f}%</td>' for m in MOTION)
    return f'<table class="heat" aria-labelledby="t1cap"><thead><tr><th></th>{head}<th scope="col"><span>All</span></th></tr></thead><tbody>{"".join(out)}<tr class="all"><th scope="row">All robots</th>{share}<td class="sum"><b>{pc(tot)}%</b></td></tr></tbody></table>'


def weakest():
    n = D["seeds"]; word = lambda x: x[0] if len(x) == 1 else ", ".join(x[:-1]) + " and " + x[-1]; low = lambda m: MOTION[m] if MOTION[m].startswith("Latin") else MOTION[m].lower()
    falls = {m: n * len(cell) - sum(cell[r][m] for r in cell) for m in MOTION}; most = max(falls, key=falls.get); full = sum(rate[r][0] == rate[r][1] for r in rate); w = min(rate, key=lambda r: rate[r][0])
    count = ["None", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight"]
    return (f"{tot[1] - tot[0]} of the {tot[1]} runs end in a fall. {count[full]} of the {len(cell)} robots finish everything, and {sum(not v for v in falls.values())} of the {len(MOTION)} motions are finished by all robots. "
            f"The most difficult motion is {low(most)}, with {falls[most]} falls. " + (f"The weakest robot is the {NAME[w]} with {rate[w][0]} of {rate[w][1]} runs." if sum(v[0] == rate[w][0] for v in rate.values()) == 1 else f"No robot finishes fewer than {rate[w][0]} of {rate[w][1]} runs."))


def refs():
    a, b = D["old_references"], D["new_references"]
    return (f"With the corrected motions and the same program, the vibration of the leg joints fell from {a['vib_leg']:.2f} to {b['vib_leg']:.2f} rad/s and the time in which a standing foot had lost the floor from {100 * a['off']:.0f} to {100 * b['off']:.0f}%. "
            f"Together with the corrections of the drives and the estimator, the finished runs rose from {D['before']} to {tot[0]} of {tot[1]}.")


def controls():
    c = D.get("controls")
    if not c: return ""
    return (f'        <p>With the exact state of the simulation instead of the estimate, {c["true_state"][0]} of {c["true_state"][1]} runs finish. The programs of 30 December that were written for a single robot finish {c["x2_own"][0]} of {c["x2_own"][1]} runs on the X2 Ultra and {c["t2_own"][0]} of {c["t2_own"][1]} on the T2, on the same motions. The generic program finishes {rate["x2_ultra"][0]} and {rate["t2"][0]}.</p>')


s = (H / "page_cross.html").read_text()
s = re.sub(r"(?m)^\s*\{\{eq\('(.*)'\)\}\}\s*$", lambda m: eq(m[1].replace("\\\\", "\\")), s)
s = re.sub(r"\{\{tex\('(.*?)'\)\}\}", lambda m: tex(m[1].replace("\\\\", "\\")), s)
s = re.sub(r"\{\{(.+?)\}\}", lambda m: str(eval(m.group(1))), s)
js = "const k=require(process.argv[1]);let d='';process.stdin.on('data',x=>d+=x).on('end',()=>console.log(JSON.stringify(JSON.parse(d).map(([s,b])=>k.renderToString(s,{displayMode:b,throwOnError:true})))))"
done = json.loads(subprocess.run(["node", "-e", js, str(H / "site/katex/katex.min.js")], input=json.dumps(TEX), capture_output=True, text=True, check=True).stdout)
s = re.sub("\0(\\d+)\0([.,:;]?)", lambda m: f'<span class="keep">{done[int(m[1])]}{m[2]}</span>' if m[2] else done[int(m[1])], s)
s = re.sub(r"(?<=>)[^<]+", lambda m: re.sub(r"(\d) (KB|MB|ms|mm|cm|m|s|kg)\b", r"\1&nbsp;\2", m[0]), s)
(H / "site/cross.html").write_text("<!doctype html>\n<!-- Written by build_cross.py from page_cross.html. Edit page_cross.html. -->" + s[len("<!doctype html>"):])
show = dict(levels=[["All 14 robots", *tot, *tot0], ["The four new robots", *ex, *ex0]])
(H / "site/cross-data.js").write_text("const DATA = " + json.dumps(show) + ";\nconst CODE = " + json.dumps({x: (P / d / x).read_text() for x, d in FILES.items()}, ensure_ascii=False).replace("</", "<\\/") + ";\n")
print("built", tot, tot0, ex, ex0, "same lines", same("plan.c"), same("estimator.c"), kb, "KB")
# the address of a style or script changes with its content, so that no browser shows a new page with old styles
page = H / "site/cross.html"
page.write_text(re.sub(r'(href|src)="([\w./-]+\.(?:css|js))"', lambda m: f'{m[1]}="{m[2]}?v={hashlib.sha256((H / "site" / m[2]).read_bytes()).hexdigest()[:8]}"', page.read_text()))
