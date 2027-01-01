"""page.html + numbers + the two programs -> site/index.html and site/data.js.   python3 build.py NUMBERS.json CODEMAP.json"""
import hashlib, html, json, re, subprocess, sys
from pathlib import Path
from types import SimpleNamespace as N
import citation
H = Path(__file__).resolve().parent
ns = lambda o: N(**{k: ns(v) for k, v in o.items()}) if isinstance(o, dict) and all(re.fullmatch(r"[A-Za-z_]\w*", k) for k in o) else {k: ns(v) for k, v in o.items()} if isinstance(o, dict) else o
raw, cmap = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])); D, C = ns(raw), ns(cmap); X, T, NET = D.results.x2, D.results.t2, D.net
FILES = "plan.c", "estimator.c", "controller.py"
PROGRAM = dict(x2=H / "code/controllers/x2", t2=H / "code_t2/controllers/t2"); KB = {r: sum((p / x).stat().st_size for x in FILES) / 1000 for r, p in PROGRAM.items()}
assert all(88 < k < 92 for k in KB.values()), KB   # the text says 90 KB
for x in FILES:
    assert (H / "code/controllers/x2" / x).stat().st_size == cmap["files"][x]["bytes"], (x, "code map is older than the code")
f = lambda x, n=0: f"{x:.{n}f}"
n = lambda x: f"{x:,}"
lines = lambda x: len((H / "code/controllers/x2" / x).read_text().rstrip("\n").split("\n"))
pc = lambda q: f(100 * q["done"] / q["of"])
ours, net = raw["results"], raw["net"]
TEX = []


def tex(s, display=False):
    TEX.append((s, display)); return f"\0{len(TEX) - 1}\0"


eq = lambda s: '<div class="equation">' + "".join(tex(part, True) for part in s.split(r"\qquad")) + "</div>"
def film(tag, title):
    r = raw["films"][tag]; assert r["finished"], tag; joint, away = f(r["joint_deg"], 1), f(r["world_cm"])
    return f'''<figure><video muted playsinline loop preload="none" data-film="films/{tag}.mp4" poster="posters/{tag}.webp" aria-label="{title}"></video><figcaption><h4>{title}</h4><p>{joint}°, {away} cm</p></figcaption></figure>'''


films = lambda *pairs: "".join(film(*p) for p in pairs)
upright = lambda: films(("run", "Running with turns"), ("hop", "Hopping on one leg"), ("fight", "Fighting steps"), ("dance", "Dancing"), ("getup", "Falling to the hands and getting up"), ("crouch", "Walking in a deep crouch"))
floor = lambda: films(("crawl", "Crawling"), ("crawlturn", "Crawling and turning"), ("roll", "Rolling forward from standing"), ("rollback", "Rolling forward from a squat"), ("risefromside", "Getting up from the side"), ("risefromfloor", "Getting up from the hands and knees"))
t2films = lambda: films(("t2_run", "Running with turns"), ("t2_dance", "Dancing"), ("t2_fight", "Fighting steps"), ("t2_getup", "Falling and getting up"), ("t2_roll", "Rolling forward from standing"), ("t2_cartwheel", "Cartwheel"))
cartwheels = lambda: films(("cartwheel", "Cartwheel"), ("cartwheel2", "Cartwheel"), ("cartwheel3", "Cartwheel"))
backflips = lambda: films(("backflip", "Back flip"), ("backflip2", "Back flip"), ("frontflip", "Front flip"))
PARTS = dict(contact=("Contact and dynamics", "Forces on feet, hands, knees and trunk, with their derivatives"), plan=("Planning", "Replay the commands on their way, measure the cost of the plan, improve it in one backward sweep"), flips=("Flips and handstands", "Recognize them in the preview, crouch, launch and tuck, press up on the hands"),
             reference=("Reference", "Extend the preview and fit footsteps and speed to what the robot can do"), estimate=("State estimation", "Pose, velocity, friction, mass centre and command delay from the sensors"), base=("Frame", "Constants, data types and the link to Python"))


def parts():
    assert set(PARTS) | {"comment"} == set(cmap["count"]); order = sorted((p for p in PARTS if p != "base"), key=lambda p: -cmap["count"][p]) + ["base"]
    return "".join(f'''<button data-part="{p}" aria-pressed="{str(not i).lower()}"><b>{PARTS[p][0]}</b><i>{cmap["count"][p]} lines</i><span>{PARTS[p][1]}</span></button>''' for i, p in enumerate(order))


SETS = ("corpus", "Everyday and mixed motions"), ("floor", "On the floor: crawling, rolling, getting up"), ("lafan", "LAFAN1: walking, running, jumping, fighting")
share_of = lambda q, best=False: (f"<b>{pc(q)}%</b>" if best else f"{pc(q)}%") + f" <small>{q['done']} of {q['of']}</small>"
mark = lambda v, best: f"<b>{v}</b>" if best else v


def rows():
    out = []
    for s, title in SETS:
        a = dict(net=net[s], ours=ours["x2"][s]); top = lambda test: max(x[test]["done"] for x in a.values()); joint, away = (min(round(x["sim"][k], d) for x in a.values()) for k, d in (("joint_deg", 1), ("world_cm", 0)))
        for i, (t, name) in enumerate((("net", "SuperMimic"), ("ours", "Ours"))):
            x = a[t]["sim"]; h = a[t]["hard"]; assert x["of"] == 6 * x["clips"] == h["of"]
            head = f"""<th rowspan="2" scope="rowgroup">{title}<small>{x["clips"]} motions</small></th>""" if not i else ""
            cells = share_of(x, x["done"] == top("sim")), share_of(h, h["done"] == top("hard")), mark(f(x["joint_deg"], 1) + "°", round(x["joint_deg"], 1) == joint), mark(f(x["world_cm"]) + " cm", round(x["world_cm"]) == away)
            out.append(f"""<tr{" class=first" if not i else ""}>{head}<td class="who {t}">{name}</td>""" + "".join(f"<td>{v}</td>" for v in cells) + "</tr>")
    return "".join(out)


def rows_t2():
    out = []
    for s, title in SETS + (("cartwheel", "Cartwheels"),):
        x, h = ours["t2"][s]["sim"], ours["t2"][s]["hard"]; assert x["of"] == 6 * x["clips"] == h["of"]
        out.append(f"""<tr class="first"><th scope="row">{title}<small>{x["clips"]} motions</small></th><td>{share_of(x)}</td><td>{share_of(h)}</td><td>{f(x["joint_deg"], 1)}°</td><td>{f(x["world_cm"])} cm</td></tr>""")
    return "".join(out)


gap = lambda s: int(pc(net[s]["sim"])) - int(pc(ours["x2"][s]["sim"]))
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
many = lambda k: WORDS[k] if k < 11 else str(k)


def ratio():
    r = D.both.net.joint_deg / D.both.ours.joint_deg; assert 1.85 < r < 2.3, r
    return "twice"


def share():
    c = cmap["count"]; whole = sum(v for k, v in c.items() if k != "comment"); a, b = (c["contact"] + c["plan"]) / whole, c["estimate"] / whole; assert .2 < b < a < .5, (a, b)
    return f"Of these, {100 * a:.0f}% simulate the robot and improve the plan, and {100 * b:.0f}% estimate its state."


def headline():
    x, t = ours["x2"], ours["t2"]; g = lambda q, s: pc(q[s]["sim"])
    return (f"On 47 motions that the agents never saw, from walking to jumping and fighting, the program for the X2 finished {g(x, 'lafan')}% of the runs and the learned policy {pc(net['lafan']['sim'])}%. On everyday motions the shares are {g(x, 'corpus')}% and {pc(net['corpus']['sim'])}%, and on the floor {g(x, 'floor')}% and {pc(net['floor']['sim'])}%. "
            f"Where both reach the end, the program follows the joints about {ratio()} as closely. It also completes {x['backflip']['sim']['done']} of {x['backflip']['sim']['of']} back flips and {x['frontflip']['sim']['done']} of {x['frontflip']['sim']['of']} front flips. The program for the T2 finished {g(t, 'lafan')}%, {g(t, 'corpus')}% and {g(t, 'floor')}% of the runs on the same three kinds of motion, and {t['cartwheel']['sim']['done']} of {t['cartwheel']['sim']['of']} cartwheels.")


MOST = max(q[t]["slowest"] for r in ours.values() for q in r.values() for t in ("sim", "again")); MOST_HARD = max(q["hard"]["slowest"] for r in ours.values() for q in r.values()); assert MOST < 10 and MOST_HARD < 20 and not any(q[t]["over"] for r in ours.values() for q in r.values() for t in q)
hard3 = lambda r: "{}%, {}% and {}%".format(*(pc(ours[r][s]["hard"]) for s in ("lafan", "corpus", "floor")))


def deployed():
    return f"In a harder test with late commands, weaker motors, sensor errors and a slower computer, the X2 still finished {hard3('x2')} of these runs and the T2 {hard3('t2')}."


def finished():
    o = ours["x2"]["lafan"]["sim"]; fell, t = o["early"], o["types"]; assert gap("floor") == -1 and gap("corpus") == 2 and gap("lafan") > 5, [gap(k) for k in ("floor", "corpus", "lafan")]
    best = max(t, key=lambda k: t[k][0] / t[k][1]).lower(); assert best == "aiming and stumbling" and all(v[0] < v[1] for v in t.values()) and ours["t2"]["lafan"]["sim"]["done"] > o["done"], best
    assert all(q["first"]["done"] == q["again"]["done"] and 2 * q["again"]["of"] == q["sim"]["of"] for r in ours.values() for q in r.values()), "a second execution differs"
    return (f"On the X2, the program trails the learned policy by two percentage points on everyday motions and by {gap('lafan')} on LAFAN1. On the floor it finishes slightly more runs. It falls in every kind of motion, least often in {best}, and {fell[0]} of its {fell[1]} falls on LAFAN1 come within the first second, when the robot starts away from the reference. On the T2, the program finishes more of the LAFAN1 runs than on the X2. "
            f"We executed the first three runs of every motion a second time, and the same number finished on every set of motions.")


def hard():
    x, t, n_ = ours["x2"], ours["t2"], net; two = lambda q: f"{q['hard']['done']} instead of {q['sim']['done']} of {q['sim']['of']}"; assert 0 <= n_["lafan"]["hard"]["done"] - n_["lafan"]["sim"]["done"] < 3 and not x["handstand"]["hard"]["done"] and not x["frontflip"]["hard"]["done"] and all(0 < int(pc(q["floor"]["sim"])) - int(pc(q["floor"]["hard"])) < 4 for q in (x, t))
    return (f"Under these conditions, the program loses little on the floor. On everyday motions the X2 finishes {two(x['corpus'])} runs and the T2 {two(t['corpus'])}, on LAFAN1 the X2 {two(x['lafan'])} and the T2 {two(t['lafan'])}. The learned policy is less sensitive: on LAFAN1 it finishes {n_['lafan']['hard']['done']} runs, about as many as without these conditions. "
            f"Of the acrobatic motions, the cartwheels hold up, with {x['cartwheel']['hard']['done']} of {x['cartwheel']['hard']['of']} runs on the X2 and {t['cartwheel']['hard']['done']} of {t['cartwheel']['hard']['of']} on the T2. The X2 still completes {x['backflip']['hard']['done']} of {x['backflip']['hard']['of']} back flips, but no front flip and no handstand. The harder test of the T2 and of the flips was run before we corrected the leaning floor of the simulation, all others after it.")


def open_cases():
    r, t, h = ours["x2"], ours["t2"], raw["handstand"]; a, x, y = (r[k]["sim"] for k in ("handstand", "frontflip", "sideflip")); assert x["done"] == 5 and x["of"] == 6 and not y["done"] and a["done"] + h["stays"] + h["falls"] == a["of"]
    b, c, d, e = (t[k]["sim"] for k in ("backflip", "frontflip", "sideflip", "handstand")); assert b["done"] == 3 and not c["done"] and d["done"] == 2 and e["done"] == 8
    return (f"The X2 completes the only front flip among the test motions in {many(x['done'])} of {many(x['of'])} runs. Side flips are not solved: it falls in all {many(y['of'])} runs. Handstands are only half solved. The {many(a['of'] // 6)} test motions start upside down. In {a['done']} of {a['of']} runs the robot presses up and stays on its hands, but only after it has rested on its head for {100 * h['head'][0]:.0f} to {100 * h['head'][1]:.0f}% of the run. "
            f"In {many(h['stays'])} runs it stays on its head for longer, and in {many(h['falls'])} it falls.</p><p>The T2 cannot do any of these motions reliably yet. It completes {many(d['done'])} of {many(d['of'])} side flips, {many(b['done'])} of {b['of']} back flips, {many(e['done'])} of {e['of']} handstands and no front flip.")


def slow():
    a = raw["time"]; assert not a["over"] and a["ticks"][1] == 1, "a step over 5 ms"
    return (f"In {n(a['steps'])} steps on the X2, none took longer than {f(a['max'], 1)} ms. On the T2, a typical step takes {f(ours['t2']['lafan']['sim']['typical'], 1)} ms. Over all test runs in simulation, which shared the computer with other programs, the slowest step of either robot took {f(MOST, 1)} ms, and in the harder test with a computer up to three times slower {f(MOST_HARD, 1)} ms. "
            f"This is processor time. A robot has to reserve a core for the controller, because any other program on it would delay the commands further.")


s = (H / "page.html").read_text()
s = re.sub(r"(?m)^\s*\{\{eq\('(.*)'\)\}\}\s*$", lambda m: eq(m[1].replace("\\\\", "\\")), s)   # formulas first: they contain braces
s = re.sub(r"\{\{tex\('(.*?)'\)\}\}", lambda m: tex(m[1].replace("\\\\", "\\")), s)
s = re.sub(r"\{\{(.+?)\}\}", lambda m: str(eval(m.group(1))), s)
js = "const k=require(process.argv[1]);let d='';process.stdin.on('data',x=>d+=x).on('end',()=>console.log(JSON.stringify(JSON.parse(d).map(([s,b])=>k.renderToString(s,{displayMode:b,throwOnError:true})))))"
done = json.loads(subprocess.run(["node", "-e", js, str(H / "site/katex/katex.min.js")], input=json.dumps(TEX), capture_output=True, text=True, check=True).stdout)
s = re.sub("\0(\\d+)\0([.,:;]?)", lambda m: f'<span class="keep">{done[int(m[1])]}{m[2]}</span>' if m[2] else done[int(m[1])], s)
s = re.sub(r"(?<=>)[^<]+", lambda m: re.sub(r"(\d) (KB|MB|ms|mm|cm|m|s)\b", r"\1&nbsp;\2", m[0]), s)
assert "{{" not in re.sub(r"<annotation.*?</annotation>", "", s), "placeholder left"
(H / "site/index.html").write_text("<!doctype html>\n<!-- Written by build.py from page.html. Edit page.html. -->" + s[len("<!doctype html>"):])
code = {r: {x: (p / x).read_text() for x in FILES} for r, p in PROGRAM.items()}
show = dict(why=raw["why"], estimate=raw["estimate"], time={k: raw["time"][k] for k in ("steps", "max", "hist")}, types=dict(net=net["lafan"]["sim"]["types"], ours=ours["x2"]["lafan"]["sim"]["types"]), map=cmap["files"])
(H / "site/data.js").write_text("const DATA = " + json.dumps(show, separators=(",", ":")) + ";\nconst CODE = " + json.dumps(code, ensure_ascii=False).replace("</", "<\\/") + ";\n")
words = len(re.sub(r"<[^>]+>", " ", re.sub(r"<(script|style|math|span class=\"katex).*?</\1>", " ", s, flags=re.S)).split()); print("built,", words, "words with formulas")
# the address of a style or script changes with its content, so that no browser shows a new page with old styles
page = H / "site/index.html"
page.write_text(re.sub(r'(href|src)="([\w./-]+\.(?:css|js))"', lambda m: f'{m[1]}="{m[2]}?v={hashlib.sha256((H / "site" / m[2]).read_bytes()).hexdigest()[:8]}"', page.read_text()))
