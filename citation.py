"""The citation on both pages, from CITATION.bib. README.md and CITATION.cff must say the same."""
import html, re
from pathlib import Path
H = Path(__file__).resolve().parent
BIB = (H / "CITATION.bib").read_text().strip(); field = lambda k: re.search(rf"(?m)^\s*{k}\s*=\s*\{{(.*)\}},?$", BIB)[1]
TITLE, URL, AUTHORS = field("title"), field("url"), [tuple(a.split(", ")) for a in field("author").split(" and ")]; DATE = re.search(r"date-released: (\S+)", (H / "CITATION.cff").read_text())[1]
CFF = (H / "CITATION.cff").read_text(); assert CFF.count(TITLE) == 2 and CFF.count(URL) == 2 and DATE[:4] == field("year"), "CITATION.cff differs from CITATION.bib"
assert re.findall(r"family-names: (.+)\n\s+given-names: (.+)", CFF) == AUTHORS, "the authors of CITATION.cff differ from CITATION.bib"
assert BIB in (H / "README.md").read_text(), "README.md does not hold the text of CITATION.bib"


def tags():   # for search engines and reference managers
    pairs = [("citation_title", TITLE)] + [("citation_author", f"{last}, {first}") for last, first in AUTHORS] + [("citation_publication_date", DATE.replace("-", "/")), ("citation_online_date", DATE.replace("-", "/")), ("citation_language", "en"), ("citation_technical_report_institution", field("institution")), ("citation_pdf_url", URL)]
    return "\n  ".join(f'<meta name="{k}" content="{html.escape(v)}">' for k, v in pairs)


def section():
    names = [f"{first} {last}" for last, first in AUTHORS]
    return f'''<section id="citation">
      <h2>Citation</h2>
      <div class="copy"><p>Both pages, the code and the technical report are one work. Please cite the report: {", ".join(names[:-1])} and {names[-1]}, “{html.escape(TITLE)}”, {field("year")}, <a href="{URL}">{re.sub("^https://|/$", "", URL)}</a>. In BibTeX:</p>
<pre class="use"><code id="bibtex">{html.escape(BIB)}</code></pre>
      <p><button id="copy-bibtex">Copy BibTeX</button></p></div>
    </section>'''
