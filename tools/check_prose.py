"""Flag stock phrases, dashes and filler in the write-ups.

Scans the LaTeX sources of the report, the paper, the walkthrough and the
workflow document where they exist (they are kept locally, not in git), the
README, docs/ and notes/, and lists every match with its file and line. Code, commands,
math, citations and verbatim blocks are skipped. Run it after editing prose:

    .venv/bin/python tools/check_prose.py            # every finding
    .venv/bin/python tools/check_prose.py --summary  # counts per file

Errors (dashes, stock words, filler, staged openers, contrast formulas, bold
labels) make it exit with status 1. Sentences over 45 words are listed as notes:
some are fine, but each one is worth a second look."""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = (sorted((ROOT / "report").glob("*.tex")) + sorted((ROOT / "report" / "sections").glob("*.tex"))
         + sorted((ROOT / "report" / "walkthrough").glob("*.tex"))
         + sorted((ROOT / "report" / "workflow").glob("*.tex")) + [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md")) + sorted((ROOT / "notes").glob("*.md")))
SKIP = {"preamble.tex"}

WORDS = (r"delve[sd]?|crucial(ly)?|pivotal|intricate|intricacies|tapestry|testament|showcas\w*|underscor\w*|"
         r"highlight(s|ed|ing)?|landscape|garner\w*|bolster\w*|interplay|meticulous\w*|vibrant|enduring|"
         r"seamless\w*|foster\w*|leverag\w*|realm|holistic|nuanced|multifaceted|paramount|groundbreaking|"
         r"cutting-edge|game-?changer|unlock\w*|harness\w*|elevat\w*|empower\w*|embark\w*|journey|commendable|"
         r"invaluable|noteworthy|utili[sz]\w*|facilitat\w*|comprehensive|extensive(ly)?|novel|plethora|myriad|"
         r"notably|importantly|interestingly|remarkabl[ey]|surprising(ly)?|dramatic(ally)?|drastic(ally)?|"
         r"significantly|substantially|fundamentally|essentially|ultimately|arguably|genuinely|truly|actually|"
         r"really|simply|clearly|obviously|undoubtedly|indeed|powerful|key (?:finding|result|insight|takeaway|"
         r"role|factor|step|idea|point|question)s?|serves? as|stands? as|boasts?")
ROBUST_OK = re.compile(r"robust (?:noise )?(?:estimat|scale|statistic)", re.I)
FILLER = (r"it is worth noting|worth noting|it should be noted|it is important to|in order to|due to the fact|"
          r"the fact that|a number of|as such,|in conclusion|in summary|to summari[sz]e|overall,|needless to say|"
          r"keep in mind|at its core|at the end of the day|when it comes to|plays? an? (?:key|crucial|vital|central) role|"
          r"paves? the way|sheds? light|a wide range of|for the first time|to the best of our knowledge")
OPENERS = (r"(?:^|(?<=[.!?]\s))(?:Moreover|Furthermore|Additionally|In addition|Notably|Importantly|Interestingly|"
           r"Crucially|Ultimately|Essentially|Indeed|In short|Put simply|Simply put|Here's|Let's|"
           r"The (?:surprise|catch|twist|good news|bad news|short answer|bottom line|takeaway|lesson|result is clear)"
           r"|Two things|One thing|The answer)\b")
CONTRAST = (r"\bnot (?:just|only|merely)\b|\bisn't\b[^.]{0,60}\bit's\b|\bis not\b[^.;]{0,60}\bbut\b|"
            r"\bnot because\b|\bno longer\b[^.]{0,40}\binstead\b")
DASHES = r"\u2014|\u2013|(?<![-!<])---(?!-)|(?<=\s)--(?=\s)"
CHECKS = [("dash", re.compile(DASHES)), ("word", re.compile(rf"\b(?:{WORDS})\b", re.I)),
          ("filler", re.compile(rf"\b(?:{FILLER})\b", re.I)), ("opener", re.compile(OPENERS)),
          ("contrast", re.compile(CONTRAST, re.I)), ("bold label", re.compile(r"^\s*(?:[-*]|\d+\.)\s+\*\*[^*]+\*\*"))]


def _mask(m):
    return re.sub(r"[^\n]", " ", m.group(0))


def visible(path):
    """the file's prose: same line numbers, with code, math, references and comments blanked."""
    text = path.read_text()
    if path.suffix == ".md":
        text = re.sub(r"```.*?```", _mask, text, flags=re.S)
        text = re.sub(r"`[^`\n]*`", _mask, text)
        text = re.sub(r"\]\([^)]*\)|https?://\S+", _mask, text)
        text = re.sub(r"(?m)^[ |:-]*-{3,}[ |:-]*$", _mask, text)  # table rules
        return text
    text = re.sub(r"(?<!\\)%.*", _mask, text)
    text = re.sub(r"\\begin\{(verbatim|tikzpicture|equation\*?|align\*?)\}.*?\\end\{\1\}", _mask, text, flags=re.S)
    text = re.sub(r"\$\$.*?\$\$|\\\[.*?\\\]|\$[^$]*\$", _mask, text, flags=re.S)
    text = re.sub(r"\\(?:texttt|url|cite[pt]?|ref|label|input|includegraphics|eqref|href|figdir|hypersetup)"
                  r"(?:\[[^\]]*\])?\{[^{}]*\}", _mask, text)
    return text


def sentences(text):
    """(line, words) of each sentence, for the length notes."""
    flat = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?|[{}~]", " ", text)
    out, start = [], 0
    for m in re.finditer(r"[.!?](?=\s+[A-Z(])|\n\s*\n", flat):
        chunk = flat[start:m.end()]
        lead = len(chunk) - len(chunk.lstrip())
        out.append((flat[:start + lead].count("\n") + 1, len(re.findall(r"[A-Za-z0-9][\w'.,%−-]*", chunk))))
        start = m.end()
    return out


def findings(path):
    text = visible(path)
    lines = text.split("\n")
    raw = path.read_text().split("\n")
    out = []
    for k, line in enumerate(lines, 1):
        for name, rx in CHECKS:
            for m in rx.finditer(line):
                if name == "word" and m.group(0).lower() == "robust" and ROBUST_OK.search(line[m.start():]):
                    continue
                out.append((k, name, m.group(0), raw[k - 1].strip()))
    if path.suffix == ".md":
        for k, line in enumerate(raw, 1):
            words = re.findall(r"[A-Za-z][\w-]*", line[2:]) if line.startswith("#") else []
            if len(words) >= 3 and sum(w[0].isupper() for w in words[1:]) >= len(words) - 1:
                out.append((k, "title case", line.strip(), line.strip()))
    return out


def long_sentences(path, limit=45):
    return [(k, n) for k, n in sentences(visible(path)) if n > limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true", help="counts per file only")
    ap.add_argument("--notes", action="store_true", help="also list sentences over 45 words")
    ap.add_argument("paths", nargs="*", help="files to check (default: every write-up)")
    args = ap.parse_args()
    paths = [Path(p).resolve() for p in args.paths] or [p for p in FILES if p.name not in SKIP]
    errors = 0
    for path in paths:
        found = findings(path)
        longs = long_sentences(path)
        errors += len(found)
        name = path.relative_to(ROOT)
        if args.summary:
            if found or longs:
                kinds = {}
                for _, kind, _, _ in found:
                    kinds[kind] = kinds.get(kind, 0) + 1
                print(f"{str(name):45s} {len(found):4d} errors {len(longs):4d} long  "
                      + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
            continue
        for k, kind, match, line in found:
            print(f"{name}:{k}: {kind}: {match!r}: {line[:150]}")
        if args.notes:
            for k, n in longs:
                print(f"{name}:{k}: note: sentence of {n} words")
    print(f"{errors} errors in {len(paths)} files")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
