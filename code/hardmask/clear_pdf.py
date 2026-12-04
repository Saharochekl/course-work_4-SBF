"""Assemble the three-treatment atlas in its own report directory."""
from pathlib import Path
import csv
import re
import subprocess
import tempfile

from .assemble_pdf import FIGURES, BUDGETS
from .distance_tables import CLEAR_COLUMNS
from .inputs import GALAXIES

PDF_NAME = "GO3055_clear_comparison.pdf"

PREAMBLE = r"""\documentclass[11pt,multi=sheet,border=8mm]{standalone}
\usepackage{fontspec,graphicx,xcolor}
\setmainfont{Arial}
\definecolor{ink}{HTML}{20354B}
\definecolor{slate}{HTML}{435768}
\newenvironment{sheet}{\begin{minipage}{256mm}\setlength{\parindent}{0pt}}{\end{minipage}}
\newcounter{folio}
\newcommand{\heading}[2]{%
  \stepcounter{folio}{\small\color{slate}JWST / NIRCam \quad GO-3055 \hfill F150W + F090W}\par\vspace{2mm}
  {\color{ink}\hrule height .6pt}\vspace{3mm}
  {\color{ink}\Large\bfseries #1.\enspace #2\par}\vspace{3mm}}
\newcommand{\foot}[1]{\par\vspace{3mm}{\small\color{slate}#1\hfill\thefolio\,/\,28}\par}
\begin{document}
"""

LEGEND = (r"\textcolor{black}{Чёрный}: исходные значения (clear). \quad "
          r"\textcolor{red}{Красный}: маска $3{,}5\sigma$. \quad "
          r"\textcolor{blue}{Синий}: винзоризация.")
BUDGET = "Цвет подписи NGC обозначает режим обработки; цвет сегмента обозначает источник погрешности."
TABLE_NOTE = (r"В каждом фильтре слева направо: винзоризация, жёсткая маска $3{,}5\sigma$, "
              r"исходные значения (clear). Погрешности $1\sigma$ для JWST включают общую шкалу TRGB.")
CELL = re.compile(r"\d+(?:\.\d+)?\s*±\s*\d+(?:\.\d+)?|…|\.{3}")


def verify_pdf(path, tables):
    meta = subprocess.check_output(["pdfinfo", path], text=True)
    if not re.search(r"^Pages:\s+28$", meta, re.M):
        raise ValueError(f"{path}: expected 26 figures and two final tables")
    for n, page in [(10, 27), (11, 28)]:
        text = subprocess.check_output(["pdftotext","-layout","-f",str(page),"-l",str(page),path,"-"], text=True)
        with (tables/f"Table{n}.csv").open(encoding="utf-8", newline="") as src:
            reader = csv.DictReader(src)
            if tuple(reader.fieldnames) != CLEAR_COLUMNS:
                raise ValueError(f"Unexpected columns in Table{n}")
            expected = {r["Galaxy"]: [r[c].replace(" ", "") or "…" for c in CLEAR_COLUMNS[1:]]
                        for r in reader}
        if tuple(expected) != GALAXIES or f"Таблица {n}." not in text:
            raise ValueError(f"Table{n}: final page or galaxy order")
        header = next((line for line in text.splitlines() if "TRGB" in line and "F110W" in line),"")
        if " ".join(header.split()) != " ".join(CLEAR_COLUMNS):
            raise ValueError(f"Table{n}: PDF headers: {header}")
        found = []
        for line in text.splitlines():
            match = re.match(r"\s*(NGC\s+\d+)\s+(.*)", line)
            if match:
                g = " ".join(match[1].split())
                cells = [c.replace(" ", "").replace("...", "…") for c in CELL.findall(match[2])]
                if cells != expected.get(g):
                    raise ValueError(f"Table{n}: PDF cells differ from CSV in {g}: {cells}")
                found.append(g)
        if tuple(found) != GALAXIES:
            raise ValueError(f"Table{n}: missing or repeated rendered rows")


def build_pdf(report):
    """Use only the fresh figure PDFs and TeX tables; verify the saved atlas before publishing."""
    report = Path(report).resolve()
    body = [PREAMBLE]
    for code, title in FIGURES:
        path = report/"figures"/f"Fig{code}.pdf"
        if not path.is_file():
            raise FileNotFoundError(path)
        body += [r"\begin{sheet}\heading{Рисунок "+code.lstrip("0")+"}{"+title+"}",
                 r"{\centering\includegraphics[width=\linewidth,height=321mm,keepaspectratio]{figures/Fig"+code+r".pdf}\par}",
                 r"\foot{"+(BUDGET if code in BUDGETS else LEGEND)+r"}\end{sheet}"]
    for n, title, units in [(10,"Расстояния до галактик",r"Расстояние $D\pm\sigma_D$, Мпк."),
                            (11,"Модули расстояния до галактик",r"Модуль расстояния $\mu\pm\sigma_\mu$, mag.")]:
        body += [r"\begin{sheet}\heading{Таблица "+str(n)+"}{"+title+"}",units+r"\par\vspace{5mm}",
                 r"{\centering\renewcommand{\arraystretch}{1.40}\setlength{\tabcolsep}{4pt}"
                 r"\resizebox{\linewidth}{!}{\input{tables/Table"+str(n)+r".tex}}\par}\vspace{4mm}",
                 r"\foot{"+TABLE_NOTE+r"}\end{sheet}"]
    source = report/(Path(PDF_NAME).stem+".tex")
    source.write_text("\n".join(body+[r"\end{document}",""]),encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix=".typeset-",dir=report) as tmp:
        run = subprocess.run(["xelatex","-no-shell-escape","-interaction=nonstopmode","-halt-on-error",
                              f"-output-directory={tmp}",source.name],cwd=report,
                             capture_output=True,text=True)
        if run.returncode:
            raise RuntimeError(run.stdout[-3000:] + run.stderr[-1000:])
        log = (Path(tmp)/(source.stem+".log")).read_text(errors="replace")
        for line in log.splitlines():
            if "Missing character:" in line or "Overfull \\" in line:
                raise RuntimeError(line)
        path = Path(tmp)/PDF_NAME
        verify_pdf(path,report/"tables")
        path.replace(report/PDF_NAME)
    return report/PDF_NAME
