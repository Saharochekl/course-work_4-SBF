"""Assemble the paired GO-3055 atlas from completed report assets (no science stages)."""
import csv
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIGURES = [
    ("01", "F150W: остатки во внутренних и внешних кольцах"),
    ("02", "F150W: постоянная калибровка"),
    ("03", "F150W: линейная зависимость от цвета"),
    ("04", "Цветовые зависимости для восьми общих галактик"),
    ("05", "Сопоставление расстояний SBF и TRGB"),
    ("06", "F150W: индивидуальные остатки калибровки LOO"),
    ("07", "F150W: погрешность видимой SBF-величины"),
    ("08", "F150W: погрешность модуля расстояния"),
    ("09", "F090W: остатки во внутренних и внешних кольцах"),
    ("10", "F090W: линейная калибровка по цвету"),
    ("11", "F090W: сопоставление расстояний SBF и TRGB"),
    ("12", "F090W: индивидуальные остатки калибровки LOO"),
    ("13", "F090W: погрешность видимой SBF-величины"),
    ("14", "F090W: погрешность модуля расстояния"),
    ("A1", "F150W: чувствительность измерений к PSF"),
    ("A2", "F090W: чувствительность измерений к PSF"),
    ("A3", "Изменение SBF-величины при обработке хвостов"),
    ("A4", "NGC 3379: распределение нормированных остатков"),
    ("A5", "NGC 1380: распределение нормированных остатков"),
    ("A6", "NGC 4486: распределение нормированных остатков"),
    ("A7", "NGC 1380: спектры мощности F150W"),
    ("A8", "NGC 1380: спектры мощности F090W"),
    ("A9", "Проверка нормировки FFT на синтетических данных"),
    ("B1", "Сравнение F150W и HST F160W"),
    ("B2", "Сравнение F090W и HST F160W"),
    ("B3", "Сопоставление F090W и F150W"),
]
BUDGETS = {"07", "08", "13", "14"}


def build():
    results = ROOT/"runs/hard-mask-3p5"
    latest = json.loads((results/"latest_report.json").read_text())
    report = Path(latest["path"])
    if not latest["complete"] or set(latest["figures"]) != {"Fig"+k for k,_ in FIGURES}:
        raise ValueError("A complete two-band report is required")
    out = ROOT/"output/pdf"
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="go3055-atlas-") as work:
        wd=Path(work)
        body=[r"""\documentclass[multi=sheet,border=6mm]{standalone}
\usepackage{fontspec,graphicx,booktabs,xcolor,array}
\setsansfont{Arial}
\renewcommand{\familydefault}{\sfdefault}
\definecolor{ink}{HTML}{182F40}
\definecolor{muted}{HTML}{526875}
\definecolor{accent}{HTML}{175771}
\newenvironment{sheet}{}{}
\standaloneenv{sheet}
\begin{document}"""]
        def heading(label,title):
            return (r"\begin{sheet}\begin{minipage}{256mm}\sffamily\color{ink}\raggedright"
                    + r"{\small\color{accent}\bfseries JWST / GO-3055}\hfill{\small\color{muted}"
                    + label + r"}\par\vspace{2mm}{\fontsize{17}{21}\selectfont\bfseries " + title
                    + r"}\par\vspace{1.5mm}{\color{muted}\rule{\linewidth}{0.3pt}}\par\vspace{2mm}")
        def footer(page,caption):
            return (r"\par\vspace{3mm}{\small\color{muted}"+caption
                    + r"\hfill "+str(page)+r" / 28}\end{minipage}\end{sheet}")
        for page,(k,title) in enumerate(FIGURES,1):
            src=(results/"publication_budgets" if k in BUDGETS else report/"figures")/f"Fig{k}.pdf"
            if not src.is_file(): raise FileNotFoundError(src)
            shutil.copyfile(src,wd/f"f{k}.pdf")
            label=k.lstrip("0")
            body += [heading("Рисунок "+label,title),r"\centering\includegraphics[width=\linewidth]{f"+k+".pdf}",
                     footer(page,("Цвет подписи NGC: красный — исключение; синий — винзоризация. Цвет сегмента — источник дисперсии."
                                  if k in BUDGETS else "Сравнение винзоризации и исключения пикселей по порогу 3,5σ."))]
        for n,title,unit in [(10,"Расстояния до галактик","Мпк"),(11,"Модули расстояния","mag")]:
            with (report/"tables"/f"Table{n}.csv").open() as f:
                reader=csv.reader(f); cols=next(reader); rows=list(reader)
            if len(rows)!=14 or cols[-2:]!=["F090W 3.5s","F150W 3.5s"]: raise ValueError(cols)
            body += [heading(f"Таблица {n}",title+" · "+unit),
                     r"\par\vspace{3mm}\begingroup\centering\large\renewcommand{\arraystretch}{1.55}",
                     r"\begin{tabular*}{\linewidth}{@{}l@{\extracolsep{\fill}}ccccccc@{}}\toprule",
                     r" & \multicolumn{3}{c}{Сопоставление} & \multicolumn{2}{c}{Винзоризация} & \multicolumn{2}{c}{Исключение пикселей}\\",
                     r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
                     " & ".join(["Галактика"]+cols[1:]) + r"\\\midrule"]
            for row in rows:
                body.append(" & ".join(v.replace(" ± ",r"\,±\,") if v else "…" for v in row)+r"\\")
            body += [r"\bottomrule\end{tabular*}\par\endgroup\vspace{4mm}",
                     r"\normalsize Значения приведены с полной погрешностью $1\sigma$. "
                     r"Для JWST использованы индивидуальные LOO-расстояния; общая составляющая шкалы TRGB равна 0,047 mag. "
                     r"Многоточие обозначает пропуск в литературной выборке.\par",
                     footer(n+17,"TRGB: Chazov et al. · HST F110W и F160W: Jensen et al.")]
        tex=wd/"atlas.tex"; tex.write_text("\n".join(body+[r"\end{document}"]))
        run=subprocess.run(["xelatex","-no-shell-escape","-interaction=nonstopmode","-halt-on-error",tex.name],
                           cwd=wd,capture_output=True,text=True)
        if run.returncode: raise RuntimeError(run.stdout[-3500:])
        log=(wd/"atlas.log").read_text()
        if "Overfull \\hbox" in log or "Missing character:" in log:
            raise RuntimeError("\n".join(l for l in log.splitlines() if "Overfull" in l or "Missing character:" in l)[:1500])
        target=out/"GO3055_hard_mask_3p5_comparison.pdf"
        shutil.copyfile(wd/"atlas.pdf",target)
        return target


if __name__=="__main__":
    print(build())
