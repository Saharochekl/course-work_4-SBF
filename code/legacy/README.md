# Historical workflows / Исторические версии

The old notebook-based processor, analysis notebooks, plotting scripts, tests
and documentation are retained for inspection. Neither release entry point
imports them. Frozen article tables are in `materials/baseline/`; existing local
`runs/F150W` and `runs/F090W` were not moved or deleted.

The shared `sbf/sbf_paths.py` accounts for the extra directory level. Individual
older cells/scripts may still require path adjustments: this is an archive,
not the supported release interface. Its requirements retain notebook tooling;
the production requirements live one level above.

Здесь прежний обработчик с исполнением ячеек, анализ, рисовалки, тесты и
документация. Новый код их не импортирует. Это архив для сверки: отдельные старые
ячейки могут требовать поправки путей после переноса. Рабочие FITS и результаты
статьи сохранены локально; таблицы статьи отдельно сохранены в materials/baseline.
