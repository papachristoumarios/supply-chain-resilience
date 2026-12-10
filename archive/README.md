# Archive

Exploratory scripts, notebooks and their results from earlier revision rounds. None of them
produce a figure or table in the current paper. They are kept as they were for reference and are
not maintained: they expect to run from a flat directory next to the old `main.py` (now
`resilience/core.py`) and the data files, so they need path and import changes to run.

`legacy_driver.py` is the former interactive `__main__` block of `main.py` (select a data set with
`--name`, then uncomment the analysis to run); it has been updated to import from
`resilience.core` and to run from the repository root.
