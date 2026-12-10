# Data

- `msom-willems.xls`: the 38 real-world multi-echelon supply chains of Willems, S. P. (2008),
  "Data set—Real-world multiechelon supply chains used for inventory optimization",
  *Manufacturing & Service Operations Management* 10(1):19–23. Sheet `NN_LL` holds the edge list
  of network `NN` (`sourceStage -> destinationStage`) and sheet `NN_SD` the stage depths.
  This is the only data set used by the current paper.
- `import_matrices.xlsx`: BEA input-output (import) matrices, one sheet per year, read by
  `resilience.core.load_us_economy`.
- `wiot.xlsb` (not committed, 62 MB): World Input-Output Table (WIOD), with the 2014 table in
  sheet `2014`, read by `resilience.core.load_wiot`. Not used by the current paper; obtain it from
  the World Input-Output Database and save it here as `wiot.xlsb` if you need it.
