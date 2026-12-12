# Original FFORMA (Montero-Manso et al. 2020), step 1: the nine M4metalearning forecasting methods
# (auto_arima_forec, ets_forec, nnetar_forec, tbats_forec, stlm_ar_forec, rw_drift_forec, thetaf_forec,
# naive_forec, snaive_forec; the package's own functions, unchanged) one step ahead at origins 0..59
# (history = the first n - 60 + o points, as ts with the series' period). One csv per series in
# <dir>/forecasts/ (resumable): id, origin, method, pred, seconds; a failed fit is NA.
#   Rscript scripts/fforma_orig_forecast.R <dir> <shard> <nshards> [origins, e.g. 0:59] [method ...]
suppressMessages(library(M4metalearning))
a <- commandArgs(TRUE)
dir <- a[1]; shard <- as.integer(a[2]); nshards <- as.integer(a[3])
origins <- if (length(a) >= 4) eval(parse(text = a[4])) else 0:59
methods <- if (length(a) >= 5) a[-(1:4)] else unlist(forec_methods())
out <- file.path(dir, "forecasts"); dir.create(out, showWarnings = FALSE)
s <- read.csv(file.path(dir, "series_full.csv"), stringsAsFactors = FALSE)
set.seed(1)
for (i in seq_len(nrow(s))) {
  if ((i - 1) %% nshards != shard) next
  f <- file.path(out, paste0(s$id[i], ".csv"))
  if (file.exists(f)) next
  y <- as.numeric(strsplit(s$values[i], " ")[[1]]); n <- length(y)
  rows <- list()
  for (o in origins) {
    x <- ts(y[1:(n - 60 + o)], frequency = s$period[i])
    for (m in methods) {
      t0 <- proc.time()[["elapsed"]]
      p <- tryCatch(as.numeric(get(m)(x, 1))[1], error = function(e) NA_real_)
      rows[[length(rows) + 1]] <- data.frame(id = s$id[i], origin = o, method = m, pred = p,
                                             seconds = proc.time()[["elapsed"]] - t0)
    }
  }
  write.csv(do.call(rbind, rows), paste0(f, ".tmp"), row.names = FALSE)
  file.rename(paste0(f, ".tmp"), f)
  cat(format(Sys.time()), s$id[i], "\n")
}
