# FFORMA point forecasts for GIFT-Eval instances, with the authors' pretrained model.
#
# For each instance: the 42 features (M4metalearning::THA_features), the nine
# pool methods' forecasts (process_forecast_methods(forec_methods())), the
# combination weights from model_M4 (the model submitted to M4, M4metaresults
# release), and the weighted combination of the forecasts. This is
# M4metalearning::forecast_meta_M4 without its interval step, which only
# supports horizons up to 48 (GIFT-Eval's medium and long terms are 480 and 720),
# and without its clipping at zero (M4 was positive; GIFT-Eval has negative
# series). A failing instance falls back to seasonal naive and is flagged.
#
# Input: a CSV with columns id, h, m, values (space-separated history, NaN-free).
# Output: a CSV with columns id, fallback, seconds, f1..fh.
#
# Rscript gifteval/fforma_forecast.R in.csv out.csv n_cores

suppressMessages({library(M4metalearning); library(forecast); library(xgboost); library(parallel)})
args <- commandArgs(TRUE)
inp <- read.csv(args[1], stringsAsFactors = FALSE)
out <- args[2]
cores <- if (length(args) >= 3) as.integer(args[3]) else 1L
load("/local/ajb2u23/Data/Forecasting/fforma/M4metaresults/data/model_M4.rda")

snaive_fc <- function(y, h, m) {
  if (m > 1 && length(y) >= m) rep_len(tail(y, m), h) else rep(tail(y, 1), h)
}

one <- function(i) {
  y <- as.numeric(strsplit(inp$values[i], " ", fixed = TRUE)[[1]])
  h <- inp$h[i]; m <- inp$m[i]
  t0 <- Sys.time()
  res <- tryCatch({
    x <- ts(y, frequency = m)
    ele <- THA_features(list(list(x = x, h = h)))
    ff <- process_forecast_methods(ele[[1]], forec_methods())
    ff <- t(sapply(ff, function(e) e$forecast))
    w <- predict_selection_ensemble(model_M4, as.matrix(ele[[1]]$features))
    f <- as.vector(w %*% ff)
    if (length(f) != h || any(!is.finite(f))) stop("bad forecast")
    list(f = f, fb = 0L)
  }, error = function(e) list(f = snaive_fc(y, h, m), fb = 1L))
  c(inp$id[i], res$fb, as.numeric(difftime(Sys.time(), t0, units = "secs")), res$f)
}

rows <- mclapply(seq_len(nrow(inp)), one, mc.cores = cores, mc.preschedule = FALSE)
h <- max(inp$h)
mat <- t(sapply(rows, function(r) c(r, rep(NA, 3 + h - length(r)))))
colnames(mat) <- c("id", "fallback", "seconds", paste0("f", seq_len(h)))
write.csv(mat, out, row.names = FALSE)
