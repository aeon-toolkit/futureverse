# FFORMA over the SAIL members, step 2 (after fforma_prep.py): the FFORMA features (M4metalearning::THA_features,
# the 42 tsfeatures of Montero-Manso et al. 2020) of each series' history before validation origin 0
# (training) and before test origin 30 (test); then, for each training set in variants.json, the FFORMA
# meta-learner (train_selection_ensemble, the M4 submission's tuned xgboost settings, softmax-weighted error
# objective) trained on the training series' features and member errors, and its combination weights for
# the target series. Training sets with fewer than 10 series give equal weights (fallback = 1).
# Usage: Rscript scripts/fforma_train.R <dir> <n_cores>
suppressPackageStartupMessages({library(M4metalearning); library(jsonlite); library(xgboost)})
# train_selection_ensemble needs a patched xgboost (pmontman/customxgboost) that keeps the error matrix as an
# attribute of the DMatrix. The same model with stock xgboost: the objective (M4metalearning::error_softmax_obj:
# softmax weights, loss = weighted mean of the members' errors) as a closure over the errors, and the M4
# submission's tuned settings.
fforma_train <- function(X, E) {
  k <- ncol(E)
  obj <- function(preds, dtrain) {
    P <- exp(matrix(preds, ncol = k, byrow = TRUE)); P <- P / rowSums(P)
    G <- P * (E - rowSums(P * E)); H <- E * P * (1 - P) - G * P
    list(grad = as.vector(t(G)), hess = as.vector(t(H)))
  }
  d <- xgb.DMatrix(X, label = rep(0, nrow(X)))
  xgb.train(list(max_depth = 14, eta = 0.575188, nthread = 3, num_class = k, subsample = 0.9161483,
                 colsample_bytree = 0.7670739), d, 94, obj = obj, verbose = 0)
}
fforma_weights <- function(bst, X, k) {
  P <- exp(matrix(predict(bst, X, outputmargin = TRUE), ncol = k, byrow = TRUE)); P / rowSums(P)
}
a <- commandArgs(TRUE); dir <- a[1]; ncores <- as.integer(a[2])
feats <- function(f) {
  s <- read.csv(file.path(dir, f), stringsAsFactors = FALSE)
  ds <- lapply(seq_len(nrow(s)), function(i)
    list(id = s$id[i], x = ts(as.numeric(strsplit(s$values[i], " ")[[1]]), frequency = s$period[i])))
  ds <- THA_features(ds, n.cores = ncores)
  m <- do.call(rbind, lapply(ds, function(e) as.data.frame(e$features)))
  rownames(m) <- s$id
  m
}
cache <- function(f, out) { p <- file.path(dir, out)
  if (file.exists(p)) return(as.matrix(read.csv(p, row.names = 1, check.names = FALSE)))
  m <- feats(f); write.csv(m, p); as.matrix(m) }
Ftr <- cache("series_train.csv", "features_train.csv")
Fte <- cache("series_test.csv", "features_test.csv")
E <- as.matrix(read.csv(file.path(dir, "errors.csv"), row.names = 1, check.names = FALSE))
V <- fromJSON(file.path(dir, "variants.json"), simplifyVector = FALSE)
out <- list()
for (v in names(V)) for (g in V[[v]]) {
  tr <- intersect(unlist(g$train), rownames(E)); te <- unlist(g$test)
  if (length(tr) < 10) {
    W <- matrix(1 / ncol(E), length(te), ncol(E)); fb <- 1
  } else {
    set.seed(0)
    bst <- fforma_train(Ftr[tr, , drop = FALSE], E[tr, , drop = FALSE])
    W <- fforma_weights(bst, Fte[te, , drop = FALSE], ncol(E)); fb <- 0
  }
  colnames(W) <- colnames(E)
  out[[length(out) + 1]] <- data.frame(variant = v, id = te, n_train = length(tr), fallback = fb, W, check.names = FALSE)
}
write.csv(do.call(rbind, out), file.path(dir, "weights.csv"), row.names = FALSE)
cat("done", nrow(do.call(rbind, out)), "rows\n")
