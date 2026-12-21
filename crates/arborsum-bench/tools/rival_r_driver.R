#!/usr/bin/env Rscript
# Cross-ecosystem R forest rival driver for `arborsum-bench bench-r-rivals`.
#
# Executes `ranger` (Random Forest & ExtraTrees regression/classification) and
# `grf` (Honest regression_forest + sparse get_forest_weights) on exact
# little-endian IEEE-754 binary splits materialized by `arborsum-bench`.
#
# Timing excludes R startup and disk I/O: all timings measure pure in-process
# kernel execution after warmup across matched 1T and NT (`num.threads`).

options(warn = 1)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Usage: rival_r_driver.R <request.json> <response.json>")
}
req_path <- args[[1L]]
resp_path <- args[[2L]]

if (!requireNamespace("jsonlite", quietly = TRUE)) {
  stop("R package 'jsonlite' is required by rival_r_driver.R")
}

read_f64_vec <- function(path, n) {
  con <- file(path, "rb")
  on.exit(close(con), add = TRUE)
  vec <- readBin(con, what = "double", n = n, size = 8L, endian = "little")
  if (length(vec) != n) {
    stop(sprintf("short read from '%s': expected %d f64s, got %d", path, n, length(vec)))
  }
  vec
}

read_f64_mat <- function(path, n_rows, n_cols) {
  raw_vec <- read_f64_vec(path, n_rows * n_cols)
  mat <- matrix(raw_vec, nrow = n_rows, ncol = n_cols, byrow = TRUE)
  colnames(mat) <- paste0("f", seq_len(n_cols) - 1L)
  mat
}

write_f64_vec <- function(path, vec) {
  out <- as.double(vec)
  if (any(is.na(out))) {
    out[is.na(out)] <- NaN
  }
  con <- file(path, "wb")
  on.exit(close(con), add = TRUE)
  writeBin(out, con, size = 8L, endian = "little")
  path
}

write_f64_mat_rowmajor <- function(path, mat) {
  write_f64_vec(path, as.double(t(mat)))
}

now_secs <- function() {
  as.numeric(Sys.time())
}

time_median_ms <- function(warmups, repeats, fn) {
  out <- NULL
  if (warmups > 0L) {
    for (i in seq_len(warmups)) {
      out <- fn()
    }
  }
  samples <- numeric(repeats)
  for (i in seq_len(repeats)) {
    t0_mono <- proc.time()[["elapsed"]]
    t0_wall <- now_secs()
    out <- fn()
    dt_wall <- now_secs() - t0_wall
    dt_mono <- proc.time()[["elapsed"]] - t0_mono
    elapsed <- if (is.finite(dt_wall) && dt_wall >= 0) dt_wall else dt_mono
    samples[[i]] <- elapsed * 1000.0
  }
  list(ms = as.double(stats::median(samples)), value = out)
}

detect_versions <- function() {
  pkg_ver <- function(pkg) {
    if (requireNamespace(pkg, quietly = TRUE)) {
      as.character(utils::packageVersion(pkg))
    } else {
      "unavailable"
    }
  }
  list(
    R = paste0(R.version$major, ".", R.version$minor),
    jsonlite = pkg_ver("jsonlite"),
    Matrix = pkg_ver("Matrix"),
    ranger = pkg_ver("ranger"),
    grf = pkg_ver("grf")
  )
}

reorder_prob_cols <- function(prob_mat, n_classes) {
  expected_cols <- as.character(seq.int(0L, n_classes - 1L))
  if (!is.matrix(prob_mat)) {
    stop("expected probability matrix from ranger")
  }
  if (!all(expected_cols %in% colnames(prob_mat))) {
    stop(sprintf(
      "ranger probability columns mismatch: expected [%s], got [%s]",
      paste(expected_cols, collapse = ","),
      paste(colnames(prob_mat), collapse = ",")
    ))
  }
  prob_mat[, expected_cols, drop = FALSE]
}

run_ranger_suite <- function(req, work_dir) {
  if (!requireNamespace("ranger", quietly = TRUE)) {
    stop("R package 'ranger' is not installed in .libPaths()")
  }
  cfg <- req$ranger
  threads_nt <- as.integer(req$threads_nt)
  warmups <- as.integer(req$warmups)
  repeats <- as.integer(req$repeats)
  seed <- as.integer(req$seed %% 2147483647)

  results <- list()
  idx <- 1L

  for (ds in cfg$datasets) {
    tier <- as.character(ds$dataset_tier)
    n_tr <- as.integer(ds$n_train)
    n_te <- as.integer(ds$n_test)
    n_cols <- as.integer(ds$n_cols)
    n_trees <- as.integer(ds$n_trees)
    max_depth <- as.integer(ds$max_depth)
    min_leaf <- as.integer(ds$min_samples_leaf)
    mtry <- as.integer(ds$mtry)
    n_classes <- as.integer(ds$n_classes)
    # Match ArborSum's min_samples_split = 2 and min_samples_leaf = min_leaf.
    min_node_size <- 2L

    x_tr <- read_f64_mat(ds$x_train_f64, n_tr, n_cols)
    x_te <- read_f64_mat(ds$x_test_f64, n_te, n_cols)
    y_reg <- read_f64_vec(ds$y_reg_train_f64, n_tr)
    y_cls_raw <- read_f64_vec(ds$y_cls_train_f64, n_tr)
    y_cls <- factor(as.integer(round(y_cls_raw)), levels = seq.int(0L, n_classes - 1L))

    run_case <- function(case_id, is_clf, splitrule, num_random_splits) {
      fit_fn <- function(nt) {
        if (is_clf) {
          ranger::ranger(
            x = x_tr,
            y = y_cls,
            num.trees = n_trees,
            mtry = mtry,
            min.node.size = min_node_size,
            min.bucket = min_leaf,
            max.depth = max_depth,
            splitrule = splitrule,
            num.random.splits = num_random_splits,
            probability = TRUE,
            replace = TRUE,
            sample.fraction = 1.0,
            oob.error = TRUE,
            verbose = FALSE,
            num.threads = nt,
            seed = seed
          )
        } else {
          ranger::ranger(
            x = x_tr,
            y = y_reg,
            num.trees = n_trees,
            mtry = mtry,
            min.node.size = min_node_size,
            min.bucket = min_leaf,
            max.depth = max_depth,
            splitrule = splitrule,
            num.random.splits = num_random_splits,
            replace = TRUE,
            sample.fraction = 1.0,
            oob.error = TRUE,
            verbose = FALSE,
            num.threads = nt,
            seed = seed
          )
        }
      }

      t1 <- time_median_ms(warmups, repeats, function() fit_fn(1L))
      tnt <- time_median_ms(warmups, repeats, function() fit_fn(threads_nt))
      model <- tnt$value

      p1 <- time_median_ms(warmups, repeats, function() {
        stats::predict(model, data = x_te, num.threads = 1L, verbose = FALSE)$predictions
      })
      pnt <- time_median_ms(warmups, repeats, function() {
        stats::predict(model, data = x_te, num.threads = threads_nt, verbose = FALSE)$predictions
      })

      test_path <- file.path(work_dir, sprintf("ranger_%s_%s_test.f64", tier, case_id))
      oob_path <- file.path(work_dir, sprintf("ranger_%s_%s_oob.f64", tier, case_id))
      if (is_clf) {
        test_mat <- reorder_prob_cols(pnt$value, n_classes)
        oob_mat <- reorder_prob_cols(model$predictions, n_classes)
        write_f64_mat_rowmajor(test_path, test_mat)
        write_f64_mat_rowmajor(oob_path, oob_mat)
      } else {
        write_f64_vec(test_path, pnt$value)
        write_f64_vec(oob_path, model$predictions)
      }

      results[[idx]] <<- list(
        dataset_tier = tier,
        case_id = case_id,
        train_1t_ms = t1$ms,
        train_nt_ms = tnt$ms,
        predict_1t_ms = p1$ms,
        predict_nt_ms = pnt$ms,
        test_pred_path = test_path,
        oob_pred_path = oob_path
      )
      idx <<- idx + 1L
    }

    run_case("rf-reg", FALSE, "variance", 1L)
    run_case("rf-clf", TRUE, "gini", 1L)
    run_case("et-reg", FALSE, "extratrees", 1L)
    run_case("et-clf", TRUE, "extratrees", 1L)
  }

  list(entries = results)
}

run_grf_suite <- function(req, work_dir) {
  if (!requireNamespace("grf", quietly = TRUE)) {
    stop("R package 'grf' is not installed in .libPaths()")
  }
  if (!requireNamespace("Matrix", quietly = TRUE)) {
    stop("R package 'Matrix' is not installed in .libPaths()")
  }
  cfg <- req$grf
  threads_nt <- as.integer(req$threads_nt)
  warmups <- as.integer(req$warmups)
  repeats <- as.integer(req$repeats)
  seed <- as.integer(req$seed %% 2147483647)

  n_tr <- as.integer(cfg$n_train)
  n_te <- as.integer(cfg$n_test)
  n_q <- as.integer(cfg$n_query)
  n_cols <- as.integer(cfg$n_cols)
  n_trees <- as.integer(cfg$n_trees)
  mtry <- as.integer(cfg$mtry)
  min_node_size <- as.integer(cfg$min_node_size)
  sample_fraction <- as.double(cfg$sample_fraction)
  honesty_fraction <- as.double(cfg$honesty_fraction)

  x_tr <- read_f64_mat(cfg$x_train_f64, n_tr, n_cols)
  y_tr <- read_f64_vec(cfg$y_train_f64, n_tr)
  x_te <- read_f64_mat(cfg$x_test_f64, n_te, n_cols)
  x_q <- read_f64_mat(cfg$x_query_f64, n_q, n_cols)

  fit_fn <- function(nt) {
    grf::regression_forest(
      X = x_tr,
      Y = y_tr,
      num.trees = n_trees,
      sample.fraction = sample_fraction,
      mtry = mtry,
      min.node.size = min_node_size,
      honesty = TRUE,
      honesty.fraction = honesty_fraction,
      honesty.prune.leaves = TRUE,
      ci.group.size = 1L,
      compute.oob.predictions = TRUE,
      num.threads = nt,
      seed = seed
    )
  }

  t1 <- time_median_ms(warmups, repeats, function() fit_fn(1L))
  tnt <- time_median_ms(warmups, repeats, function() fit_fn(threads_nt))
  forest <- tnt$value

  p1 <- time_median_ms(warmups, repeats, function() {
    stats::predict(forest, newdata = x_te, num.threads = 1L)$predictions
  })
  pnt <- time_median_ms(warmups, repeats, function() {
    stats::predict(forest, newdata = x_te, num.threads = threads_nt)$predictions
  })

  w1 <- time_median_ms(warmups, repeats, function() {
    grf::get_forest_weights(forest, newdata = x_q, num.threads = 1L)
  })
  wnt <- time_median_ms(warmups, repeats, function() {
    grf::get_forest_weights(forest, newdata = x_q, num.threads = threads_nt)
  })
  w_mat <- wnt$value

  # Compute exact sparse structure metrics and linear smoother consistency.
  pred_q <- stats::predict(forest, newdata = x_q, num.threads = threads_nt)$predictions
  w_pred_q <- as.numeric(w_mat %*% y_tr)
  weight_pred_max_diff <- as.double(max(abs(w_pred_q - pred_q)))
  max_row_sum_err <- as.double(max(abs(Matrix::rowSums(w_mat) - 1.0)))

  nnz <- as.integer(length(w_mat@x))
  idx_len <- if ("i" %in% methods::slotNames(w_mat)) {
    length(w_mat@i)
  } else if ("j" %in% methods::slotNames(w_mat)) {
    length(w_mat@j)
  } else {
    nnz
  }
  csr_payload_bytes <- as.numeric(length(w_mat@p)) * 4.0 +
    as.numeric(idx_len) * 4.0 +
    as.numeric(length(w_mat@x)) * 8.0
  r_object_size_bytes <- as.numeric(utils::object.size(w_mat))
  storage_class <- as.character(class(w_mat)[[1L]])

  test_pred_path <- write_f64_vec(file.path(work_dir, "grf_honest_test.f64"), pnt$value)
  oob_pred_path <- write_f64_vec(file.path(work_dir, "grf_honest_oob.f64"), forest$predictions)

  list(
    train_1t_ms = t1$ms,
    train_nt_ms = tnt$ms,
    predict_1t_ms = p1$ms,
    predict_nt_ms = pnt$ms,
    test_pred_path = test_pred_path,
    oob_pred_path = oob_pred_path,
    weights_1t_ms = w1$ms,
    weights_nt_ms = wnt$ms,
    weights_nnz = nnz,
    csr_payload_bytes = csr_payload_bytes,
    r_object_size_bytes = r_object_size_bytes,
    storage_class = storage_class,
    max_row_sum_err = max_row_sum_err,
    weight_pred_max_diff = weight_pred_max_diff
  )
}

req <- jsonlite::fromJSON(req_path, simplifyVector = FALSE)
work_dir <- as.character(req$work_dir)
resp <- list(versions = detect_versions())

if (!is.null(req$ranger)) {
  resp$ranger <- run_ranger_suite(req, work_dir)
}
if (!is.null(req$grf)) {
  resp$grf <- run_grf_suite(req, work_dir)
}

jsonlite::write_json(resp, resp_path, auto_unbox = TRUE, digits = NA, pretty = TRUE)
