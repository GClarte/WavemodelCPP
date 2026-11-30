# ============================================================================
#  plot_results.R  (memory-efficient version)
#
#  Reads the C++ WaveModel MCMC output files and produces:
#    1. Geographical map of the inferred graph (edge probability + mean length)
#    2. Trace plots for nu, mu and log-likelihood
#    3. Marginal posterior densities for nu and mu
#    4. Move acceptance rates per replicate
#
#  MEMORY STRATEGY
#  ----------------
#  The original script built a full  m x m x nsteps  array per replicate,
#  then combined all replicates with abind(). For large niter this can use
#  gigabytes of RAM and crash the R session.
#
#  This version STREAMS each _graph.txt file in small chunks of lines and
#  accumulates only two m x m matrices (edge presence count, edge length
#  sum). The full per-step trajectory is never held in memory — peak
#  memory is bounded by the chunk size, not by the number of MCMC steps.
#
#  As a side effect this also fixes a subtle bug in the original script:
#  burn-in was removed from the *concatenated* array of all replicates
#  (which, depending on lengths, could silently drop an entire replicate).
#  Here burn-in is removed per replicate, consistent with how nu/mu/lkld
#  were already handled.
# ============================================================================

library(ggmap)
library(ggplot2)
library(ggrepel)

# ============================================================================
#  Configuration
# ============================================================================
outdir         <- "Results_Vanuatu"
threshold_plot <- 0.3
burnin_frac    <- 0.2
# ============================================================================
#  Read node coordinates from info.csv (one row per node: name, longitude, latitude)
#  and compute the bounding box automatically with 10% padding.
# ============================================================================
if (!file.exists("metadata_vanuatu.csv"))
  stop("metadata file not found in working directory")

info <- read.csv("metadata_vanuatu.csv", header = TRUE,
                 stringsAsFactors = FALSE)

if (nrow(info) == 0)
  stop("info.csv is empty")

# 10% padding on each side
lon_range <- diff(range(info$longitude))
lat_range <- diff(range(info$latitude))
bbox <- c(
  left   = min(info$longitude) - 0.10 * diff(range(info$longitude)),
  bottom = min(info$latitude)  - 0.15 * lat_range,   # 15 % instead of 10 %
  right  = max(info$longitude) + 0.10 * diff(range(info$longitude)),
  top    = max(info$latitude)  + 0.15 * lat_range
)

message("Bounding box (auto-computed from info.csv):\n",
        "  left=", round(bbox["left"], 2),
        "  bottom=", round(bbox["bottom"], 2),
        "  right=", round(bbox["right"], 2),
        "  top=", round(bbox["top"], 2))

chunk_size     <- 40000           # lines processed at a time (tune if needed)

node_names <- info$name
# node_names <- readLines("node_names.txt")

register_stadiamaps("6cb4683f-9853-4568-86af-5f4277707012")


# ============================================================================
#  Low-memory line counter (bounded by chunk, never loads whole file)
# ============================================================================
count_lines <- function(path, chunk = 100000L) {
  con <- file(path, open = "r")
  on.exit(close(con))
  n <- 0L
  repeat {
    got <- readLines(con, n = chunk, warn = FALSE)
    n   <- n + length(got)
    if (length(got) < chunk) break
  }
  n
}

# ============================================================================
#  Vectorised per-chunk aggregation (relies on D symmetric).
# ============================================================================
process_chunk <- function(lines, expected, m) {
  ntok  <- lengths(strsplit(lines, "\\s+"))
  valid <- ntok == expected
  n_dropped <- sum(!valid)
  
  if (!any(valid))
    return(list(present_count = matrix(0L, m, m),
                length_sum    = matrix(0,  m, m),
                n_used = 0L, n_dropped = n_dropped))
  
  valid_lines <- lines[valid]
  n_valid     <- length(valid_lines)
  
  vals     <- scan(text = valid_lines, what = double(), quiet = TRUE)
  flat_mat <- matrix(vals, nrow = n_valid, ncol = expected, byrow = TRUE)
  arr3d    <- array(t(flat_mat), dim = c(m, m, n_valid))   # symmetric => exact
  
  present3d     <- arr3d != 0
  present_count <- rowSums(present3d, dims = 2L)
  length_sum    <- rowSums(arr3d * present3d, dims = 2L)
  
  list(present_count = present_count, length_sum = length_sum,
       n_used = n_valid, n_dropped = n_dropped)
}

# ============================================================================
#  Stream one _graph.txt file: skip header + burn-in, accumulate stats.
#  Returns a small list of m x m matrices — never the full trajectory.
# ============================================================================
process_graph_file <- function(path, burnin_frac, chunk_size = 5000L) {
  
  # ---- peek at first line: header or raw data? -----------------------------
  con0 <- file(path, open = "r")
  first_line <- readLines(con0, n = 1L, warn = FALSE)
  close(con0)
  
  if (!length(first_line) || !nchar(trimws(first_line))) {
    warning("Empty graph file — skipped: ", basename(path))
    return(NULL)
  }
  
  header_present <- startsWith(trimws(first_line), "#")
  if (header_present) {
    tokens <- strsplit(trimws(first_line), "\\s+")[[1L]]
    m <- as.integer(tokens[3L])
  } else {
    first_vals <- suppressWarnings(as.numeric(strsplit(trimws(first_line), "\\s+")[[1L]]))
    m <- as.integer(round(sqrt(length(first_vals))))
    if (is.na(m) || m * m != length(first_vals)) {
      warning("Cannot infer m from first line — skipped: ", basename(path))
      return(NULL)
    }
  }
  expected <- m * m
  
  # ---- total data-line count (bounded memory) ------------------------------
  total_lines <- count_lines(path)
  if (header_present) total_lines <- total_lines - 1L
  if (total_lines <= 0L) {
    warning("No data lines — skipped: ", basename(path))
    return(NULL)
  }
  bi <- floor(total_lines * burnin_frac)
  
  # ---- reopen, skip header + burn-in lines ---------------------------------
  con <- file(path, open = "r")
  on.exit(close(con))
  if (header_present) readLines(con, n = 1L, warn = FALSE)
  
  skipped <- 0L
  while (skipped < bi) {
    got <- readLines(con, n = min(chunk_size, bi - skipped), warn = FALSE)
    if (!length(got)) break
    skipped <- skipped + length(got)
  }
  
  # ---- stream remaining lines in chunks, accumulate ------------------------
  present_count <- matrix(0L, m, m)
  length_sum    <- matrix(0,  m, m)
  n_used        <- 0L
  n_dropped     <- 0L
  n_processed   <- 0L
  expected_total <- total_lines - bi
  
  repeat {
    lines <- readLines(con, n = chunk_size, warn = FALSE)
    if (!length(lines)) break
    lines <- lines[nchar(trimws(lines)) > 0L]
    if (!length(lines)) next
    
    res <- process_chunk(lines, expected, m)
    present_count <- present_count + res$present_count
    length_sum    <- length_sum    + res$length_sum
    n_used        <- n_used        + res$n_used
    n_dropped     <- n_dropped     + res$n_dropped
    n_processed   <- n_processed   + length(lines)
    
    message(sprintf("  %s: %d / %d lines processed",
                    basename(path), n_processed, expected_total))
  }
  
  if (n_dropped > 0L)
    message("  Dropped ", n_dropped, " incomplete row(s) from: ", basename(path))
  if (n_used == 0L) {
    warning("No complete rows after filtering — skipped: ", basename(path))
    return(NULL)
  }
  
  message("  ", basename(path), ": m=", m,
          ", steps used=", n_used, " (burn-in removed: ", bi, ")")
  
  list(m = m, present_count = present_count,
       length_sum = length_sum, n_used = n_used)
}

# ============================================================================
#  Resilient scalar / integer chain readers (scan, not readLines).
#  A failed/empty file returns NULL instead of aborting.
# ============================================================================
read_scalar_vector <- function(path) {
  tryCatch({
    v <- scan(path, what = double(), quiet = TRUE)
    if (!length(v)) { warning("Empty file: ", basename(path)); return(NULL) }
    v
  }, error = function(e) {
    warning("Failed to read ", basename(path), ": ", conditionMessage(e))
    NULL
  })
}

read_int_vector <- function(path) {
  tryCatch({
    v <- scan(path, what = integer(), quiet = TRUE)
    if (!length(v)) { warning("Empty file: ", basename(path)); return(NULL) }
    v
  }, error = function(e) {
    warning("Failed to read ", basename(path), ": ", conditionMessage(e))
    NULL
  })
}

# Build a long data.frame from a set of per-replicate scalar files.
# Failed files (NULL) are skipped; replicate indices stay aligned to the
# ORIGINAL file order so colours remain consistent across variables.
read_scalar_files <- function(paths, var_name, burnin_frac = 0.2) {
  pieces <- lapply(seq_along(paths), function(i) {
    v <- read_scalar_vector(paths[[i]])
    if (is.null(v)) return(NULL)
    bi <- floor(length(v) * burnin_frac)
    if (length(v) - bi <= 0L) {
      warning("All data removed by burn-in: ", basename(paths[[i]]))
      return(NULL)
    }
    data.frame(
      step      = seq_len(length(v) - bi),
      value     = v[(bi + 1L):length(v)],
      variable  = var_name,
      replicate = factor(i, levels = seq_along(paths)),
      stringsAsFactors = FALSE
    )
  })
  pieces <- Filter(Negate(is.null), pieces)
  if (!length(pieces)) {
    warning("No readable files for variable '", var_name, "'.")
    return(NULL)
  }
  do.call(rbind, pieces)
}

# ============================================================================
#  Per-run PDF saver (prefix passed explicitly).
# ============================================================================
save_pdf <- function(p, suffix, run_prefix, h = 10, w = 16)
  ggsave(file.path(outdir, paste0(run_prefix, suffix, ".pdf")),
         plot = p, height = h, width = w, units = "cm")

# ============================================================================
#  Prefix-aware file finder: only files belonging to THIS run.
# ============================================================================
find_files <- function(run_prefix, suffix) {
  esc <- gsub("([.|()\\^{}+$*?\\[\\]])", "\\\\\\1", run_prefix)  # escape regex
  sort(list.files(
    outdir,
    pattern    = paste0("^", esc, "_rep[0-9]+", suffix, "$"),
    full.names = TRUE
  ))
}

# ============================================================================
#  Process a SINGLE run: all plots for one date+time prefix.
# ============================================================================
process_run <- function(run_prefix) {
  cat("\n==================================================================\n")
  cat("Processing run:", run_prefix, "\n")
  cat("==================================================================\n")
  
  graph_files <- find_files(run_prefix, "_graph\\.txt")
  nu_files    <- find_files(run_prefix, "_nu\\.txt")
  mu_files    <- find_files(run_prefix, "_mu\\.txt")
  lkld_files  <- find_files(run_prefix, "_lkld\\.txt")
  moves_files <- find_files(run_prefix, "_moves\\.txt")
  
  if (!length(graph_files)) {
    warning("No graph files for run ", run_prefix, " — skipped.")
    return(invisible(NULL))
  }
  cat(length(graph_files), "replicate(s) for this run.\n")
  
  # --------------------------------------------------------------------------
  #  Stream all graph files, accumulate global statistics.
  # --------------------------------------------------------------------------
  cat("Processing graph files (streaming)...\n")
  
  m_global            <- NULL
  present_count_total <- NULL
  length_sum_total    <- NULL
  n_used_total        <- 0L
  n_files_used        <- 0L
  
  for (f in graph_files) {
    res <- process_graph_file(f, burnin_frac, chunk_size)
    if (is.null(res)) next
    
    if (is.null(m_global)) {
      m_global            <- res$m
      present_count_total <- res$present_count
      length_sum_total    <- res$length_sum
    } else if (res$m != m_global) {
      stop("Graph files have different node counts: ", res$m,
           " vs ", m_global, ". Make sure you are not mixing runs with different data.")
    } else {
      present_count_total <- present_count_total + res$present_count
      length_sum_total    <- length_sum_total    + res$length_sum
    }
    n_used_total <- n_used_total + res$n_used
    n_files_used <- n_files_used + 1L
    
    rm(res); gc(verbose = FALSE)
  }
  
  if (is.null(m_global))
    stop("No valid graph files found for run: ", run_prefix)
  
  m      <- m_global
  nsteps <- n_used_total
  cat("Total MCMC steps (post burn-in, all replicates):", nsteps,
      "| Nodes:", m, "| Replicates used:", n_files_used, "\n")
  
  nn <- node_names
  if (length(nn) != m) {
    warning("node_names has ", length(nn), " elements but m = ", m,
            ". Falling back to numeric indices.")
    nn <- as.character(seq_len(m))
  }
  rownames(present_count_total) <- colnames(present_count_total) <- nn
  rownames(length_sum_total)    <- colnames(length_sum_total)    <- nn
  
  # --------------------------------------------------------------------------
  #  Edge statistics (finalise).
  # --------------------------------------------------------------------------
  dat        <- present_count_total
  dat_length <- length_sum_total / present_count_total
  dat_length[present_count_total == 0] <- NA_real_
  
  d1                            <- as.data.frame.table(dat, stringsAsFactors = FALSE)
  d2                            <- as.data.frame.table(dat_length, stringsAsFactors = FALSE)
  colnames(d1)                  <- c("Language", "Languagebis", "Count")
  d1$Length                     <- d2$Freq
  d1$`Probability of connexion` <- d1$Count / nsteps
  
  rm(present_count_total, length_sum_total, dat, dat_length, d2); gc(verbose = FALSE)
  
  # --------------------------------------------------------------------------
  #  Connection-probability / mean-length heatmap.
  # --------------------------------------------------------------------------
  p_heatmap <- ggplot(d1, aes(Language, Languagebis)) +
    geom_tile(aes(fill = `Probability of connexion`)) +
    geom_text(aes(label = round(Length, 2)), size = 3) +
    scale_fill_gradient(low = "white", high = "red", limits = c(0, 1)) +
    theme(
      axis.text.x  = element_text(angle = 90, vjust = 0.5, hjust = 1),
      axis.title.y = element_blank()
    ) +
    labs(fill = "Connection \n probability") +
    xlab("Site")
  
  save_pdf(p_heatmap, "_graph", run_prefix, h = 20, w = 30)
  rm(p_heatmap); gc(verbose = FALSE)
  
  # --------------------------------------------------------------------------
  #  Geographic coordinates (robust matching).
  # --------------------------------------------------------------------------
  coord_df <- info
  
  lkp_x <- setNames(coord_df$longitude, nn)
  lkp_y <- setNames(coord_df$latitude,  nn)
  
  dgraph      <- d1
  dgraph$x1   <- lkp_x[dgraph$Language]
  dgraph$y1   <- lkp_y[dgraph$Language]
  dgraph$x2   <- lkp_x[dgraph$Languagebis]
  dgraph$y2   <- lkp_y[dgraph$Languagebis]
  
  dgraph <- dgraph[dgraph$Language != dgraph$Languagebis, ]
  dgraph <- dgraph[!is.na(dgraph$x1) & !is.na(dgraph$x2), ]
  
  dgraph$`Probability of connexion`[
    dgraph$`Probability of connexion` < threshold_plot] <- 0
  dgraph$plotonoff <- dgraph$`Probability of connexion` > 0
  
  if (!any(dgraph$plotonoff)) {
    cat("WARNING: no edges above threshold", threshold_plot,
        "- falling back to top 20%.\n")
    q80 <- quantile(dgraph$`Probability of connexion`, 0.80, na.rm = TRUE)
    dgraph$plotonoff <- dgraph$`Probability of connexion` >= q80
  }
  
  # --------------------------------------------------------------------------
  #  Map plot.
  # --------------------------------------------------------------------------
  map <- get_stadiamap(bbox = bbox, maptype = "stamen_terrain", zoom = 8L)
  
  max_len <- max(dgraph$Length[dgraph$plotonoff], na.rm = TRUE)
  min_len <- min(dgraph$Length[dgraph$plotonoff], na.rm = TRUE)
  
  p_map <- ggmap(map) +
    geom_segment(data = dgraph[dgraph$plotonoff, ],
                 aes(x = x1, y = y1, xend = x2, yend = y2,
                     colour = Length, linewidth = `Probability of connexion`),
                 alpha = 0.6) +
    scale_colour_distiller(limits = c(min_len, max_len),
                           na.value = "grey80", name = "Mean edge\nlength") +
    scale_linewidth_continuous(range = c(0.3, 3), name = "Connection\nprobability") +
    geom_point(data = coord_df[!is.na(coord_df$longitude), ],
               aes(longitude, latitude), size = 1, color = "black") +
    suppressMessages(
      geom_text_repel(
        data  = coord_df,
        aes(longitude, latitude, label = name),
        size  = 2.5,
        color = "black",
        max.overlaps = 10,
        box.padding  = 0.3
      )
    ) +
    coord_cartesian() +
    labs(x = NULL, y = NULL) +
    theme(axis.title = element_blank(), axis.text = element_blank(),
          axis.ticks = element_blank(), panel.grid.major = element_blank(),
          panel.grid.minor = element_blank())
  
  save_pdf(p_map, "_plot_map", run_prefix, h = 15, w = 20)
  rm(map, p_map, dgraph, d1); gc(verbose = FALSE)
  
  # --------------------------------------------------------------------------
  #  Diagnostic trace plots (resilient scalar chains).
  # --------------------------------------------------------------------------
  nu_df   <- read_scalar_files(nu_files,   "nu",   burnin_frac)
  mu_df   <- read_scalar_files(mu_files,   "mu",   burnin_frac)
  lkld_df <- read_scalar_files(lkld_files, "lkld", burnin_frac)
  if (!is.null(lkld_df)) lkld_df <- lkld_df[is.finite(lkld_df$value), ]
  
  trace_theme <- theme_bw() + theme(legend.position = "right")
  
  if (!is.null(nu_df)) {
    p_nu <- ggplot(nu_df, aes(step, value, colour = replicate)) +
      geom_line(alpha = 0.7, linewidth = 0.4) +
      labs(title = "Trace: nu", x = "Iteration (post burn-in)",
           y = expression(nu), colour = "Replicate") + trace_theme
    save_pdf(p_nu, "_trace_nu", run_prefix)
    rm(p_nu)
  }
  
  if (!is.null(mu_df)) {
    p_mu <- ggplot(mu_df, aes(step, value, colour = replicate)) +
      geom_line(alpha = 0.7, linewidth = 0.4) +
      labs(title = "Trace: mu", x = "Iteration (post burn-in)",
           y = expression(mu), colour = "Replicate") + trace_theme
    save_pdf(p_mu, "_trace_mu", run_prefix)
    rm(p_mu)
  }
  
  if (!is.null(lkld_df) && nrow(lkld_df)) {
    p_lkld <- ggplot(lkld_df, aes(step, value, colour = replicate)) +
      geom_line(alpha = 0.7, linewidth = 0.4) +
      labs(title = "Trace: log-likelihood", x = "Iteration (post burn-in)",
           y = "Log-likelihood", colour = "Replicate") + trace_theme
    save_pdf(p_lkld, "_trace_lkld", run_prefix)
    rm(p_lkld)
  }
  
  # --------------------------------------------------------------------------
  #  Marginal posteriors for nu and mu (only the frames that loaded).
  # --------------------------------------------------------------------------
  params_df <- do.call(rbind, Filter(Negate(is.null), list(nu_df, mu_df)))
  if (!is.null(params_df) && nrow(params_df)) {
    p_post <- ggplot(params_df, aes(value, fill = variable)) +
      geom_density(alpha = 0.5, colour = NA) +
      facet_wrap(~variable, scales = "free",
                 labeller = as_labeller(c(nu = "nu", mu = "mu"))) +
      scale_fill_manual(values = c("nu" = "#E69F00", "mu" = "#56B4E9"),
                        guide = "none") +
      labs(title = "Marginal posteriors: nu and mu", x = "Value", y = "Density") +
      theme_bw()
    save_pdf(p_post, "_posterior_params", run_prefix, h = 8, w = 14)
    rm(p_post)
  }
  
  rm(nu_df, mu_df, lkld_df, params_df); gc(verbose = FALSE)
  
  # --------------------------------------------------------------------------
  #  Move acceptance rates (resilient).
  # --------------------------------------------------------------------------
  move_labels <- c("1"="Add/remove\nedge","2"="Reweight\nedge","3"="Rewire\nedge",
                   "4"="Joint edge+\nsource (1)","5"="Joint edge+\nsource (2)",
                   "6"="Joint edge+\nsource (3)","7"="MH source","8"="Gibbs source",
                   "9"="Update nu","10"="Update mu")
  
  if (length(moves_files)) {
    pieces <- lapply(seq_along(moves_files), function(i) {
      v <- read_int_vector(moves_files[[i]])
      if (is.null(v)) return(NULL)
      bi <- floor(length(v) * burnin_frac)
      if (length(v) - bi <= 0L) return(NULL)
      v  <- v[(bi + 1L):length(v)]
      data.frame(accepted  = v > 0L,
                 move_code = ifelse(abs(v) <= 10L, abs(v), abs(v) %/% 10L),
                 replicate = factor(i, levels = seq_along(moves_files)),
                 stringsAsFactors = FALSE)
    })
    moves_df <- do.call(rbind, Filter(Negate(is.null), pieces))
    
    if (!is.null(moves_df) && nrow(moves_df)) {
      moves_df <- moves_df[moves_df$move_code %in% 1:10, ]
      
      acc_rates <- aggregate(accepted ~ move_code + replicate,
                             data = moves_df, FUN = mean)
      acc_rates$move_label <- factor(move_labels[as.character(acc_rates$move_code)],
                                     levels = move_labels)
      
      p_acc <- ggplot(acc_rates, aes(move_label, accepted, fill = replicate)) +
        geom_col(position = "dodge") +
        scale_y_continuous(limits = c(0, 1),
                           labels = function(x) paste0(round(x * 100), "%")) +
        labs(title = "Move acceptance rates", x = "Move type",
             y = "Acceptance rate", fill = "Replicate") +
        theme_bw() +
        theme(axis.text.x = element_text(angle = 30, hjust = 1, size = 8))
      
      save_pdf(p_acc, "_acceptance_rates", run_prefix, h = 10, w = 16)
      rm(moves_df, acc_rates, p_acc)
    }
  }
  gc(verbose = FALSE)
  
  cat("Finished run:", run_prefix, "\n")
  invisible(NULL)
}

# ============================================================================
#  Discover all distinct run prefixes (full date+time+config).
# ============================================================================
all_graph_files <- sort(list.files(outdir, pattern = "_graph\\.txt$", full.names = TRUE))
if (!length(all_graph_files)) stop("No _graph.txt files found in: ", outdir)

run_prefixes <- unique(sub("_rep[0-9]+_graph\\.txt$", "", basename(all_graph_files)))
cat(length(run_prefixes), "distinct run(s) found:\n")
for (rp in run_prefixes) cat("  -", rp, "\n")

# ============================================================================
#  Driver: one plot set per run, skipping any run that errors.
# ============================================================================
for (rp in run_prefixes) {
  tryCatch(
    process_run(rp),
    error = function(e)
      message("  !! Skipping run '", rp, "' due to error: ", conditionMessage(e))
  )
}

cat("\nAll runs processed. Plots saved to:", outdir, "\n")