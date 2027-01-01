args <- commandArgs(trailingOnly = TRUE)
market_csv <- ifelse(length(args) >= 1, args[1], "outputs/empirical_market_panel.csv")
fred_csv   <- ifelse(length(args) >= 2, args[2], "outputs/empirical_fred_macro.csv")
mc_csv     <- ifelse(length(args) >= 3, args[3], "outputs/mc_double_event_paths.csv")
out_txt    <- ifelse(length(args) >= 4, args[4], "outputs/semi_r_summary.txt")

safe_num <- function(x) suppressWarnings(as.numeric(as.character(x)))

mkt <- read.csv(market_csv, stringsAsFactors = FALSE)
for (col in c("kospi_ret", "kosdaq_ret", "sox_ret", "usdkrw_ret", "vix_ret", "kq_minus_kp_ret")) {
  if (col %in% names(mkt)) mkt[[col]] <- safe_num(mkt[[col]])
}

df1 <- na.omit(mkt[, intersect(c("kospi_ret", "sox_ret", "usdkrw_ret", "vix_ret"), names(mkt))])
fit1 <- lm(kospi_ret ~ sox_ret + usdkrw_ret + vix_ret, data = df1)
s1 <- summary(fit1)

has_fred <- file.exists(fred_csv)
if (has_fred) {
  fr <- read.csv(fred_csv, stringsAsFactors = FALSE)
  for (col in c("kospi_ret", "dgs10_chg_bp", "dexkous_ret")) {
    if (col %in% names(fr)) fr[[col]] <- safe_num(fr[[col]])
  }
  df2 <- na.omit(fr[, intersect(c("kospi_ret", "dgs10_chg_bp", "dexkous_ret"), names(fr))])
  if (nrow(df2) >= 30) {
    fit2 <- lm(kospi_ret ~ dgs10_chg_bp + dexkous_ret, data = df2)
    s2 <- summary(fit2)
  } else {
    has_fred <- FALSE
  }
}

mc <- read.csv(mc_csv, stringsAsFactors = FALSE)
for (col in c("outperformance_pct_p", "semi_earnings_shock_pct", "nfp_rate_shock_bp", "fx_shock_pct")) {
  if (col %in% names(mc)) mc[[col]] <- safe_num(mc[[col]])
}
df3 <- na.omit(mc[, c("outperformance_pct_p", "semi_earnings_shock_pct", "nfp_rate_shock_bp", "fx_shock_pct")])
fit3 <- lm(outperformance_pct_p ~ semi_earnings_shock_pct + nfp_rate_shock_bp + fx_shock_pct, data = df3)
s3 <- summary(fit3)

con <- file(out_txt, open = "wt", encoding = "UTF-8")
sink(con)
cat("=== R Independent Cross-Validation (Empirical + FRED + Stress Test) ===\n\n")

cat("[Part 1: Empirical Real Market OLS (KOSPI ~ SOX + USDKRW + VIX)]\n")
cat(sprintf("Obs: %d | Adj R2: %.4f\n", nrow(df1), s1$adj.r.squared))
print(s1$coefficients)
cat("\n")

if (has_fred) {
  cat("[Part 2: Empirical FRED Real Macro OLS (KOSPI ~ DGS10 Chg bp + DEXKOUS Ret)]\n")
  cat(sprintf("Obs: %d | Adj R2: %.4f\n", nrow(df2), s2$adj.r.squared))
  print(s2$coefficients)
  cat("\n")
} else {
  cat("[Part 2: Empirical FRED Real Macro OLS]\n")
  cat("Skipped (FRED_API_KEY not configured or insufficient rows).\n\n")
}

cat("[Part 3: Stress Test 2,000-Path OLS Regression]\n")
cat(sprintf("Paths: %d | Mean Outperformance: %+.4f%%p | Adj R2: %.4f\n",
            nrow(df3), mean(df3$outperformance_pct_p), s3$adj.r.squared))
print(s3$coefficients)
sink()
close(con)

cat(paste(readLines(out_txt, warn = FALSE), collapse = "\n"), "\n")
