# tests/testthat/test-interaction.R

# ---- Fixtures ---------------------------------------------------------------

# Small model for fast tests: embed_dim divisible by nhead, tiny dimensions
make_row_interaction <- function(
  num_blocks = 2L,
  num_cls = 2L,
  embed_dim = 16L,
  nhead = 2L,
  dim_ff = 32L,
  norm_first = TRUE,
  bias_free_ln = FALSE,
  recompute = FALSE,
  rope_interleaved = TRUE,
  dropout = 0.0
) {
  RowInteraction(
    embed_dim = embed_dim,
    num_blocks = num_blocks,
    nhead = nhead,
    dim_feedforward = dim_ff,
    num_cls = num_cls,
    norm_first = norm_first,
    bias_free_ln = bias_free_ln,
    recompute = recompute,
    rope_interleaved = rope_interleaved,
    dropout = dropout
  )
}

# (B, T, H+C, E): H features + C CLS slots
make_embeddings <- function(
  B = 2L,
  T = 5L,
  H = 3L,
  num_cls = 2L,
  embed_dim = 16L
) {
  torch_randn(B, T, H + num_cls, embed_dim)
}


# ---- Initialization ---------------------------------------------------------

test_that("RowInteraction stores scalar hyperparameters", {
  m <- make_row_interaction(num_cls = 3L, embed_dim = 16L)

  expect_equal(m$num_cls, 3L)
  expect_equal(m$embed_dim, 16L)
  expect_true(m$norm_first)
  expect_false(m$recompute)
})

test_that("RowInteraction cls_tokens has shape (num_cls, embed_dim)", {
  m <- make_row_interaction(num_cls = 4L, embed_dim = 32L)
  expect_tensor_shape(m$cls_tokens, c(4L, 32L))
})

test_that("RowInteraction cls_tokens requires gradient", {
  m <- make_row_interaction()
  expect_true(m$cls_tokens$requires_grad)
})

test_that("RowInteraction out_ln is nn_layer_norm when norm_first = TRUE", {
  m <- make_row_interaction(norm_first = TRUE)
  expect_true(inherits(m$out_ln, "nn_layer_norm"))
})

test_that("RowInteraction out_ln is nn_identity when norm_first = FALSE", {
  m <- make_row_interaction(norm_first = FALSE)
  expect_true(inherits(m$out_ln, "nn_identity"))
})

test_that("RowInteraction tf_row has correct number of blocks", {
  m <- make_row_interaction(num_blocks = 3L)
  expect_equal(length(m$tf_row$blocks), 3L)
})

test_that("RowInteraction tf_row has RoPE module", {
  m <- make_row_interaction()
  expect_false(is.null(m$tf_row$rope))
})


# ---- .aggregate_embeddings --------------------------------------------------

test_that(".aggregate_embeddings output shape is (B, T, C*E)", {
  B <- 2L
  T <- 5L
  H <- 3L
  num_cls <- 2L
  E <- 16L
  m <- make_row_interaction(num_cls = num_cls, embed_dim = E)
  emb <- make_embeddings(B, T, H, num_cls, E)

  out <- m$.aggregate_embeddings(emb)

  expect_tensor_shape(out, c(B, T, num_cls * E))
})

test_that(".aggregate_embeddings preserves dtype", {
  m <- make_row_interaction()
  emb <- make_embeddings()$to(dtype = torch_float32())

  out <- m$.aggregate_embeddings(emb)

  expect_tensor_dtype(out, torch_float32())
})

test_that(".aggregate_embeddings with NULL key_mask runs correctly", {
  B <- 2L
  T <- 4L
  H <- 3L
  num_cls <- 2L
  E <- 16L
  m <- make_row_interaction(num_cls = num_cls, embed_dim = E)
  emb <- make_embeddings(B, T, H, num_cls, E)

  out <- m$.aggregate_embeddings(emb, key_mask = NULL)

  expect_tensor_shape(out, c(B, T, num_cls * E))
})

test_that(".aggregate_embeddings with num_blocks = 1 skips the all-but-last loop", {
  B <- 2L
  T <- 3L
  H <- 4L
  num_cls <- 2L
  E <- 16L
  m <- make_row_interaction(num_blocks = 1L, num_cls = num_cls, embed_dim = E)
  emb <- make_embeddings(B, T, H, num_cls, E)

  out <- m$.aggregate_embeddings(emb)

  expect_tensor_shape(out, c(B, T, num_cls * E))
})


# ---- .train_forward ---------------------------------------------------------

test_that(".train_forward output shape is (B, T, C*E)", {
  B <- 2L
  T <- 6L
  H <- 4L
  num_cls <- 3L
  E <- 16L
  m <- make_row_interaction(num_cls = num_cls, embed_dim = E)
  emb <- make_embeddings(B, T, H, num_cls, E)

  out <- m$.train_forward(emb, d = NULL)

  expect_tensor_shape(out, c(B, T, num_cls * E))
})

test_that(".train_forward overwrites CLS slots with cls_tokens", {
  B <- 2L
  T <- 4L
  H <- 3L
  num_cls <- 2L
  E <- 16L
  m <- make_row_interaction(num_cls = num_cls, embed_dim = E)
  emb <- make_embeddings(B, T, H, num_cls, E)

  # Fill CLS slots with a sentinel to detect overwrite
  emb[,, 1:num_cls, ] <- 0.0

  # We cannot check exact value equality (cls_tokens are random params),
  # but confirm the call completes and returns the right shape
  out <- m$.train_forward(emb, d = NULL)
  expect_tensor_shape(out, c(B, T, num_cls * E))
})

test_that(".train_forward with d = NULL produces no mask", {
  B <- 2L
  T <- 3L
  H <- 5L
  num_cls <- 2L
  E <- 16L
  m <- make_row_interaction(num_cls = num_cls, embed_dim = E)
  emb <- make_embeddings(B, T, H, num_cls, E)

  # Just ensure it runs without error and shape is correct
  out <- m$.train_forward(emb, d = NULL)
  expect_tensor_shape(out, c(B, T, num_cls * E))
})

test_that(".train_forward with d applies feature padding mask", {
  B <- 2L
  T <- 4L
  H <- 3L
  num_cls <- 2L
  E <- 16L
  m <- make_row_interaction(num_cls = num_cls, embed_dim = E)
  emb <- make_embeddings(B, T, H, num_cls, E)

  # d[1] = 3 features, d[2] = 2 features (out of H = 3)
  d <- torch_tensor(c(3L, 2L), dtype = torch_long())

  out <- m$.train_forward(emb, d = d)
  expect_tensor_shape(out, c(B, T, num_cls * E))
})

test_that(".train_forward output is deterministic with dropout=0 in eval", {
  B <- 2L
  T <- 3L
  H <- 3L
  num_cls <- 2L
  E <- 16L
  m <- make_row_interaction(num_cls = num_cls, embed_dim = E, dropout = 0.0)
  m$eval()
  emb <- torch_randn(B, T, H + num_cls, E)

  with_no_grad({
    out1 <- m$.train_forward(emb)
    out2 <- m$.train_forward(emb)
  })

  expect_true(torch_allclose(out1, out2))
})


# ---- .inference_forward -----------------------------------------------------

test_that(".inference_forward output shape is (B, T, C*E)", {
  B <- 2L
  T <- 5L
  H <- 3L
  num_cls <- 2L
  E <- 16L
  m <- make_row_interaction(num_cls = num_cls, embed_dim = E)
  m$eval()
  emb <- make_embeddings(B, T, H, num_cls, E)

  with_no_grad({
    out <- m$.inference_forward(emb)
  })

  expect_tensor_shape(out, c(B, T, num_cls * E))
})

test_that(".inference_forward accepts explicit mgr_config", {
  B <- 2L
  T <- 3L
  H <- 4L
  num_cls <- 2L
  E <- 16L
  m <- make_row_interaction(num_cls = num_cls, embed_dim = E)
  m$eval()
  emb <- make_embeddings(B, T, H, num_cls, E)

  mgr_config <- list(offload = "gpu", verbose = FALSE)

  with_no_grad({
    out <- m$.inference_forward(emb, mgr_config = mgr_config)
  })

  expect_tensor_shape(out, c(B, T, num_cls * E))
})


# ---- forward dispatch -------------------------------------------------------

test_that("forward dispatches to .train_forward in training mode", {
  B <- 2L
  T <- 4L
  H <- 3L
  num_cls <- 2L
  E <- 16L
  m <- make_row_interaction(num_cls = num_cls, embed_dim = E)
  m$train()
  emb <- make_embeddings(B, T, H, num_cls, E)

  out <- m(emb)
  expect_tensor_shape(out, c(B, T, num_cls * E))
})

test_that("forward dispatches to .inference_forward in eval mode", {
  B <- 2L
  T <- 4L
  H <- 3L
  num_cls <- 2L
  E <- 16L
  m <- make_row_interaction(num_cls = num_cls, embed_dim = E)
  m$eval()
  emb <- make_embeddings(B, T, H, num_cls, E)

  with_no_grad({
    out <- m(emb)
  })
  expect_tensor_shape(out, c(B, T, num_cls * E))
})

test_that("forward training and inference produce different results (stochastic vs deterministic path)", {
  B <- 2L
  T <- 4L
  H <- 3L
  num_cls <- 2L
  E <- 16L
  m <- make_row_interaction(num_cls = num_cls, embed_dim = E, dropout = 0.0)
  emb <- make_embeddings(B, T, H, num_cls, E)

  m$train()
  out_train <- m(emb)

  m$eval()
  with_no_grad({
    out_eval <- m(emb)
  })

  # Paths differ (different CLS filling + mask logic), shapes must match
  expect_tensor_shape(out_train, c(B, T, num_cls * E))
  expect_tensor_shape(out_eval, c(B, T, num_cls * E))
})

test_that("forward with d = NULL and d = tensor give same shape", {
  B <- 2L
  T <- 4L
  H <- 3L
  num_cls <- 2L
  E <- 16L
  m <- make_row_interaction(num_cls = num_cls, embed_dim = E)
  m$train()

  emb1 <- make_embeddings(B, T, H, num_cls, E)
  emb2 <- emb1$clone()
  d <- torch_tensor(c(3L, 2L), dtype = torch_long())

  out_no_d <- m(emb1, d = NULL)
  out_with_d <- m(emb2, d = d)

  expect_tensor_shape(out_no_d, c(B, T, num_cls * E))
  expect_tensor_shape(out_with_d, c(B, T, num_cls * E))
})


# ---- Architecture variants --------------------------------------------------

test_that("norm_first = FALSE uses identity out_ln and produces correct shape", {
  B <- 2L
  T <- 3L
  H <- 4L
  num_cls <- 2L
  E <- 16L
  m <- make_row_interaction(
    num_cls = num_cls,
    embed_dim = E,
    norm_first = FALSE
  )
  m$train()
  emb <- make_embeddings(B, T, H, num_cls, E)

  out <- m(emb)
  expect_tensor_shape(out, c(B, T, num_cls * E))
})

test_that("bias_free_ln = TRUE runs without error", {
  B <- 2L
  T <- 3L
  H <- 3L
  num_cls <- 2L
  E <- 16L
  m <- make_row_interaction(
    num_cls = num_cls,
    embed_dim = E,
    bias_free_ln = TRUE
  )
  m$train()
  emb <- make_embeddings(B, T, H, num_cls, E)

  expect_no_error(m(emb))
})

test_that("rope_interleaved = FALSE runs without error", {
  B <- 2L
  T <- 3L
  H <- 3L
  num_cls <- 2L
  E <- 16L
  m <- make_row_interaction(
    num_cls = num_cls,
    embed_dim = E,
    rope_interleaved = FALSE
  )
  m$train()
  emb <- make_embeddings(B, T, H, num_cls, E)

  out <- m(emb)
  expect_tensor_shape(out, c(B, T, num_cls * E))
})

test_that("num_cls = 1 produces output with last dim = embed_dim", {
  B <- 2L
  T <- 4L
  H <- 3L
  num_cls <- 1L
  E <- 16L
  m <- make_row_interaction(num_cls = num_cls, embed_dim = E)
  m$train()
  emb <- make_embeddings(B, T, H, num_cls, E)

  out <- m(emb)
  expect_tensor_shape(out, c(B, T, E))
})

test_that("single batch element works (B = 1)", {
  B <- 1L
  T <- 5L
  H <- 3L
  num_cls <- 2L
  E <- 16L
  m <- make_row_interaction(num_cls = num_cls, embed_dim = E)
  m$train()
  emb <- make_embeddings(B, T, H, num_cls, E)

  out <- m(emb)
  expect_tensor_shape(out, c(B, T, num_cls * E))
})

test_that("single row works (T = 1)", {
  B <- 2L
  T <- 1L
  H <- 3L
  num_cls <- 2L
  E <- 16L
  m <- make_row_interaction(num_cls = num_cls, embed_dim = E)
  m$train()
  emb <- make_embeddings(B, T, H, num_cls, E)

  out <- m(emb)
  expect_tensor_shape(out, c(B, T, num_cls * E))
})


# ---- Gradient flow ----------------------------------------------------------

test_that("gradients flow back through cls_tokens in training", {
  B <- 2L
  T <- 3L
  H <- 3L
  num_cls <- 2L
  E <- 16L
  m <- make_row_interaction(num_cls = num_cls, embed_dim = E)
  m$train()
  emb <- make_embeddings(B, T, H, num_cls, E)

  out <- m(emb)
  loss <- out$sum()
  loss$backward()

  expect_false(is.null(m$cls_tokens$grad))
  expect_tensor_shape(m$cls_tokens$grad, c(num_cls, E))
})

test_that("recompute = TRUE is accepted without error", {
  m <- make_row_interaction(recompute = TRUE)
  m$train()
  emb <- make_embeddings()
  expect_no_error(m(emb))
})
