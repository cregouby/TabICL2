# tests/testthat/test-icl_learning.R

test_that("ICLearning initializes correctly for classification", {
  icl <- ICLearning(
    max_classes = 10L,
    out_dim = 10L,
    d_model = 64L,
    num_blocks = 2L,
    nhead = 4L,
    dim_feedforward = 128L
  )

  expect_s3_class(icl, "nn_module")
  expect_true("ICLearning" %in% class(icl))
  expect_equal(icl$max_classes, 10L)

  state <- icl$state_dict()
  expect_true(length(state) > 0)

  expect_true(is_torch_tensor(
    icl$tf_icl$blocks[[1]]$multihead_attn1$linear1$weight
  ))
  expect_true(is_torch_tensor(icl$y_encoder$weight))
  expect_true(is_torch_tensor(icl$decoder[[1]]$weight))
})

test_that("ICLearning initializes correctly for regression", {
  icl <- ICLearning(
    max_classes = 0L,
    out_dim = 99L,
    d_model = 64L,
    num_blocks = 2L,
    nhead = 4L,
    dim_feedforward = 128L
  )

  expect_equal(icl$max_classes, 0L)
  expect_true(inherits(icl$y_encoder, "nn_linear"))
})

test_that("ICLearning forward pass classification works", {
  max_classes <- 5L
  icl <- ICLearning(
    max_classes = max_classes,
    out_dim = max_classes,
    d_model = 32L,
    num_blocks = 1L,
    nhead = 2L,
    dim_feedforward = 64L
  )

  icl$train()

  B <- 2L
  T <- 20L
  D <- 32L
  train_size <- 12L

  R <- torch_randn(B, T, D)
  y_train <- torch_randint(1, max_classes + 1, c(B, train_size))

  out <- icl$forward(R, y_train)

  expect_tensor(out)
  expect_tensor_shape(out, c(B, T - train_size, 5L))
})

test_that("ICLearning forward pass regression works", {
  icl <- ICLearning(
    max_classes = 0L,
    out_dim = 11L,
    d_model = 32L,
    num_blocks = 1L,
    nhead = 2L,
    dim_feedforward = 64L
  )

  icl$train()

  B <- 2L
  T <- 16L
  D <- 32L
  train_size <- 10L

  R <- torch_randn(B, T, D)
  y_train <- torch_randn(B, train_size)

  out <- icl$forward(R, y_train)

  expect_tensor(out)
  expect_tensor_shape(out, c(B, T - train_size, 11L))
})

test_that("ICLearning inference mode returns probabilities by default", {
  max_classes <- 4L
  icl <- ICLearning(
    max_classes = max_classes,
    out_dim = max_classes,
    d_model = 32L,
    num_blocks = 1L,
    nhead = 2L,
    dim_feedforward = 64L
  )

  icl$eval()

  B <- 1L
  T <- 12L
  D <- 32L
  train_size <- 8L

  R <- torch_randn(B, T, D)
  y_train <- torch_randint(1, max_classes + 1, c(B, train_size))

  # Configure inference manager
  icl$inference_mgr$configure(offload = "gpu")

  out <- icl$forward(R, y_train, return_logits = FALSE)

  expect_tensor(out)
  expect_tensor_shape(out, c(B, T - train_size, 4L))

  # Probabilities should sum to ~1
  probs_sum <- out$sum(dim = -1L)
  expect_equal_to_r(probs_sum,  array(1L, dim = probs_sum$shape), atol = 1e-4)
})

test_that("ICLearning inference mode returns logits when requested", {
  max_classes <- 3L
  icl <- ICLearning(
    max_classes = max_classes,
    out_dim = max_classes,
    d_model = 32L,
    num_blocks = 1L,
    nhead = 2L,
    dim_feedforward = 64L
  )

  icl$eval()

  B <- 1L
  T <- 10L
  D <- 32L
  train_size <- 6L

  R <- torch_randn(B, T, D)
  y_train <- torch_randint(1, max_classes + 1, c(B, train_size))

  icl$inference_mgr$configure(offload = "gpu")

  out <- icl$forward(R, y_train, return_logits = TRUE)

  expect_tensor(out)
  expect_tensor_shape(out, c(B, T - train_size, 3L))
})

test_that("ICLearning hierarchical classification works for many classes", {
  max_classes <- 3L
  num_classes <- 7L

  icl <- ICLearning(
    max_classes = max_classes,
    out_dim = max_classes,
    d_model = 32L,
    num_blocks = 1L,
    nhead = 2L,
    dim_feedforward = 64L
  )

  icl$eval()

  B <- 1L
  T <- 16L
  D <- 32L
  train_size <- 10L

  R <- torch_randn(B, T, D)
  y_train <- torch_randint(1, num_classes + 1, c(B, train_size))

  icl$inference_mgr$configure(offload = "gpu")

  out <- icl$forward(R, y_train, return_logits = FALSE, mgr_config = list(offload = FALSE))

  expect_tensor(out)
  expect_tensor_shape(out, c(B, T - train_size, num_classes))

  # Probabilities should sum to ~1
  probs_sum <- out$sum(dim = -1L)
  expect_equal_to_r(probs_sum,  array(1L, dim = probs_sum$shape), atol = 1e-4)
})

test_that("ICLearning grouping creates balanced groups", {
  icl <- ICLearning(
    max_classes = 10L,
    out_dim = 10L,
    d_model = 32L,
    num_blocks = 1L,
    nhead = 2L,
    dim_feedforward = 64L
  )

  # Test with 25 classes and max_classes = 10
  result <- icl$.grouping(25L)

  expect_equal(result$num_groups, 3L)
  expect_equal(length(result$group_assignments), 25L)

  # Check group sizes are balanced
  group_sizes <- table(as.array(result$group_assignments))
  expect_true(all(group_sizes >= 8L & group_sizes <= 9L))
})

test_that("ICLearning grouping returns single group for small num_classes", {
  icl <- ICLearning(
    max_classes = 10L,
    out_dim = 10L,
    d_model = 32L,
    num_blocks = 1L,
    nhead = 2L,
    dim_feedforward = 64L
  )

  result <- icl$.grouping(5L)

  expect_equal(result$num_groups, 1L)
  expect_true(all(as.array(result$group_assignments) == 0L))
})

test_that("ICLearning prepare_repr_cache adds target embeddings", {
  max_classes <- 5L
  icl <- ICLearning(
    max_classes = max_classes,
    out_dim = max_classes,
    d_model = 32L,
    num_blocks = 1L,
    nhead = 2L,
    dim_feedforward = 64L
  )

  B <- 2L
  T <- 12L
  D <- 32L
  train_size <- 8L

  R <- torch_randn(B, T, D)
  y_train <- torch_randint(1, max_classes + 1, c(B, train_size))

  R_original <- R$clone()
  R_cached <- icl$prepare_repr_cache(R, y_train)

  expect_tensor_shape(R_cached, c(B, T, D))

  # Training portion should be modified
  train_diff <- (R_cached[, 1:train_size, ..] -
    R_original[, 1:train_size, ..])$abs()$sum()$item()
  expect_true(train_diff > 0)

  # Test portion should be unchanged
  test_diff <- (R_cached[, (train_size + 1L):T, ..] -
    R_original[, (train_size + 1L):T, ..])$abs()$sum()$item()
  expect_equal(test_diff, 0, tolerance = 1e-6)
})

test_that("ICLearning forward_with_repr_cache works", {
  icl <- ICLearning(
    max_classes = 4L,
    out_dim = 4L,
    d_model = 32L,
    num_blocks = 1L,
    nhead = 2L,
    dim_feedforward = 64L
  )

  icl$eval()

  B <- 1L
  T <- 12L
  D <- 32L
  train_size <- 8L

  R <- torch_randn(B, T, D)
  y_train <- torch_randint(1L, 5L, c(B, train_size))

  # Prepare cache
  R_cached <- icl$prepare_repr_cache(R, y_train)

  icl$inference_mgr$configure(offload = "gpu")

  out <- icl$forward_with_repr_cache(
    R = R_cached,
    train_size = train_size,
    num_classes = 4L,
    return_logits = FALSE
  )

  expect_tensor(out)
  expect_tensor_shape(out, c(B, T - train_size, 4L))
})

test_that("ICLearning forward_with_repr_cache errors without num_classes", {
  icl <- ICLearning(
    max_classes = 4L,
    out_dim = 4L,
    d_model = 32L,
    num_blocks = 1L,
    nhead = 2L,
    dim_feedforward = 64L
  )

  icl$eval()

  B <- 1L
  T <- 10L
  D <- 32L
  train_size <- 6L

  R <- torch_randn(B, T, D)

  icl$inference_mgr$configure(offload = "gpu")

  expect_error(
    icl$forward_with_repr_cache(
      R = R,
      train_size = train_size,
      num_classes = NULL
    ),
    class = "value_error"
  )
})

test_that("ICLearning forward_with_cache works for classification", {
  skip_if(TRUE, "waiting for kv_cache()")
  icl <- ICLearning(
    max_classes = 5L,
    out_dim = 5L,
    d_model = 32L,
    num_blocks = 1L,
    nhead = 2L,
    dim_feedforward = 64L
  )

  icl$eval()

  B <- 1L
  T <- 12L
  D <- 32L
  train_size <- 8L

  R_train <- torch_randn(B, train_size, D)
  y_train <- torch_randint(1L, 6L, c(B, train_size))
  R_test <- torch_randn(B, T - train_size, D)

  icl$inference_mgr$configure(offload = "gpu")

  # Create cache
  cache <- kv_cache()

  # Store cache
  out_store <- icl$forward_with_cache(
    R = R_train,
    icl_cache = cache,
    y_train = y_train,
    store_cache = TRUE,
    use_cache = FALSE
  )

  expect_null(out_store) # store_cache without X_test returns NULL

  # Use cache
  out_use <- icl$forward_with_cache(
    R = R_test,
    icl_cache = cache,
    num_classes = 5L,
    use_cache = TRUE,
    store_cache = FALSE,
    return_logits = FALSE
  )

  expect_tensor(out_use)
  expect_tensor_shape(out_use, c(B, T - train_size, 5L))
})

test_that("ICLearning forward_with_cache validates arguments", {
  skip_if(TRUE, "waiting for kv_cache()")
  icl <- ICLearning(
    max_classes = 5L,
    out_dim = 5L,
    d_model = 32L,
    num_blocks = 1L,
    nhead = 2L,
    dim_feedforward = 64L
  )

  B <- 1L
  D <- 32L
  train_size <- 8L

  R <- torch_randn(B, train_size, D)
  y_train <- torch_randint(1L, 6L, c(B, train_size))
  cache <- kv_cache()

  # Both use_cache and store_cache TRUE
  expect_error(
    icl$forward_with_cache(
      R = R,
      icl_cache = cache,
      y_train = y_train,
      use_cache = TRUE,
      store_cache = TRUE
    ),
    class = "value_error"
  )

  # Both use_cache and store_cache FALSE
  expect_error(
    icl$forward_with_cache(
      R = R,
      icl_cache = cache,
      y_train = y_train,
      use_cache = FALSE,
      store_cache = FALSE
    ),
    class = "value_error"
  )

  # store_cache without y_train
  expect_error(
    icl$forward_with_cache(
      R = R,
      icl_cache = cache,
      y_train = NULL,
      use_cache = FALSE,
      store_cache = TRUE
    ),
    class = "value_error"
  )
})

test_that("ICLearning forward_with_cache rejects many-class classification", {
  skip_if(TRUE, "waiting for kv_cache()")
  icl <- ICLearning(
    max_classes = 3L,
    out_dim = 3L,
    d_model = 32L,
    num_blocks = 1L,
    nhead = 2L,
    dim_feedforward = 64L
  )

  B <- 1L
  D <- 32L
  train_size <- 10L
  num_classes <- 7L # > max_classes

  R <- torch_randn(B, train_size, D)
  y_train <- torch_randint(1L, num_classes + 1L, c(B, train_size))
  cache <- kv_cache()

  icl$inference_mgr$configure(offload = "gpu")

  expect_error(
    icl$forward_with_cache(
      R = R,
      icl_cache = cache,
      y_train = y_train,
      store_cache = TRUE,
      use_cache = FALSE
    ),
    class = "value_error"
  )
})

test_that("ICLearning handles single batch", {
  icl <- ICLearning(
    max_classes = 3L,
    out_dim = 3L,
    d_model = 32L,
    num_blocks = 1L,
    nhead = 2L,
    dim_feedforward = 64L
  )

  icl$train()

  B <- 1L
  T <- 10L
  D <- 32L
  train_size <- 6L

  R <- torch_randn(B, T, D)
  y_train <- torch_randint(1L, 4L, c(B, train_size))

  out <- icl$forward(R, y_train)

  expect_tensor_shape(out, c(B, T - train_size, 3L))
})

test_that("ICLearning handles different d_model values", {
  purrr::walk(c(16L, 32L, 64L), function(dim) {
    icl <- ICLearning(
      max_classes = 4L,
      out_dim = 4L,
      d_model = dim,
      num_blocks = 1L,
      nhead = 2L,
      dim_feedforward = dim * 2L
    )

    icl$train()

    B <- 1L
    T <- 8L
    train_size <- 5L

    R <- torch_randn(B, T, dim)
    y_train <- torch_randint(1L, 5L, c(B, train_size))

    out <- icl$forward(R, y_train)

    expect_tensor_shape(out, c(B, T - train_size, 4L))
  })
})

test_that("ICLearning output is finite for random input", {
  icl <- ICLearning(
    max_classes = 5L,
    out_dim = 5L,
    d_model = 32L,
    num_blocks = 1L,
    nhead = 2L,
    dim_feedforward = 64L
  )

  icl$train()

  B <- 2L
  T <- 16L
  D <- 32L
  train_size <- 10L

  R <- torch_randn(B, T, D)
  y_train <- torch_randint(1L, 6L, c(B, train_size))

  out <- icl$forward(R, y_train)

  expect_false(torch_isinf(out)$max()$item())
  expect_false(torch_isnan(out)$max()$item())
})

test_that("ICLearning state dict contains expected keys", {
  icl <- ICLearning(
    max_classes = 5L,
    out_dim = 5L,
    d_model = 32L,
    num_blocks = 2L,
    nhead = 2L,
    dim_feedforward = 64L
  )

  state <- icl$state_dict()

  expect_true(length(state) > 0)

  state_names <- names(state)
  expect_true(any(grepl("tf_icl", state_names)))
  expect_true(any(grepl("y_encoder", state_names)))
  expect_true(any(grepl("decoder", state_names)))

  # expected_keys <- c(
  #   "tf_icl.blocks.0.mha.in_proj_weight",
  #   "tf_icl.blocks.0.mha.in_proj_bias",
  #   "tf_icl.blocks.0.ln_attn.weight",
  #   "y_encoder.embedding.weight",
  #   "y_encoder.linear.weight",
  #   "decoder.0.weight",
  #   "decoder.2.weight",
  #   "ln.weight"
  # )
  #
  # for (key in expected_keys) {
  #   expect_true(key %in% names(state), info = paste("Missing key:", key))
  # }
})

test_that("ICLearning load_state_dict restores weights", {
  icl1 <- ICLearning(
    max_classes = 5L,
    out_dim = 5L,
    d_model = 32L,
    num_blocks = 1L,
    nhead = 2L,
    dim_feedforward = 64L
  )

  icl2 <- ICLearning(
    max_classes = 5L,
    out_dim = 5L,
    d_model = 32L,
    num_blocks = 1L,
    nhead = 2L,
    dim_feedforward = 64L
  )

  # Save and load weights
  state <- icl1$state_dict()
  icl2$load_state_dict(state)

  state1 <- icl1$state_dict()
  state2 <- icl2$state_dict()

  for (key in names(state1)) {
    expect_true(torch_allclose(state1[[key]], state2[[key]]))
  }
})
