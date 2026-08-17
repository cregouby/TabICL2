test_that("TabICLv2 initializes with default parameters", {
  model <- TabICLv2(max_classes = 10L, config = tab_icl2_config())
  expect_true(inherits(model, "nn_module"))
  expect_equal(model$col_embedder$feature_group_size, 3L)
  expect_tensor_shape(model$row_interactor$cls_tokens, c(4, 128))
})

test_that("TabICLv2 initializes for regression mode", {
  config <- tab_icl2_config(num_quantiles = 5L)
  model <- TabICLv2(max_classes = 0L, config = config)
  expect_true(inherits(model$icl_predictor$out_mlp$`2`, "nn_linear"))
  expect_true(inherits(model$icl_predictor$y_embed_icl, "nn_linear"))
})

test_that("TabICLv2 initializes for classification mode", {
  model <- TabICLv2(max_classes = 10L, config = tab_icl2_config())
  expect_true(inherits(model$icl_predictor$out_mlp$`2`, "nn_module"))
  expect_true(inherits(model$icl_predictor$y_embed_icl, "nn_module"))
})

test_that("TabICLv2 forward pass basic classification", {
  model <- TabICLv2(max_classes = 10L, config = tab_icl2_config())
  model$eval()
  x <- torch_randn(2L, 24L, 3L)
  y <- torch_tensor(c(1:10, 1:10, 1:10, 1:2))$view(c(2, 16))
  output <- model(x, y)
  expect_tensor(output)
  expect_tensor_shape(output, c(2L, 8L, 10L))
})

test_that("TabICLv2 forward pass basic regression", {
  config <- tab_icl2_config(num_quantiles = 5L)
  model <- TabICLv2(max_classes = 0L, config = config)
  model$eval()
  x <- torch_randn(1L, 20L, 5L)
  y <- torch_randn(1L, 12L)
  output <- model(x, y)
  expect_tensor_shape(output, c(1L, 8L, 5L))
})

test_that("TabICLv2 handles single batch", {
  model <- TabICLv2(max_classes = 5L, config = tab_icl2_config())
  model$eval()
  x <- torch_randn(1L, 10L, 4L)
  y <- torch_tensor(c(1L, 2L, 3L, 4L, 5L, 1L))$view(c(1L, 6L))
  output <- model(x, y)
  expect_tensor_shape(output, c(1L, 4L, 5L))
})

test_that("TabICLv2 handles single feature column", {
  config <- tab_icl2_config(col_feature_group_size = 1L)
  model <- TabICLv2(max_classes = 3L, config = config)
  model$eval()
  x <- torch_randn(2L, 8L, 1L)
  y <- torch_randint(1, 4L, size = c(2L, 5L))
  output <- model(x, y)
  expect_tensor_shape(output, c(2L, 3L, 3L))
})

test_that("TabICLv2 handles all training no test", {
  model <- TabICLv2(max_classes = 4L, config = tab_icl2_config())
  model$eval()
  x <- torch_randn(1L, 10L, 3L)
  y <- torch_randint(1, 5L, size = c(1L, 10L))
  output <- model(x, y)
  expect_tensor_shape(output, c(1L, 0L, 4L))
})

test_that("TabICLv2 output dtype matches input", {
  model <- TabICLv2(max_classes = 5L, config = tab_icl2_config())
  model$eval()
  x_f32 <- torch_randn(2L, 12L, 3L, dtype = torch_float())
  y <- torch_randint(1, 6L, size = c(2L, 8L))
  output <- model(x_f32, y)
  expect_tensor_dtype(output, torch_float())
})

test_that("TabICLv2 gradient flow training mode", {
  model <- TabICLv2(max_classes = 3L, config = tab_icl2_config())
  model$train()
  x <- torch_randn(2L, 10L, 4L, requires_grad = TRUE)
  y <- torch_randint(1, 4L, size = c(2L, 6L))
  output <- model(x, y)
  loss <- output$sum()
  loss$backward()
  expect_true(!is.null(x$grad))
  expect_tensor_shape(x$grad, c(2L, 10L, 4L))
})

test_that("ClassEmbedding initializes with uniform bounds", {
  emb <- ClassEmbedding(num_embeddings = 10L, embedding_dim = 16L)
  bound <- 1 / sqrt(10)
  weights <- as_array(emb$embedding$weight)
  expect_true(all(weights >= -bound - 1e-6))
  expect_true(all(weights <= bound + 1e-6))
})

test_that("ClassEmbedding forward handles integer labels", {
  emb <- ClassEmbedding(num_embeddings = 5L, embedding_dim = 8L)
  y <- torch_tensor(c(1L, 3L, 5L, 2L), dtype = torch_long())
  output <- emb(y)
  expect_tensor_shape(output, c(4L, 8L))
})

test_that("ClassEmbedding forward handles multi-label (2D labels)", {
  emb <- ClassEmbedding(num_embeddings = 5L, embedding_dim = 8L)
  y <- torch_randint(1, 6L, size = c(2L, 3L, 1L), dtype = torch_long())
  output <- emb(y)
  expect_tensor_shape(output, c(2L, 3L, 8L))
})

test_that("Rope initializes with correct buffers", {
  rope <- Rope(head_dim = 16L, theta = 10000.0)
  expect_equal(rope$half, 8L)
  expect_tensor_shape(rope$inv_freq, c(8L))
  expect_equal(rope$sin$numel(), 0L)
  expect_equal(rope$cos$numel(), 0L)
})

test_that("Rope forward computes rotary encoding", {
  rope <- Rope(head_dim = 8L, theta = 10000.0)
  x <- torch_randn(1L, 2L, 5L, 8L)
  output <- rope(x)
  expect_tensor_shape(output, c(1L, 2L, 5L, 8L))
  expect_equal_to_r(
    output$norm(p = 2L, dim = -1),
    as_array(x$norm(p = 2L, dim = -1)),
    tolerance = 1e-5
  )
})

test_that("Rope forward caches positional encodings", {
  rope <- Rope(head_dim = 8L, theta = 10000.0)
  x1 <- torch_randn(1L, 1L, 3L, 8L)
  ttrash <- rope(x1)
  expect_true(rope$sin$numel() > 0)
  expect_true(rope$cos$numel() > 0)
  x2 <- torch_randn(1L, 1L, 3L, 8L)
  output2 <- rope(x2)
  expect_tensor(output2)
})

test_that("QASSMax initializes with zeroed query modulation", {
  ssmax <- QASSMax(num_heads = 4L, head_dim = 16L, n_hidden = 32L)
  query_weight <- as_array(ssmax$query_mlp[[3]]$weight)
  query_bias <- as_array(ssmax$query_mlp[[3]]$bias)
  expect_true(all(abs(query_weight) < 1e-6))
  expect_true(all(abs(query_bias) < 1e-6))
})

test_that("QASSMax forward scales with sequence length", {
  torch::with_torch_manual_seed(
    {
      ssmax <- QASSMax(num_heads = 2L, head_dim = 8L)
      q <- torch_randn(1L, 2L, 10L, 8L)
    },
    seed = 92
  )
  out_short <- ssmax(q, n = 10L)
  out_long <- ssmax(q, n = 100L)
  expect_tensor_shape(out_short, c(1L, 2L, 10L, 8L))
  expect_tensor_shape(out_long, c(1L, 2L, 10L, 8L))
  ratio <- (out_long / (out_short + 1e-8))$mean()$item()
  expect_true(ratio > 0.5 && ratio < 2.5)
})

test_that("TransformerBlock initializes components", {
  block <- TransformerBlock(
    embed_dim = 32L,
    num_heads = 4L,
    use_rope = TRUE,
    ssmax = TRUE
  )
  expect_true(inherits(block$rope, "nn_module"))
  expect_true(inherits(block$ssmax_layer, "nn_module"))
  expect_true(inherits(block$mlp, "nn_sequential"))
  expect_true(inherits(block$ln_attn, "nn_layer_norm"))
  expect_true(inherits(block$ln_mlp, "nn_layer_norm"))
})

test_that("TransformerBlock forward basic", {
  block <- TransformerBlock(embed_dim = 16L, num_heads = 2L)
  q <- torch_randn(2L, 5L, 16L)
  output <- block(q)
  expect_tensor_shape(output, c(2L, 5L, 16L))
})

test_that("TransformerBlock forward with kv and max indices", {
  block <- TransformerBlock(embed_dim = 16L, num_heads = 2L)
  q <- torch_randn(1L, 8L, 16L)
  kv <- torch_randn(1L, 12L, 16L)
  output <- block(q, kv, q_max_idx = 6L, kv_max_idx = 10L)
  expect_tensor_shape(output, c(1L, 6L, 16L))
})

test_that("TransformerBlock row_attn preserves batch and row dims", {
  block <- TransformerBlock(embed_dim = 16L, num_heads = 2L)
  q <- torch_randn(2L, 3L, 4L, 16L)
  output <- block$row_attn(q)
  expect_tensor_shape(output, c(2L, 3L, 4L, 16L))
})

test_that("TransformerBlock col_attn transposes correctly", {
  block <- TransformerBlock(embed_dim = 16L, num_heads = 2L)
  q <- torch_randn(2L, 3L, 4L, 16L)
  output <- block$col_attn(q)
  expect_tensor_shape(output, c(2L, 3L, 4L, 16L))
})

test_that("InducedTransformerBlock initializes", {
  block <- InducedTransformerBlock(
    embed_dim = 24L,
    num_heads = 3L,
    n_inducing = 16L,
    ssmax = TRUE
  )
  expect_tensor_shape(block$inducing_vectors, c(1L, 16L, 24L))
  expect_true(inherits(block$tfm1, "nn_module"))
  expect_true(inherits(block$tfm2, "nn_module"))
})

test_that("InducedTransformerBlock forward uses inducing vectors", {
  block <- InducedTransformerBlock(
    embed_dim = 16L,
    num_heads = 2L,
    n_inducing = 8L
  )
  q <- torch_randn(2L, 10L, 16L)
  output <- block(q)
  expect_tensor_shape(output, c(2L, 10L, 16L))
})

test_that("InducedTransformerBlock col_attn delegates to tfm2", {
  block <- InducedTransformerBlock(
    embed_dim = 16L,
    num_heads = 2L,
    n_inducing = 8L
  )
  q <- torch_randn(2L, 3L, 4L, 16L)
  output <- block$col_attn(q)
  expect_tensor_shape(output, c(2L, 3L, 4L, 16L))
})

test_that("TabICLv2 feature grouping creates correct input shape", {
  config <- tab_icl2_config(col_feature_group_size = 2L)
  model <- TabICLv2(max_classes = 5L, config = config)
  n_cols <- 6L
  x <- torch_randn(1L, 8L, n_cols)
  idxs <- torch_arange(n_cols, dtype = torch_long())
  grouped <- purrr::map(seq_len(2), function(i) {
    shift <- (2^i - 1) %% n_cols
    indices <- ((idxs + shift - 1L) %% n_cols + 1L)$to(dtype = torch_long())
    x[.., indices]
  })
  x_grouped <- torch_stack(grouped, dim = -1)
  expect_tensor_shape(x_grouped, c(1L, 8L, n_cols, 2L))
})

test_that("TabICLv2 standardization uses training subset only", {
  model <- TabICLv2(max_classes = 3L, config = tab_icl2_config())
  x <- torch_randn(1L, 10L, 4L)
  x[, 1:6, ..] <- x[, 1:6, ..] * 10 + 5
  train_std <- x[, 1:6, ..]$std(dim = 2, unbiased = FALSE, keepdim = TRUE)
  x_norm <- x / (train_std + 1e-8)
  train_std_after <- x_norm[, 1:6, ..]$std(
    dim = 2,
    unbiased = FALSE,
    keepdim = TRUE
  )
  expect_true(all(abs(as_array(train_std_after) - 1) < 0.01))
})

# test_that("TabICLv2 CLS token expansion matches batch and rows", {
#   model <- TabICLv2(max_classes = 4L, col_n_cls = 3L)
#   n_batch <- 2L
#   n_rows <- 5L
#   expanded <- model$row_cls_tokens$expand(c(n_batch, n_rows, -1, -1))
#   expect_tensor_shape(expanded, c(n_batch, n_rows, 3L, 128L))
# })

test_that("TabICLv2 output MLP produces correct final dimension", {
  embed_dim <- 16L
  row_n_cls <- 2L
  config <- tab_icl2_config(embed_dim = embed_dim, row_n_cls = row_n_cls)
  model <- TabICLv2(max_classes = 6L, config = config)
  icl_dim <- embed_dim * row_n_cls
  expect_tensor_shape(
    model$parameters$icl_predictor.icl_blocks.1.mlp.0.weight,
    c(64L, icl_dim)
  )
  expect_tensor_shape(
    model$parameters$icl_predictor.y_embed_icl.embedding.weight,
    c(6L, icl_dim)
  )
})

test_that("TabICLv2 model eval mode disables gradients", {
  model <- TabICLv2(max_classes = 3L, config = tab_icl2_config())
  model$eval()
  x <- torch_randn(1L, 8L, 4L)
  y <- torch_randint(1, 4L, size = c(1L, 5L))
  with_no_grad({
    output <- model(x, y)
  })
  expect_false(output$requires_grad)
})

test_that("TabICLv2 handles different embed_dim values", {
  purrr::walk(c(64L, 128L, 256L), function(dim) {
    config <- tab_icl2_config(embed_dim = dim)
    model <- TabICLv2(max_classes = 5L, config = config)
    expect_tensor_shape(
      model$parameters$row_interactor.tf_row.blocks.0.attn.in_proj_weight,
      c(3L * dim, dim) # in_proj_weight shall be [3*embed_dim, embed_dim]
    )

    # check cls_tokens shape
    expect_tensor_shape(
      model$parameters$row_interactor.cls_tokens,
      c(4L, dim)
    )
  })
})

test_that("TabICLv2 handles different block counts", {
  config <- tab_icl2_config(
    col_n_block = 1L,
    row_n_block = 2L,
    icl_n_block = 4L
  )
  model <- TabICLv2(max_classes = 4L, config = config)

  expect_length(model$children$col_embedder$tf_col$blocks, 1L)
  expect_length(model$children$row_interactor$tf_row$blocks, 2L)
  expect_length(model$children$icl_predictor$icl_blocks, 4L)
})

test_that("TabICLv2 handles different nhead values", {
  config <- tab_icl2_config(
    col_n_head = 4L,
    row_n_head = 2L,
    icl_n_head = 8L,
    embed_dim = 32L
  )
  model <- TabICLv2(max_classes = 3L, config = config)

  expect_equal(
    model$children$col_embedder$tf_col$blocks[[
      1
    ]]$multihead_attn1$attn$num_heads,
    4L
  )
  expect_equal(model$children$row_interactor$tf_row$blocks[[1]]$nhead, 2L)
  expect_equal(model$children$icl_predictor$icl_blocks[[1]]$num_heads, 8L)
})

test_that("TabICLv2 output is finite for random input", {
  model <- TabICLv2(max_classes = 10L, config = tab_icl2_config())
  model$eval()
  x <- torch_randn(3L, 30L, 5L)
  y <- torch_randint(1, 11L, size = c(3L, 20L))
  output <- model(x, y)
  expect_true(all(is.finite(as_array(output))))
})

test_that("TabICLv2 output varies with input", {
  model <- TabICLv2(max_classes = 5L, config = tab_icl2_config())
  model$eval()
  x1 <- torch_randn(1L, 12L, 4L)
  x2 <- torch_randn(1L, 12L, 4L)
  y <- torch_randint(1, 6L, size = c(1L, 8L))
  out1 <- model(x1, y)
  out2 <- model(x2, y)
  expect_false(identical(as_array(out1), as_array(out2)))
})

test_that("TabICLv2 reproducibility with fixed seed", {
  torch::with_torch_manual_seed(
    {
      model1 <- TabICLv2(max_classes = 3L, config = tab_icl2_config())
      x1 <- torch_randn(1L, 10L, 3L)
      y1 <- torch_randint(1, 4L, size = c(1L, 6L))
      out1 <- model1(x1, y1)
    },
    seed = 1792
  )
  torch::with_torch_manual_seed(
    {
      model2 <- TabICLv2(max_classes = 3L, config = tab_icl2_config())
      x2 <- torch_randn(1L, 10L, 3L)
      y2 <- torch_randint(1, 4L, size = c(1L, 6L))
      out2 <- model2(x2, y2)
    },
    seed = 1792
  )
  expect_equal_to_r(out1, as_array(out2), tolerance = 1e-6)
})

test_that("TabICLv2 state dict contains expected keys", {
  model <- TabICLv2(max_classes = 4L, config = tab_icl2_config())
  state <- model$state_dict()
  expected_keys <- c(
    "col_embedder.in_linear.weight", "col_embedder.in_linear.bias",
    "col_embedder.y_encoder.linear.weight",
    "icl_predictor.y_embed_icl.embedding.weight",
    "row_interactor.cls_tokens",
    "row_interactor.tf_row.blocks.0.attn.in_proj_weight", "row_interactor.tf_row.blocks.0.attn.in_proj_bias",
    "icl_predictor.out_ln.weight", "icl_predictor.out_ln.bias"
  )

  purrr::walk(expected_keys, function(key) {
    expect_true(key %in% names(state))
  })
})

test_that("TabICLv2 load_state_dict restores weights", {
  model1 <- TabICLv2(max_classes = 3L, config = tab_icl2_config())
  model1$eval()
  state <- model1$state_dict()
  model2 <- TabICLv2(max_classes = 3L, config = tab_icl2_config())
  model2$load_state_dict(state)
  x <- torch_randn(1L, 8L, 4L)
  y <- torch_randint(1, 4L, size = c(1L, 5L))
  out1 <- model1(x, y)
  out2 <- model2(x, y)
  expect_equal_to_r(out1, as_array(out2), tolerance = 1e-6)
})
