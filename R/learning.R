#' Dataset-wise In-Context Learning Module
#'
#' @description
#' Implements in-context learning for tabular data using transformer architecture.
#' Supports both classification (with hierarchical classification for many classes)
#' and regression tasks. Includes KV caching for efficient inference.
#'
#' @param max_classes Integer. Determines task type and output behavior:
#'   \itemize{
#'     \item If \code{max_classes = 0}: Regression using quantile prediction
#'     \item If \code{max_classes > 0}: Classification. Specifies native class support.
#'       If dataset classes exceed this, hierarchical classification is used.
#'   }
#' @param out_dim Integer. Output dimension of the model.
#' @param d_model Integer. Model dimension for the transformer.
#' @param num_blocks Integer. Number of transformer blocks.
#' @param nhead Integer. Number of attention heads.
#' @param dim_feedforward Integer. Feedforward network dimension.
#' @param dropout Numeric. Dropout probability (default: 0.0).
#' @param activation Character or function. Activation function (default: "gelu").
#' @param norm_first Logical. Use pre-norm architecture (default: TRUE).
#' @param bias_free_ln Logical. Remove bias from LayerNorm (default: FALSE).
#' @param ssmax Logical or character. Scalable softmax type (default: FALSE).
#' @param recompute Logical. Use gradient checkpointing (default: FALSE).
#'
#' @return An \code{nn_module} object.
#'
#' @section Methods:
#' \describe{
#'   \item{\code{forward(R, y_train, ...)}}{Main forward pass}
#'   \item{\code{prepare_repr_cache(R, y_train)}}{Prepare representation cache}
#'   \item{\code{forward_with_repr_cache(...)}}{Forward with representation cache}
#'   \item{\code{forward_with_cache(...)}}{Forward with KV cache}
#' }
#'
#' @examples
#' \dontrun{
#' icl <- ICLearning(
#'   max_classes = 10L,
#'   out_dim = 10L,
#'   d_model = 128L,
#'   num_blocks = 6L,
#'   nhead = 8L,
#'   dim_feedforward = 512L
#' )
#' }
#'
#' @export
ICLearning <- torch::nn_module(
  "ICLearning",

  initialize = function(
    max_classes,
    out_dim,
    d_model,
    num_blocks,
    nhead,
    dim_feedforward,
    dropout = 0.0,
    activation = "gelu",
    norm_first = TRUE,
    bias_free_ln = FALSE,
    ssmax = FALSE,
    recompute = FALSE
  ) {
    self$max_classes <- as.integer(max_classes)
    self$out_dim <- as.integer(out_dim)
    self$norm_first <- norm_first

    # ICL Transformer encoder
    self$tf_icl <- set_transformer(
      num_blocks = num_blocks,
      d_model = d_model,
      nhead = nhead,
      dim_feedforward = dim_feedforward,
      dropout = dropout,
      activation = activation,
      norm_first = norm_first,
      bias_free_ln = bias_free_ln,
      ssmax = ssmax,
      recompute = recompute
    )

    # LayerNorm for pre-norm architecture
    if (self$norm_first) {
      self$ln <- nn_layer_norm(d_model, elementwise_affine = !bias_free_ln)
    }

    # Target encoder
    if (self$max_classes > 0L) {
      self$y_encoder <- one_hot_and_linear(self$max_classes, d_model)
    } else {
      self$y_encoder <- nn_linear(1L, d_model)
    }

    # Decoder MLP
    self$decoder <- nn_sequential(
      nn_linear(d_model, d_model * 2L),
      nn_gelu(),
      nn_linear(d_model * 2L, out_dim)
    )

    # Inference manager for automatic batching
    self$inference_mgr <- inference_manager$new(enc_name = "tf_icl", out_dim = out_dim)

    # Root node for hierarchical classification (initialized during inference)
    self$root <- NULL
  },

  # Hierarchical Classification Helpers

  .grouping = function(num_classes) {
    # Divide classes into balanced groups for hierarchical classification
    if (num_classes <= self$max_classes) {
      return(list(
        group_assignments = torch_zeros(num_classes, dtype = torch_int()),
        num_groups = 1L
      ))
    }

    num_groups <- min(ceiling(num_classes / self$max_classes), self$max_classes)
    group_assignments <- torch_zeros(num_classes, dtype = torch_int())
    current_pos <- 1L

    remaining_classes <- num_classes
    remaining_groups <- num_groups

    for (i in seq_len(num_groups)) {
      group_size <- ceiling(remaining_classes / remaining_groups)
      group_assignments[current_pos:(current_pos + group_size - 1L)] <- i - 1L
      current_pos <- current_pos + group_size
      remaining_classes <- remaining_classes - group_size
      remaining_groups <- remaining_groups - 1L
    }

    list(group_assignments = group_assignments, num_groups = num_groups)
  },

  .fit_node = function(node, R, y, current_depth) {
    # Recursively build a node in the hierarchical classification tree
    unique_classes <- .torch_unique(y)$values$to(dtype = torch_int())
    node$classes_ <- unique_classes

    if (length(unique_classes) <= self$max_classes) {
      # Create leaf node
      node$is_leaf <- TRUE
      node$R <- R
      node$y <- y
      return(invisible(NULL))
    }

    # Split into groups
    grouping_result <- self$.grouping(length(unique_classes))
    group_assignments <- grouping_result$group_assignments
    num_groups <- grouping_result$num_groups

    # Create mapping from class to group
    class_mapping <- list()
    for (i in seq_along(unique_classes)) {
      c <- unique_classes[i]$item()
      g <- group_assignments[i]$item()
      class_mapping[[as.character(c)]] <- g
    }
    node$class_mapping <- class_mapping

    # Map y values to group indices
    group_indices <- integer(length(y))
    for (i in seq_along(y)) {
      c <- y[i]$item()
      group_indices[i] <- class_mapping[[as.character(c)]]
    }
    node$group_indices <- torch_tensor(group_indices + 1L, dtype = torch_int32())
    node$R <- R
    node$y <- y
    node$is_leaf <- FALSE

    # Create child nodes
    for (group in seq_len(num_groups)) {
      mask <- node$group_indices == group
      child_node <- class_node$new(current_depth + 1L)
      self$.fit_node(child_node, R[mask], y[mask], current_depth + 1L)
      node$add_child(child_node)
    }

    invisible(NULL)
  },

  .fit_hierarchical = function(R_train, y_train) {
    # Initialize hierarchical classification tree
    self$root <- class_node$new(depth = 0L)
    self$.fit_node(self$root, R_train, y_train, current_depth = 0L)
  },

  .label_encoding = function(y) {
    # Remap target values to contiguous integers starting from 0
    unique_result <- .torch_unique(y, return_inverse = TRUE)
    inverse <- unique_result$inverse
    return(inverse +1L) # maintain 1-based indexing
  },

  # Prediction Methods

  .icl_predictions = function(R, y_train) {
    # Core ICL predictions
    train_size <- y_train$shape[2L]

    if (self$max_classes > 0L) {
      Ry_train <- self$y_encoder(y_train$to(dtype = torch_float()))
    } else {
      Ry_train <- self$y_encoder(y_train$unsqueeze(-1L))
    }

    # Add target embeddings to training portion
    R[, 1:train_size, ..] <- R[, 1:train_size, ..] + Ry_train

    src <- self$tf_icl(R, train_size = train_size)
    if (self$norm_first) {
      src <- self$ln(src)
    }
    out <- self$decoder(src)

    return(out)
  },

  .predict_standard = function(R, y_train, return_logits = FALSE, softmax_temperature = 0.9,
                               auto_batch = TRUE, num_classes = NULL) {
    # Standard classification/regression predictions
    out <- self$inference_mgr$forward(
      forward_fn = self$.icl_predictions,
      inputs = list(R = R, y_train = y_train),
      auto_batch = auto_batch
    )

    train_size <- y_train$shape[2L]

    if (self$max_classes == 0L) {
      # Regression: return all test predictions
      out <- out[, (train_size + 1L):N, ..]
    } else {
      # Classification: slice to actual number of classes
      # Determine the number of classes to slice to.
      # - Standard classification: self$out_dim (= self$max_classes)
      # - Hierarchical: caller passes num_classes = num_groups (or length(unique_classes))
      n_cls <- num_classes %||% self$out_dim
      out <- out[, (train_size + 1L):N, 1:n_cls]

      if (!return_logits) {
        out <- nnf_softmax(out / softmax_temperature, dim = -1L)
      }
    }
    return(out)
  },

  .predict_hierarchical = function(R_test, softmax_temperature = 0.9, inference_recurrence = NULL) {
    # Hierarchical classification predictions
    test_size <- R_test$shape[1L]
    device <- R_test$device
    num_classes <- as.integer(self$root$classes_$max()$item())

    # Recursive helper function
    process_node <- function(node, R_test) {
      # Concatenate node data with test data
      R_node <- node$R$to(device = device)
      node_R <- torch_cat(list(R_node, R_test), dim = 1L)

      if (node$is_leaf) {
        # Leaf node: direct classification
        node_y <- self$.label_encoding(node$y$to(device = device))
        leaf_preds <- self$.predict_standard(
          R = node_R$unsqueeze(1L),
          y_train = node_y$unsqueeze(1L),
          softmax_temperature = softmax_temperature,
          auto_batch = FALSE,
          num_classes = length(node$classes_)
        )$squeeze(1L)

        # Map to global class space
        global_preds <- torch_zeros(test_size, num_classes, device = device)
        for (local_idx in seq_along(node$classes_)) {
          global_idx <- node$classes_[local_idx]$item() # labels are already 1-indexed
          global_preds[, global_idx] <- leaf_preds[, local_idx]
        }

        return(global_preds)
      } else {
        # Internal node: combine group probabilities
        final_probs <- torch_zeros(test_size, num_classes, device = device)

        node_y <- node$group_indices$to(device = device)
        group_probs <- self$.predict_standard(
          R = node_R$unsqueeze(1L),
          y_train = node_y$unsqueeze(1L),
          softmax_temperature = softmax_temperature,
          auto_batch = FALSE
        )$squeeze(1L)

        # Recursively process children
        for (group_idx in seq_along(node$child_nodes)) {
          child_node <- node$child_nodes[[group_idx]]
          child_probs <- process_node(child_node, R_test)
          final_probs <- final_probs + child_probs * group_probs[, group_idx:group_idx]
        }

        return(final_probs)
      }
    }

    return(process_node(self$root, R_test))
  },

  # Forward Methods

  .inference_forward = function(R, y_train, return_logits = TRUE, softmax_temperature = 0.9, mgr_config = NULL) {
    # Inference mode forward
    if (is.null(mgr_config)) {
      mgr_config <- inference_config()$ICL_CONFIG
    }
    if (!is.null(mgr_config) && length(mgr_config) > 0) {
      do.call(self$inference_mgr$configure, mgr_config)
    }

    if (self$max_classes == 0L) {
      # Regression
      out <- self$.predict_standard(R, y_train)
    } else {
      # Classification
      num_classes <- .torch_unique(y_train)$length

      # Verify all tables have same number of classes
      for (i in seq_len(y_train$shape[1L])) {
        if (.torch_unique(y_train[i, ..])$length != num_classes) {
          value_error("All tables must have the same number of classes")
        }
      }

      if (num_classes <= self$max_classes) {
        # Standard classification
        out <- self$.predict_standard(R, y_train, return_logits = return_logits, softmax_temperature = softmax_temperature)
      } else {
        # Hierarchical classification
        out_list <- list()
        train_size <- y_train$shape[2L]

        for (i in seq_len(R$shape[1L])) {
          ri <- R[i, ..]
          yi <- y_train[i, ..]

          if (mgr_config$offload) {
            ri <- ri$cpu()
            yi <- yi$cpu()
          } else {
            ri <- ri$to(device = mgr_config$device)
            yi <- yi$to(device = mgr_config$device)
          }

          self$.fit_hierarchical(ri[1:train_size, ..], yi)
          probs <- self$.predict_hierarchical(ri[(train_size + 1L):N, ..])
          out_list[[i]] <- probs
        }

        out <- torch_stack(out_list, dim = 1L)

        if (return_logits) {
          out <- softmax_temperature * torch_log(out + 1e-6)
        }
      }
    }

    return(out)
  },

  forward = function(R, y_train, return_logits = TRUE, softmax_temperature = 0.9, mgr_config = NULL) {
    # Main forward pass
    if (self$training) {
      train_size <- y_train$shape[2L]
      out <- self$.icl_predictions(R, y_train)
      out <- out[, (train_size + 1L):N, ..]
    } else {
      out <- self$.inference_forward(R, y_train, return_logits, softmax_temperature, mgr_config)
    }

    return(out)
  },

  # Caching Methods

  prepare_repr_cache = function(R, y_train) {
    # Add target embedding to train representations
    train_size <- y_train$shape[2L]

    if (self$max_classes > 0L) {
      Ry_train <- self$y_encoder(y_train$to(dtype = torch_float()))
    } else {
      Ry_train <- self$y_encoder(y_train$unsqueeze(-1L))
    }

    R[, 1:train_size, ..] <- R[, 1:train_size, ..] + Ry_train
    return(R)
  },

  .icl_predictions_repr_cache = function(R, train_size) {
    # ICL predictions with representation cache (y_train already baked in)
    src <- self$tf_icl(R, train_size = train_size)

    if (self$norm_first) {
      src <- self$ln(src)
    }

    out <- self$decoder(src)
    return(out)
  },

  forward_with_repr_cache = function(
    R,
    train_size,
    num_classes = NULL,
    return_logits = TRUE,
    softmax_temperature = 0.9,
    mgr_config = NULL
  ) {
    # Forward with representation cache
    if (is.null(mgr_config)) {
      mgr_config <- inference_config()$ICL_CONFIG
    }
    if (!is.null(mgr_config) && length(mgr_config) > 0) {
      do.call(self$inference_mgr$configure, mgr_config)
    }

    out <- self$inference_mgr$forward(
      forward_fn = self$.icl_predictions_repr_cache,
      inputs = list(R = R, train_size = train_size)
    )

    out <- out[, (train_size + 1L):N, ..]

    if (self$max_classes > 0L) {
      if (is.null(num_classes)) {
        value_error("num_classes must be provided for classification")
      }
      out <- out[.., 1:num_classes]

      if (!return_logits) {
        out <- nnf_softmax(out / softmax_temperature, dim = -1L)
      }
    }

    return(out)
  },

  .icl_predictions_with_cache = function(R, icl_cache, y_train = NULL, use_cache = FALSE, store_cache = TRUE) {
    # ICL predictions with KV caching
    if (store_cache) {
      if (is.null(y_train)) {
        value_error("y_train must be provided when store_cache = TRUE")
      }

      train_size <- y_train$shape[2L]

      if (self$max_classes > 0L) {
        Ry_train <- self$y_encoder(y_train$to(dtype = torch_float()))
      } else {
        Ry_train <- self$y_encoder(y_train$unsqueeze(-1L))
      }

      R[, 1:train_size, ..] <- R[, 1:train_size, ..] + Ry_train
    } else {
      train_size <- NULL
    }

    src <- self$tf_icl$forward_with_cache(
      R,
      icl_cache = icl_cache,
      train_size = train_size,
      use_cache = use_cache,
      store_cache = store_cache
    )

    if (self$norm_first) {
      src <- self$ln(src)
    }

    out <- self$decoder(src)
    return(out)
  },

  forward_with_cache = function(
    R,
    icl_cache,
    y_train = NULL,
    num_classes = NULL,
    return_logits = TRUE,
    softmax_temperature = 0.9,
    use_cache = FALSE,
    store_cache = TRUE,
    mgr_config = NULL
  ) {
    # Forward with KV caching
    if (use_cache == store_cache) {
      value_error("Exactly one of use_cache or store_cache must be TRUE")
    }

    if (store_cache) {
      if (is.null(y_train)) {
        value_error("y_train must be provided when store_cache = TRUE")
      }

      # Check for many-class classification (not supported with caching)
      if (self$max_classes > 0L) {
        num_classes <- .torch_unique(y_train[1L, ..])$length
        if (num_classes > self$max_classes) {
          value_error(
            "KV caching is not supported for classification with more classes ",
            "({num_classes}) than max_classes ({self$max_classes}). ",
            "Hierarchical classification requires multiple forward passes which is incompatible with caching."
          )
        }
      }
    } else {
      if (is.null(num_classes)) {
        value_error("num_classes must be provided when use_cache = TRUE")
      }
    }

    if (is.null(mgr_config)) {
      mgr_config <- inference_config()$ICL_CONFIG
    }
    if (!is.null(mgr_config) && length(mgr_config) > 0) {
      do.call(self$inference_mgr$configure, mgr_config)
    }

    out <- self$inference_mgr$forward(
      forward_fn = self$.icl_predictions_with_cache,
      inputs = list(
        R = R,
        icl_cache = icl_cache,
        y_train = y_train,
        use_cache = use_cache,
        store_cache = store_cache
      )
    )

    if (store_cache) {
      train_size <- y_train$shape[2L]
      out <- out[, (train_size + 1L):N, ..]
    }

    if (self$max_classes > 0L) {
      out <- out[.., 1:num_classes]

      if (!return_logits) {
        out <- nnf_softmax(out / softmax_temperature, dim = -1L)
      }
    }

    return(out)
  }
)
