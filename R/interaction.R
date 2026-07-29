#' @importFrom torch nn_module nn_parameter nn_layer_norm nn_identity
#' @importFrom torch nn_init_trunc_normal_
#' @importFrom torch torch_empty torch_arange
#' @importFrom torch checkpoint
#' @keywords internal
NULL


#' Row-Wise Feature Interaction Module
#'
#' Captures interactions between features within each row using a transformer
#' encoder with rotary positional encoding (RoPE). Prepends learnable CLS
#' tokens to feature embeddings and uses only those tokens to aggregate
#' per-row representations.
#'
#' @param embed_dim Integer. Embedding dimension.
#' @param num_blocks Integer. Number of transformer blocks in the encoder.
#' @param nhead Integer. Number of attention heads.
#' @param dim_feedforward Integer. Dimension of the feedforward network.
#' @param num_cls Integer. Number of learnable CLS tokens prepended to feature
#'   embeddings. Their outputs are concatenated to form the row representation
#'   (default: `4L`).
#' @param rope_base Numeric. Base scaling factor for rotary position encoding
#'   (default: `100000`).
#' @param rope_interleaved Logical. If `TRUE`, uses interleaved rotation where
#'   dimension pairs are (0,1), (2,3), etc. If `FALSE`, splits the embedding
#'   into first and second halves (default: `TRUE`).
#' @param dropout Numeric. Dropout probability in the encoder (default: `0.0`).
#' @param activation Character or function. Activation for the feedforward
#'   network: `"relu"`, `"gelu"`, or a unary callable (default: `"gelu"`).
#' @param norm_first Logical. If `TRUE`, uses pre-norm architecture
#'   (LayerNorm before attention and feedforward) (default: `TRUE`).
#' @param bias_free_ln Logical. If `TRUE`, removes bias from all LayerNorm
#'   layers (default: `FALSE`).
#' @param recompute Logical. If `TRUE`, uses gradient checkpointing to save
#'   memory at the cost of extra computation (default: `FALSE`).
#'
#' @return An `nn_module` instance of class `RowInteraction`.
#'
#' @section Forward signature:
#' ```
#' row_int <- RowInteraction(embed_dim = 128L, num_blocks = 3L,
#'                           nhead = 8L, dim_feedforward = 256L)
#' # Training
#' repr <- row_int(embeddings, d = d)
#' # Inference
#' repr <- row_int(embeddings)
#' ```
#'
#' @seealso [Encoder], [RotaryEmbedding], [inference_manager]
#'
#' @export
RowInteraction <- nn_module(
  "RowInteraction",

  initialize = function(
    embed_dim,
    num_blocks,
    nhead,
    dim_feedforward,
    num_cls          = 4L,
    rope_base        = 100000,
    rope_interleaved = TRUE,
    dropout          = 0.0,
    activation       = "gelu",
    norm_first       = TRUE,
    bias_free_ln     = FALSE,
    recompute        = FALSE
  ) {
    self$embed_dim  <- embed_dim
    self$num_blocks <- num_blocks
    self$num_cls    <- as.integer(num_cls)
    self$norm_first <- norm_first
    self$recompute  <- recompute

    self$tf_row <- Encoder(
      num_blocks       = num_blocks,
      d_model          = embed_dim,
      nhead            = nhead,
      dim_feedforward  = dim_feedforward,
      dropout          = dropout,
      activation       = activation,
      norm_first       = norm_first,
      bias_free_ln     = bias_free_ln,
      use_rope         = TRUE,
      rope_base        = rope_base,
      rope_interleaved = rope_interleaved,
      recompute        = recompute
    )

    self$cls_tokens <- nn_parameter(torch_empty(num_cls, embed_dim))
    nn_init_trunc_normal_(self$cls_tokens, std = 0.02)

    self$out_ln <- if (norm_first) {
      nn_layer_norm(embed_dim, elementwise_affine = !bias_free_ln)
    } else {
      nn_identity()
    }

    self$inference_mgr <- inference_manager$new(
      enc_name   = "tf_row",
      out_dim    = embed_dim * num_cls,
      out_no_seq = TRUE
    )
  },

  # Process rows through all transformer blocks, returning CLS token outputs.
  #
  # All blocks except the last perform full self-attention on the complete
  # sequence. The last block uses only the num_cls leading positions as queries
  # (cross-attending to the full sequence as keys/values), yielding one output
  # vector per CLS token per row.
  #
  # @param embeddings Tensor (B, T, H+C, E). The first num_cls positions in
  #   the feature dimension must already contain the CLS token embeddings.
  # @param key_mask Optional boolean tensor (B, T, H+C). TRUE marks positions
  #   to ignore during attention (empty feature slots).
  # @return Tensor (B, T, C*E).
  # @keywords internal
  .aggregate_embeddings = function(embeddings, key_mask = NULL) {
    rope     <- self$tf_row$rope
    n_blocks <- length(self$tf_row$blocks)

    # All blocks except the last: full self-attention over the sequence
    if (n_blocks > 1L) {
      for (i in seq_len(n_blocks - 1L)) {
        block <- self$tf_row$blocks[[i]]
        if (self$recompute) {
          embeddings <- checkpoint(
            function(x) block(x, key_padding_mask = key_mask, rope = rope),
            embeddings,
            use_reentrant = FALSE
          )
        } else {
          embeddings <- block(embeddings, key_padding_mask = key_mask, rope = rope)
        }
      }
    }

    # Last block: q = CLS tokens only, k/v = full sequence
    last_block <- self$tf_row$blocks[[n_blocks]]
    if (self$recompute) {
      cls_outputs <- checkpoint(
        function(emb) last_block(
          q                = emb[, , 1:self$num_cls, ],
          k                = emb,
          v                = emb,
          key_padding_mask = key_mask,
          rope             = rope
        ),
        embeddings,
        use_reentrant = FALSE
      )
    } else {
      cls_outputs <- last_block(
        q                = embeddings[, , 1:self$num_cls, ],
        k                = embeddings,
        v                = embeddings,
        key_padding_mask = key_mask,
        rope             = rope
      )
    }
    rm(embeddings)

    cls_outputs <- self$out_ln(cls_outputs)
    cls_outputs$flatten(start_dim = -2L)  # (B, T, C*E)
  },

  # Training forward: place CLS tokens, build padding mask, aggregate.
  #
  # @param embeddings Tensor (B, T, H+C, E).
  # @param d Optional integer tensor (B,). Number of actual features per
  #   dataset in the batch. Positions beyond d + num_cls are masked out.
  # @return Tensor (B, T, C*E).
  # @keywords internal
  .train_forward = function(embeddings, d = NULL) {
    B  <- embeddings$shape[1L]
    T  <- embeddings$shape[2L]
    HC <- embeddings$shape[3L]
    device <- embeddings$device

    cls_tokens <- self$cls_tokens$expand(c(B, T, self$num_cls, self$embed_dim))
    embeddings[, , 1:self$num_cls, ] <- cls_tokens$to(device = device)

    key_mask <- if (is.null(d)) {
      NULL
    } else {
      # Mask positions with index >= d + num_cls (0-based feature index)
      d_eff   <- d + self$num_cls
      indices <- torch_arange(0L, as.integer(HC) - 1L, device = device)$
        view(c(1L, 1L, HC))$
        expand(c(B, T, HC))
      indices >= d_eff$view(c(B, 1L, 1L))
    }

    self$.aggregate_embeddings(embeddings, key_mask)
  },

  # Inference forward: place CLS tokens, run via InferenceManager.
  #
  # No key mask is used during inference (all features are present).
  # The InferenceManager handles automatic memory-efficient batching.
  #
  # @param embeddings Tensor (B, T, H+C, E).
  # @param mgr_config Optional named list passed to `inference_manager$configure()`.
  #   When NULL, the manager is configured with its default parameters.
  # @return Tensor (B, T, C*E).
  # @keywords internal
  .inference_forward = function(embeddings, mgr_config = NULL) {
    if (is.null(mgr_config)) {
      self$inference_mgr$configure()
    } else {
      do.call(self$inference_mgr$configure, mgr_config)
    }

    B      <- embeddings$shape[1L]
    T      <- embeddings$shape[2L]
    device <- embeddings$device

    cls_tokens <- self$cls_tokens$expand(c(B, T, self$num_cls, self$embed_dim))
    embeddings[, , 1:self$num_cls, ] <- cls_tokens$to(device = device)

    self$inference_mgr$forward(
      forward_fn = function(embeddings) self$.aggregate_embeddings(embeddings),
      inputs     = list(embeddings = embeddings)
    )
  },

  #' @description Transform feature embeddings into per-row representations.
  #'
  #' Dispatches to `.train_forward` or `.inference_forward` according to
  #' `self$training`.
  #'
  #' @param embeddings Tensor `(B, T, H+C, E)` where:
  #'   - `B` = number of tables (batch)
  #'   - `T` = number of rows (samples)
  #'   - `H` = number of features
  #'   - `C` = `num_cls` (pre-allocated CLS slots, values are overwritten)
  #'   - `E` = embedding dimension
  #' @param d Optional integer tensor `(B,)`. Number of actual features per
  #'   table in the batch, used to build the key padding mask. Training only.
  #' @param mgr_config Optional named list for [inference_manager]`$configure()`.
  #'   Inference only.
  #' @return Tensor `(B, T, C*E)`.
  forward = function(embeddings, d = NULL, mgr_config = NULL) {
    if (self$training) {
      self$.train_forward(embeddings, d)
    } else {
      self$.inference_forward(embeddings, mgr_config)
    }
  }
)
