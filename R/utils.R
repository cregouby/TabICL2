.model_urls <- list(
  # tabicl_classifier_v1_0 = c(
  #   "https://huggingface.co/jingang/TabICL/resolve/main/tabicl-classifier-v1-20250208.ckpt",
  #   "TODO_MD5_V1", "85 MB"),
  # tabicl_classifier_v1_1 = c(
  #   "https://huggingface.co/jingang/TabICL/resolve/main/tabicl-classifier-v1.1-20250506.ckpt",
  #   "TODO_MD5_V1_1", "87 MB"),
  tabicl_classifier_v2 = c(
    "https://torch-cdn.mlverse.org/models/vision/v2/models/tabicl_classifier_v2.pth",
    "1aec661f8b0eb911db1dc06ed088031d", "105 MB"),
  tabicl_regressor_v2 = c(
    "https://torch-cdn.mlverse.org/models/vision/v2/models/tabicl_regressor_v2.pth",
    "38f68362f9dce8a12269d4d59c8aa498", "109 MB")
)

# deeply inspired from torchvision:::download_and_cache

#' @importFrom utils download.file
#' @importFrom fs path_file path_sanitize
#' @importFrom tools md5sum
.download_and_cache <- function(url, redownload = FALSE, prefix = "TabICL2", md5 = NULL, size_hint = NULL,
                                progress = TRUE) {
  cache_path <- rappdirs::user_cache_dir("torch")

  fs::dir_create(cache_path)
  if (!is.null(prefix)) {
    cache_path <- file.path(cache_path, prefix)
  }
  try(fs::dir_create(cache_path, recurse = TRUE), silent = TRUE)
  dest_name <- path_file(url)
  dest_path <- file.path(cache_path, path_sanitize(dest_name))

  if (!redownload && file.exists(dest_path)) {
    return(dest_path)
  }

  temp_dest <- paste0(dest_path, ".tmp")
  on.exit({
    if (file.exists(temp_dest)) file.remove(temp_dest)
  }, add = TRUE)

  size_msg <- if (!is.null(size_hint)) paste0(" (~", size_hint, ")") else ""
  cli_inform(
    "Downloading {.file {dest_name}}{size_msg} to {.file {cache_path}}"
  )

  if (progress) {
    download.file(url, destfile = temp_dest, mode = "wb")
  } else {
    download.file(url, destfile = temp_dest, mode = "wb", quiet = TRUE)
  }

  if (!file.exists(temp_dest) || file.info(temp_dest)$size == 0) {
    cli_abort("Download failed for {.url {url}}")
  }

  if (!is.null(md5)) {
    actual_md5 <- md5sum(temp_dest)
    if (!identical(actual_md5[[1L]], md5)) {
      cli_abort(
        "Corrupt file! Checksum mismatch for {.file {dest_name}}. Delete the file in {.file {cache_path}} and try again."
      )
    }
  }

  file.rename(temp_dest, dest_path)
  dest_path
}

# Resolve model_version to a local file path and load it as a torch object
#
# model_version may be:
#   - a registry key (partial or exact match in .model_urls)
#   - an https:// or http:// URL  -> downloaded and cached
#   - a file:// URI               -> stripped to a plain path and checked
#
# Returns the torch object
#' @importFrom torch torch_load load_state_dict
load_checkpoint_path <- function(model_version, progress = TRUE) {
  stopifnot(!is.null(model_version), is.character(model_version), length(model_version) == 1L)

  # file:// URI
  if (startsWith(model_version, "file://")) {
    path <- sub("^file://", "", model_version)
    if (!file.exists(path)) {
      cli_abort("Checkpoint not found at {.file {path}}.")
    }
  } else if (startsWith(model_version, "https://") || startsWith(model_version, "http://")) {
  # https:// or http:// URL
    path <- .download_and_cache(url = model_version, progress = progress)
  } else {
    # registry key
    registry_names <- names(.model_urls)
    matched <- registry_names[grepl(model_version, registry_names, fixed = TRUE)]
    if (length(matched) == 0L) {
      cli_abort(c(
        "{.val {model_version}} is not a known checkpoint key, a valid URL, or a {.code file://} path.",
        i = "Known registry keys: {.val {registry_names}}."
      ))
    }
    if (length(matched) > 1L) {
      cli_warn(
        "Multiple registry keys match {.val {model_version}}. Using {.val {matched[1L]}}."
      )
    } else {
      info <- .model_urls[[matched[1L]]]
      path <- .download_and_cache(
        url       = info[1L],
        md5       = info[2L],
        size_hint = info[3L],
        progress  = progress
      )
    }
  }

  return(load_state_dict(path))
}

#' Map pretrained TabICL2 checkpoint keys to R implementation keys
#'
#' @param file_state Named list. State dict from pretrained checkpoint.
#' @return Named list with R-compatible keys.
#' @keywords internal
.rename_tabiclv2_state_dict <- function(file_state) {
  result <- list()

  for (i in seq_along(file_state)) {
    old_key <- names(file_state)[i]
    value <- file_state[[i]]

    # Skip rope.freqs (not used in R implementation)
    if (grepl("rope\\.freqs$", old_key)) next


    # ROW INTERACTOR

    if (old_key == "row_interactor.cls_tokens") {
      result[["row_cls_tokens"]] <- value
      next
    }

    if (grepl("^row_interactor\\.out_ln\\.", old_key)) {
      result[[sub("^row_interactor\\.out_ln\\.", "row_ln.", old_key)]] <- value
      next
    }

    if (grepl("^row_interactor\\.tf_row\\.blocks\\.(\\d+)\\.", old_key)) {
      match <- regmatches(old_key, regexec("^row_interactor\\.tf_row\\.blocks\\.(\\d+)\\.(.+)$", old_key))[[1]]
      if (length(match) == 3) {
        block_num <- match[2]
        rest <- match[3]
        base <- paste0("row_blocks.", block_num, ".")

        # linear1/linear2 → mlp (feedforward layers)
        if (rest %in% c("linear1.weight", "linear1.bias")) {
          suffix <- sub("linear1\\.", "", rest)
          result[[paste0(base, "mlp.0.", suffix)]] <- value
          next
        }
        if (rest %in% c("linear2.weight", "linear2.bias")) {
          suffix <- sub("linear2\\.", "", rest)
          result[[paste0(base, "mlp.2.", suffix)]] <- value
          next
        }

        # attn.in_proj → in_proj and mha.in_proj (duplicate for R)
        if (rest == "attn.in_proj_weight") {
          result[[paste0(base, "in_proj_weight")]] <- value
          result[[paste0(base, "mha.in_proj_weight")]] <- value
          next
        }
        if (rest == "attn.in_proj_bias") {
          result[[paste0(base, "in_proj_bias")]] <- value
          result[[paste0(base, "mha.in_proj_bias")]] <- value
          next
        }

        # attn.out_proj → out_proj and mha.out_proj (duplicate for R)
        if (rest == "attn.out_proj.weight") {
          result[[paste0(base, "out_proj.weight")]] <- value
          result[[paste0(base, "mha.out_proj.weight")]] <- value
          next
        }
        if (rest == "attn.out_proj.bias") {
          result[[paste0(base, "out_proj.bias")]] <- value
          result[[paste0(base, "mha.out_proj.bias")]] <- value
          next
        }

        # norm1 → ln_attn (weight only, bias will be added later if missing)
        if (rest == "norm1.weight") {
          result[[paste0(base, "ln_attn.weight")]] <- value
          next
        }

        # norm2 → ln_mlp (weight only, bias will be added later if missing)
        if (rest == "norm2.weight") {
          result[[paste0(base, "ln_mlp.weight")]] <- value
          next
        }

        # Skip other attn.* keys (already handled)
        if (grepl("^attn\\.", rest)) next

        # Default: keep as is
        result[[paste0(base, rest)]] <- value
        next
      }
    }


    # COL EMBEDDER

        # col_embedder.in_linear and y_encoder: keep as is
    if (grepl("^col_embedder\\.(in_linear|y_encoder)\\.", old_key)) {
      result[[old_key]] <- value
      next
    }

    if (grepl("^col_embedder\\.tf_col\\.blocks\\.(\\d+)\\.", old_key)) {
      match <- regmatches(old_key, regexec("^col_embedder\\.tf_col\\.blocks\\.(\\d+)\\.(.+)$", old_key))[[1]]
      if (length(match) == 3) {
        block_num <- match[2]
        rest <- match[3]
        base <- paste0("col_blocks.", block_num, ".")

        # ind_vectors → inducing_vectors
        if (rest == "ind_vectors") {
          result[[paste0(base, "inducing_vectors")]] <- value
          next
        }

        # multihead_attn1/2 → tfm1/2
        if (grepl("^multihead_attn([12])\\.", rest)) {
          tfm_num <- sub("^multihead_attn([12])\\..*", "\\1", rest)
          rest_tfm <- sub("^multihead_attn[12]\\.", "", rest)
          tfm_base <- paste0(base, "tfm", tfm_num, ".")

          # linear1/linear2 → mlp
          if (rest_tfm %in% c("linear1.weight", "linear1.bias")) {
            suffix <- sub("linear1\\.", "", rest_tfm)
            result[[paste0(tfm_base, "mlp.0.", suffix)]] <- value
            next
          }
          if (rest_tfm %in% c("linear2.weight", "linear2.bias")) {
            suffix <- sub("linear2\\.", "", rest_tfm)
            result[[paste0(tfm_base, "mlp.2.", suffix)]] <- value
            next
          }

          # attn.in_proj → duplicate
          if (rest_tfm == "attn.in_proj_weight") {
            result[[paste0(tfm_base, "in_proj_weight")]] <- value
            result[[paste0(tfm_base, "mha.in_proj_weight")]] <- value
            next
          }
          if (rest_tfm == "attn.in_proj_bias") {
            result[[paste0(tfm_base, "in_proj_bias")]] <- value
            result[[paste0(tfm_base, "mha.in_proj_bias")]] <- value
            next
          }

          # attn.out_proj → duplicate
          if (rest_tfm == "attn.out_proj.weight") {
            result[[paste0(tfm_base, "out_proj.weight")]] <- value
            result[[paste0(tfm_base, "mha.out_proj.weight")]] <- value
            next
          }
          if (rest_tfm == "attn.out_proj.bias") {
            result[[paste0(tfm_base, "out_proj.bias")]] <- value
            result[[paste0(tfm_base, "mha.out_proj.bias")]] <- value
            next
          }

          # norm1/2 → ln_attn/ln_mlp
          if (rest_tfm == "norm1.weight") {
            result[[paste0(tfm_base, "ln_attn.weight")]] <- value
            next
          }
          if (rest_tfm == "norm2.weight") {
            result[[paste0(tfm_base, "ln_mlp.weight")]] <- value
            next
          }

          # attn.ssmax_layer → ssmax_layer (remove attn.)
          if (grepl("^attn\\.ssmax_layer\\.", rest_tfm)) {
            result[[paste0(tfm_base, sub("^attn\\.", "", rest_tfm))]] <- value
            next
          }

          # Skip other attn.* keys
          if (grepl("^attn\\.", rest_tfm)) next

          # Default: keep as is
          result[[paste0(tfm_base, rest_tfm)]] <- value
          next
        }

        result[[paste0(base, rest)]] <- value
        next
      }
    }


    # ICL PREDICTOR

    # icl_predictor.ln → icl_predictor.out_ln
    if (grepl("^icl_predictor\\.ln\\.", old_key)) {
      result[[sub("^icl_predictor\\.ln\\.", "icl_predictor.out_ln.", old_key)]] <- value
      next
    }

    # icl_predictor.y_encoder → icl_predictor.y_embed_icl (assuming embedding structure)
    if (grepl("^icl_predictor\\.y_encoder\\.", old_key)) {
      rest <- sub("^icl_predictor\\.y_encoder\\.", "", old_key)
      result[[paste0("icl_predictor.y_embed_icl.", rest)]] <- value
      next
    }

    # icl_predictor.decoder → icl_predictor.out_mlp
    if (grepl("^icl_predictor\\.decoder\\.", old_key)) {
      rest <- sub("^icl_predictor\\.decoder\\.", "", old_key)
      result[[paste0("icl_predictor.out_mlp.", rest)]] <- value
      next
    }

    if (grepl("^icl_predictor\\.tf_icl\\.blocks\\.(\\d+)\\.", old_key)) {
      match <- regmatches(old_key, regexec("^icl_predictor\\.tf_icl\\.blocks\\.(\\d+)\\.(.+)$", old_key))[[1]]
      if (length(match) == 3) {
        block_num <- match[2]
        rest <- match[3]
        base <- paste0("icl_blocks.", block_num, ".")

        # linear1/linear2 → mlp
        if (rest %in% c("linear1.weight", "linear1.bias")) {
          suffix <- sub("linear1\\.", "", rest)
          result[[paste0(base, "mlp.0.", suffix)]] <- value
          next
        }
        if (rest %in% c("linear2.weight", "linear2.bias")) {
          suffix <- sub("linear2\\.", "", rest)
          result[[paste0(base, "mlp.2.", suffix)]] <- value
          next
        }

        # attn.in_proj → duplicate
        if (rest == "attn.in_proj_weight") {
          result[[paste0(base, "in_proj_weight")]] <- value
          result[[paste0(base, "mha.in_proj_weight")]] <- value
          next
        }
        if (rest == "attn.in_proj_bias") {
          result[[paste0(base, "in_proj_bias")]] <- value
          result[[paste0(base, "mha.in_proj_bias")]] <- value
          next
        }

        # attn.out_proj → duplicate
        if (rest == "attn.out_proj.weight") {
          result[[paste0(base, "out_proj.weight")]] <- value
          result[[paste0(base, "mha.out_proj.weight")]] <- value
          next
        }
        if (rest == "attn.out_proj.bias") {
          result[[paste0(base, "out_proj.bias")]] <- value
          result[[paste0(base, "mha.out_proj.bias")]] <- value
          next
        }

        # norm1/2 → ln_attn/ln_mlp
        if (rest == "norm1.weight") {
          result[[paste0(base, "ln_attn.weight")]] <- value
          next
        }
        if (rest == "norm2.weight") {
          result[[paste0(base, "ln_mlp.weight")]] <- value
          next
        }

        # attn.ssmax_layer → ssmax_layer
        if (grepl("^attn\\.ssmax_layer\\.", rest)) {
          result[[paste0(base, sub("^attn\\.", "", rest))]] <- value
          next
        }

        # Skip other attn.* keys
        if (grepl("^attn\\.", rest)) next

        # Default: keep as is
        result[[paste0(base, rest)]] <- value
        next
      }
    }

    # Default: keep as is
    result[[old_key]] <- value
  }

  # Add missing biases for layer norms (initialized to zeros)
  # This is needed because Python checkpoint may not have them but R model expects them
  add_missing_bias <- function(state, pattern_prefix, embed_dim) {
    ln_attn_key <- paste0(pattern_prefix, "ln_attn.weight")
    ln_mlp_key <- paste0(pattern_prefix, "ln_mlp.weight")
    ln_attn_bias_key <- paste0(pattern_prefix, "ln_attn.bias")
    ln_mlp_bias_key <- paste0(pattern_prefix, "ln_mlp.bias")

    if (ln_attn_key %in% names(state) && !(ln_attn_bias_key %in% names(state))) {
      state[[ln_attn_bias_key]] <- torch::torch_zeros(embed_dim)
    }
    if (ln_mlp_key %in% names(state) && !(ln_mlp_bias_key %in% names(state))) {
      state[[ln_mlp_bias_key]] <- torch::torch_zeros(embed_dim)
    }

    state
  }

  # Infer embed_dim from first ln_attn.weight
  for (key in names(result)) {
    if (grepl("ln_attn\\.weight$", key)) {
      embed_dim <- result[[key]]$shape[1]
      prefix <- sub("ln_attn\\.weight$", "", key)
      result <- add_missing_bias(result, prefix, embed_dim)
    }
  }

  result
}


#' Emulate torch.unique() for R {torch}
#'
#' Returns unique values of a tensor, optionally with inverse indices.
#' Implementation goes through R for simplicity since this is used on small
#' label tensors (not performance-critical).
#'
#' @param input Tensor. Input tensor.
#' @param return_inverse Logical. If `TRUE`, also return inverse indices
#'   that reconstruct the input from unique values.
#' @return If `return_inverse = FALSE`: a 1D tensor of unique values.
#'   If `return_inverse = TRUE`: a list with two elements:
#'   - `values`: 1D tensor of unique values
#'   - `inverse`: tensor of same shape as input mapping each element to its
#'     position in `values` (0-based indices, matching PyTorch semantics)
#' @keywords internal
#' @noRd
.torch_unique <- function(input, return_inverse = FALSE) {
  # Move to CPU and convert to R array
  original_shape <- input$shape
  flat_array <- as.array(input$detach()$cpu()$flatten())

  # Use base R unique (sorted by default for numeric)
  unique_vals <- sort(unique(flat_array))

  # Convert back to tensor on original device/dtype
  values_tensor <- torch_tensor(unique_vals,
                                dtype = input$dtype,
                                device = input$device)

  if (!return_inverse) {
    return(list(values = values_tensor, length = length(unique_vals)))
  }

  # Build inverse mapping: index of each element in unique_vals
  # PyTorch returns 0-based indices
  inverse_flat <- match(flat_array, unique_vals) - 1L  # convert to 0-based
  inverse_tensor <- torch_tensor(inverse_flat,
                                 dtype = torch_long(),
                                 device = input$device)

  if (length(original_shape) > 1L) {
    inverse_tensor <- inverse_tensor$view(original_shape)
  }

  list(values = values_tensor, inverse = inverse_tensor, length = length(unique_vals))
}
