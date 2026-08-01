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
