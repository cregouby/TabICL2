# Package-level private state, never locked by R CMD check or load_all
.tabicl2_state <- new.env(parent = emptyenv())
.tabicl2_state$flash_attn3_enabled <- TRUE

#' @keywords internal
"_PACKAGE"

## usethis namespace: start
#' @import rlang
#' @importFrom stats predict
#' @importFrom magrittr %>%
#' @importFrom generics augment
#' @importFrom dplyr bind_cols bind_rows
#' @importFrom torch as_array torch_cummax torch_sort torch_clamp torch_where torch_zeros_like torch_isnan torch_isinf
#' @export
generics::augment

## usethis namespace: end
NULL
# prevent `no visible binding for global variable`
.. <- .row_order <- data <- NULL
