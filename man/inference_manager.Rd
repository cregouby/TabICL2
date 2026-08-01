% manually crafted
\name{inference_manager}
\alias{inference_manager}
\title{Manages memory-efficient model inference by automatically batching inputs}
\description{
Service class that orchestrates memory-efficient inference through automatic
batching, flexible offloading (GPU/CPU/disk), and OOM recovery.
}
\format{
An \code{R6Class} generator object.
}
\section{Methods}{
\describe{
  \item{\code{initialize(enc_name, out_dim, out_no_seq)}}{Create a new inference manager}
  \item{\code{configure(...)}}{Configure inference parameters}
  \item{\code{forward(forward_fn, inputs, auto_batch, output_repeat)}}{Run inference}
}
}
\examples{
\dontrun{
mgr <- inference_manager$new(enc_name = "tf_col", out_dim = 128L)
mgr$configure(offload = "auto", verbose = TRUE)
}
}
