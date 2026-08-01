# Apply rotary embeddings to tensor

Computes \\x \cdot \cos(\theta) + \text{rotate}(x) \cdot \sin(\theta)\\
for the portion of the input that overlaps with the frequency tensor.

## Usage

``` r
apply_rotary_emb(
  freqs,
  t,
  start_index = 1L,
  scale = 1,
  seq_dim = -2L,
  interleaved = TRUE
)
```

## Arguments

- freqs:

  Frequency tensor for rotation.

- t:

  Input tensor to rotate.

- start_index:

  Starting index for rotation in the last dimension (default: `1L`).

- scale:

  Scaling factor for the rotation (default: `1.0`).

- seq_dim:

  Sequence dimension (default: `-2L`).

- interleaved:

  If `TRUE`, uses interleaved rotation (default: `TRUE`).

## Value

Rotated tensor, same shape as `t`.
