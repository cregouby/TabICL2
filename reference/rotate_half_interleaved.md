# Interleaved rotation: pairs (1,2), (3,4), (5,6), etc. (1-based indexing)

Given input `[.., d]`, rearranges to `[.., d/2, 2]` and rotates pairs.
Used by default in most RoPE implementations (e.g., LLaMA).

## Usage

``` r
rotate_half_interleaved(x)
```

## Arguments

- x:

  Input tensor of shape `[.., d]` where `d` is even.

## Value

Rotated tensor with same shape as `x`.
