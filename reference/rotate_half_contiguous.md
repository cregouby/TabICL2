# Contiguous rotation: split into first/second halves (1-based indexing)

Given input `[.., d]`, splits into `[.., 1:(d/2)]` and `[.., (d/2+1):d]`
and rotates. Returns `[-x2, x1]`.

## Usage

``` r
rotate_half_contiguous(x)
```

## Arguments

- x:

  Input tensor of shape `[.., d]` where `d` is even.

## Value

Rotated tensor with same shape as `x`.
