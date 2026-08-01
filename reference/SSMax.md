# SSMax – Scalable Softmax with Learnable Per-Head Scaling

Applies scaling to queries: \\q\_{\text{scaled}} = q \cdot (s \cdot \log
n)\\, where \\s\\ is a learnable per-head parameter.

## Usage

``` r
SSMax(num_heads)
```

## Arguments

- num_heads:

  `integer(1)` Number of attention heads.

## Value

An
[`nn_module`](https://torch.mlverse.org/docs/reference/nn_module.html)
object (class generator).

## See also

[`create_ssmax_layer`](https://cregouby.github.io/TabICL2/reference/create_ssmax_layer.md)
