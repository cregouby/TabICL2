# Create a ClassNode for hierarchical classification tree

Simple S3 class for handling many-class problems via hierarchical
decomposition. This is a lightweight data container, not a torch module.

## Usage

``` r
class_node(depth = 0L)
```

## Arguments

- depth:

  Integer. Current depth level in the hierarchical tree (default: `0L`).

## Value

A `ClassNode` object (list with class attribute).

## Examples

``` r
if (FALSE) { # \dontrun{
# Create a root node
root <- class_node(depth = 0L)
root$is_leaf <- FALSE
root$classes_ <- torch_arange(1L, 100L)

# Create a child leaf node
child <- class_node(depth = 1L)
child$is_leaf <- TRUE
child$classes_ <- torch_arange(1L, 10L)

# Add child to parent
root$child_nodes <- list(child)
} # }
```
