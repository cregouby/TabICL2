# TabICL Key-Value Cache Structures

Cache data structures for storing key-value projections from attention
layers, enabling efficient inference by reusing computed values across
test samples.

The caching strategy focuses on:

1.  ColEmbedding: Cache K/V of the second attention layer of ISAB blocks

2.  ICLearning: Cache K/V from training data at each layer of the ICL
    transformer

## See also

Useful links:

- <https://cregouby.github.io/TabICL2/>

- <https://github.com/cregouby/TabICL2/>

## Author

**Maintainer**: Christophe Regouby <christophe.regouby@free.fr>

Authors:

- Christophe Regouby <christophe.regouby@free.fr>
