# Package index

## All functions

- [`ColEmbedding()`](https://cregouby.github.io/TabICL2/reference/ColEmbedding.md)
  : Distribution-aware Column-wise Embedding Module

- [`Encoder()`](https://cregouby.github.io/TabICL2/reference/Encoder.md)
  : Encoder

- [`ICLearning()`](https://cregouby.github.io/TabICL2/reference/ICLearning.md)
  : Dataset-wise In-Context Learning Module

- [`KVCache`](https://cregouby.github.io/TabICL2/reference/KVCache.md) :
  Base Class for Key-Value Caches

- [`KVCacheEntry`](https://cregouby.github.io/TabICL2/reference/KVCacheEntry.md)
  : A Single Key-Value Cache Entry for an Attention Layer

- [`NanoTabICLv2()`](https://cregouby.github.io/TabICL2/reference/NanoTabICLv2.md)
  : NanoTabICL v2 Model

- [`QASSMaxMLP()`](https://cregouby.github.io/TabICL2/reference/QASSMaxMLP.md)
  : QASSMaxMLP – Query-Aware Scalable Softmax with MLPs

- [`QuantileDistribution()`](https://cregouby.github.io/TabICL2/reference/QuantileDistribution.md)
  : Probability distribution constructed from predicted quantiles

- [`QuantileDistributionConfig`](https://cregouby.github.io/TabICL2/reference/QuantileDistributionConfig.md)
  : Configuration constants for Quantile Distribution

- [`RotaryEmbedding()`](https://cregouby.github.io/TabICL2/reference/RotaryEmbedding.md)
  : Rotary Positional Embeddings Module

- [`RowInteraction()`](https://cregouby.github.io/TabICL2/reference/RowInteraction.md)
  : Row-Wise Feature Interaction Module

- [`SSMax()`](https://cregouby.github.io/TabICL2/reference/SSMax.md) :
  SSMax – Scalable Softmax with Learnable Per-Head Scaling

- [`SSMaxMLP()`](https://cregouby.github.io/TabICL2/reference/SSMaxMLP.md)
  : SSMaxMLP – Scalable Softmax with MLP-Computed Scaling

- [`TabICLCache`](https://cregouby.github.io/TabICL2/reference/TabICLCache.md)
  : Top-Level Cache Container for the Entire TabICL Model

- [`TabICLv2()`](https://cregouby.github.io/TabICL2/reference/TabICLv2.md)
  : TabICL: A Tabular In-Context Learning Foundation Model

- [`async_copy_manager`](https://cregouby.github.io/TabICL2/reference/async_copy_manager.md)
  : Manages asynchronous GPU-to-CPU copies using CUDA streams

- [`create_ssmax_layer()`](https://cregouby.github.io/TabICL2/reference/create_ssmax_layer.md)
  : Create an SSMax Layer by Type

- [`disk_tensor`](https://cregouby.github.io/TabICL2/reference/disk_tensor.md)
  : A tensor backed by a memory-mapped file on disk

- [`enforce_monotonicity()`](https://cregouby.github.io/TabICL2/reference/enforce_monotonicity.md)
  : Enforce monotonicity of quantiles to fix crossing

- [`flash_attn3_toggle()`](https://cregouby.github.io/TabICL2/reference/flash_attn3_toggle.md)
  : Temporarily enable or disable Flash Attention 3

- [`induced_self_attention_block()`](https://cregouby.github.io/TabICL2/reference/induced_self_attention_block.md)
  : Induced Self-Attention Block for efficient O(n) attention

- [`inference_manager`](https://cregouby.github.io/TabICL2/reference/inference_manager.md)
  : Manages memory-efficient model inference by automatically batching
  inputs

- [`kv_cache_concat()`](https://cregouby.github.io/TabICL2/reference/kv_cache_concat.md)
  : Concatenate Multiple KVCache Objects

- [`kv_cache_entry_concat()`](https://cregouby.github.io/TabICL2/reference/kv_cache_entry_concat.md)
  : Concatenate Multiple KVCacheEntry Objects

- [`multihead_attention()`](https://cregouby.github.io/TabICL2/reference/multihead_attention.md)
  : Enhanced multi-head attention with RoPE, scalable softmax, and KV
  caching

- [`multihead_attention_block()`](https://cregouby.github.io/TabICL2/reference/multihead_attention_block.md)
  : Attention block supporting RoPE, scalable softmax, and KV caching

- [`one_hot_and_linear()`](https://cregouby.github.io/TabICL2/reference/one_hot_and_linear.md)
  : One-hot encoding combined with linear projection

- [`pinned_buffer_pool`](https://cregouby.github.io/TabICL2/reference/pinned_buffer_pool.md)
  : Pool of pinned CPU memory buffers for efficient GPU-to-CPU transfers

- [`predict(`*`<tab_icl_v2>`*`)`](https://cregouby.github.io/TabICL2/reference/predict.tab_icl_v2.md)
  [`predict(`*`<tab_icl_v2.regressor>`*`)`](https://cregouby.github.io/TabICL2/reference/predict.tab_icl_v2.md)
  [`predict(`*`<tab_icl_v2.classifier>`*`)`](https://cregouby.github.io/TabICL2/reference/predict.tab_icl_v2.md)
  [`augment(`*`<tab_icl_v2>`*`)`](https://cregouby.github.io/TabICL2/reference/predict.tab_icl_v2.md)
  :

  Predict using `TabICL2`

- [`quantile_to_distribution()`](https://cregouby.github.io/TabICL2/reference/quantile_to_distribution.md)
  : Module wrapper for QuantileDistribution

- [`set_transformer()`](https://cregouby.github.io/TabICL2/reference/set_transformer.md)
  : Stack of induced self-attention blocks.

- [`skippable_linear()`](https://cregouby.github.io/TabICL2/reference/skippable_linear.md)
  : Linear layer that handles inputs flagged with a skip value

- [`tab_icl2()`](https://cregouby.github.io/TabICL2/reference/tab_icl2.md)
  : Fit a TabICL2 model.

- [`tab_icl2_config()`](https://cregouby.github.io/TabICL2/reference/tab_icl2_config.md)
  : Configure TabICL2 model architecture

- [`tab_icl2_control()`](https://cregouby.github.io/TabICL2/reference/tab_icl2_control.md)
  [`inference_config()`](https://cregouby.github.io/TabICL2/reference/tab_icl2_control.md)
  : Control TabICL2 inference execution

- [`tabicl_cache_concat()`](https://cregouby.github.io/TabICL2/reference/tabicl_cache_concat.md)
  : Concatenate Multiple TabICLCache Objects
