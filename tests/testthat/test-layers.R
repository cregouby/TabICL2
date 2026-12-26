test_that("class_node creates valid R6 object", {
  node <- class_node$new(depth = 2L)

  expect_true(inherits(node, "ClassNode"))
  expect_true(inherits(node, "R6"))

  expect_equal(node$depth, 2L)
  expect_false(node$is_leaf)
  expect_null(node$classes_)
  expect_length(node$child_nodes, 0L)
  expect_length(node$class_mapping, 0L)
  expect_null(node$group_indices)
  expect_null(node$R)
  expect_null(node$y)
})

test_that("ClassNode fields can be modified", {
  node <- class_node$new()

  node$is_leaf <- TRUE
  node$classes_ <- torch_arange(1L, 10L)
  node$class_mapping <- list(`1` = 0L, `2` = 0L, `3` = 1L)

  expect_true(node$is_leaf)
  expect_tensor_shape(node$classes_, c(10L))
  expect_length(node$class_mapping, 3L)
})

test_that("ClassNode supports child nodes via add_child", {
  parent <- class_node$new(depth = 0L)
  child1 <- class_node$new(depth = 1L)
  child2 <- class_node$new(depth = 1L)

  parent$add_child(child1)
  parent$add_child(child2)

  expect_length(parent$child_nodes, 2L)
  expect_true(inherits(parent$child_nodes[[1L]], "ClassNode"))
  expect_equal(parent$child_nodes[[1L]]$depth, 1L)
})

test_that("ClassNode supports direct child_nodes assignment", {
  parent <- class_node$new(depth = 0L)
  parent$child_nodes <- list(class_node$new(depth = 1L), class_node$new(depth = 1L))

  expect_length(parent$child_nodes, 2L)
  expect_true(inherits(parent$child_nodes[[1L]], "ClassNode"))
})

test_that("print.ClassNode produces informative output", {
  node <- class_node$new(depth = 3L)
  node$is_leaf <- TRUE
  node$classes_ <- torch_arange(1L, 42L)
  node$add_child(class_node$new())
  node$add_child(class_node$new())

  output <- capture.output(print(node))

  expect_true(any(grepl("<ClassNode>", output)))
  expect_true(any(grepl("depth: 3", output)))
  expect_true(any(grepl("is_leaf: TRUE", output)))
  expect_true(any(grepl("n_classes: 42", output)))
  expect_true(any(grepl("n_children: 2", output)))
})
