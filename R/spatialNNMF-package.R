#' spatialNNMF: Neighborhood Non-Negative Matrix Factorization for Spatial Data
#'
#' Recovers soft spatial clusters together with their gene programs from spatial
#' transcriptomics data. The main function, \code{\link{nnmf}}, runs non-negative
#' matrix factorization (NMF) where Gaussian smoothing in the multiplicative updates
#' makes neighboring observations share similar weights for the factors.
#'
#' @details
#' For a guide and overview of the package, please see the vignette:
#' \code{vignette("NNMFguide", package = "spatialNNMF")}
#'
#' @references
#' Laursen R, Chen H, Demaray J, Pelka K, Engelhardt BE. Neighborhood nonnegative matrix
#' factorization identifies patterns and spatially-variable genes in large-scale spatial
#' transcriptomics data. \emph{Genome Biology} (2026). \doi{10.1186/s13059-025-03846-6}
#'
#' @name spatialNNMF
"_PACKAGE"
