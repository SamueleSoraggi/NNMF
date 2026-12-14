\name{spatialNNMF}
\alias{spatialNNMF-package}
\alias{spatialNNMF}
\docType{package}
\title{
\packageTitle{spatialNNMF}
}
\description{
\packageDescription{spatialNNMF}
}
\details{
The DESCRIPTION file:
\packageDESCRIPTION{spatialNNMF}
\packageIndices{spatialNNMF}
}
\author{
\packageAuthor{spatialNNMF}

Maintainer: \packageMaintainer{spatialNNMF}
}
\references{

}
\keyword{ package }
\seealso{
https://github.com/ragnhildlaursen/NNMF for more decription
~~ \code{\link[<pkg>:<pkg>-package]{<pkg>}} ~~
}
\examples{
library(spatialNNMF)
# simulate data
data = matrix(rpois(1000*100,10), nrow = 1000) # load your count data here (observations x features)
location = matrix(runif(1000*2), nrow = 1000) # location of your observation (observations x 2)

res = nnmf(data = data, noSignatures = 2, location = location)

res$weights # The weights for each signature
res$signatures # The two signatures
}
