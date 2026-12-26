#include "bench.h"
#include "falconnpp.h"

int main(int argc, char** argv) {
  bench::Data data(argv);
  auto start = bench::Clock::now();
  // The dot product is a query constant minus half the squared L2 distance.
  Eigen::Map<RowMatrixXf> x(data.x.data(), data.n, data.d);
  RowVectorXf mean = x.colwise().mean();
  RowMatrixXf lifted(data.n, data.d+1);
  lifted.leftCols(data.d) = x.rowwise() - mean;
  float R = lifted.leftCols(data.d).rowwise().norm().maxCoeff();
  lifted.col(data.d) = lifted.leftCols(data.d).rowwise().squaredNorm() / (-2*R);
  long resident = bench::rss();
  FalconnPP index(data.n, data.d+1);
  const int projections = std::atoi(std::getenv("BENCH_PROJECTIONS"));
  const int bucket = std::atoi(std::getenv("BENCH_BUCKET"));
  index.Index2Layers(200, projections, bucket, 0.01f, 3, 8, 27);
  index.build2Layers_1D(lifted);
  bench::build(start, bench::rss() - resident);
  lifted.resize(0,0);
  index.set_threads(1);
  data.sweep(argc, argv, [&](const float* q, double probes) {
    RowMatrixXf y(1, data.d+1);
    y.leftCols(data.d) = Eigen::Map<const RowVectorXf>(q, data.d) - mean;
    y(0, data.d) = R;
    index.set_qProbes(int(probes));
    auto top = index.query2Layers_1D(y, 50);
    return std::vector<int>(top.data(), top.data()+50);
  });
}
