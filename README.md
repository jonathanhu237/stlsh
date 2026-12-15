# STLSH: nearest neighbor search with sign tests

STLSH finds the k nearest neighbors of a query under Euclidean distance, in memory and on the CPU. You choose a number alpha, and every true neighbor is
missing from the answer with probability at most alpha, for any data and any query. There is nothing to tune: with alpha = 0.01 the expected recall is at
least 0.99.

The index holds one bit per point and random direction, the side of the direction on which the point lies. A query picks the directions along which it is
strongest and counts for every point on how many of them the two lie on different sides. Many differences are evidence that the point is far away. STLSH
drops a point when a statistical test on this count says, at the level alpha, that the point is farther than the k-th distance found so far. For the
points that are left, it computes exact distances.

## License

STLSH is under the [MIT license](LICENSE).
