// A data set is a folder with base.bin (n x d float32), queries.bin (nq x d float32) and metadata.json.
#pragma once
#include <climits>
#include <cmath>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

struct Dataset {
  int n = 0, d = 0, queries = 0;
  std::vector<float> base, query;
};

// alpha in millionths, the unit of the threshold tables.
inline int Millionths(const std::string& alpha) {
  size_t used = 0;
  double v = 0;
  try {
    v = 1e6 * std::stod(alpha, &used);
  } catch (const std::exception&) {
  }
  if (used != alpha.size() || !(v > .5 && v < 999999.5) || std::abs(v - std::round(v)) > 1e-9) throw std::runtime_error("alpha must be a multiple of 0.000001 between 0 and 1, not '" + alpha + "'");
  return int(std::lround(v));
}

// A list of alphas with commas in between.
inline std::vector<int> Levels(const std::string& list) {
  std::vector<int> levels;
  for (size_t from = 0, end = 0; end != std::string::npos; from = end + 1) {
    end = list.find(',', from);
    levels.push_back(Millionths(list.substr(from, end == std::string::npos ? end : end - from)));
  }
  return levels;
}

inline int JsonNumber(const std::string& text, const std::string& key) {
  const size_t at = text.find("\"" + key + "\"");
  if (at == std::string::npos) throw std::runtime_error("metadata.json has no " + key);
  const long value = std::stol(text.substr(text.find(':', at) + 1));
  if (value < 1 || value > INT_MAX) throw std::runtime_error("metadata.json has a wrong " + key);
  return int(value);
}

inline std::vector<float> ReadFloats(const std::string& path, size_t count) {
  std::vector<float> v(count);
  std::ifstream in(path, std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(v.data()), std::streamsize(count * sizeof(float)))) throw std::runtime_error("cannot read " + path);
  if (in.peek() != std::ifstream::traits_type::eof()) throw std::runtime_error(path + " is longer than metadata.json says");
  for (float value : v)
    if (!std::isfinite(value)) throw std::runtime_error(path + " has a coordinate that is not finite");
  return v;
}

inline Dataset ReadDataset(const std::string& folder) {
  std::ifstream in(folder + "/metadata.json");
  if (!in) throw std::runtime_error("no metadata.json in " + folder);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Dataset s;
  s.n = JsonNumber(text, "num_points_in_base");
  s.d = JsonNumber(text, "num_dimensions");
  s.queries = JsonNumber(text, "num_queries");
  s.base = ReadFloats(folder + "/base.bin", size_t(s.n) * s.d);
  s.query = ReadFloats(folder + "/queries.bin", size_t(s.queries) * s.d);
  return s;
}
