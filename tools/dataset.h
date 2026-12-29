// A data set is a folder with base.bin (n x d float32), queries.bin (nq x d float32) and metadata.json.
#pragma once
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

struct Dataset {
  int n = 0, d = 0, queries = 0;
  std::vector<float> base, query;
};

inline long JsonNumber(const std::string& text, const std::string& key) {
  const size_t at = text.find("\"" + key + "\"");
  if (at == std::string::npos) throw std::runtime_error("metadata.json has no " + key);
  return std::stol(text.substr(text.find(':', at) + 1));
}

inline std::vector<float> ReadFloats(const std::string& path, size_t count) {
  std::vector<float> v(count);
  std::ifstream in(path, std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(v.data()), std::streamsize(count * sizeof(float)))) throw std::runtime_error("cannot read " + path);
  return v;
}

inline Dataset ReadDataset(const std::string& folder) {
  std::ifstream in(folder + "/metadata.json");
  if (!in) throw std::runtime_error("no metadata.json in " + folder);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  Dataset s;
  s.n = int(JsonNumber(text, "num_points_in_base"));
  s.d = int(JsonNumber(text, "num_dimensions"));
  s.queries = int(JsonNumber(text, "num_queries"));
  s.base = ReadFloats(folder + "/base.bin", size_t(s.n) * s.d);
  s.query = ReadFloats(folder + "/queries.bin", size_t(s.queries) * s.d);
  return s;
}
