#include <svdpi.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

// Defined and populated by the unchanged Cheshire ELF loader.
extern std::map<uint64_t, std::vector<uint8_t>> mems;

extern "C" char task_read_section_chunk(
    long long address, long long offset,
    const svOpenArrayHandle buffer, long long total_length) {
  const auto section = mems.find(static_cast<uint64_t>(address));
  if (section == mems.end() || offset < 0 || total_length < offset ||
      section->second.size() > static_cast<uint64_t>(total_length)) {
    return -1;
  }
  const auto capacity = svSize(buffer, 1);
  if (capacity != 4096) return -1;
  auto* destination = static_cast<uint8_t*>(svGetArrayPtr(buffer));
  if (destination == nullptr) return -1;
  if (static_cast<uint64_t>(offset) < section->second.size()) {
    const auto count = std::min<uint64_t>(capacity, section->second.size() - offset);
    std::memcpy(destination, section->second.data() + offset, count);
  }
  return 0;
}
