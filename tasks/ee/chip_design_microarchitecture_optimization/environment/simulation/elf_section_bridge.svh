// Transport the author's ELF section bytes through a fixed DPI array. The
// caller's dynamic array, ELF parser, and preload tasks keep their semantics.
import "DPI-C" context function byte task_read_section_chunk(
    input longint address, input longint offset,
    inout byte buffer[], input longint total_length);

function automatic byte read_section(
    input longint address, inout byte buffer[], input longint len);
  byte chunk[4096];
  byte result;
  longint offset;
  int count;
  if (len < 0 || len > buffer.size()) return -1;
  offset = 0;
  do begin
    count = int'((len - offset < 4096) ? len - offset : 4096);
    for (int j = 0; j < count; j++) chunk[j] = buffer[offset + j];
    result = task_read_section_chunk(address, offset, chunk, len);
    if (result != 0) return result;
    for (int j = 0; j < count; j++) buffer[offset + j] = chunk[j];
    offset += count;
  end while (offset < len);
  return 0;
endfunction
