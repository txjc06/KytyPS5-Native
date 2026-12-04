#ifndef LOADER_FRAMEGEN_H_
#define LOADER_FRAMEGEN_H_

#include <cstdint>

namespace Loader {

struct Program;
class SymbolDatabase;

namespace FrameGen {

// KYTY_FG_RUNTIME=<dir>: installs HSgod's GPL-3 frame generation runtime (ps5-fpsunlocker-gta6,
// fg_runtime.c and fg_blend.s, built into <dir>/fg_runtime.bin and <dir>/fg_shader.bin) into
// PPSA38500 01.002.001, as its PS5 payload does on a console: after the title is relocated and
// before it runs. Returns false only when the variable is set and the install failed; true when off
// or not this title.
bool InstallIfRequested(Program* program, const SymbolDatabase* symbols);

// Guest VA of struct fg_rt_ctx once InstallIfRequested installed the runtime; 0 otherwise.
uint64_t ContextVa();

} // namespace FrameGen

} // namespace Loader

#endif /* LOADER_FRAMEGEN_H_ */
