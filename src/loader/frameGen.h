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

// Relocated guest base VA of PPSA38500 01.002.001 eboot.bin (set even when KYTY_FG_RUNTIME is off); 0 otherwise.
uint64_t EbootBase() noexcept;

// Applies raw 1:1 mouse delta (dx, dy in pixels) directly to PPSA38500 01.002.001's active gameplay
// camera heading/pitch (radians, zero deadzone/stick curve/turn-speed cap).
// Returns true when an active, unfrozen gameplay camera was matched (caller should keep right stick centered);
// returns false on menus/map/weapon-wheel/cutscenes/unknown cameras (caller can fall back to stick).
bool ApplyRawMouseCamera(double dx, double dy, double rad_per_px, bool allow_camera,
                         uint32_t buttons, bool* in_vehicle_out) noexcept;

} // namespace FrameGen

} // namespace Loader

#endif /* LOADER_FRAMEGEN_H_ */
