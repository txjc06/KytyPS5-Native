#include "loader/frameGen.h"

#include "common/abi.h"
#include "common/virtualMemory.h"
#include "graphics/presentation/exitVideo.h"
#include "kernel/memory.h"
#include "loader/runtimeLinker.h"
#include "loader/symbolDatabase.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace Loader::FrameGen {

namespace {

// PPSA38500 01.002.001 layout, from HSgod's ps5-fpsunlocker-gta6 (src/gtavi-unlockfps.c,
// src/fg_runtime.h).
constexpr uint64_t kCaveMinRva =
    0x08f69300; // .text tail cave (past the segment's file data, zero-filled)
constexpr uint64_t kCaveEndRva = 0x08f6c000;
constexpr uint32_t kCaveMagic =
    0x7a5c9600; // 32-bit immediate in the runtime, replaced by the cave's RVA
constexpr uint64_t kSymsRva      = 0x0a3eda40; // struct fg_rt_syms (RELRO padding)
constexpr uint64_t kCtxRva       = 0x0dc86900; // struct fg_rt_ctx (.bss)
constexpr uint32_t kCtxMagic     = 0x47465647; // 'GVFG'
constexpr uint64_t kTaa2uExecRva = 0x062eae60; // TAA2U::Execute
constexpr uint64_t kPssrExecRva  = 0x062e6c60; // PSSR::Execute
constexpr uint64_t kTaa2uSlotRva = 0x0a34c548; // their vtable slots
constexpr uint64_t kPssrSlotRva  = 0x0a34c4a8;
// The title's own import slots, already bound to Kyty's functions when this runs.
constexpr uint64_t kGotRegisterBuffers2 = 0x0a3eaa28; // rKBUtgRrtbk
constexpr uint64_t kGotSubmitFlip       = 0x0a3eaa70; // U46NwOiJpys
constexpr uint64_t kGotGetFlipStatus    = 0x0a3eaa78; // SbU3dwp80lQ
constexpr uint64_t kGotSetFlipRate      = 0x0a3eaab8; // CBiu4mCE1DA
constexpr uint64_t kGotAgcSubmitAcb     = 0x0a3eb488; // gSRnr79F8tQ
constexpr uint64_t kGotAllocateDmem     = 0x0a3ea2b0; // rTXw65xmLIA
constexpr uint64_t kGotDmemSize         = 0x0a3ea2b8; // pO96TwzOm5E
constexpr uint64_t kGotMapDmem          = 0x0a3ea2c0; // L-Q3LEjIbgA
constexpr uint64_t kGotUsleep           = 0x0a3ea628; // 1jfXLRVzisc
constexpr uint64_t kGotPthreadCreate    = 0x0a3ea958; // 6UgtwV+0zb4
// Entry table of the runtime (8-byte tail jumps).
constexpr uint64_t kEntryRegisterBuffers2 = 0x00;
constexpr uint64_t kEntrySubmitFlip       = 0x08;
constexpr uint64_t kEntryTaa2uExec        = 0x10;
constexpr uint64_t kEntryPssrExec         = 0x18;
constexpr uint64_t kEntrySetFlipRate      = 0x20;
// The main memory pool (64-bit immediates), shrunk by 64 MiB for the two double-buffered
// generated-frame display buffers (buffers 2 and 3).
constexpr uint64_t kPoolStock    = 0x185c00000;
constexpr uint64_t kPoolFg       = kPoolStock - 0x04000000;
constexpr uint64_t kPoolRvas[10] = {0xc7a3e1,  0xc7a627,  0x148f3b7, 0x64a230e, 0x67a2cf2,
                                    0x8480de4, 0x84811d7, 0x85443a4, 0x8b032ec, 0x8b03968};

#pragma pack(push, 1)
struct Syms { // struct fg_rt_syms, 4256 bytes (kSymsRva has 8192 bytes of zero padding)
	uint32_t magic;
	uint32_t flags;
	uint64_t base;
	uint64_t fn_reg_bufs2;
	uint64_t fn_submit_flip;
	uint64_t fn_taa2u_exec;
	uint64_t fn_pssr_exec;
	uint64_t fn_alloc_dmem;
	uint64_t fn_map_dmem;
	uint64_t fn_dmem_size;
	uint64_t fn_proc_time_us;
	uint64_t fn_get_flip_st;
	uint64_t fn_set_flip_rate;
	uint64_t fn_agc_compute;
	uint64_t fn_pth_create;
	uint64_t fn_usleep;
	char     thr_name[8];
	uint32_t out_w;
	uint32_t out_h;
	uint32_t inv_out_w_bits;
	uint32_t inv_out_h_bits;
	uint32_t half_out_w_bits;
	uint32_t half_out_h_bits;
	uint32_t shader_size;
	uint32_t reserved;
	uint8_t  shader_code[4096];
};
#pragma pack(pop)
static_assert(sizeof(Syms) == 4256, "fg_rt_syms is 4256 bytes");

std::atomic<uint64_t> g_ctx_va {0};
std::atomic<uint64_t> g_eboot_base {0};
std::atomic<uint64_t> g_eboot_mapped_size {0};

// PPSA38500 01.002.001 gameplay camera & vehicle globals (from VI-Patch gyro/link.ld, verified vs eboot.bin).
constexpr uint64_t kGpDirRva          = 0xADB8A30ull; // camGameplayDirector*
constexpr uint64_t kRadioRva          = 0xDCEC6C0ull; // audRadioAudioEntity* (+0xF98 = current vehicle ptr)
constexpr uint64_t kVtThirdPersonRva  = 0xA2DF1D8ull; // camThirdPersonCamera vtable (heading +0x2E70, pitch +0x2E74)
constexpr uint64_t kVtThirdPersonSub  = 0xA2DF098ull; // direct subclass calling camThirdPersonCamera ctor
constexpr uint64_t kVtFirstPersonRva  = 0xA2DEF70ull; // camFirstPersonCamera vtable (heading +0x2CA0, pitch +0x2CA4)
constexpr uint64_t kEbootDataStartRva = 0xA3F0000ull; // PT_LOAD[7] RW .data/.bss start
constexpr uint32_t kHeadingOffTp      = 0x2E70u;
constexpr uint32_t kHeadingOffFp      = 0x2CA0u;

// PPSA38500 01.002.001 Pause Menu "Exit Game" (ported from gamingwithhomie/larp PR #613):
// 1. pause_menu.DataProvider (vt[14] at eboot+0x51c7260) computes ExitGameVisible (+0x84) as
//    (mode != 0x5b5eeffe) at 0x51c75c4, hiding the Game page's Exit item in Story Mode.
//    Patching the two setne instructions (0x51c75cb and 0x51c75f0) to 1 makes Exit Game visible
//    whenever the pause menu opens and notifies UI bindings ("pause_menu", 0x01c46ad2).
// 2. StateDispatchScriptEvent::OnEnter (vtable slot 8 at eboot+0xa0ee718 -> eboot+0x535be40)
//    dispatches state+0x20 event hash to g_ScriptEventManager. For EXIT_GAME (0xF352993A),
//    console scripts reload the last save; we intercept it and push SDL_EVENT_QUIT instead.
constexpr uint64_t kExitGameVisCheckRva   = 0x051c75c4ull;
constexpr uint64_t kExitGameVisSetAlOff   = 7u;  // 0x51c75cb: 0f 95 c0 -> b0 01 90 (mov $1,%al; nop)
constexpr uint64_t kExitGameVisSetMemOff  = 44u; // 0x51c75f0: 0f 95 02 -> c6 02 01 (movb $1,(%rdx))
constexpr uint64_t kStateDispatchSlotRva  = 0x0a0ee718ull;
constexpr uint64_t kStateDispatchEnterRva = 0x0535be40ull;
constexpr uint32_t kEventHashExitGame     = 0xF352993Au; // joaat("EXIT_GAME")
constexpr std::array<uint8_t, 54> kExitGameVisExpected = {
    0x41, 0x81, 0xfd, 0xfe, 0xef, 0x5e, 0x5b, // cmp $0x5b5eeffe,%r13d
    0x0f, 0x95, 0xc0,                         // setne %al
    0x48, 0x85, 0xff,                         // test %rdi,%rdi
    0x74, 0x27,                               // je +0x27
    0x32, 0x83, 0x84, 0x00, 0x00, 0x00,       // xor 0x84(%rbx),%al
    0xa8, 0x01,                               // test $0x1,%al
    0x74, 0x1d,                               // je +0x1d
    0x48, 0x8d, 0x93, 0x84, 0x00, 0x00, 0x00, // lea 0x84(%rbx),%rdx
    0x41, 0x81, 0xfd, 0xfe, 0xef, 0x5e, 0x5b, // cmp $0x5b5eeffe,%r13d
    0xbe, 0xd2, 0x6a, 0xc4, 0x01,             // mov $0x1c46ad2,%esi ("pause_menu")
    0x0f, 0x95, 0x02,                         // setne (%rdx)
    0x31, 0xc9,                               // xor %ecx,%ecx
    0xe8, 0xb6, 0x89, 0x7c, 0xfc,             // call 0x198ffb0 (NotifyPropertyChanged)
};
constexpr std::array<uint8_t, 16> kStateDispatchPrologue = {
    0x55, 0x48, 0x89, 0xe5, 0x53, 0x48, 0x83, 0xec,
    0x28, 0x48, 0x8b, 0x1d, 0x58, 0xe1, 0x08, 0x05,
};

using StateDispatchFn = void(KYTY_SYSV_ABI*)(void* state);
std::atomic<StateDispatchFn> g_orig_state_dispatch {nullptr};
std::atomic<bool>            g_exit_game_triggered {false};
constexpr int      kProtCpuRead       = 0x01;
constexpr int      kProtCpuWrite      = 0x02;
constexpr float    kPi                = 3.14159265358979323846f;
constexpr float    kTwoPi             = 6.28318530717958647692f;

float WrapPi(float a) noexcept {
	while (a > kPi) {
		a -= kTwoPi;
	}
	while (a < -kPi) {
		a += kTwoPi;
	}
	return a;
}

bool GuestRangeOk(uint64_t base, uint64_t mapped_size, uint64_t addr, uint64_t len, bool write) noexcept {
	if (addr < 0x100000000ull || addr + len < addr) {
		return false;
	}
	if (mapped_size > kEbootDataStartRva && addr >= base + kEbootDataStartRva &&
	    addr + len <= base + mapped_size) {
		return true;
	}
	void* start = nullptr;
	void* end   = nullptr;
	int   prot  = 0;
	if (Libs::LibKernel::Memory::KernelQueryMemoryProtection(reinterpret_cast<void*>(addr), &start, &end, &prot) != 0) {
		return false;
	}
	const auto s = reinterpret_cast<uint64_t>(start);
	const auto e = reinterpret_cast<uint64_t>(end);
	const int  need = write ? (kProtCpuRead | kProtCpuWrite) : kProtCpuRead;
	return addr >= s && addr + len <= e && (prot & need) == need;
}

uint64_t NowUs() noexcept {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::microseconds>(
	        std::chrono::steady_clock::now().time_since_epoch())
	        .count());
}

bool ReadFile(const std::string& path, std::vector<uint8_t>* out) {
	std::ifstream f(path, std::ios::binary);
	if (!f) {
		return false;
	}
	out->assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
	return !out->empty();
}

uint64_t Read64(uint64_t address) {
	uint64_t v = 0;
	std::memcpy(&v, reinterpret_cast<const void*>(address), 8);
	return v;
}

void Write(uint64_t address, const void* data, size_t size) {
	std::memcpy(reinterpret_cast<void*>(address), data, size);
	Common::VirtualMemory::FlushInstructionCache(address, size);
}

void KYTY_SYSV_ABI OnStateDispatchScriptEvent(void* state) {
	if (state != nullptr) {
		uint32_t event_hash = 0;
		std::memcpy(&event_hash, static_cast<const uint8_t*>(state) + 0x20, sizeof(event_hash));
		if (event_hash == kEventHashExitGame) {
			if (!g_exit_game_triggered.exchange(true, std::memory_order_acq_rel)) {
				std::printf("pause menu: Exit Game chosen; ending the title cleanly\n");
				std::fflush(stdout);
				Libs::Graphics::MarkUserExit();
				SDL_Event quit {};
				quit.type = SDL_EVENT_QUIT;
				SDL_PushEvent(&quit);
			}
			return;
		}
	}
	if (const auto orig = g_orig_state_dispatch.load(std::memory_order_acquire); orig != nullptr) {
		orig(state);
	}
}

void InstallExitGame(uint64_t base, uint64_t mapped_size) {
	if (const char* env = std::getenv("KYTY_EXIT_GAME"); env != nullptr && std::strcmp(env, "0") == 0) {
		std::printf("pause menu: Exit Game disabled by KYTY_EXIT_GAME=0\n");
		return;
	}
	if (mapped_size <= kStateDispatchSlotRva + 8u ||
	    mapped_size <= kExitGameVisCheckRva + kExitGameVisExpected.size()) {
		return;
	}
	if (Read64(base + kStateDispatchSlotRva) != base + kStateDispatchEnterRva ||
	    std::memcmp(reinterpret_cast<const void*>(base + kStateDispatchEnterRva),
	                kStateDispatchPrologue.data(), kStateDispatchPrologue.size()) != 0) {
		std::printf("pause menu: Exit Game skipped (StateDispatchScriptEvent signature mismatch)\n");
		return;
	}
	if (std::memcmp(reinterpret_cast<const void*>(base + kExitGameVisCheckRva),
	                kExitGameVisExpected.data(), kExitGameVisExpected.size()) != 0) {
		std::printf("pause menu: Exit Game skipped (ExitGameVisible site mismatch)\n");
		return;
	}
	const uint8_t mov_al_1[3]  = {0xb0, 0x01, 0x90}; // mov $0x1,%al; nop
	const uint8_t mov_mem_1[3] = {0xc6, 0x02, 0x01}; // movb $0x1,(%rdx)
	Write(base + kExitGameVisCheckRva + kExitGameVisSetAlOff, mov_al_1, sizeof(mov_al_1));
	Write(base + kExitGameVisCheckRva + kExitGameVisSetMemOff, mov_mem_1, sizeof(mov_mem_1));

	g_exit_game_triggered.store(false, std::memory_order_relaxed);
	g_orig_state_dispatch.store(reinterpret_cast<StateDispatchFn>(base + kStateDispatchEnterRva),
	                            std::memory_order_release);
	const uint64_t hook_va = reinterpret_cast<uint64_t>(&OnStateDispatchScriptEvent);
	Write(base + kStateDispatchSlotRva, &hook_va, sizeof(hook_va));
	std::printf("pause menu: Exit Game enabled (ExitGameVisible forced on, "
	            "StateDispatchScriptEvent slot eboot+0x%llx hooked; KYTY_EXIT_GAME=0 disables)\n",
	            static_cast<unsigned long long>(kStateDispatchSlotRva));
}

uint32_t FloatBits(float f) {
	uint32_t u = 0;
	std::memcpy(&u, &f, 4);
	return u;
}

bool Fail(const char* why) {
	std::printf("frame gen: not installed: %s\n", why);
	return false;
}

} // namespace

bool InstallIfRequested(Program* program, const SymbolDatabase* symbols) {
	if (program == nullptr || program->file_name.filename() != "eboot.bin") {
		return true;
	}
	const uint64_t base = program->base_vaddr;
	// Identify PPSA38500 01.002.001 via relocated upscaler vtable slots even when KYTY_FG_RUNTIME is unset
	// so optional features (such as direct raw mouse camera look) work in both 30/60 and 30fg modes.
	const bool is_gta6_1002 = program->mapped_size >= kCaveEndRva &&
	                          Read64(base + kTaa2uSlotRva) == base + kTaa2uExecRva &&
	                          Read64(base + kPssrSlotRva) == base + kPssrExecRva;
	if (is_gta6_1002) {
		g_eboot_mapped_size.store(program->mapped_size, std::memory_order_relaxed);
		g_eboot_base.store(base, std::memory_order_release);
		InstallExitGame(base, program->mapped_size);
	}
	const char* dir = std::getenv("KYTY_FG_RUNTIME");
	if (dir == nullptr || dir[0] == '\0') {
		return true;
	}
	if (!is_gta6_1002) {
		return Fail("not PPSA38500 01.002.001 (upscaler vtable slots differ)");
	}
	std::vector<uint8_t> runtime;
	std::vector<uint8_t> shader;
	if (!ReadFile(std::string(dir) + "/fg_runtime.bin", &runtime) ||
	    !ReadFile(std::string(dir) + "/fg_shader.bin", &shader)) {
		return Fail("fg_runtime.bin / fg_shader.bin not found in KYTY_FG_RUNTIME");
	}
	if (shader.size() > sizeof(Syms::shader_code)) {
		return Fail("shader larger than 4096 bytes");
	}

	Syms syms {};
	syms.magic            = kCtxMagic;
	syms.flags            = 15; // buffer 2, GPU DMA, pacing, RDNA2 compute blend
	syms.base             = base;
	syms.fn_reg_bufs2     = Read64(base + kGotRegisterBuffers2);
	syms.fn_submit_flip   = Read64(base + kGotSubmitFlip);
	syms.fn_get_flip_st   = Read64(base + kGotGetFlipStatus);
	syms.fn_set_flip_rate = Read64(base + kGotSetFlipRate);
	syms.fn_agc_compute   = Read64(base + kGotAgcSubmitAcb);
	syms.fn_alloc_dmem    = Read64(base + kGotAllocateDmem);
	syms.fn_dmem_size     = Read64(base + kGotDmemSize);
	syms.fn_map_dmem      = Read64(base + kGotMapDmem);
	syms.fn_usleep        = Read64(base + kGotUsleep);
	syms.fn_pth_create    = Read64(base + kGotPthreadCreate);
	syms.fn_taa2u_exec    = base + kTaa2uExecRva;
	syms.fn_pssr_exec     = base + kPssrExecRva;
	// The title does not import sceKernelGetProcessTime: Kyty's own, as an import of it would be
	// bound.
	if (const auto* rec =
	        (symbols != nullptr ? symbols->FindByNid("4J2sUJmuHZQ", SymbolType::Func) : nullptr);
	    rec != nullptr) {
		syms.fn_proc_time_us = rec->vaddr;
	}
	for (uint64_t fn:
	     {syms.fn_reg_bufs2, syms.fn_submit_flip, syms.fn_get_flip_st, syms.fn_set_flip_rate,
	      syms.fn_agc_compute, syms.fn_alloc_dmem, syms.fn_dmem_size, syms.fn_map_dmem,
	      syms.fn_usleep, syms.fn_pth_create, syms.fn_proc_time_us}) {
		if (fn == 0) {
			return Fail("an import the runtime needs is not bound");
		}
	}
	std::memcpy(syms.thr_name, "fg_pace", 8);
	// The display Kyty reports (4K unless KYTY_VIDEO_OUT_RESOLUTION=1080).
	const char* res      = std::getenv("KYTY_VIDEO_OUT_RESOLUTION");
	const bool  hd       = res != nullptr && std::strcmp(res, "1080") == 0;
	syms.out_w           = hd ? 1920 : 3840;
	syms.out_h           = hd ? 1080 : 2160;
	syms.inv_out_w_bits  = FloatBits(1.0f / static_cast<float>(syms.out_w));
	syms.inv_out_h_bits  = FloatBits(1.0f / static_cast<float>(syms.out_h));
	syms.half_out_w_bits = FloatBits(0.5f * static_cast<float>(syms.out_w));
	syms.half_out_h_bits = FloatBits(0.5f * static_cast<float>(syms.out_h));
	syms.shader_size     = static_cast<uint32_t>(shader.size());
	std::memcpy(syms.shader_code, shader.data(), shader.size());

	// Places that must still be stock: the table's padding and the pool's immediates.
	const auto* table = reinterpret_cast<const uint8_t*>(base + kSymsRva);
	for (size_t i = 0; i < sizeof(Syms); i++) {
		if (table[i] != 0x00 && table[i] != 0xcc) {
			return Fail("the runtime's table area is in use");
		}
	}
	for (uint64_t rva: kPoolRvas) {
		if (Read64(base + rva) != kPoolStock) {
			return Fail("main pool immediates are not stock (another memory patch?)");
		}
	}

	// A clean cave in the .text tail, searched from its top in 64-byte steps as the payload does.
	// If game cheats (e.g. PPSA38500.json at 0x8f6b000..0x8f6b3ff) occupy the .text tail, fall back
	// to an allocated executable page within 4 GiB above eboot base (fg_base() uses a 32-bit RVA).
	uint64_t       cave_rva = 0;
	const uint64_t span     = kCaveEndRva - kCaveMinRva;
	if (runtime.size() <= span) {
		for (uint64_t off = (span - runtime.size()) & ~uint64_t {0x3f};; off -= 0x40) {
			const auto* p     = reinterpret_cast<const uint8_t*>(base + kCaveMinRva + off);
			bool        clean = true;
			for (size_t j = 0; j < runtime.size() && clean; j++) {
				clean = p[j] == 0x00 || p[j] == 0x90 || p[j] == 0xcc;
			}
			if (clean) {
				cave_rva = kCaveMinRva + off;
				break;
			}
			if (off < 0x40) {
				break;
			}
		}
	}
	if (cave_rva == 0) {
		constexpr uint64_t kPageSize  = 0x4000;
		const uint64_t     cave_bytes = (runtime.size() + kPageSize - 1u) & ~(kPageSize - 1u);
		const uint64_t     search     = (base + program->mapped_size + kPageSize - 1u) & ~(kPageSize - 1u);
		const uint64_t     allocated  = Libs::LibKernel::Memory::AllocateRuntimeMemory(
		    search, cave_bytes, Common::VirtualMemory::Mode::ExecuteReadWrite, "fg_runtime_cave", false);
		if (allocated == 0 || allocated < base || allocated - base > 0xffffffffull) {
			if (allocated != 0) {
				Libs::LibKernel::Memory::FreeGuestMemory(allocated, cave_bytes);
			}
			return Fail("no clean cave in the .text tail and fallback allocation failed");
		}
		cave_rva = allocated - base;
	}
	int patched = 0;
	for (size_t i = 0; i + 4 <= runtime.size(); i++) {
		uint32_t v = 0;
		std::memcpy(&v, runtime.data() + i, 4);
		if (v == kCaveMagic) {
			const auto rva = static_cast<uint32_t>(cave_rva);
			std::memcpy(runtime.data() + i, &rva, 4);
			patched++;
			i += 3;
		}
	}
	if (patched == 0) {
		return Fail("runtime has no cave immediate");
	}

	// Install, in the payload's order: pool, table, state, runtime, then the hooks.
	for (uint64_t rva: kPoolRvas) {
		Write(base + rva, &kPoolFg, 8);
	}
	Write(base + kSymsRva, &syms, sizeof(syms));
	const std::vector<uint8_t> zero_ctx(256, 0);
	Write(base + kCtxRva, zero_ctx.data(), zero_ctx.size());
	const uint64_t cave = base + cave_rva;
	Write(cave, runtime.data(), runtime.size());
	const uint64_t hooks[5][2] = {{kGotRegisterBuffers2, cave + kEntryRegisterBuffers2},
	                              {kGotSubmitFlip, cave + kEntrySubmitFlip},
	                              {kGotSetFlipRate, cave + kEntrySetFlipRate},
	                              {kTaa2uSlotRva, cave + kEntryTaa2uExec},
	                              {kPssrSlotRva, cave + kEntryPssrExec}};
	for (const auto& h: hooks) {
		Write(base + h[0], &h[1], 8);
	}
	g_ctx_va.store(base + kCtxRva, std::memory_order_release);
	std::printf("frame gen: installed (HSgod fg_runtime %zu B at eboot+0x%llx, shader %u B, output "
	            "%ux%u, main pool -64 MiB); "
	            "RegisterBuffers2/SubmitFlip/SetFlipRate and TAA2U/PSSR Execute hooked\n",
	            runtime.size(), static_cast<unsigned long long>(cave_rva), syms.shader_size,
	            syms.out_w, syms.out_h);
	return true;
}

uint64_t ContextVa() {
	return g_ctx_va.load(std::memory_order_acquire);
}

uint64_t EbootBase() noexcept {
	return g_eboot_base.load(std::memory_order_acquire);
}

bool ApplyRawMouseCamera(double dx, double dy, double rad_per_px, bool allow_camera,
                         uint32_t buttons, bool* in_vehicle_out) noexcept {
	const uint64_t base        = g_eboot_base.load(std::memory_order_acquire);
	const uint64_t mapped_size = g_eboot_mapped_size.load(std::memory_order_relaxed);
	if (base == 0 || mapped_size <= kRadioRva + 8u) {
		return false;
	}

	if (in_vehicle_out != nullptr) {
		bool in_veh = false;
		if (GuestRangeOk(base, mapped_size, base + kRadioRva, 8u, false)) {
			const uint64_t radio = Read64(base + kRadioRva);
			if (radio >= 0x100000000ull && (radio & 7u) == 0u &&
			    GuestRangeOk(base, mapped_size, radio + 0xF98u, 8u, false)) {
				in_veh = Read64(radio + 0xF98u) != 0u;
			}
		}
		*in_vehicle_out = in_veh;
	}

	if (!allow_camera) {
		return false;
	}
	if (!GuestRangeOk(base, mapped_size, base + kGpDirRva, 8u, false)) {
		return false;
	}
	const uint64_t gpdir = Read64(base + kGpDirRva);
	if (gpdir < 0x100000000ull || (gpdir & 7u) != 0u ||
	    !GuestRangeOk(base, mapped_size, gpdir + 0x230u, 8u, false)) {
		return false;
	}
	const uint64_t cam = Read64(gpdir + 0x230u);
	if (cam < 0x100000000ull || (cam & 0xFu) != 0u ||
	    !GuestRangeOk(base, mapped_size, cam, 0x40u, false)) {
		return false;
	}

	const uint64_t vt  = Read64(cam);
	uint32_t       off = 0;
	if (vt == base + kVtThirdPersonRva || vt == base + kVtThirdPersonSub) {
		off = kHeadingOffTp;
	} else if (vt == base + kVtFirstPersonRva) {
		off = kHeadingOffFp;
	} else {
		if (dx != 0.0 || dy != 0.0) {
			static std::array<uint64_t, 16> seen_vts {};
			static size_t                   seen_count = 0;
			const uint64_t                  vt_rva     = vt >= base ? (vt - base) : vt;
			bool                            already    = false;
			for (size_t i = 0; i < seen_count; i++) {
				if (seen_vts[i] == vt_rva) {
					already = true;
					break;
				}
			}
			if (!already && seen_count < seen_vts.size()) {
				seen_vts[seen_count++] = vt_rva;
				std::fprintf(stderr,
				             "raw mouse cam: unseen camera vtable rva=0x%llx (in_vehicle=%d) — using stick fallback\n",
				             static_cast<unsigned long long>(vt_rva),
				             (in_vehicle_out != nullptr && *in_vehicle_out) ? 1 : 0);
			}
		}
		return false;
	}

	if (!GuestRangeOk(base, mapped_size, cam + off - 0x20u, 0x28u, true)) {
		return false;
	}
	auto*        hp = reinterpret_cast<float*>(cam + off);
	const auto*  w  = reinterpret_cast<const float*>(cam + 0x30u);
	const float  cur_h = hp[0];
	const float  cur_p = hp[1];
	const float  wx    = w[0];
	const float  wy    = w[1];
	if (!std::isfinite(cur_h) || !std::isfinite(cur_p) || !std::isfinite(wx) || !std::isfinite(wy)) {
		return false;
	}

	struct RawCamState {
		uint64_t last_cam       = 0;
		uint64_t last_write_us  = 0;
		uint64_t frozen_since   = 0;
		uint32_t prev_buttons   = 0;
		float    last_written_h = 0.0f;
		float    last_h_frame   = 0.0f;
		float    pre_write_h    = 0.0f;
		float    pre_write_p    = 0.0f;
		bool     pending_verify = false;
		bool     frozen         = false;
		bool     logged_active  = false;
	};
	static RawCamState s {};

	const uint64_t now_us       = NowUs();
	const uint32_t pressed_edge = buttons & ~s.prev_buttons;
	s.prev_buttons              = buttons;
	// Clear frozen flag immediately when camera swaps or user presses menu exit / confirm buttons.
	constexpr uint32_t kMenuNavMask = 0x00000008u | 0x00100000u | 0x00002000u | 0x00004000u; // Options, TouchPad, Circle, Cross
	if (cam != s.last_cam || (pressed_edge & kMenuNavMask) != 0u) {
		s.frozen         = false;
		s.pending_verify = false;
	}

	const float horiz_sq = wx * wx + wy * wy;
	const bool  near_pole = horiz_sq < 0.01f;
	const float h_frame   = near_pole ? cur_h : std::atan2(-wx, wy);

	if (s.pending_verify && cam == s.last_cam && (now_us - s.last_write_us) >= 12000u) {
		s.pending_verify = false;
		if (!near_pole && std::fabs(WrapPi(h_frame - s.last_h_frame)) < 1e-4f &&
		    std::fabs(WrapPi(cur_h - s.last_written_h)) < 1e-4f) {
			// Pause menu / map / frozen camera: revert the 1-frame probe write and fall back to right stick.
			hp[0]          = s.pre_write_h;
			hp[1]          = s.pre_write_p;
			s.frozen       = true;
			s.frozen_since = now_us;
			return false;
		}
	}

	if (s.frozen) {
		if (!near_pole && std::fabs(WrapPi(h_frame - s.last_h_frame)) > 1e-3f) {
			s.frozen = false;
		} else if ((now_us - s.frozen_since) >= 250000u && std::fabs(dx) > 3.0) {
			s.frozen = false; // periodic 250 ms re-probe when moving mouse after unpause
		} else {
			return false;
		}
	}

	if (!near_pole) {
		const float err = std::fabs(WrapPi(cur_h - h_frame));
		const bool  same_frame_reentry =
		    cam == s.last_cam && std::fabs(WrapPi(cur_h - s.last_written_h)) < 1e-3f &&
		    (now_us - s.last_write_us) < 8000u;
		if (err >= 0.40f && !same_frame_reentry) {
			return false;
		}
	} else if (cam != s.last_cam) {
		return false;
	}

	s.last_cam = cam;
	if (!s.logged_active) {
		s.logged_active = true;
		std::fprintf(stderr, "raw mouse cam: active (direct 1:1 camera rotation, vtable rva=0x%llx, off=0x%x)\n",
		             static_cast<unsigned long long>(vt - base), off);
	}

	if ((dx != 0.0 || dy != 0.0) && std::isfinite(rad_per_px) && rad_per_px > 0.0) {
		const double dyaw   = dx * rad_per_px;
		const double dpitch = -dy * rad_per_px; // SDL yrel < 0 (mouse up) -> positive pitch up
		if (!s.pending_verify) {
			s.pre_write_h  = cur_h;
			s.pre_write_p  = cur_p;
			s.last_h_frame = h_frame;
		}
		if (dyaw != 0.0) {
			const float new_h = WrapPi(cur_h - static_cast<float>(dyaw)); // RAGE heading grows left
			if (std::isfinite(new_h)) {
				hp[0]            = new_h;
				s.last_written_h = new_h;
			}
		} else {
			s.last_written_h = cur_h;
		}
		if (dpitch != 0.0) {
			float lo = hp[-8];
			float hi = hp[-7];
			if (!(std::isfinite(lo) && lo < 0.0f && lo > -1.6f)) {
				lo = -1.4f;
			}
			if (!(std::isfinite(hi) && hi > 0.0f && hi < 1.6f)) {
				hi = 1.4f;
			}
			const float new_p = std::clamp(cur_p + static_cast<float>(dpitch), lo, hi);
			if (std::isfinite(new_p)) {
				hp[1] = new_p;
			}
		}
		s.last_write_us = now_us;
		if (!near_pole && std::fabs(dyaw) > 0.005) {
			s.pending_verify = true;
		}
	}
	return true;
}

} // namespace Loader::FrameGen
