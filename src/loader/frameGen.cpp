#include "loader/frameGen.h"

#include "common/virtualMemory.h"
#include "kernel/memory.h"
#include "loader/runtimeLinker.h"
#include "loader/symbolDatabase.h"

#include <atomic>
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
	const char* dir = std::getenv("KYTY_FG_RUNTIME");
	if (dir == nullptr || dir[0] == '\0' || program == nullptr ||
	    program->file_name.filename() != "eboot.bin") {
		return true;
	}
	const uint64_t base = program->base_vaddr;
	// This title and version: the upscalers' vtable slots hold their Execute, relocated.
	if (program->mapped_size < kCaveEndRva ||
	    Read64(base + kTaa2uSlotRva) != base + kTaa2uExecRva ||
	    Read64(base + kPssrSlotRva) != base + kPssrExecRva) {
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

} // namespace Loader::FrameGen
