#include "libs/acm.h"

#include "common/assert.h"
#include "common/deviceThread.h"
#include "common/threads.h"
#include "libs/errno.h"
#include "libs/libs.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <pthread.h>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Audio {

namespace Acm {

LIB_NAME("Acm", "Acm");

struct AcmBatchInfo {
	void*  buffer;
	size_t offset;
	size_t buffer_size;
};

struct AcmBatchError {
	uint32_t reserved[8];
};

static std::atomic_uint32_t g_acm_next_context {1};
static std::atomic_uint32_t g_acm_next_batch {1};

static void acm_advance_batch(AcmBatchInfo* info, size_t bytes) {
	if (info == nullptr || info->buffer == nullptr || info->buffer_size == 0) {
		return;
	}

	info->offset = std::min(info->buffer_size, info->offset + bytes);
}

// ---- Convolution reverb ------------------------------------------------------------------------------------------
// The structures are the ones AnyPS5 (github.com/boykopovar/AnyPS5, GPL-2.0, core/libs/SceTypes.hpp and
// core/libs/prx/libSceAcm/Export.cpp) read out of libSceAcm.sprx, firmware 13.40. That library only encodes jobs for
// the console's audio DSP; what the DSP computes is not documented. Here a job runs when its batch starts, on that thread:
//   sceAcm_FFT (real, forward)       keeps each block's samples in the output slot (the slots are read back by this
//                                    library alone, so their content is ours to choose; a block fits every format);
//   sceAcm_ConvReverb_SharedInput    puts the new input block in the history ring at the block the real library
//                                    moves to, and writes to each output the last `blockSize` samples of the
//                                    uniformly partitioned convolution of the history with the filter's blocks.
// The open-world title sends the sound of phone calls and of boomboxes through it; with the jobs as no-ops both are silent.
struct AcmReverbBuffer {
	void*       samples;
	const void* block_metadata;
};
struct AcmReverbInput {
	uint32_t                      block_size;
	uint32_t                      block_count;
	uint32_t                      channel_count;
	uint32_t                      sample_format; // 0: 8 bytes a sample in a slot, 1: 4
	uint32_t                      current_block;
	uint32_t                      available_blocks;
	const AcmReverbBuffer* const* history;
	const void* const*            input_channels;
};
struct AcmReverbFilter {
	uint32_t                      block_size;
	uint32_t                      block_count;
	uint32_t                      channel_count;
	uint32_t                      sample_format;
	const void*                   block_metadata;
	const AcmReverbBuffer* const* channels;
};
// AnyPS5 names the two pointer arrays `samples` and `workspace`, in that order. The open-world title points them 1024 bytes apart into
// one 2048-byte buffer a channel and plays the second: with a test tone in each, only the one behind `workspace` was
// heard. The DSP presumably leaves its whole inverse transform there, the finished block in the upper half.
struct AcmReverbOutput {
	uint32_t     block_size;
	uint32_t     channel_count;
	void* const* transform; // (`samples` in AnyPS5)
	void* const* samples;   // (`workspace` in AnyPS5): what the title plays
};

static bool acm_pointer(const void* p) {
	const auto v = reinterpret_cast<uintptr_t>(p);
	return v >= 0x10000 && v < 0x800000000000ull && (v & 3u) == 0;
}

// Radix-2 complex FFT, in place, with each stage's twiddles in a row of their own (no strided table walk).
struct AcmComplexFft {
	uint32_t              n = 0;
	std::vector<uint32_t> reverse;
	std::vector<float>    cosine, sine; // stage len = 2, 4, ... n: len / 2 twiddles each, one after the other
	explicit AcmComplexFft(uint32_t size): n(size), reverse(size) {
		uint32_t bits = 0;
		while ((1u << bits) < n) {
			bits++;
		}
		for (uint32_t i = 0; i < n; i++) {
			uint32_t r = 0;
			for (uint32_t b = 0; b < bits; b++) {
				r |= ((i >> b) & 1u) << (bits - 1 - b);
			}
			reverse[i] = r;
		}
		for (uint32_t len = 2; len <= n; len <<= 1) {
			for (uint32_t k = 0; k < len / 2; k++) {
				const double a = -2.0 * 3.14159265358979323846 * k / len;
				cosine.push_back(static_cast<float>(std::cos(a)));
				sine.push_back(static_cast<float>(std::sin(a)));
			}
		}
	}
	void Run(float* __restrict re, float* __restrict im, bool inverse) const {
		for (uint32_t i = 0; i < n; i++) {
			const uint32_t j = reverse[i];
			if (j > i) {
				std::swap(re[i], re[j]);
				std::swap(im[i], im[j]);
			}
		}
		const float sign   = inverse ? -1.0f : 1.0f;
		size_t      offset = 0;
		for (uint32_t len = 2; len <= n; len <<= 1) {
			const uint32_t            half = len / 2;
			const float* __restrict tc   = cosine.data() + offset;
			const float* __restrict ts   = sine.data() + offset;
			offset += half;
			for (uint32_t start = 0; start < n; start += len) {
				float* __restrict ar = re + start;
				float* __restrict ai = im + start;
				float* __restrict br = re + start + half;
				float* __restrict bi = im + start + half;
				for (uint32_t k = 0; k < half; k++) {
					const float c = tc[k], s = sign * ts[k];
					const float tr = br[k] * c - bi[k] * s, ti = br[k] * s + bi[k] * c;
					br[k] = ar[k] - tr;
					bi[k] = ai[k] - ti;
					ar[k] += tr;
					ai[k] += ti;
				}
			}
		}
	}
};
// The transform of a real signal of n samples (twice a block: 256 to 2048) through a complex one of n / 2: half the work
// of transforming it as complex. Forward gives bins 0..n/2; Inverse takes them (the rest mirror them) and gives the n
// samples, unnormalized like the complex inverse of n.
struct AcmFftPlan {
	uint32_t              n = 0, half = 0;
	AcmComplexFft         fft;
	std::vector<float>    wr, wi;
	mutable std::vector<float> zr, zi;
	explicit AcmFftPlan(uint32_t size): n(size), half(size / 2), fft(size / 2), wr(size / 2 + 1), wi(size / 2 + 1), zr(size / 2), zi(size / 2) {
		EXIT_IF(half == 0 || (half & (half - 1)) != 0); // Forward's masks need a power of two
		for (uint32_t k = 0; k <= half; k++) {
			const double a = -2.0 * 3.14159265358979323846 * k / n;
			wr[k]          = static_cast<float>(std::cos(a));
			wi[k]          = static_cast<float>(std::sin(a));
		}
	}
	void Forward(const float* x, float* re, float* im) const {
		for (uint32_t m = 0; m < half; m++) {
			zr[m] = x[2 * m];
			zi[m] = x[2 * m + 1];
		}
		fft.Run(zr.data(), zi.data(), false);
		// The split step. half is a power of two (acm_plan takes n = 256..8192 only), so k % half and (half - k) % half
		// are masks: the same indices and the same float expressions in the same order as before, so the same bits
		// (-ffp-contract=off), at about 1.4x the speed of the modulo form (it divided twice per bin).
		const uint32_t mask = half - 1;
		const float* __restrict zr_p = zr.data();
		const float* __restrict zi_p = zi.data();
		const float* __restrict wr_p = wr.data();
		const float* __restrict wi_p = wi.data();
		float* __restrict       re_p = re;
		float* __restrict       im_p = im;
		for (uint32_t k = 0; k <= half; k++) {
			const uint32_t a = k & mask, b = (half - k) & mask;
			const float    er = 0.5f * (zr_p[a] + zr_p[b]), ei = 0.5f * (zi_p[a] - zi_p[b]);
			const float    odd_r = 0.5f * (zi_p[a] + zi_p[b]), odd_i = -0.5f * (zr_p[a] - zr_p[b]);
			re_p[k] = er + wr_p[k] * odd_r - wi_p[k] * odd_i;
			im_p[k] = ei + wr_p[k] * odd_i + wi_p[k] * odd_r;
		}
	}
	void Inverse(const float* re, const float* im, float* x) const {
		for (uint32_t k = 0; k < half; k++) {
			const uint32_t j  = half - k;
			const float    er = re[k] + re[j], ei = im[k] - im[j];
			const float    dr = re[k] - re[j], di = im[k] + im[j];
			const float    odd_r = dr * wr[k] + di * wi[k], odd_i = di * wr[k] - dr * wi[k];
			zr[k] = er - odd_i;
			zi[k] = ei + odd_r;
		}
		fft.Run(zr.data(), zi.data(), true);
		for (uint32_t m = 0; m < half; m++) {
			x[2 * m]     = zr[m];
			x[2 * m + 1] = zi[m];
		}
	}
};
static const AcmFftPlan* acm_plan(uint32_t n) { // (under g_acm_conv_mutex)
	static std::unordered_map<uint32_t, AcmFftPlan> plans;
	if (n != 256 && n != 512 && n != 1024 && n != 2048 && n != 4096 && n != 8192) {
		return nullptr;
	}
	auto it = plans.find(n);
	if (it == plans.end()) {
		it = plans.emplace(n, AcmFftPlan(n)).first;
	}
	return &it->second;
}

// The spectra of a ring of blocks (a history, or a filter's blocks): bins 0..blockSize of the 2 x blockSize transform.
struct AcmSpectra {
	uint32_t              block_size = 0, block_count = 0;
	std::vector<float>    re, im;
	std::vector<uint64_t> tag;   // filters: what the block held when its spectrum was made
	std::vector<uint8_t>  state; // 0 not made, 1 made, 2 made and all zero
	uint32_t              check = 0; // filters: which eighth of the blocks this job re-reads (acm_conv_run)
	void Shape(uint32_t size, uint32_t count) {
		if (size == block_size && count == block_count) {
			return;
		}
		block_size  = size;
		block_count = count;
		re.assign(static_cast<size_t>(count) * (size + 1), 0.0f);
		im.assign(static_cast<size_t>(count) * (size + 1), 0.0f);
		tag.assign(count, 0);
		state.assign(count, 0);
	}
};
static std::mutex                                g_acm_conv_mutex;
static std::unordered_map<uintptr_t, AcmSpectra> g_acm_histories, g_acm_filters;
static uint64_t g_acm_conv_jobs = 0, g_acm_conv_ns = 0, g_acm_conv_max_ns = 0, g_acm_conv_blocks = 0, g_acm_conv_loud = 0;
static int64_t  g_acm_conv_report_ms = 0;

// A filter block's fingerprint: 24 of its words, spread over the block. Enough to see a block the title filled later.
static uint64_t acm_block_tag(const float* block, uint32_t block_size) {
	uint64_t       h    = 0x9e3779b97f4a7c15ull ^ block_size;
	const uint32_t step = std::max<uint32_t>(1, block_size / 24);
	for (uint32_t i = 0; i < block_size; i += step) {
		uint32_t w = 0;
		std::memcpy(&w, block + i, sizeof(w));
		h = (h ^ w) * 0x100000001b3ull;
	}
	uint32_t last = 0;
	std::memcpy(&last, block + block_size - 1, sizeof(last));
	return ((h ^ last) * 0x100000001b3ull) | 1u;
}

// The spectrum of [first | second] (each blockSize samples; null: zeros) into slot `index` of `spectra`.
static void acm_block_spectrum(AcmSpectra* spectra, uint32_t index, const float* first, const float* second, const AcmFftPlan& plan,
                               std::vector<float>* work_re, std::vector<float>* work_im) {
	const uint32_t b = spectra->block_size, n = 2 * b;
	(void)work_im;
	work_re->resize(n);
	float* x    = work_re->data();
	bool   loud = false;
	for (uint32_t i = 0; i < b; i++) {
		const float v = first != nullptr ? first[i] : 0.0f, w = second != nullptr ? second[i] : 0.0f;
		x[i]          = std::isfinite(v) ? v : 0.0f;
		x[b + i]      = std::isfinite(w) ? w : 0.0f;
		loud          = loud || x[i] != 0.0f || x[b + i] != 0.0f;
	}
	float* re = spectra->re.data() + static_cast<size_t>(index) * (b + 1);
	float* im = spectra->im.data() + static_cast<size_t>(index) * (b + 1);
	if (!loud) {
		std::memset(re, 0, (b + 1) * sizeof(float));
		std::memset(im, 0, (b + 1) * sizeof(float));
		spectra->state[index] = 2;
		return;
	}
	plan.Forward(x, re, im);
	spectra->state[index] = 1;
}

// Two-level partitioning (KYTY_ACM_TWO_LEVEL=0 turns it off). A filter's first kAcmTailFactor blocks are convolved block by
// block as the library describes; the rest in partitions of kAcmTailFactor blocks (P = 4 x blockSize samples) through a 2P
// transform, once every kAcmTailFactor jobs of a history. The sum is the same (up to rounding) with a quarter of the
// spectrum products for the tail, which is where the time went: ~78-block filters, 86% of the reverb in the
// multiply-accumulate. The history's samples are kept here in P-sample segments (the guest ring is read only to seed them),
// so a tail partition m of group G (jobs G x F .. G x F + F - 1) uses the spectrum of [S(G-2-m) | S(G-1-m)], already complete
// when the group's first job runs. History older than the ring's count of held blocks is zero here, and filter blocks
// beyond the ring's length are left out, as in the block-by-block form.
constexpr uint32_t kAcmTailFactor = 4;
// Below this many blocks the tail's own work (its segments' transforms, a 2P inverse a group) costs more than it saves
// (standalone bench: 16 blocks 0.6-0.9x, 32 blocks 1.25x, 78 blocks 2x, 200 blocks 2.7x).
constexpr uint32_t kAcmTailMinBlocks = 24;
static bool        g_acm_two_level = [] {
    const char* v = std::getenv("KYTY_ACM_TWO_LEVEL");
    return v == nullptr || v[0] != '0';
}();
struct AcmTailInput {
	uint32_t             b = 0, depth = 0, ring_blocks = 0, last_current = 0, last_available = 0;
	bool                 seeded = false;
	uint64_t             seed = 0;     // which seeding (outputs made before it are stale)
	uint64_t             jobs = 0;     // blocks fed since the seeding
	uint64_t             segments = 0; // full segments since the seeding
	std::vector<float>   seg, prev;    // the segment being filled, the last full one
	std::vector<float>   re, im;       // [S(q-1) | S(q)] of the last `depth` full segments, P + 1 bins each
	std::vector<uint8_t> loud;
};
struct AcmTailFilter {
	uint32_t             b = 0, blocks = 0, chunks = 0; // blocks: the filter's, capped at the ring's
	uint64_t             epoch = 1;                     // grows when a partition is made again
	std::vector<float>   re, im;
	std::vector<uint8_t> state; // per partition: 0 to make, 1 made, 2 made and all zero
	std::vector<uint64_t> tag;  // per block: what it held when its partition was made (blocks 0..F-1 unused)
};
struct AcmTailOut {
	uint64_t           group = ~0ull, seed = 0, epoch = 0;
	bool               loud = false;
	std::vector<float> y; // the group's P samples, normalized, before the gain
};
static uint64_t                                                           g_acm_tail_seeds = 0;
static std::unordered_map<uintptr_t, AcmTailInput>                        g_acm_tail_inputs;
static std::map<std::pair<uintptr_t, uint32_t>, AcmTailFilter>            g_acm_tail_filters;
static std::map<std::pair<uintptr_t, uintptr_t>, AcmTailOut>              g_acm_tail_outs;

static void acm_tail_push(AcmTailInput& t, const float* x, const AcmFftPlan& big, std::vector<float>* work) {
	const uint32_t b = t.b, p = kAcmTailFactor * b;
	float*         dst = t.seg.data() + static_cast<size_t>(t.jobs % kAcmTailFactor) * b;
	for (uint32_t i = 0; i < b; i++) {
		dst[i] = x != nullptr && std::isfinite(x[i]) ? x[i] : 0.0f;
	}
	t.jobs++;
	if (t.jobs % kAcmTailFactor != 0) {
		return;
	}
	work->resize(2 * p);
	std::memcpy(work->data(), t.prev.data(), p * sizeof(float));
	std::memcpy(work->data() + p, t.seg.data(), p * sizeof(float));
	const uint32_t slot = static_cast<uint32_t>(t.segments % t.depth);
	float*         re   = t.re.data() + static_cast<size_t>(slot) * (p + 1);
	float*         im   = t.im.data() + static_cast<size_t>(slot) * (p + 1);
	bool           loud = false;
	for (uint32_t i = 0; i < 2 * p && !loud; i++) {
		loud = (*work)[i] != 0.0f;
	}
	if (loud) {
		big.Forward(work->data(), re, im);
	}
	t.loud[slot] = loud ? 1 : 0;
	t.prev.swap(t.seg);
	t.segments++;
}

// The history's state for this job, kept in step with the guest ring: (re)seeded from the ring's held blocks when the ring
// did not move by exactly one block since the last job (a new ring, a reset, a job not seen), then fed the new block.
static AcmTailInput& acm_tail_input(uintptr_t ring, uint32_t b, uint32_t ring_blocks, uint32_t current, uint32_t available,
                                    const std::function<const float*(uint32_t)>& age, const AcmFftPlan& big, std::vector<float>* work) {
	AcmTailInput& t        = g_acm_tail_inputs[ring];
	const bool    in_step  = t.seeded && t.b == b && t.ring_blocks == ring_blocks &&
	                         current == (t.last_current + ring_blocks - 1) % ring_blocks &&
	                         available == std::min(t.last_available + 1, ring_blocks);
	if (!in_step) {
		const uint32_t p = kAcmTailFactor * b;
		t.b              = b;
		t.ring_blocks    = ring_blocks;
		t.depth          = (ring_blocks + kAcmTailFactor - 1) / kAcmTailFactor + 2;
		t.seg.assign(p, 0.0f);
		t.prev.assign(p, 0.0f);
		t.re.assign(static_cast<size_t>(t.depth) * (p + 1), 0.0f);
		t.im.assign(static_cast<size_t>(t.depth) * (p + 1), 0.0f);
		t.loud.assign(t.depth, 0);
		t.jobs = t.segments = 0;
		t.seed             = ++g_acm_tail_seeds;
		t.seeded           = true;
		for (uint32_t a = available - 1; a >= 1; a--) { // the held blocks before this one, oldest first
			acm_tail_push(t, age(a), big, work);
		}
	}
	acm_tail_push(t, age(0), big, work);
	t.last_current   = current;
	t.last_available = available;
	return t;
}

// The tail partitions of a filter (its blocks kAcmTailFactor..blocks-1), made again where `dirty` says a block changed.
static AcmTailFilter& acm_tail_filter(uintptr_t taps, uint32_t b, uint32_t blocks) {
	AcmTailFilter& f = g_acm_tail_filters[{taps, blocks}];
	if (f.b != b || f.blocks != blocks) {
		const uint32_t p = kAcmTailFactor * b;
		f.b              = b;
		f.blocks         = blocks;
		f.chunks         = (blocks - kAcmTailFactor + kAcmTailFactor - 1) / kAcmTailFactor;
		f.re.assign(static_cast<size_t>(f.chunks) * (p + 1), 0.0f);
		f.im.assign(static_cast<size_t>(f.chunks) * (p + 1), 0.0f);
		f.state.assign(f.chunks, 0);
		f.tag.assign(blocks, 0);
		f.epoch++;
	}
	return f;
}
static void acm_tail_filter_make(AcmTailFilter& f, const unsigned char* tap_base, size_t filter_slot, const AcmFftPlan& big,
                                 std::vector<float>* work) {
	const uint32_t b = f.b, p = kAcmTailFactor * b;
	for (uint32_t c = 0; c < f.chunks; c++) {
		if (f.state[c] != 0) {
			continue;
		}
		work->assign(2 * p, 0.0f);
		bool loud = false;
		for (uint32_t j = 0; j < kAcmTailFactor; j++) {
			const uint32_t k = kAcmTailFactor + c * kAcmTailFactor + j;
			if (k >= f.blocks) {
				break;
			}
			const auto* tap = reinterpret_cast<const float*>(tap_base + static_cast<size_t>(k) * filter_slot);
			for (uint32_t i = 0; i < b; i++) {
				const float v                      = std::isfinite(tap[i]) ? tap[i] : 0.0f;
				(*work)[static_cast<size_t>(j) * b + i] = v;
				loud                               = loud || v != 0.0f;
			}
		}
		float* re = f.re.data() + static_cast<size_t>(c) * (p + 1);
		float* im = f.im.data() + static_cast<size_t>(c) * (p + 1);
		if (loud) {
			big.Forward(work->data(), re, im);
		}
		f.state[c] = loud ? 1 : 2;
		f.epoch++;
	}
}
// The group's tail samples for one history and one filter (made once per group, again if the filter changed).
static const AcmTailOut& acm_tail_output(uintptr_t ring, uintptr_t taps, const AcmTailInput& t, const AcmTailFilter& f,
                                         const AcmFftPlan& big, std::vector<float>* work, std::vector<float>* sum_re,
                                         std::vector<float>* sum_im, uint64_t* products) {
	AcmTailOut&    o     = g_acm_tail_outs[{ring, taps}];
	const uint64_t group = (t.jobs - 1) / kAcmTailFactor;
	if (o.group == group && o.seed == t.seed && o.epoch == f.epoch) {
		return o;
	}
	const uint32_t b = t.b, p = kAcmTailFactor * b;
	o.group = group;
	o.seed  = t.seed;
	o.epoch = f.epoch;
	sum_re->assign(p + 1, 0.0f);
	sum_im->assign(p + 1, 0.0f);
	bool loud = false;
	for (uint32_t m = 0; m < f.chunks && m + 1 <= group; m++) {
		const uint64_t q = group - 1 - m; // the segment whose [S(q-1) | S(q)] spectrum partition m takes
		if (t.segments - q > t.depth) {
			break; // (cannot happen: depth covers the ring)
		}
		const uint32_t slot = static_cast<uint32_t>(q % t.depth);
		if (t.loud[slot] == 0 || f.state[m] != 1) {
			continue;
		}
		const float* __restrict xr = t.re.data() + static_cast<size_t>(slot) * (p + 1);
		const float* __restrict xi = t.im.data() + static_cast<size_t>(slot) * (p + 1);
		const float* __restrict hr = f.re.data() + static_cast<size_t>(m) * (p + 1);
		const float* __restrict hi = f.im.data() + static_cast<size_t>(m) * (p + 1);
		float* __restrict       sr = sum_re->data();
		float* __restrict       si = sum_im->data();
		for (uint32_t bin = 0; bin <= p; bin++) {
			sr[bin] = std::fma(xr[bin], hr[bin], std::fma(-xi[bin], hi[bin], sr[bin]));
			si[bin] = std::fma(xr[bin], hi[bin], std::fma(xi[bin], hr[bin], si[bin]));
		}
		loud = true;
		(*products)++;
	}
	o.loud = loud;
	if (!loud) {
		return o;
	}
	work->resize(2 * p);
	big.Inverse(sum_re->data(), sum_im->data(), work->data());
	o.y.resize(p);
	const float scale = 1.0f / static_cast<float>(2 * p);
	for (uint32_t i = 0; i < p; i++) {
		o.y[i] = (*work)[p + i] * scale;
	}
	return o;
}

// The output slots sceAcm_FFT filled: they hold samples (see above). A filter whose first block is not one of them was
// made by the title itself and holds what the console's DSP takes, spectra (acm_title_filter).
static std::mutex                    g_acm_fft_slots_mutex;
static std::unordered_set<uintptr_t> g_acm_fft_slots;
static bool acm_fft_made(const void* slot) {
	std::lock_guard lock(g_acm_fft_slots_mutex);
	return g_acm_fft_slots.count(reinterpret_cast<uintptr_t>(slot)) != 0;
}

static float acm_half(uint16_t h) {
	const uint32_t e = (h >> 10u) & 31u, m = h & 1023u;
	if (e == 31) {
		return 0.0f; // (infinity, NaN: not a sample)
	}
	const float v = e == 0 ? std::ldexp(static_cast<float>(m), -24) : std::ldexp(static_cast<float>(m | 1024u), static_cast<int>(e) - 25);
	return (h & 0x8000u) != 0 ? -v : v;
}

// A filter a title prepared without sceAcm_FFT, as its sound engine ships them: each block is the spectrum of
// [the block's samples | zeros] (2 x blockSize points, forward, not scaled), bins 0 .. blockSize - 1 as (re, im) pairs
// of half floats (format 1) or of floats (format 0, by analogy: not seen yet). The blocks are packed one after the other;
// the buffer's metadata gives each block's length in bytes as two equal 16-bit words (the late blocks of an impulse
// response keep their low bins only; no metadata: every block is whole). Read as samples, such a filter is noise a
// million times too loud. Here its blocks are turned back into samples, in a buffer of ours the convolution then takes;
// a block the title changes is seen as acm_block_tag sees it for the others: at once when new, within 8 jobs otherwise.
struct AcmTitleFilter {
	uint32_t              b = 0, blocks = 0, check = 0;
	std::vector<float>    samples;
	std::vector<uint64_t> tag;
};
static std::unordered_map<uintptr_t, AcmTitleFilter> g_acm_title_filters; // (under g_acm_conv_mutex)

static const unsigned char* acm_title_filter(const unsigned char* base, const uint16_t* meta, uint32_t b, uint32_t blocks, uint32_t format,
                                             const AcmFftPlan& plan) {
	static std::vector<float> re, im, time;
	AcmTitleFilter&           f = g_acm_title_filters[reinterpret_cast<uintptr_t>(base)];
	if (f.b != b || f.blocks != blocks) {
		f.b      = b;
		f.blocks = blocks;
		f.samples.assign(static_cast<size_t>(blocks) * b, 0.0f);
		f.tag.assign(blocks, 0);
	}
	const uint32_t bin_bytes = format == 0 ? 8 : 4, whole = b * bin_bytes;
	const uint32_t check = f.check++ & 7u;
	size_t         offset = 0;
	for (uint32_t k = 0; k < blocks; k++) {
		uint32_t bytes = whole;
		if (meta != nullptr) {
			uint16_t m = 0;
			std::memcpy(&m, meta + static_cast<size_t>(k) * 2, sizeof(m));
			bytes = std::min<uint32_t>(m, whole) & ~(bin_bytes - 1);
		}
		const unsigned char* src = base + offset;
		offset += bytes;
		if (f.tag[k] != 0 && (k & 7u) != check) {
			continue;
		}
		uint64_t       h    = 0x9e3779b97f4a7c15ull ^ bytes;
		const uint32_t step = std::max<uint32_t>(4, (bytes / 24) & ~3u);
		for (uint32_t i = 0; i + 4 <= bytes; i += step) {
			uint32_t w = 0;
			std::memcpy(&w, src + i, sizeof(w));
			h = (h ^ w) * 0x100000001b3ull;
		}
		h |= 1u;
		if (f.tag[k] == h) {
			continue;
		}
		f.tag[k]   = h;
		float* out = f.samples.data() + static_cast<size_t>(k) * b;
		const uint32_t bins = bytes / bin_bytes;
		if (bins == 0) {
			std::memset(out, 0, static_cast<size_t>(b) * sizeof(float));
			continue;
		}
		re.assign(b + 1, 0.0f);
		im.assign(b + 1, 0.0f);
		for (uint32_t bin = 0; bin < bins; bin++) {
			if (format == 0) {
				float pair[2];
				std::memcpy(pair, src + static_cast<size_t>(bin) * 8, sizeof(pair));
				re[bin] = std::isfinite(pair[0]) ? pair[0] : 0.0f;
				im[bin] = std::isfinite(pair[1]) ? pair[1] : 0.0f;
			} else {
				uint16_t pair[2];
				std::memcpy(pair, src + static_cast<size_t>(bin) * 4, sizeof(pair));
				re[bin] = acm_half(pair[0]);
				im[bin] = acm_half(pair[1]);
			}
		}
		im[0] = 0.0f;
		time.resize(2 * static_cast<size_t>(b));
		plan.Inverse(re.data(), im.data(), time.data());
		const float scale = 1.0f / static_cast<float>(2 * b);
		for (uint32_t i = 0; i < b; i++) {
			out[i] = time[i] * scale;
		}
	}
	return reinterpret_cast<const unsigned char*>(f.samples.data());
}

// sceAcm_FFT, real and forward: each input block's samples are kept in its output slot (see above).
static void acm_fft_execute(int size, int count, int input_format, const void* const input[], int output_format, void* const output[],
                            uint32_t flags) {
	if ((flags & 1u) == 0 || input_format != 0 || count <= 0 || input == nullptr || output == nullptr ||
	    (size != 256 && size != 512 && size != 1024 && size != 2048)) {
		return;
	}
	(void)output_format; // (a slot is size x 2 or size x 4 bytes: size / 2 samples fit both)
	std::lock_guard lock(g_acm_fft_slots_mutex);
	for (int i = 0; i < count; i++) {
		if (acm_pointer(input[i]) && acm_pointer(output[i])) {
			std::memmove(output[i], input[i], static_cast<size_t>(size / 2) * sizeof(float));
			g_acm_fft_slots.insert(reinterpret_cast<uintptr_t>(output[i]));
		}
	}
}

// A recorded job. The console's DSP runs it once its batch is started, so a title may fill the input or clear the
// output between the two calls, and may reuse or clear the descriptors themselves: the ring moves and the descriptors
// (sizes, channel counts, the buffers they point at) are read when the job is recorded, as the library does; the
// samples when a batch starts. The batch runs on the ACM thread, so nothing of the title's but the samples is read
// there.
struct AcmConvFilterJob {
	uint32_t             block_count = 0, channel_count = 0, format = 0; // channel_count 0: the pair is left out
	const unsigned char* taps[16] {};                                    // nullptr: the channel is left out
	const uint16_t*      meta[16] {};                                    // each block's bytes (nullptr: whole blocks)
};
struct AcmConvOutputJob {
	uint32_t channel_count = 0;
	float*   samples[16] {}; // nullptr: the channel is left out
};
struct AcmConvJob {
	uint32_t         b = 0, blocks = 0, channels = 0, format = 0, current = 0, available = 0, count = 0; // b 0: left out
	unsigned char*   history[16] {}; // each input channel's ring (nullptr: the channel is left out)
	const float*     fresh[16] {};
	AcmConvFilterJob filter[16];
	AcmConvOutputJob output[16];
	float            gain[16] {};
};
static std::mutex               g_acm_pending_mutex;
static std::vector<AcmConvJob>  g_acm_pending;

static void acm_conv_run(const AcmConvJob& job) {
	const uint32_t count = job.count;
	const uint32_t b = job.b, blocks = job.blocks, channels = job.channels;
	if (b == 0) {
		return;
	}
	const auto started = std::chrono::steady_clock::now();
	// The ring moves as in the library: one block down, wrapping to the last; the count of blocks held grows to the ring's.
	const uint32_t current = job.current, available = std::min(job.available, blocks);
	if (current >= blocks || available == 0) {
		return;
	}
	const size_t slot_bytes  = static_cast<size_t>(b) * (job.format == 0 ? 8 : 4);

	std::lock_guard    lock(g_acm_conv_mutex);
	const AcmFftPlan*  plan = acm_plan(2 * b);
	if (plan == nullptr) {
		return;
	}
	static std::vector<float> work_re, work_im, sum_re, sum_im, tail_re, tail_im;
	const AcmFftPlan*         big = g_acm_two_level && blocks >= kAcmTailMinBlocks ? acm_plan(2 * kAcmTailFactor * b) : nullptr;
	uint64_t                  used_blocks = 0;
	bool                      any_loud    = false;

	for (uint32_t channel = 0; channel < channels; channel++) {
		unsigned char* ring  = job.history[channel];
		const float*   fresh = job.fresh[channel];
		if (ring == nullptr || fresh == nullptr) {
			continue;
		}
		auto  slot = [&](uint32_t age) { return reinterpret_cast<float*>(ring + static_cast<size_t>((current + age) % blocks) * slot_bytes); };
		std::memmove(slot(0), fresh, static_cast<size_t>(b) * sizeof(float));
		// KYTY_ACM_BYPASS=1 (test): the history ring is kept as the library keeps it, but no convolution runs and every
		// output is silent, to see what the reverb's CPU time costs the title's frames.
		static const bool bypass = [] {
			const char* v = std::getenv("KYTY_ACM_BYPASS");
			return v != nullptr && v[0] == '1';
		}();
		if (bypass) {
			for (uint32_t o = 0; o < count; o++) {
				const AcmConvOutputJob& output = job.output[o];
				for (uint32_t oc = 0; oc < output.channel_count; oc++) {
					if (output.samples[oc] != nullptr) {
						std::memset(output.samples[oc], 0, static_cast<size_t>(b) * sizeof(float));
					}
				}
			}
			continue;
		}

		// Fed only while a long filter takes this history: a job that skipped it is seen as a ring out of step, and the
		// next one seeds the history again from the ring.
		AcmTailInput* tail_in = nullptr;
		auto          tail    = [&]() -> AcmTailInput* {
			if (tail_in == nullptr) {
				tail_in = &acm_tail_input(reinterpret_cast<uintptr_t>(ring), b, blocks, current, available, [&](uint32_t a) {
					return static_cast<const float*>(slot(a));
				}, *big, &work_re);
			}
			return tail_in;
		};
		AcmSpectra& past = g_acm_histories[reinterpret_cast<uintptr_t>(ring)];
		past.Shape(b, blocks);
		// The newest block's spectrum, over [the block before it | it]. Older ones were made when they were the newest;
		// one this table never saw (the table is younger than the ring) is made from the ring now.
		acm_block_spectrum(&past, current % blocks, available > 1 ? slot(1) : nullptr, slot(0), *plan, &work_re, &work_im);

		for (uint32_t o = 0; o < count; o++) {
			const AcmConvFilterJob& filter          = job.filter[o];
			const AcmConvOutputJob& output          = job.output[o];
			const uint32_t          filter_channels = filter.channel_count;
			if (filter_channels == 0 || (filter_channels != channels && channels != 1 && filter_channels != 1)) {
				continue;
			}
			const uint32_t first  = filter_channels == channels ? channel : 0;
			const uint32_t last   = filter_channels == channels ? channel + 1 : channels == 1 ? filter_channels : 1;
			const uint32_t length = std::min(available, filter.block_count);
			const float    scale  = job.gain[o] / static_cast<float>(2 * b);
			for (uint32_t fc = first; fc < last; fc++) {
				const uint32_t       oc       = channel - first + fc;
				const unsigned char* tap_base = filter.taps[fc];
				float*               target   = oc < output.channel_count ? output.samples[oc] : nullptr;
				if (tap_base == nullptr || target == nullptr) {
					continue;
				}
				size_t filter_slot = static_cast<size_t>(b) * (filter.format == 0 ? 8 : 4);
				if (!acm_fft_made(tap_base)) {
					tap_base    = acm_title_filter(tap_base, filter.meta[fc], b, filter.block_count, filter.format, *plan);
					filter_slot = static_cast<size_t>(b) * sizeof(float);
				}
				AcmSpectra&  response    = g_acm_filters[reinterpret_cast<uintptr_t>(tap_base)];
				response.Shape(b, filter.block_count);
				sum_re.assign(b + 1, 0.0f);
				sum_im.assign(b + 1, 0.0f);
				bool loud = false;
				// A block's fingerprint reads 24 words spread over it: for all of a long filter on every job that was a
				// quarter of the reverb's time. Blocks never seen are read at once; the others an eighth at a time, so a
				// block the title fills later is seen within 8 of this filter's jobs.
				const uint32_t check = response.check++ & 7u;
				// Two-level: blocks 0..F-1 here, the rest as the tail's partitions (acm_tail_*).
				const uint32_t tail_blocks = std::min(filter.block_count, blocks);
				const bool     two         = big != nullptr && tail_blocks >= kAcmTailMinBlocks && tail() != nullptr;
				const uint32_t head        = two ? std::min(length, kAcmTailFactor) : length;
				const AcmTailOut* tail_out = nullptr;
				if (two) {
					AcmTailFilter& tf = acm_tail_filter(reinterpret_cast<uintptr_t>(tap_base), b, tail_blocks);
					for (uint32_t k = kAcmTailFactor; k < tail_blocks; k++) {
						if (tf.tag[k] == 0 || (k & 7u) == check) {
							const uint64_t tag = acm_block_tag(reinterpret_cast<const float*>(tap_base + static_cast<size_t>(k) * filter_slot), b);
							if (tf.tag[k] != tag) {
								tf.tag[k]                                    = tag;
								tf.state[(k - kAcmTailFactor) / kAcmTailFactor] = 0;
							}
						}
					}
					acm_tail_filter_make(tf, tap_base, filter_slot, *big, &work_re);
					uint64_t products = 0;
					tail_out = &acm_tail_output(reinterpret_cast<uintptr_t>(ring), reinterpret_cast<uintptr_t>(tap_base), *tail_in, tf, *big,
					                            &work_re, &tail_re, &tail_im, &products);
					used_blocks += products * kAcmTailFactor;
				}
				for (uint32_t k = 0; k < head; k++) {
					const uint32_t at = (current + k) % blocks;
					if (past.state[at] == 0) {
						acm_block_spectrum(&past, at, k + 1 < available ? slot(k + 1) : nullptr, slot(k), *plan, &work_re, &work_im);
					}
					if (past.state[at] != 1) {
						continue;
					}
					const auto*    tap = reinterpret_cast<const float*>(tap_base + static_cast<size_t>(k) * filter_slot);
					if (response.tag[k] == 0 || (k & 7u) == check) {
						const uint64_t tag = acm_block_tag(tap, b);
						if (response.tag[k] != tag) {
							acm_block_spectrum(&response, k, tap, nullptr, *plan, &work_re, &work_im);
							response.tag[k] = tag;
						}
					}
					if (response.state[k] != 1) {
						continue;
					}
					const float* __restrict xr = past.re.data() + static_cast<size_t>(at) * (b + 1);
					const float* __restrict xi = past.im.data() + static_cast<size_t>(at) * (b + 1);
					const float* __restrict hr = response.re.data() + static_cast<size_t>(k) * (b + 1);
					const float* __restrict hi = response.im.data() + static_cast<size_t>(k) * (b + 1);
					float* __restrict       sr = sum_re.data();
					float* __restrict       si = sum_im.data();
					for (uint32_t bin = 0; bin <= b; bin++) {
						sr[bin] = std::fma(xr[bin], hr[bin], std::fma(-xi[bin], hi[bin], sr[bin]));
						si[bin] = std::fma(xr[bin], hi[bin], std::fma(xi[bin], hr[bin], si[bin]));
					}
					loud = true;
					used_blocks++;
				}
				const bool tail_loud = tail_out != nullptr && tail_out->loud;
				if (!loud && !tail_loud) {
					std::memset(target, 0, static_cast<size_t>(b) * sizeof(float));
					continue;
				}
				if (loud) {
					work_re.resize(2 * b);
					plan->Inverse(sum_re.data(), sum_im.data(), work_re.data()); // (a real signal: the upper bins mirror these)
					for (uint32_t i = 0; i < b; i++) {
						target[i] = work_re[b + i] * scale;
					}
				} else {
					std::memset(target, 0, static_cast<size_t>(b) * sizeof(float));
				}
				if (tail_loud) {
					const float  g = job.gain[o];
					const float* y = tail_out->y.data() + static_cast<size_t>((tail_in->jobs - 1) % kAcmTailFactor) * b;
					for (uint32_t i = 0; i < b; i++) {
						target[i] += g * y[i];
					}
				}
				any_loud = true;
			}
		}
	}

	// KYTY_ACM_STATS=1: the jobs, their cost and how many carried sound, every 10 s.
	static const bool stats = [] {
		const char* v = std::getenv("KYTY_ACM_STATS");
		return v != nullptr && v[0] == '1';
	}();
	const auto     now = std::chrono::steady_clock::now();
	const uint64_t ns  = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now - started).count());
	g_acm_conv_jobs++;
	g_acm_conv_ns += ns;
	g_acm_conv_max_ns = std::max(g_acm_conv_max_ns, ns);
	g_acm_conv_blocks += used_blocks;
	g_acm_conv_loud += any_loud ? 1u : 0u;
	const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
	if (g_acm_conv_report_ms == 0) {
		g_acm_conv_report_ms = now_ms;
	}
	if (stats && now_ms - g_acm_conv_report_ms >= 10000) {
		std::fprintf(stderr, "[acm] conv in %.1f s: %llu jobs (%llu with sound), %.1f us each (max %.1f), %.1f blocks a job, %.1f%% of a core\n",
		             static_cast<double>(now_ms - g_acm_conv_report_ms) / 1000.0, static_cast<unsigned long long>(g_acm_conv_jobs),
		             static_cast<unsigned long long>(g_acm_conv_loud), static_cast<double>(g_acm_conv_ns) / 1000.0 / g_acm_conv_jobs,
		             static_cast<double>(g_acm_conv_max_ns) / 1000.0, static_cast<double>(g_acm_conv_blocks) / g_acm_conv_jobs,
		             static_cast<double>(g_acm_conv_ns) / 1e4 / static_cast<double>(now_ms - g_acm_conv_report_ms));
		g_acm_conv_jobs = g_acm_conv_ns = g_acm_conv_max_ns = g_acm_conv_blocks = g_acm_conv_loud = 0;
		g_acm_conv_report_ms = now_ms;
	}
}

// The job as the title records it: the ring moves now, as in the library (one block down, wrapping to the last; the
// count of blocks held grows to the ring's), the descriptors are read, and the job waits for its batch to start.
static void acm_conv_record(void* in, uint32_t count, const void* const ir[], const float* gain, void* const out[]) {
	auto* input = static_cast<AcmReverbInput*>(in);
	if (!acm_pointer(input) || ir == nullptr || out == nullptr || count == 0 || count > 16) {
		return;
	}
	const uint32_t blocks = input->block_count;
	if (blocks == 0 || blocks > 4096) {
		return;
	}
	AcmConvJob job;
	job.current =
	    (input->available_blocks == 0 || input->current_block == 0 || input->current_block > blocks ? blocks : input->current_block) - 1;
	job.available           = std::min(input->available_blocks + 1, blocks);
	input->current_block    = job.current;
	input->available_blocks = job.available;

	const uint32_t                b = input->block_size, channels = input->channel_count, format = input->sample_format;
	const AcmReverbBuffer* const* history = input->history;
	const void* const*            fresh   = input->input_channels;
	if ((b != 128 && b != 256 && b != 512 && b != 1024) || channels == 0 || channels > 16 || format > 1 || !acm_pointer(history) ||
	    !acm_pointer(fresh)) {
		return;
	}
	job.b = b, job.blocks = blocks, job.channels = channels, job.format = format, job.count = count;
	for (uint32_t c = 0; c < channels; c++) {
		const AcmReverbBuffer* ring = history[c];
		void*                  data = acm_pointer(ring) ? ring->samples : nullptr;
		const void*            in_c = fresh[c];
		if (acm_pointer(data) && acm_pointer(in_c)) {
			job.history[c] = static_cast<unsigned char*>(data);
			job.fresh[c]   = static_cast<const float*>(in_c);
		}
	}
	for (uint32_t o = 0; o < count; o++) {
		job.gain[o]        = gain != nullptr ? gain[o] : 1.0f;
		const auto* filter = static_cast<const AcmReverbFilter*>(ir[o]);
		const auto* output = static_cast<const AcmReverbOutput*>(out[o]);
		if (!acm_pointer(filter) || !acm_pointer(output)) {
			continue;
		}
		const uint32_t                filter_blocks = filter->block_count, filter_channels = filter->channel_count;
		const AcmReverbBuffer* const* taps          = filter->channels;
		void* const*                  samples       = output->samples;
		if (filter->block_size != b || output->block_size != b || filter_blocks == 0 || filter_blocks > 4096 || filter_channels == 0 ||
		    filter_channels > 16 || !acm_pointer(taps) || !acm_pointer(samples)) {
			continue;
		}
		AcmConvFilterJob& f = job.filter[o];
		AcmConvOutputJob& w = job.output[o];
		f.block_count       = filter_blocks;
		f.channel_count     = filter_channels;
		f.format            = filter->sample_format;
		w.channel_count     = std::min<uint32_t>(output->channel_count, 16);
		for (uint32_t fc = 0; fc < filter_channels; fc++) {
			const AcmReverbBuffer* t = taps[fc];
			const void*            d = acm_pointer(t) ? t->samples : nullptr;
			f.taps[fc]               = acm_pointer(d) ? static_cast<const unsigned char*>(d) : nullptr;
			const auto md            = reinterpret_cast<uintptr_t>(acm_pointer(t) ? t->block_metadata : nullptr);
			f.meta[fc]               = md >= 0x10000 && md < 0x800000000000ull && (md & 1u) == 0 ? reinterpret_cast<const uint16_t*>(md) : nullptr;
		}
		for (uint32_t oc = 0; oc < w.channel_count; oc++) {
			void* d       = samples[oc];
			w.samples[oc] = acm_pointer(d) ? static_cast<float*>(d) : nullptr;
		}
	}
	std::lock_guard lock(g_acm_pending_mutex);
	g_acm_pending.push_back(job);
}

// KYTY_ACM_ASYNC=1: a started batch's jobs run on a thread of their own, as the console's DSP runs them beside the title,
// and AcmBatchWait waits for them (the title reads the outputs only after its wait). Off: they run when the batch starts.
static bool acm_async() {
	static const bool on = [] {
		const char* v = std::getenv("KYTY_ACM_ASYNC");
		return v != nullptr && v[0] == '1';
	}();
	return on;
}
static std::mutex                                              g_acm_async_mutex;
static std::condition_variable                                 g_acm_async_cv, g_acm_async_done_cv;
static std::deque<std::pair<uint32_t, std::vector<AcmConvJob>>> g_acm_async_queue;
static uint32_t                                                g_acm_async_done = 0; // the last batch the thread finished
static uint64_t g_acm_async_waits = 0, g_acm_async_blocked = 0, g_acm_async_blocked_ns = 0;
static void acm_async_start(uint32_t batch, std::vector<AcmConvJob>&& jobs) {
	static const bool started = [] {
		std::thread([] {
			pthread_setname_np(pthread_self(), "kyty-acm");
			for (;;) {
				std::pair<uint32_t, std::vector<AcmConvJob>> work;
				{
					std::unique_lock lock(g_acm_async_mutex);
					g_acm_async_cv.wait(lock, [] { return !g_acm_async_queue.empty(); });
					work = std::move(g_acm_async_queue.front());
					g_acm_async_queue.pop_front();
				}
				for (const auto& job: work.second) {
					acm_conv_run(job);
				}
				{
					std::lock_guard lock(g_acm_async_mutex);
					g_acm_async_done = work.first;
				}
				g_acm_async_done_cv.notify_all();
			}
		}).detach();
		return true;
	}();
	(void)started;
	{
		std::lock_guard lock(g_acm_async_mutex);
		g_acm_async_queue.emplace_back(batch, std::move(jobs));
	}
	g_acm_async_cv.notify_one();
}
// Until the thread has finished `batch` and everything started before it (batch ids grow by one; at most 100 ms).
static void acm_async_wait(uint32_t batch) {
	const auto t0 = std::chrono::steady_clock::now();
	bool       blocked = false;
	{
		std::unique_lock lock(g_acm_async_mutex);
		const auto done = [&] { return static_cast<int32_t>(g_acm_async_done - batch) >= 0; };
		if (!done()) {
			blocked = true;
			g_acm_async_done_cv.wait_for(lock, std::chrono::milliseconds(100), done);
		}
		g_acm_async_waits++;
		if (blocked) {
			g_acm_async_blocked++;
			g_acm_async_blocked_ns += static_cast<uint64_t>(
			    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
		}
		if (g_acm_async_waits % 20000 == 0) {
			std::fprintf(stderr, "[acm] async: %llu waits, %llu blocked (%.1f us each)\n", static_cast<unsigned long long>(g_acm_async_waits),
			             static_cast<unsigned long long>(g_acm_async_blocked),
			             g_acm_async_blocked != 0 ? static_cast<double>(g_acm_async_blocked_ns) / 1000.0 / g_acm_async_blocked : 0.0);
		}
	}
}

// A batch starts (or is waited for): the jobs recorded so far run, in order.
static void acm_conv_flush() {
	std::vector<AcmConvJob> jobs;
	{
		std::lock_guard lock(g_acm_pending_mutex);
		jobs.swap(g_acm_pending);
	}
	for (const auto& job: jobs) {
		acm_conv_run(job);
	}
}

int KYTY_SYSV_ABI AcmContextCreate(AcmContextId* context) {
	PRINT_NAME();

	EXIT_NOT_IMPLEMENTED(context == nullptr);

	*context = g_acm_next_context.fetch_add(1, std::memory_order_relaxed);

	LOGF("\t context = %" PRIu32 "\n", *context);

	return OK;
}

int KYTY_SYSV_ABI AcmContextDestroy(AcmContextId context) {
	PRINT_NAME();
	LOGF("\t context = %" PRIu32 "\n", context);
	return OK;
}

int KYTY_SYSV_ABI AcmBatchStartBuffer(AcmContextId context, const void* batch_commands,
                                      size_t batch_size, AcmBatchError* batch_error,
                                      AcmBatchId* batch) {
	PRINT_NAME();
	const bool async = acm_async();
	if (!async) {
		acm_conv_flush();
	}

	EXIT_NOT_IMPLEMENTED(batch == nullptr);

	if (batch_error != nullptr) {
		std::memset(batch_error, 0, sizeof(AcmBatchError));
	}

	*batch = g_acm_next_batch.fetch_add(1, std::memory_order_relaxed);
	if (async) {
		std::vector<AcmConvJob> jobs;
		{
			std::lock_guard lock(g_acm_pending_mutex);
			jobs.swap(g_acm_pending);
		}
		acm_async_start(*batch, std::move(jobs));
	}

	return OK;
}

int KYTY_SYSV_ABI AcmBatchStartBuffers(AcmContextId context, uint32_t batch_info_count,
                                       const AcmBatchInfo* const batch_info[],
                                       AcmBatchError* batch_error, AcmBatchId* batch) {
	PRINT_NAME();
	const bool async = acm_async();
	if (!async) {
		acm_conv_flush();
	}

	EXIT_NOT_IMPLEMENTED(batch_info_count != 0 && batch_info == nullptr);
	EXIT_NOT_IMPLEMENTED(batch == nullptr);

	if (batch_error != nullptr) {
		std::memset(batch_error, 0, sizeof(AcmBatchError));
	}

	*batch = g_acm_next_batch.fetch_add(1, std::memory_order_relaxed);
	if (async) {
		std::vector<AcmConvJob> jobs;
		{
			std::lock_guard lock(g_acm_pending_mutex);
			jobs.swap(g_acm_pending);
		}
		acm_async_start(*batch, std::move(jobs));
	}

	return OK;
}

int KYTY_SYSV_ABI AcmBatchWait(AcmContextId context, AcmBatchId batch, uint32_t timeout) {
	if (acm_async()) {
		acm_async_wait(batch);
		bool pending = false;
		{
			std::lock_guard lock(g_acm_pending_mutex);
			pending = !g_acm_pending.empty();
		}
		if (pending) { // they run now, as before, but after every batch started before them
			acm_async_wait(g_acm_next_batch.load(std::memory_order_relaxed) - 1);
		}
	}
	acm_conv_flush(); // jobs recorded but not started yet run now, as before
	return OK;
}

int KYTY_SYSV_ABI AcmBatchJobNotification(AcmBatchInfo* batch_info) {
	PRINT_NAME();
	acm_advance_batch(batch_info, 2 * 16);
	return OK;
}

int KYTY_SYSV_ABI AcmBatchJobPriority(AcmBatchInfo* batch_info, uint32_t priority) {
	PRINT_NAME();
	(void)batch_info;
	(void)priority;
	return OK;
}

int KYTY_SYSV_ABI AcmConvReverbSharedInput(AcmBatchInfo* batch_info, uint32_t block_count, void* in,
                                           uint32_t count, const void* const ir[],
                                           const float* gain, void* const out[]) {
	PRINT_NAME();
	if (block_count == 1) {
		acm_conv_record(in, count, ir, gain, out);
	}
	acm_advance_batch(batch_info, 1024);
	return OK;
}

int KYTY_SYSV_ABI AcmConvReverbSharedIr(AcmBatchInfo* batch_info, uint32_t block_count,
                                        const void* ir, uint32_t count, void* const in[],
                                        const float* gain, void* const out[]) {
	PRINT_NAME();
	(void)block_count;
	(void)ir;
	(void)count;
	(void)in;
	(void)gain;
	(void)out;
	acm_advance_batch(batch_info, 1024);
	return OK;
}

int KYTY_SYSV_ABI AcmFft(AcmBatchInfo* batch_info, int size, int count, int input_format,
                         const void* const input[], int output_format, void* const output[],
                         uint32_t flags) {
	PRINT_NAME();
	acm_fft_execute(size, count, input_format, input, output_format, output, flags);
	acm_advance_batch(batch_info, 256);
	return OK;
}

int KYTY_SYSV_ABI AcmIfft(AcmBatchInfo* batch_info, int size, int count, int input_format,
                          const void* const input[], int output_format, void* const output[],
                          uint32_t flags) {
	PRINT_NAME();
	(void)size;
	(void)count;
	(void)input_format;
	(void)input;
	(void)output_format;
	(void)output;
	(void)flags;
	acm_advance_batch(batch_info, 256);
	return OK;
}

int KYTY_SYSV_ABI AcmPanner(AcmBatchInfo* batch_info, uint32_t in_count, const float* const in[],
                            uint32_t biquad_count, uint32_t biquad_update_count, uint32_t out_count,
                            const void* const parameter[], void* const state[],
                            const float* const out_init[], float* const out[]) {
	PRINT_NAME();
	(void)in_count;
	(void)in;
	(void)biquad_count;
	(void)biquad_update_count;
	(void)out_count;
	(void)parameter;
	(void)state;
	(void)out_init;
	(void)out;
	acm_advance_batch(batch_info, 512);
	return OK;
}

} // namespace Acm

} // namespace Libs::Audio
