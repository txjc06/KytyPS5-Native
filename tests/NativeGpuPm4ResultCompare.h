// Field-by-field comparison of two Pm4TranslateResults, for the tests and the bench that translate the same buffers with
// KYTY_NATIVE_GPU_TRANSLATE_FAST off and on (Pm4Translator::SetTranslateFast) and require the same results. Returns the
// first field that differs, or nullptr when they agree on everything compared: every field the backend reads, the IB and
// the CP shadow resume bit for bit, the stats, the references and buckets, the shaders, the segments with their points,
// writes and waits, the CPU tail and the refusals. Pointers into the buffer being translated (LabelWrite::data) are
// compared by value.

#ifndef KYTY_TESTS_NATIVEGPUPM4RESULTCOMPARE_H_
#define KYTY_TESTS_NATIVEGPUPM4RESULTCOMPARE_H_

#include "graphics/native_gpu/nativePm4.h"

#include <cstring>

namespace Pm4ResultCompare {

using Libs::Graphics::NativeGpu::LabelWrite;
using Libs::Graphics::NativeGpu::Pm4Segment;
using Libs::Graphics::NativeGpu::Pm4TranslateResult;
using Libs::Graphics::NativeGpu::TrackerPoint;
using Libs::Graphics::NativeGpu::WaitCond;

inline bool SameWait(const WaitCond& a, const WaitCond& b) {
	return a.addr == b.addr && a.ref == b.ref && a.mask == b.mask && a.function == b.function && a.wide == b.wide && a.pfp == b.pfp &&
	       a.seen == b.seen && a.unmet == b.unmet && a.own == b.own;
}

inline bool SamePoint(const TrackerPoint& a, const TrackerPoint& b) {
	return a.kind == b.kind && a.dw == b.dw && a.ctx == b.ctx && a.addr == b.addr && a.size == b.size && a.one_addr == b.one_addr &&
	       a.mirror == b.mirror && a.data == b.data && a.prior == b.prior;
}

inline bool SameWrite(const LabelWrite& a, const LabelWrite& b) {
	return a.addr == b.addr && a.value == b.value && a.known == b.known && a.gpu == b.gpu && a.wide == b.wide && a.span_dw == b.span_dw &&
	       a.data == b.data;
}

template <typename T, typename F>
bool SameList(const std::vector<T>& a, const std::vector<T>& b, F same) {
	if (a.size() != b.size()) {
		return false;
	}
	for (size_t i = 0; i < a.size(); i++) {
		if (!same(a[i], b[i])) {
			return false;
		}
	}
	return true;
}

inline bool SameSegment(const Pm4Segment& a, const Pm4Segment& b) {
	return a.begin == b.begin && a.end == b.end && a.held == b.held && SameWait(a.wait, b.wait) && a.barrier_dw == b.barrier_dw &&
	       a.barrier_len == b.barrier_len && a.wait_dw == b.wait_dw && a.wait_len == b.wait_len && SameList(a.points, b.points, SamePoint) &&
	       SameList(a.writes, b.writes, SameWrite) && SameList(a.gpu_waits, b.gpu_waits, SameWait) && a.guards == b.guards &&
	       a.cp_shadow_head == b.cp_shadow_head &&
	       SameList(a.audit_waits, b.audit_waits, [](const Pm4Segment::AuditWait& x, const Pm4Segment::AuditWait& y) {
		       return SameWait(x.wait, y.wait) && x.next_point == y.next_point && x.barrier == y.barrier && x.local == y.local &&
		              x.met == y.met;
	       });
}

inline const char* FirstDifference(const Pm4TranslateResult& a, const Pm4TranslateResult& b) {
	if (a.ok != b.ok) {
		return "ok";
	}
	if (a.unknown_op != b.unknown_op || a.unknown_dw != b.unknown_dw || a.unknown_ops != b.unknown_ops ||
	    a.unknown_detail != b.unknown_detail) {
		return "unknown";
	}
	if (a.ib != b.ib) {
		return "ib";
	}
	static_assert(std::is_trivially_copyable_v<decltype(a.stats)>);
	if (std::memcmp(&a.stats, &b.stats, sizeof(a.stats)) != 0) {
		return "stats";
	}
	if (a.shader_addrs != b.shader_addrs) {
		return "shader_addrs";
	}
	if (a.skipped_uconfig != b.skipped_uconfig) {
		return "skipped_uconfig";
	}
	if (!SameList(a.refs, b.refs, [](const auto& x, const auto& y) { return x == y && x.pointer == y.pointer && x.index == y.index; })) {
		return "refs";
	}
	if (a.ref_buckets != b.ref_buckets) {
		return "ref_buckets";
	}
	if (!SameList(a.render_targets, b.render_targets, [](const auto& x, const auto& y) {
		    return x.addr == y.addr && x.size == y.size && x.draws == y.draws && x.width == y.width && x.height == y.height &&
		           x.info == y.info && x.attrib == y.attrib && x.attrib3 == y.attrib3;
	    })) {
		return "render_targets";
	}
	if (a.inspected.size() != b.inspected.size() || a.draw_log.size() != b.draw_log.size() || a.find_hits.size() != b.find_hits.size() ||
	    a.lod_scans.size() != b.lod_scans.size()) {
		return "diagnostic lists";
	}
	if (a.display_copies != b.display_copies || a.flip_marks != b.flip_marks) {
		return "display copies";
	}
	if (!SameList(a.unmet_waits, b.unmet_waits, [](const auto& x, const auto& y) {
		    return x.addr == y.addr && x.ref == y.ref && x.value == y.value && x.function == y.function && x.dw == y.dw &&
		           x.draws == y.draws && x.dispatches == y.dispatches;
	    })) {
		return "unmet_waits";
	}
	if (a.label_writes != b.label_writes || a.data_writes != b.data_writes || a.gds_dma != b.gds_dma) {
		return "writes";
	}
	if (!SameList(a.segments, b.segments, SameSegment)) {
		return "segments";
	}
	if (a.cpu_tail != b.cpu_tail) {
		return "cpu_tail";
	}
	if (a.cp_shadow != b.cp_shadow || a.cp_shadow_resume != b.cp_shadow_resume) {
		return "cp_shadow";
	}
	if (a.injected != b.injected) {
		return "injected";
	}
	if (!SameList(a.refusals, b.refusals, [](const auto& x, const auto& y) {
		    return x.op == y.op && x.why == y.why && x.count == y.count && x.dw == y.dw && x.last == y.last && x.nd == y.nd && x.d == y.d;
	    })) {
		return "refusals";
	}
	return nullptr;
}

} // namespace Pm4ResultCompare

#endif // KYTY_TESTS_NATIVEGPUPM4RESULTCOMPARE_H_
