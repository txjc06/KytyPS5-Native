#include "graphics/presentation/window/hostInput.h"

#include <SDL3/SDL.h>

#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "libs/controller.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {

namespace {

struct ControlInfo {
	std::string_view name;
	uint32_t         button   = 0;
	Controller::Axis axis     = Controller::Axis::AxisMax;
	bool             positive = false;
	float            touch_x  = 0.0f;

	Controller::Setting setting {};
	bool                gyro          = false;
	bool                touchpad_mode = false;
	bool                drive_mode    = false;
	// Direction of a touch pad swipe along x and y.
	float swipe_x = 0.0f;
	float swipe_y = 0.0f;
};

static constexpr std::array CONTROL_INFO = {
    ControlInfo {"L3", Controller::PAD_BUTTON_L3},
    ControlInfo {"R3", Controller::PAD_BUTTON_R3},
    ControlInfo {"Options", Controller::PAD_BUTTON_OPTIONS},
    ControlInfo {"Up", Controller::PAD_BUTTON_UP},
    ControlInfo {"Right", Controller::PAD_BUTTON_RIGHT},
    ControlInfo {"Down", Controller::PAD_BUTTON_DOWN},
    ControlInfo {"Left", Controller::PAD_BUTTON_LEFT},
    ControlInfo {"L2", Controller::PAD_BUTTON_L2},
    ControlInfo {"R2", Controller::PAD_BUTTON_R2},
    ControlInfo {"L1", Controller::PAD_BUTTON_L1},
    ControlInfo {"R1", Controller::PAD_BUTTON_R1},
    ControlInfo {"Triangle", Controller::PAD_BUTTON_TRIANGLE},
    ControlInfo {"Circle", Controller::PAD_BUTTON_CIRCLE},
    ControlInfo {"Cross", Controller::PAD_BUTTON_CROSS},
    ControlInfo {"Square", Controller::PAD_BUTTON_SQUARE},
    ControlInfo {"TouchPad", Controller::PAD_BUTTON_TOUCH_PAD, Controller::Axis::AxisMax, false,
                 0.25f},
    ControlInfo {"TouchPadRight", Controller::PAD_BUTTON_TOUCH_PAD, Controller::Axis::AxisMax,
                 false, 0.75f},
    ControlInfo {"LeftStickLeft", 0, Controller::Axis::LeftX, false},
    ControlInfo {"LeftStickRight", 0, Controller::Axis::LeftX, true},
    ControlInfo {"LeftStickUp", 0, Controller::Axis::LeftY, false},
    ControlInfo {"LeftStickDown", 0, Controller::Axis::LeftY, true},
    ControlInfo {"RightStickLeft", 0, Controller::Axis::RightX, false},
    ControlInfo {"RightStickRight", 0, Controller::Axis::RightX, true},
    ControlInfo {"RightStickUp", 0, Controller::Axis::RightY, false},
    ControlInfo {"RightStickDown", 0, Controller::Axis::RightY, true},
    ControlInfo {.name = "SpeakerVolume", .setting = Controller::Setting::SpeakerVolume},
    ControlInfo {.name = "VibrationIntensity", .setting = Controller::Setting::VibrationIntensity},
    ControlInfo {.name    = "TriggerEffectIntensity",
                 .setting = Controller::Setting::TriggerEffectIntensity},
    ControlInfo {.name = "GyroToggle", .gyro = true},
    ControlInfo {.name = "TouchPadMode", .touchpad_mode = true},
    ControlInfo {.name = "DriveMode", .drive_mode = true},
    ControlInfo {.name = "TouchPadSwipeUp", .swipe_y = -1.0f},
    ControlInfo {.name = "TouchPadSwipeDown", .swipe_y = 1.0f},
    ControlInfo {.name = "TouchPadSwipeLeft", .swipe_x = -1.0f},
    ControlInfo {.name = "TouchPadSwipeRight", .swipe_x = 1.0f},
};

constexpr std::size_t INVALID_CONTROL = CONTROL_INFO.size();

struct PadSource {
	std::string_view name;
	int              button; // SDL_GamepadButton, or -1 for an analog trigger
};

constexpr std::array PAD_SOURCES = {
    PadSource {"South", SDL_GAMEPAD_BUTTON_SOUTH},
    PadSource {"East", SDL_GAMEPAD_BUTTON_EAST},
    PadSource {"West", SDL_GAMEPAD_BUTTON_WEST},
    PadSource {"North", SDL_GAMEPAD_BUTTON_NORTH},
    PadSource {"Back", SDL_GAMEPAD_BUTTON_BACK},
    PadSource {"Guide", SDL_GAMEPAD_BUTTON_GUIDE},
    PadSource {"Start", SDL_GAMEPAD_BUTTON_START},
    PadSource {"LeftStick", SDL_GAMEPAD_BUTTON_LEFT_STICK},
    PadSource {"RightStick", SDL_GAMEPAD_BUTTON_RIGHT_STICK},
    PadSource {"LeftShoulder", SDL_GAMEPAD_BUTTON_LEFT_SHOULDER},
    PadSource {"RightShoulder", SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER},
    PadSource {"DpadUp", SDL_GAMEPAD_BUTTON_DPAD_UP},
    PadSource {"DpadDown", SDL_GAMEPAD_BUTTON_DPAD_DOWN},
    PadSource {"DpadLeft", SDL_GAMEPAD_BUTTON_DPAD_LEFT},
    PadSource {"DpadRight", SDL_GAMEPAD_BUTTON_DPAD_RIGHT},
    PadSource {"Misc1", SDL_GAMEPAD_BUTTON_MISC1},
    PadSource {"RightPaddle1", SDL_GAMEPAD_BUTTON_RIGHT_PADDLE1},
    PadSource {"LeftPaddle1", SDL_GAMEPAD_BUTTON_LEFT_PADDLE1},
    PadSource {"RightPaddle2", SDL_GAMEPAD_BUTTON_RIGHT_PADDLE2},
    PadSource {"LeftPaddle2", SDL_GAMEPAD_BUTTON_LEFT_PADDLE2},
    PadSource {"Touchpad", SDL_GAMEPAD_BUTTON_TOUCHPAD},
    PadSource {"LeftTrigger", -1},
    PadSource {"RightTrigger", -1},
};

constexpr std::size_t LEFT_TRIGGER_SOURCE  = PAD_SOURCES.size() - 2;
constexpr std::size_t RIGHT_TRIGGER_SOURCE = PAD_SOURCES.size() - 1;
constexpr std::size_t INVALID_SOURCE       = PAD_SOURCES.size();

struct PadDefault {
	std::string_view control;
	std::string_view source;
};

constexpr std::array PAD_DEFAULTS = {
    PadDefault {"Cross", "South"},         PadDefault {"Circle", "East"},
    PadDefault {"Square", "West"},         PadDefault {"Triangle", "North"},
    PadDefault {"Options", "Start"},       PadDefault {"L3", "LeftStick"},
    PadDefault {"R3", "RightStick"},       PadDefault {"L1", "LeftShoulder"},
    PadDefault {"R1", "RightShoulder"},    PadDefault {"L2", "LeftTrigger"},
    PadDefault {"R2", "RightTrigger"},     PadDefault {"Up", "DpadUp"},
    PadDefault {"Down", "DpadDown"},       PadDefault {"Left", "DpadLeft"},
    PadDefault {"Right", "DpadRight"},     PadDefault {"TouchPad", "Touchpad"},
    PadDefault {"GyroToggle", "Back"},
};

constexpr std::string_view PAD_PREFIX = "Pad:";

struct Binding {
	SDL_Keycode key          = SDLK_UNKNOWN;
	uint8_t     mouse_button = 0;
	int8_t      mouse_wheel  = 0; // +1 = WheelUp, -1 = WheelDown
	std::size_t control      = INVALID_CONTROL;
};

constexpr int              MOUSE_POLL_INTERVAL_MS    = 8;
constexpr uint64_t         MOUSE_WHEEL_PULSE_MS      = 60;
constexpr uint64_t         CURSOR_IDLE_HIDE_MS       = 2000;
constexpr double           MOUSE_REF_SPEED_PX_PER_S  = 900.0;
constexpr double           MOUSE_ATTACK_TAU_S        = 0.010;
constexpr double           MOUSE_DECAY_TAU_S         = 0.014;
constexpr double           MOUSE_STOP_SPEED_PX_PER_S = 12.0;
constexpr uint64_t         MOUSE_MAX_STILL_MS        = 40;
constexpr std::string_view MOUSE_SENSITIVITY         = "MouseSensitivity=";
constexpr std::string_view MOUSE_DEADZONE            = "MouseDeadzone=";
constexpr std::string_view MOUSE_EXPONENT            = "MouseExponent=";
constexpr std::string_view MOUSE_AUTO_CAPTURE        = "MouseAutoCapture=";
constexpr std::string_view MOUSE_RAW_CAMERA          = "MouseRawCamera=";
constexpr std::string_view TOUCH_PARTICLE_SKIN       = "TouchParticleSkin=";

struct MouseJoystickState {
	bool     enabled         = false;
	bool     output          = false;
	bool     auto_suppressed = false;
	uint64_t next_poll       = 0;
	uint64_t last_poll       = 0;
	uint64_t still_ms        = 0;
	double   vx              = 0.0;
	double   vy              = 0.0;
};

MouseJoystickState g_mouse;
SDL_Window*        g_mouse_window   = nullptr;
uint64_t           g_cursor_hide_at = 0;
bool               g_drive_mode     = false;

std::mutex        g_raw_mouse_mutex;
double            g_raw_mouse_dx       = 0.0;
double            g_raw_mouse_dy       = 0.0;
std::atomic<bool> g_raw_mouse_enabled  {false};
std::atomic<bool> g_raw_cam_active     {false};
std::atomic<bool> g_auto_drive_pending {false};
std::atomic<bool> g_auto_drive_state   {false};
bool              g_last_auto_vehicle  = false;
bool              g_last_raw_active    = false;

constexpr uint32_t SOURCE_MOUSE_BUTTON_TAG = 0x40000000u;
constexpr uint32_t SOURCE_MOUSE_WHEEL_TAG  = 0x80000000u;
constexpr uint32_t SOURCE_WHEEL_UP         = SOURCE_MOUSE_WHEEL_TAG | 1u;
constexpr uint32_t SOURCE_WHEEL_DOWN       = SOURCE_MOUSE_WHEEL_TAG | 2u;

struct HeldHostSource {
	uint32_t    source_id = 0;
	std::size_t control   = INVALID_CONTROL;
};

std::vector<HeldHostSource> g_held_sources;
std::array<uint64_t, 2>     g_wheel_release_ms {0, 0}; // [0]=WheelUp, [1]=WheelDown

struct GamepadTouchPadState {
	bool     enabled   = false;
	bool     drawing   = false;
	int      id        = -1;
	int      x_axis    = 128;
	int      y_axis    = 128;
	float    x         = 0.5f;
	float    y         = 0.5f;
	uint64_t next_poll = 0;
	uint64_t last_poll = 0;
};

constexpr int   GAMEPAD_TOUCHPAD_POLL_MS = 8;
constexpr int   GAMEPAD_TOUCHPAD_DEADZONE = 18;
constexpr float GAMEPAD_TOUCHPAD_SPEED    = 0.8f;

HostInputTouchPadVisualState                 g_mouse_touchpad;
GamepadTouchPadState                         g_gamepad_touchpad;
std::mutex                                   g_touchpad_mutex;
std::unordered_map<int, std::array<bool, 2>> g_pad_trigger_pressed;

constexpr float TOUCHPAD_SWIPE_MS      = 200.0f;
constexpr int   TOUCHPAD_SWIPE_POLL_MS = 8;

// The control of the touch pad swipe in progress and its start time.
std::size_t g_swipe_control  = INVALID_CONTROL;
uint64_t    g_swipe_start_ms = 0;

std::size_t ControlFromName(std::string_view name) {
	const auto info = std::find_if(CONTROL_INFO.begin(), CONTROL_INFO.end(),
	                               [name](const auto& item) { return item.name == name; });
	return static_cast<std::size_t>(std::distance(CONTROL_INFO.begin(), info));
}

SDL_Keycode NormalizeKey(SDL_Keycode key) {
	switch (key) {
		case SDLK_RSHIFT: return SDLK_LSHIFT;
		case SDLK_RCTRL: return SDLK_LCTRL;
		case SDLK_RALT: return SDLK_LALT;
		case SDLK_RGUI: return SDLK_LGUI;
		default: return key;
	}
}

uint8_t MouseButtonFromName(std::string_view name) {
	static constexpr std::array buttons = {
	    std::pair {std::string_view("Mouse:Left"), uint8_t {SDL_BUTTON_LEFT}},
	    std::pair {std::string_view("Mouse:Middle"), uint8_t {SDL_BUTTON_MIDDLE}},
	    std::pair {std::string_view("Mouse:Right"), uint8_t {SDL_BUTTON_RIGHT}},
	    std::pair {std::string_view("Mouse:X1"), uint8_t {SDL_BUTTON_X1}},
	    std::pair {std::string_view("Mouse:X2"), uint8_t {SDL_BUTTON_X2}},
	};

	const auto button = std::find_if(buttons.begin(), buttons.end(),
	                                 [name](const auto& item) { return item.first == name; });
	return button != buttons.end() ? button->second : 0;
}

int8_t MouseWheelFromName(std::string_view name) {
	if (name == "Mouse:WheelUp") {
		return 1;
	}
	if (name == "Mouse:WheelDown") {
		return -1;
	}
	return 0;
}

bool Conflicts(const Binding& first, const Binding& second) {
	// Multiple distinct host inputs may map to the same DualSense control; only replace when the
	// same physical host input is bound twice.
	return (first.key != SDLK_UNKNOWN && first.key == second.key) ||
	       (first.mouse_button != 0 && first.mouse_button == second.mouse_button) ||
	       (first.mouse_wheel != 0 && first.mouse_wheel == second.mouse_wheel);
}

class InputMap {
public:
	InputMap() {
		for (const auto& value: Config::GetKeymap()) {
			const std::string_view entry = value;
			if (entry == "Keyboard=Disabled") {
				m_custom = true;
				continue;
			}
			if (entry == "Pad=Disabled") {
				m_custom_pad = true;
				continue;
			}
			if (entry.starts_with(MOUSE_SENSITIVITY)) {
				const float sensitivity =
				    std::strtof(value.c_str() + MOUSE_SENSITIVITY.size(), nullptr);
				m_mouse_sensitivity =
				    std::clamp(std::isfinite(sensitivity) ? sensitivity : 1.0f, 0.1f, 5.0f);
				continue;
			}
			if (entry.starts_with(MOUSE_DEADZONE)) {
				const float deadzone =
				    std::strtof(value.c_str() + MOUSE_DEADZONE.size(), nullptr);
				m_mouse_deadzone =
				    std::clamp(std::isfinite(deadzone) ? deadzone : 22.0f, 0.0f, 64.0f);
				continue;
			}
			if (entry.starts_with(MOUSE_EXPONENT)) {
				const float exponent =
				    std::strtof(value.c_str() + MOUSE_EXPONENT.size(), nullptr);
				m_mouse_exponent =
				    std::clamp(std::isfinite(exponent) ? exponent : 0.75f, 0.3f, 2.0f);
				continue;
			}
			if (entry.starts_with(MOUSE_AUTO_CAPTURE)) {
				const auto flag = entry.substr(MOUSE_AUTO_CAPTURE.size());
				m_mouse_auto_capture = (flag == "1" || flag == "true" || flag == "on");
				continue;
			}
			if (entry.starts_with(MOUSE_RAW_CAMERA)) {
				const auto flag = entry.substr(MOUSE_RAW_CAMERA.size());
				m_mouse_raw_camera = (flag == "1" || flag == "true" || flag == "on");
				continue;
			}
			if (entry.starts_with(TOUCH_PARTICLE_SKIN) || entry.starts_with("TouchCursorImage=")) {
				continue;
			}
			if (entry.starts_with(PAD_PREFIX)) {
				AddPadEntry(entry.substr(PAD_PREFIX.size()), value);
				continue;
			}
			const auto split = entry.find('=');

			Binding binding;
			if (split != std::string_view::npos) {
				binding.control       = ControlFromName(entry.substr(0, split));
				const auto host_input = entry.substr(split + 1);
				binding.mouse_button  = MouseButtonFromName(host_input);
				if (binding.mouse_button == 0) {
					binding.mouse_wheel = MouseWheelFromName(host_input);
				}
				if (binding.mouse_button == 0 && binding.mouse_wheel == 0) {
					binding.key = NormalizeKey(SDL_GetKeyFromName(std::string(host_input).c_str()));
				}
			}

			const bool reserved = binding.key == SDLK_ESCAPE || binding.key == SDLK_F1 ||
			                      binding.key == SDLK_F2 || binding.key == SDLK_F7 ||
			                      binding.key == SDLK_F8 || binding.key == SDLK_F11;
			if (binding.control == INVALID_CONTROL || reserved ||
			    (binding.key == SDLK_UNKNOWN && binding.mouse_button == 0 &&
			     binding.mouse_wheel == 0)) {
				EXIT("Invalid input mapping: %s\n", value.c_str());
			}
			Add(binding);
		}
		if (!m_custom_pad) {
			for (const auto& item: PAD_DEFAULTS) {
				AssignPad(ControlFromName(item.control), SourceFromName(item.source));
			}
		}
	}
	[[nodiscard]] bool  Custom() const { return m_custom; }
	[[nodiscard]] float MouseSensitivity() const { return m_mouse_sensitivity; }
	[[nodiscard]] float MouseDeadzone() const { return m_mouse_deadzone; }
	[[nodiscard]] float MouseExponent() const { return m_mouse_exponent; }
	[[nodiscard]] bool  MouseAutoCapture() const { return m_mouse_auto_capture; }
	[[nodiscard]] bool  MouseRawCamera() const { return m_mouse_raw_camera; }

	[[nodiscard]] std::size_t PadControl(std::size_t source) const {
		return source < m_pad_controls.size() ? m_pad_controls[source] : INVALID_CONTROL;
	}

	static std::size_t SourceFromButton(int button) {
		const auto item = std::find_if(PAD_SOURCES.begin(), PAD_SOURCES.end(),
		                               [button](const auto& s) { return s.button == button; });
		return static_cast<std::size_t>(std::distance(PAD_SOURCES.begin(), item));
	}

	[[nodiscard]] std::size_t FindKey(int key_code) const {
		key_code = NormalizeKey(static_cast<SDL_Keycode>(key_code));
		const auto binding =
		    std::find_if(m_bindings.begin(), m_bindings.end(),
		                 [key_code](const auto& item) { return item.key == key_code; });
		return binding != m_bindings.end() ? binding->control : INVALID_CONTROL;
	}

	[[nodiscard]] std::size_t FindMouseButton(uint8_t mouse_button) const {
		const auto binding = std::find_if(
		    m_bindings.begin(), m_bindings.end(),
		    [mouse_button](const auto& item) { return item.mouse_button == mouse_button; });
		return binding != m_bindings.end() ? binding->control : INVALID_CONTROL;
	}

	[[nodiscard]] std::size_t FindMouseWheel(int8_t dir) const {
		const auto binding = std::find_if(
		    m_bindings.begin(), m_bindings.end(),
		    [dir](const auto& item) { return item.mouse_wheel == dir; });
		return binding != m_bindings.end() ? binding->control : INVALID_CONTROL;
	}

private:
	static std::size_t SourceFromName(std::string_view name) {
		const auto item = std::find_if(PAD_SOURCES.begin(), PAD_SOURCES.end(),
		                               [name](const auto& s) { return s.name == name; });
		return static_cast<std::size_t>(std::distance(PAD_SOURCES.begin(), item));
	}

	void AssignPad(std::size_t control, std::size_t source) {
		for (auto& existing: m_pad_controls) {
			if (existing == control) {
				existing = INVALID_CONTROL;
			}
		}
		m_pad_controls[source] = control;
	}

	void AddPadEntry(std::string_view entry, const std::string& original) {
		const auto split   = entry.find('=');
		const auto control = split != std::string_view::npos ? ControlFromName(entry.substr(0, split))
		                                                     : INVALID_CONTROL;
		const auto source  = split != std::string_view::npos ? SourceFromName(entry.substr(split + 1))
		                                                     : INVALID_SOURCE;
		if (control == INVALID_CONTROL || source == INVALID_SOURCE) {
			EXIT("Invalid input mapping: %s\n", original.c_str());
		}
		const auto& info = CONTROL_INFO[control];
		if ((info.button == 0 && !info.gyro && info.axis != Controller::Axis::AxisMax) ||
		    info.drive_mode || info.swipe_x != 0.0f || info.swipe_y != 0.0f) {
			EXIT("Invalid input mapping: %s\n", original.c_str());
		}
		m_custom_pad = true;
		AssignPad(control, source);
	}
	void Add(const Binding& binding) {
		m_custom = true;
		std::erase_if(m_bindings, [&](const Binding& existing) { return Conflicts(existing, binding); });
		m_bindings.push_back(binding);
	}

	std::vector<Binding> m_bindings;
	std::array<std::size_t, PAD_SOURCES.size()> m_pad_controls = [] {
		std::array<std::size_t, PAD_SOURCES.size()> a {};
		a.fill(INVALID_CONTROL);
		return a;
	}();
	bool  m_custom             = false;
	bool  m_custom_pad         = false;
	float m_mouse_sensitivity  = 1.0f;
	float m_mouse_deadzone     = 22.0f;
	float m_mouse_exponent     = 0.75f;
	bool  m_mouse_auto_capture = false;
	bool  m_mouse_raw_camera   = false;
};

const InputMap& GetInputMap() {
	static const InputMap map;
	return map;
}

void SetButton(uint32_t button, bool down, int id = Controller::HOST_INPUT_CONTROLLER_ID) {
	if (button == Controller::PAD_BUTTON_L2) {
		Controller::SetAxis(id, Controller::Axis::TriggerLeft, down ? 255 : 0);
	} else if (button == Controller::PAD_BUTTON_R2) {
		Controller::SetAxis(id, Controller::Axis::TriggerRight, down ? 255 : 0);
	} else if (button != 0) {
		Controller::SetButton(id, button, down);
	}
}

void SetTouchPad(float x, bool down) {
	Controller::SetTouchPad(Controller::HOST_INPUT_CONTROLLER_ID, 0, down, x, 0.5f);
}

void SetSwipeTouchPad(bool down, float x, float y) {
	Controller::SetTouchPad(Controller::HOST_INPUT_CONTROLLER_ID, 1, down, x, y);
}

// Moves the swipe finger across 60% of the pad without clicking it, then lifts it.
int PollTouchPadSwipe(uint64_t now_ms) {
	if (g_swipe_control == INVALID_CONTROL) {
		return -1;
	}
	const auto& info     = CONTROL_INFO[g_swipe_control];
	const float progress = static_cast<float>(now_ms - g_swipe_start_ms) / TOUCHPAD_SWIPE_MS;
	const float offset   = 0.6f * progress - 0.3f;
	const bool  down     = progress <= 1.0f;
	Controller::SetTouchPad(Controller::HOST_INPUT_CONTROLLER_ID, 1, down,
	                        0.5f + info.swipe_x * offset, 0.5f + info.swipe_y * offset, false);
	if (down) {
		return TOUCHPAD_SWIPE_POLL_MS;
	}
	g_swipe_control = INVALID_CONTROL;
	return -1;
}

void RecordMouseTouchPadPosition(float x, float y) {
	int width  = 0;
	int height = 0;
	if (g_mouse_window != nullptr) {
		SDL_GetWindowSize(g_mouse_window, &width, &height);
	}
	if (width > 0 && height > 0) {
		x = std::clamp(x / static_cast<float>(width), 0.0f, 1.0f);
		y = std::clamp(y / static_cast<float>(height), 0.0f, 1.0f);
	} else {
		x = 0.5f;
		y = 0.5f;
	}

	std::scoped_lock lock(g_touchpad_mutex);
	if (!g_mouse_touchpad.enabled) {
		return;
	}
	g_mouse_touchpad.x              = x;
	g_mouse_touchpad.y              = y;
	g_mouse_touchpad.position_valid = true;
	g_mouse_touchpad.revision++;
}

bool TouchPadModeActive() {
	std::scoped_lock lock(g_touchpad_mutex);
	return g_mouse_touchpad.enabled || g_gamepad_touchpad.enabled;
}

struct AxisKeys {
	bool negative = false;
	bool positive = false;
};

// Held stick keys of the LeftX, LeftY, RightX and RightY axes.
std::array<AxisKeys, 4> g_axis_keys;

void SetStickKey(Controller::Axis axis, bool positive, bool down) {
	auto& keys = g_axis_keys[static_cast<std::size_t>(axis)];
	if (positive) {
		keys.positive = down;
	} else {
		keys.negative = down;
	}
	int value = 128;
	if (keys.negative && !keys.positive) {
		value = 0;
	} else if (keys.positive && !keys.negative) {
		value = 255;
	}
	Controller::SetAxis(Controller::HOST_INPUT_CONTROLLER_ID, axis, value);
}

void CycleSettingOnPress(Controller::Setting setting, bool down) {
	if (down) {
		Controller::CycleSetting(setting);
	}
}

bool IsDriveModeSource(uint32_t source_id) {
	return source_id == static_cast<uint32_t>(SDLK_W) ||
	       source_id == static_cast<uint32_t>(SDLK_S) ||
	       source_id == static_cast<uint32_t>(SDLK_LSHIFT) ||
	       source_id == static_cast<uint32_t>(SDLK_LCTRL) ||
	       source_id == (SOURCE_MOUSE_BUTTON_TAG | SDL_BUTTON_LEFT);
}

std::size_t DriveModeOverrideKey(int key_code) {
	switch (NormalizeKey(static_cast<SDL_Keycode>(key_code))) {
		case SDLK_W: return ControlFromName("R2");
		case SDLK_S: return ControlFromName("L2");
		case SDLK_LSHIFT: return ControlFromName("LeftStickUp");
		case SDLK_LCTRL: return ControlFromName("LeftStickDown");
		default: return INVALID_CONTROL;
	}
}

std::size_t DriveModeOverrideMouseButton(uint8_t mouse_button) {
	return mouse_button == SDL_BUTTON_LEFT ? ControlFromName("L1") : INVALID_CONTROL;
}

bool ControlIsHeld(std::size_t control) {
	return std::any_of(g_held_sources.begin(), g_held_sources.end(),
	                   [control](const HeldHostSource& h) { return h.control == control; });
}

void SetControl(std::size_t control, bool down);

void ReleaseHostSource(uint32_t source_id) {
	const auto it = std::find_if(g_held_sources.begin(), g_held_sources.end(),
	                             [source_id](const HeldHostSource& h) { return h.source_id == source_id; });
	if (it == g_held_sources.end()) {
		return;
	}
	const std::size_t control = it->control;
	g_held_sources.erase(it);
	if (!ControlIsHeld(control)) {
		SetControl(control, false);
	}
}

void ApplyHostSource(uint32_t source_id, std::size_t control, bool down) {
	if (!down) {
		ReleaseHostSource(source_id);
		return;
	}
	if (control == INVALID_CONTROL) {
		return;
	}
	const auto& info = CONTROL_INFO[control];
	const bool  is_held_state = info.button != 0 || info.axis != Controller::Axis::AxisMax;
	if (!is_held_state) {
		SetControl(control, true);
		return;
	}
	const auto it = std::find_if(g_held_sources.begin(), g_held_sources.end(),
	                             [source_id](const HeldHostSource& h) { return h.source_id == source_id; });
	if (it != g_held_sources.end()) {
		if (it->control == control) {
			return;
		}
		ReleaseHostSource(source_id);
	}
	const bool was_held = ControlIsHeld(control);
	g_held_sources.push_back({source_id, control});
	if (!was_held) {
		SetControl(control, true);
	}
}

void ReleaseAllHostInputs() {
	while (!g_held_sources.empty()) {
		ReleaseHostSource(g_held_sources.back().source_id);
	}
	g_wheel_release_ms = {0, 0};
}

void SetDriveMode(bool enabled) {
	if (g_drive_mode == enabled) {
		return;
	}
	// Release only the keys/buttons whose role changes between on-foot and driving so steering
	// stays smooth and no trigger/weapon sticks across the transition.
	std::vector<uint32_t> to_release;
	for (const auto& h: g_held_sources) {
		if (IsDriveModeSource(h.source_id)) {
			to_release.push_back(h.source_id);
		}
	}
	for (uint32_t sid: to_release) {
		ReleaseHostSource(sid);
	}
	g_drive_mode = enabled;
	LOGF("Drive mode (W/S=R2/L2, LMB=L1): %s\n", g_drive_mode ? "enabled" : "disabled");
}

void ToggleDriveMode() {
	SetDriveMode(!g_drive_mode);
}

void SetControl(std::size_t control, bool down) {
	if (control == INVALID_CONTROL) {
		return;
	}

	const auto& info = CONTROL_INFO[control];
	if (info.button == Controller::PAD_BUTTON_TOUCH_PAD) {
		SetTouchPad(info.touch_x, down);
		return;
	}
	if (info.button != 0) {
		SetButton(info.button, down);
		return;
	}
	if (info.gyro) {
		if (down) {
			Controller::ToggleGyroEmulation(Controller::HOST_INPUT_CONTROLLER_ID);
		}
		return;
	}
	if (info.touchpad_mode) {
		if (down) {
			HostInputToggleTouchPadMode();
		}
		return;
	}
	if (info.drive_mode) {
		if (down) {
			ToggleDriveMode();
		}
		return;
	}
	if (info.swipe_x != 0.0f || info.swipe_y != 0.0f) {
		if (down) {
			// A new swipe starts a new touch.
			if (g_swipe_control != INVALID_CONTROL) {
				Controller::SetTouchPad(Controller::HOST_INPUT_CONTROLLER_ID, 1, false, 0.5f, 0.5f,
				                        false);
			}
			g_swipe_control  = control;
			g_swipe_start_ms = SDL_GetTicks();
		}
		return;
	}
	if (info.axis == Controller::Axis::AxisMax) {
		CycleSettingOnPress(info.setting, down);
		return;
	}
	SetStickKey(info.axis, info.positive, down);
}

void DefaultKeyboardInput(int key_code, bool down) {
	switch (NormalizeKey(static_cast<SDL_Keycode>(key_code))) {
		case SDLK_BACKSPACE: SetTouchPad(0.25f, down); return;
		case SDLK_F6:
			if (down) {
				HostInputToggleTouchPadMode();
			}
			return;
		case SDLK_TAB: SetTouchPad(0.75f, down); return;
		case SDLK_1: CycleSettingOnPress(Controller::Setting::SpeakerVolume, down); return;
		case SDLK_2: CycleSettingOnPress(Controller::Setting::VibrationIntensity, down); return;
		case SDLK_3: CycleSettingOnPress(Controller::Setting::TriggerEffectIntensity, down); return;
		case SDLK_A: SetStickKey(Controller::Axis::LeftX, false, down); return;
		case SDLK_D: SetStickKey(Controller::Axis::LeftX, true, down); return;
		case SDLK_W: SetStickKey(Controller::Axis::LeftY, false, down); return;
		case SDLK_S: SetStickKey(Controller::Axis::LeftY, true, down); return;
		case SDLK_F: SetStickKey(Controller::Axis::RightX, false, down); return;
		case SDLK_H: SetStickKey(Controller::Axis::RightX, true, down); return;
		case SDLK_T: SetStickKey(Controller::Axis::RightY, false, down); return;
		case SDLK_G: SetStickKey(Controller::Axis::RightY, true, down); return;
		case SDLK_UP: SetButton(Controller::PAD_BUTTON_UP, down); return;
		case SDLK_LEFT: SetButton(Controller::PAD_BUTTON_LEFT, down); return;
		case SDLK_DOWN: SetButton(Controller::PAD_BUTTON_DOWN, down); return;
		case SDLK_RIGHT: SetButton(Controller::PAD_BUTTON_RIGHT, down); return;
		case SDLK_J: SetButton(Controller::PAD_BUTTON_CROSS, down); return;
		case SDLK_I: SetButton(Controller::PAD_BUTTON_TRIANGLE, down); return;
		case SDLK_K: SetButton(Controller::PAD_BUTTON_SQUARE, down); return;
		case SDLK_L: SetButton(Controller::PAD_BUTTON_CIRCLE, down); return;
		case SDLK_Q: SetButton(Controller::PAD_BUTTON_L1, down); return;
		case SDLK_E: SetButton(Controller::PAD_BUTTON_R1, down); return;
		case SDLK_Z: SetButton(Controller::PAD_BUTTON_L2, down); return;
		case SDLK_C: SetButton(Controller::PAD_BUTTON_R2, down); return;
		case SDLK_LSHIFT: SetButton(Controller::PAD_BUTTON_L3, down); return;
		case SDLK_LCTRL: SetButton(Controller::PAD_BUTTON_R3, down); return;
		case SDLK_RETURN:
		case SDLK_RETURN2: SetButton(Controller::PAD_BUTTON_OPTIONS, down); return;
		default: return;
	}
}

std::array<int, 2> MapMouseVelocityToStick(double vx, double vy, double sensitivity,
                                           double deadzone, double exponent) {
	const double speed = std::hypot(vx, vy);
	if (speed < MOUSE_STOP_SPEED_PX_PER_S) {
		return {128, 128};
	}
	const double norm   = std::clamp((speed * sensitivity) / MOUSE_REF_SPEED_PX_PER_S, 0.0, 1.0);
	const double curved = std::pow(norm, exponent);
	const double dz     = std::clamp(deadzone, 0.0, 64.0);
	const double mag    = dz + curved * (127.0 - dz);
	const double scale  = mag / speed;
	const auto   axis   = [scale](double v) {
        return std::clamp(128 + static_cast<int>(std::lround(v * scale)), 0, 255);
	};
	return {axis(vx), axis(vy)};
}

void ClearRawMouseDelta() {
	std::scoped_lock lock(g_raw_mouse_mutex);
	g_raw_mouse_dx = 0.0;
	g_raw_mouse_dy = 0.0;
}

void ResetMouseMotion() {
	g_mouse.next_poll = 0;
	g_mouse.last_poll = 0;
	g_mouse.still_ms  = 0;
	g_mouse.vx        = 0.0;
	g_mouse.vy        = 0.0;
	ClearRawMouseDelta();
}

void CenterMouseStick() {
	if (!g_mouse.output) {
		return;
	}
	Controller::SetRightStick(Controller::HOST_INPUT_CONTROLLER_ID, 128, 128);
	g_mouse.output = false;
}

void StepMouseJoystick(float delta_x, float delta_y, uint64_t elapsed_ms, double sensitivity,
                       double deadzone, double exponent) {
	const double dt = std::clamp(static_cast<double>(elapsed_ms) * 0.001, 0.004, 0.050);
	if (delta_x != 0.0f || delta_y != 0.0f) {
		g_mouse.still_ms      = 0;
		const double inst_vx  = static_cast<double>(delta_x) / dt;
		const double inst_vy  = static_cast<double>(delta_y) / dt;
		// Snap opposing axis component on sharp reversals so back-and-forth aiming has zero lag.
		if (inst_vx * g_mouse.vx < 0.0) {
			g_mouse.vx = 0.0;
		}
		if (inst_vy * g_mouse.vy < 0.0) {
			g_mouse.vy = 0.0;
		}
		const double inst_speed = std::hypot(inst_vx, inst_vy);
		const double cur_speed  = std::hypot(g_mouse.vx, g_mouse.vy);
		const double tau        = inst_speed >= cur_speed ? MOUSE_ATTACK_TAU_S : MOUSE_DECAY_TAU_S;
		const double alpha      = 1.0 - std::exp(-dt / tau);
		g_mouse.vx += (inst_vx - g_mouse.vx) * alpha;
		g_mouse.vy += (inst_vy - g_mouse.vy) * alpha;
	} else {
		g_mouse.still_ms += elapsed_ms;
		if (g_mouse.still_ms >= MOUSE_MAX_STILL_MS) {
			g_mouse.vx = 0.0;
			g_mouse.vy = 0.0;
		} else {
			const double decay = std::exp(-dt / MOUSE_DECAY_TAU_S);
			g_mouse.vx *= decay;
			g_mouse.vy *= decay;
		}
	}

	const auto stick = MapMouseVelocityToStick(g_mouse.vx, g_mouse.vy, sensitivity, deadzone, exponent);
	if (stick[0] == 128 && stick[1] == 128) {
		g_mouse.vx = 0.0;
		g_mouse.vy = 0.0;
		CenterMouseStick();
	} else {
		Controller::SetRightStick(Controller::HOST_INPUT_CONTROLLER_ID, stick[0], stick[1]);
		g_mouse.output = true;
	}
}

bool SetRelativeMouseMode(bool enabled) {
	if (SDL_SetWindowRelativeMouseMode(g_mouse_window, enabled)) {
		return true;
	}
	LOGF("Mouse-to-joystick relative mode failed: %s\n", SDL_GetError());
	return false;
}

int PollMouse(uint64_t now_ms) {
	if (now_ms < g_mouse.next_poll) {
		return static_cast<int>(g_mouse.next_poll - now_ms);
	}
	const uint64_t elapsed_ms = (g_mouse.last_poll == 0 || now_ms <= g_mouse.last_poll)
	                                ? static_cast<uint64_t>(MOUSE_POLL_INTERVAL_MS)
	                                : std::min<uint64_t>(now_ms - g_mouse.last_poll, 50u);
	g_mouse.last_poll = now_ms;
	g_mouse.next_poll = now_ms + MOUSE_POLL_INTERVAL_MS;

	float delta_x = 0;
	float delta_y = 0;
	SDL_GetRelativeMouseState(&delta_x, &delta_y);
	const auto& map = GetInputMap();
	StepMouseJoystick(delta_x, delta_y, elapsed_ms, map.MouseSensitivity(), map.MouseDeadzone(),
	                  map.MouseExponent());
	return MOUSE_POLL_INTERVAL_MS;
}

int PollMouseWheel(uint64_t now_ms) {
	int next_wait = -1;
	constexpr std::array<uint32_t, 2> kSources = {SOURCE_WHEEL_UP, SOURCE_WHEEL_DOWN};
	for (std::size_t i = 0; i < 2; i++) {
		const uint64_t deadline = g_wheel_release_ms[i];
		if (deadline == 0) {
			continue;
		}
		if (now_ms >= deadline) {
			g_wheel_release_ms[i] = 0;
			ReleaseHostSource(kSources[i]);
		} else {
			const int rem = static_cast<int>(deadline - now_ms);
			next_wait     = next_wait < 0 ? rem : std::min(next_wait, rem);
		}
	}
	return next_wait;
}

bool IsCursorActivity(const SDL_Event& event) {
	SDL_MouseID which;
	switch (event.type) {
		case SDL_EVENT_MOUSE_MOTION:
			if (event.motion.xrel == 0.0f && event.motion.yrel == 0.0f) {
				return false;
			}
			which = event.motion.which;
			break;
		case SDL_EVENT_MOUSE_BUTTON_DOWN:
		case SDL_EVENT_MOUSE_BUTTON_UP: which = event.button.which; break;
		case SDL_EVENT_MOUSE_WHEEL: which = event.wheel.which; break;
		default: return false;
	}
	return which != SDL_TOUCH_MOUSEID && which != SDL_PEN_MOUSEID;
}

std::array<int, 2> GamepadLeftStick(int id) {
	auto* pad = SDL_GetGamepadFromID(id);
	if (pad == nullptr) {
		return {128, 128};
	}
	const auto value = [pad](SDL_GamepadAxis axis) {
		return Controller::controller_get_axis(SDL_JOYSTICK_AXIS_MIN, SDL_JOYSTICK_AXIS_MAX,
		                                       SDL_GetGamepadAxis(pad, axis));
	};
	return {value(SDL_GAMEPAD_AXIS_LEFTX), value(SDL_GAMEPAD_AXIS_LEFTY)};
}

void ApplyPadControl(int id, std::size_t control, std::size_t source, bool down) {
	if (control == INVALID_CONTROL) {
		return;
	}
	const auto& info = CONTROL_INFO[control];
	if (info.gyro) {
		if (down) {
			Controller::ToggleGyroEmulation(id);
		}
	} else if (info.touchpad_mode) {
		if (down) {
			HostInputToggleGamepadTouchPad(id);
		}
	} else if (info.button == Controller::PAD_BUTTON_CROSS && HostInputGamepadDrawButton(id, down)) {
		return;
	} else if (info.button == Controller::PAD_BUTTON_TOUCH_PAD) {
		// Real touchpads report their own finger position; other inputs emulate a click.
		if (PAD_SOURCES[source].button != SDL_GAMEPAD_BUTTON_TOUCHPAD) {
			Controller::SetTouchPad(id, 0, down, info.touch_x, 0.5f);
		}
		Controller::SetButton(id, Controller::PAD_BUTTON_TOUCH_PAD, down);
	} else if (info.button != 0) {
		SetButton(info.button, down, id);
	} else if (info.axis == Controller::Axis::AxisMax) {
		CycleSettingOnPress(info.setting, down);
	}
}

int PollGamepadTouchPad(uint64_t now_ms) {
	float x       = 0;
	float y       = 0;
	int   id      = -1;
	bool  drawing = false;
	{
		std::scoped_lock lock(g_touchpad_mutex);
		if (!g_gamepad_touchpad.enabled) {
			return -1;
		}
		if (now_ms < g_gamepad_touchpad.next_poll) {
			return static_cast<int>(g_gamepad_touchpad.next_poll - now_ms);
		}

		const float dt = g_gamepad_touchpad.last_poll == 0 || now_ms <= g_gamepad_touchpad.last_poll
		                     ? 0.008f
		                     : std::min(static_cast<float>(now_ms - g_gamepad_touchpad.last_poll) *
		                                    0.001f,
		                                0.05f);
		g_gamepad_touchpad.last_poll = now_ms;
		g_gamepad_touchpad.next_poll = now_ms + GAMEPAD_TOUCHPAD_POLL_MS;
		const auto velocity          = [](int axis) {
            const int offset = axis - 128;
            if (std::abs(offset) <= GAMEPAD_TOUCHPAD_DEADZONE) {
                return 0.0f;
            }
            const int adjusted =
                offset > 0 ? offset - GAMEPAD_TOUCHPAD_DEADZONE : offset + GAMEPAD_TOUCHPAD_DEADZONE;
            return static_cast<float>(adjusted) / static_cast<float>(127 - GAMEPAD_TOUCHPAD_DEADZONE);
		};
		const float old_x = g_gamepad_touchpad.x;
		const float old_y = g_gamepad_touchpad.y;
		g_gamepad_touchpad.x = std::clamp(
		    old_x + velocity(g_gamepad_touchpad.x_axis) * GAMEPAD_TOUCHPAD_SPEED * dt, 0.0f, 1.0f);
		g_gamepad_touchpad.y = std::clamp(
		    old_y + velocity(g_gamepad_touchpad.y_axis) * GAMEPAD_TOUCHPAD_SPEED * dt, 0.0f, 1.0f);
		if (old_x != g_gamepad_touchpad.x || old_y != g_gamepad_touchpad.y) {
			g_mouse_touchpad.revision++;
		}
		id      = g_gamepad_touchpad.id;
		x       = g_gamepad_touchpad.x;
		y       = g_gamepad_touchpad.y;
		drawing = g_gamepad_touchpad.drawing;
	}
	if (drawing) {
		Controller::SetTouchPad(id, 1, true, x, y);
	}
	return GAMEPAD_TOUCHPAD_POLL_MS;
}

} // namespace

void HostInputPadButton(int id, int button, bool down) {
	const auto  source = InputMap::SourceFromButton(button);
	const auto& map    = GetInputMap();
	ApplyPadControl(id, map.PadControl(source), source, down);
}

void HostInputPadTrigger(int id, bool left, int value) {
	const auto  source     = left ? LEFT_TRIGGER_SOURCE : RIGHT_TRIGGER_SOURCE;
	const auto  control    = GetInputMap().PadControl(source);
	if (control == INVALID_CONTROL) {
		return;
	}
	const auto& info = CONTROL_INFO[control];
	if (info.button == Controller::PAD_BUTTON_L2) {
		Controller::SetAxis(id, Controller::Axis::TriggerLeft, value);
	} else if (info.button == Controller::PAD_BUTTON_R2) {
		Controller::SetAxis(id, Controller::Axis::TriggerRight, value);
	} else {
		auto& state = g_pad_trigger_pressed[id][left ? 0 : 1];
		const bool down = state ? value > 32 : value > 96;
		if (down != state) {
			state = down;
			ApplyPadControl(id, control, source, down);
		}
	}
}

void HostInputDisconnectGamepad(int id) {
	g_pad_trigger_pressed.erase(id);
	HostInputDisconnectGamepadTouchPad(id);
}

void HostInputInit(SDL_Window* window) {
	GetInputMap();
	g_mouse_window = window;
	if (Config::HideCursorEnabled()) {
		g_cursor_hide_at = SDL_GetTicks() + CURSOR_IDLE_HIDE_MS;
	}
}

void HostInputShutdown() {
	ReleaseAllHostInputs();
	g_drive_mode        = false;
	g_last_auto_vehicle = false;
	g_last_raw_active   = false;
	g_raw_mouse_enabled.store(false, std::memory_order_release);
	g_raw_cam_active.store(false, std::memory_order_release);
	g_auto_drive_pending.store(false, std::memory_order_release);
	g_auto_drive_state.store(false, std::memory_order_release);
	ClearRawMouseDelta();
	g_pad_trigger_pressed.clear();
	HostInputSetTouchPadMode(false);
	int gamepad_touch_id = -1;
	{
		std::scoped_lock lock(g_touchpad_mutex);
		gamepad_touch_id = g_gamepad_touchpad.enabled ? g_gamepad_touchpad.id : -1;
	}
	if (gamepad_touch_id >= 0) {
		HostInputDisconnectGamepadTouchPad(gamepad_touch_id);
	}
	if (g_mouse.enabled) {
		SetRelativeMouseMode(false);
		CenterMouseStick();
		g_mouse = {};
	} else {
		g_mouse = {};
	}
	g_mouse_window   = nullptr;
	g_cursor_hide_at = 0;
	if (Config::HideCursorEnabled()) {
		SDL_ShowCursor();
	}
}

void HostInputKey(int key_code, bool down) {
	const auto& map = GetInputMap();
	if (map.Custom()) {
		const SDL_Keycode norm      = NormalizeKey(static_cast<SDL_Keycode>(key_code));
		const uint32_t    source_id = static_cast<uint32_t>(norm);
		if (!down) {
			ReleaseHostSource(source_id);
			return;
		}
		std::size_t control = g_drive_mode ? DriveModeOverrideKey(key_code) : INVALID_CONTROL;
		if (control == INVALID_CONTROL) {
			control = map.FindKey(key_code);
		}
		ApplyHostSource(source_id, control, true);
	} else {
		DefaultKeyboardInput(key_code, down);
	}
}

void HostInputMouseButton(uint8_t mouse_button, bool down) {
	const auto& map = GetInputMap();
	if (map.Custom() && mouse_button != 0) {
		const uint32_t source_id = SOURCE_MOUSE_BUTTON_TAG | static_cast<uint32_t>(mouse_button);
		if (!down) {
			ReleaseHostSource(source_id);
			return;
		}
		std::size_t control = g_drive_mode ? DriveModeOverrideMouseButton(mouse_button) : INVALID_CONTROL;
		if (control == INVALID_CONTROL) {
			control = map.FindMouseButton(mouse_button);
		}
		ApplyHostSource(source_id, control, true);
	}
}

void HostInputMouseWheel(float delta_y) {
	if (!std::isfinite(delta_y) || std::abs(delta_y) < 0.01f) {
		return;
	}
	const auto& map = GetInputMap();
	if (!map.Custom()) {
		return;
	}
	const bool        up        = delta_y > 0.0f;
	const std::size_t control   = map.FindMouseWheel(up ? 1 : -1);
	if (control == INVALID_CONTROL) {
		return;
	}
	const uint32_t source_id        = up ? SOURCE_WHEEL_UP : SOURCE_WHEEL_DOWN;
	g_wheel_release_ms[up ? 0 : 1]  = SDL_GetTicks() + MOUSE_WHEEL_PULSE_MS;
	ApplyHostSource(source_id, control, true);
}

void HostInputMouseRelativeMotion(float dx, float dy) {
	if (!g_raw_mouse_enabled.load(std::memory_order_acquire)) {
		return;
	}
	if (!std::isfinite(dx) || !std::isfinite(dy) || (dx == 0.0f && dy == 0.0f)) {
		return;
	}
	std::scoped_lock lock(g_raw_mouse_mutex);
	g_raw_mouse_dx += static_cast<double>(dx);
	g_raw_mouse_dy += static_cast<double>(dy);
}

bool HostInputConsumeRawMouse(double* dx, double* dy, float* sensitivity, bool* auto_drive) {
	const auto& map     = GetInputMap();
	const bool  raw_cfg = map.MouseRawCamera();
	if (auto_drive != nullptr) {
		*auto_drive = raw_cfg;
	}
	if (sensitivity != nullptr) {
		*sensitivity = map.MouseSensitivity();
	}
	if (!raw_cfg || !g_raw_mouse_enabled.load(std::memory_order_acquire)) {
		if (dx != nullptr) {
			*dx = 0.0;
		}
		if (dy != nullptr) {
			*dy = 0.0;
		}
		return false;
	}
	std::scoped_lock lock(g_raw_mouse_mutex);
	if (dx != nullptr) {
		*dx = g_raw_mouse_dx;
	}
	if (dy != nullptr) {
		*dy = g_raw_mouse_dy;
	}
	g_raw_mouse_dx = 0.0;
	g_raw_mouse_dy = 0.0;
	return true;
}

void HostInputSetRawCameraActive(bool active) {
	g_raw_cam_active.store(active, std::memory_order_release);
}

void HostInputSetAutoDriveMode(bool in_vehicle) {
	if (g_auto_drive_state.exchange(in_vehicle, std::memory_order_acq_rel) != in_vehicle) {
		g_auto_drive_pending.store(true, std::memory_order_release);
	}
}

void HostInputMouseTouchPad(bool down, float x, float y) {
	RecordMouseTouchPadPosition(x, y);
	{
		std::scoped_lock lock(g_touchpad_mutex);
		if (!g_mouse_touchpad.enabled) {
			return;
		}
		if (down && !g_mouse_touchpad.drawing) {
			g_mouse_touchpad.gesture++;
		}
		g_mouse_touchpad.drawing = down;
		g_mouse_touchpad.revision++;
		x = g_mouse_touchpad.x;
		y = g_mouse_touchpad.y;
	}
	SetSwipeTouchPad(down, x, y);
}

void HostInputMouseMotion(float x, float y) {
	RecordMouseTouchPadPosition(x, y);
	std::scoped_lock lock(g_touchpad_mutex);
	if (g_mouse_touchpad.enabled && g_mouse_touchpad.drawing) {
		SetSwipeTouchPad(true, g_mouse_touchpad.x, g_mouse_touchpad.y);
	}
}

void HostInputSetTouchPadMode(bool enabled) {
	if (enabled) {
		if (g_mouse.enabled) {
			SetRelativeMouseMode(false);
			CenterMouseStick();
			ResetMouseMotion();
			g_mouse.enabled = false;
			g_raw_mouse_enabled.store(false, std::memory_order_release);
			g_raw_cam_active.store(false, std::memory_order_release);
		}
		int gamepad_id = -1;
		{
			std::scoped_lock lock(g_touchpad_mutex);
			if (g_gamepad_touchpad.enabled) {
				gamepad_id = g_gamepad_touchpad.id;
			}
		}
		if (gamepad_id >= 0) {
			HostInputDisconnectGamepadTouchPad(gamepad_id);
		}
	}
	{
		std::scoped_lock lock(g_touchpad_mutex);
		if (g_mouse_touchpad.enabled == enabled) {
			return;
		}
	}
	if (!enabled) {
		float x = 0;
		float y = 0;
		(void) SDL_GetMouseState(&x, &y);
		HostInputMouseTouchPad(false, x, y);
	}
	bool show_system_cursor = false;
	{
		std::scoped_lock lock(g_touchpad_mutex);
		g_mouse_touchpad.enabled        = enabled;
		g_mouse_touchpad.drawing        = false;
		g_mouse_touchpad.position_valid = false;
		g_mouse_touchpad.gesture++;
		g_mouse_touchpad.revision++;
		show_system_cursor = !enabled && !g_gamepad_touchpad.enabled;
	}
	if (enabled) {
		if (!SDL_HideCursor()) {
			LOGF("Failed to hide mouse cursor for touchpad mode: %s\n", SDL_GetError());
		}
	} else if (show_system_cursor && !Config::HideCursorEnabled() && !SDL_ShowCursor()) {
		LOGF("Failed to restore mouse cursor after touchpad mode: %s\n", SDL_GetError());
	}
	LOGF("Mouse touchpad mode: %s\n", enabled ? "enabled" : "disabled");
}

void HostInputToggleTouchPadMode() {
	bool enabled = false;
	{
		std::scoped_lock lock(g_touchpad_mutex);
		enabled = !g_mouse_touchpad.enabled;
	}
	HostInputSetTouchPadMode(enabled);
}

void HostInputToggleGamepadTouchPad(int id) {
	bool mouse_mode = false;
	{
		std::scoped_lock lock(g_touchpad_mutex);
		mouse_mode = g_mouse_touchpad.enabled;
	}
	if (mouse_mode) {
		HostInputSetTouchPadMode(false);
	}

	const auto stick = GamepadLeftStick(id);
	bool  enabled = false;
	float x       = 0.5f;
	float y       = 0.5f;
	{
		std::scoped_lock lock(g_touchpad_mutex);
		if (g_gamepad_touchpad.enabled && g_gamepad_touchpad.id != id) {
			return;
		}
		enabled = !g_gamepad_touchpad.enabled;
		if (enabled) {
			g_gamepad_touchpad           = {};
			g_gamepad_touchpad.enabled   = true;
			g_gamepad_touchpad.id        = id;
			g_gamepad_touchpad.x_axis    = stick[0];
			g_gamepad_touchpad.y_axis    = stick[1];
			g_gamepad_touchpad.last_poll = SDL_GetTicks();
			g_gamepad_touchpad.next_poll = g_gamepad_touchpad.last_poll + GAMEPAD_TOUCHPAD_POLL_MS;
			g_mouse_touchpad.gesture++;
		} else {
			x                          = g_gamepad_touchpad.x;
			y                          = g_gamepad_touchpad.y;
			g_gamepad_touchpad         = {};
		}
		g_mouse_touchpad.revision++;
	}
	Controller::SetAxis(id, Controller::Axis::LeftX, enabled ? 128 : stick[0]);
	Controller::SetAxis(id, Controller::Axis::LeftY, enabled ? 128 : stick[1]);
	if (enabled) {
		if (!SDL_HideCursor()) {
			LOGF("Failed to hide mouse cursor for gamepad touchpad mode: %s\n", SDL_GetError());
		}
	} else {
		Controller::SetTouchPad(id, 1, false, x, y);
		if (!Config::HideCursorEnabled() && !SDL_ShowCursor()) {
			LOGF("Failed to restore mouse cursor after gamepad touchpad mode: %s\n",
			     SDL_GetError());
		}
	}
	LOGF("Gamepad touchpad mode: %s\n", enabled ? "enabled" : "disabled");
}

bool HostInputGamepadDrawButton(int id, bool down) {
	float x = 0;
	float y = 0;
	{
		std::scoped_lock lock(g_touchpad_mutex);
		if (!g_gamepad_touchpad.enabled || g_gamepad_touchpad.id != id) {
			return false;
		}
		if (!down && !g_gamepad_touchpad.drawing) {
			return false;
		}
		if (down && !g_gamepad_touchpad.drawing) {
			g_mouse_touchpad.gesture++;
		}
		g_gamepad_touchpad.drawing = down;
		x                          = g_gamepad_touchpad.x;
		y                          = g_gamepad_touchpad.y;
		g_mouse_touchpad.revision++;
	}
	Controller::SetTouchPad(id, 1, down, x, y);
	return true;
}

bool HostInputGamepadAxis(int id, bool horizontal, int value) {
	std::scoped_lock lock(g_touchpad_mutex);
	if (!g_gamepad_touchpad.enabled || g_gamepad_touchpad.id != id) {
		return false;
	}
	(horizontal ? g_gamepad_touchpad.x_axis : g_gamepad_touchpad.y_axis) = std::clamp(value, 0, 255);
	g_gamepad_touchpad.next_poll = SDL_GetTicks();
	return true;
}

void HostInputDisconnectGamepadTouchPad(int id) {
	float x = 0;
	float y = 0;
	{
		std::scoped_lock lock(g_touchpad_mutex);
		if (!g_gamepad_touchpad.enabled || g_gamepad_touchpad.id != id) {
			return;
		}
		x                  = g_gamepad_touchpad.x;
		y                  = g_gamepad_touchpad.y;
		g_gamepad_touchpad = {};
		g_mouse_touchpad.revision++;
	}
	Controller::SetTouchPad(id, 1, false, x, y);
	const auto stick = GamepadLeftStick(id);
	Controller::SetAxis(id, Controller::Axis::LeftX, stick[0]);
	Controller::SetAxis(id, Controller::Axis::LeftY, stick[1]);
	if (!TouchPadModeActive() && !Config::HideCursorEnabled() && !SDL_ShowCursor()) {
		LOGF("Failed to restore mouse cursor after gamepad disconnect: %s\n", SDL_GetError());
	}
}

HostInputTouchPadVisualState GetHostInputTouchPadVisualState() {
	std::scoped_lock lock(g_touchpad_mutex);
	auto             state = g_mouse_touchpad;
	if (g_gamepad_touchpad.enabled) {
		state.enabled        = true;
		state.drawing        = g_gamepad_touchpad.drawing;
		state.x              = g_gamepad_touchpad.x;
		state.y              = g_gamepad_touchpad.y;
		state.position_valid = true;
	}
	return state;
}

void HostInputToggleMouseToJoystick() {
	if (g_mouse.enabled) {
		SetRelativeMouseMode(false);
		CenterMouseStick();
		ResetMouseMotion();
		g_mouse.enabled         = false;
		g_mouse.auto_suppressed = true;
		g_raw_mouse_enabled.store(false, std::memory_order_release);
		g_raw_cam_active.store(false, std::memory_order_release);
		LOGF("Mouse to right stick: disabled (F7 to recapture)\n");
		return;
	}

	if (TouchPadModeActive()) {
		HostInputSetTouchPadMode(false);
	}
	if (!SetRelativeMouseMode(true)) {
		g_mouse.auto_suppressed = true;
		return;
	}
	ResetMouseMotion();
	g_mouse.enabled         = true;
	g_mouse.auto_suppressed = false;
	g_raw_mouse_enabled.store(GetInputMap().MouseRawCamera(), std::memory_order_release);
	LOGF("Mouse look: enabled (F7 to release)\n");
}

bool HostInputWaitEvent(SDL_Event* event, int max_wait_ms) {
	if (g_auto_drive_pending.exchange(false, std::memory_order_acq_rel)) {
		const bool veh = g_auto_drive_state.load(std::memory_order_acquire);
		if (veh != g_last_auto_vehicle) {
			g_last_auto_vehicle = veh;
			SetDriveMode(veh);
		}
	}

	const uint64_t now_before = SDL_GetTicks();
	const bool     focused = g_mouse_window != nullptr && SDL_GetKeyboardFocus() == g_mouse_window;
	if (focused && !g_mouse.enabled && !g_mouse.auto_suppressed && !TouchPadModeActive() &&
	    GetInputMap().MouseAutoCapture()) {
		if (SetRelativeMouseMode(true)) {
			ResetMouseMotion();
			g_mouse.enabled = true;
			g_raw_mouse_enabled.store(GetInputMap().MouseRawCamera(), std::memory_order_release);
			LOGF("Mouse look: auto-enabled (F7 to release)\n");
		} else {
			g_mouse.auto_suppressed = true;
		}
	}

	int        timeout    = -1;
	const bool raw_active = g_raw_cam_active.load(std::memory_order_acquire);
	if (!g_mouse.enabled || !focused) {
		g_raw_mouse_enabled.store(false, std::memory_order_release);
		ResetMouseMotion();
		CenterMouseStick();
		g_last_raw_active = false;
	} else {
		g_raw_mouse_enabled.store(GetInputMap().MouseRawCamera(), std::memory_order_release);
		if (raw_active) {
			// Raw 1:1 camera owns mouse motion: keep right stick centered and discard stick deltas so
			// switching back (weapon wheel / pause map) starts cleanly with zero jump.
			if (!g_last_raw_active) {
				CenterMouseStick();
				g_mouse.vx       = 0.0;
				g_mouse.vy       = 0.0;
				g_mouse.still_ms = 0;
			}
			SDL_GetRelativeMouseState(nullptr, nullptr);
			g_mouse.last_poll = now_before;
			g_mouse.next_poll = now_before + MOUSE_POLL_INTERVAL_MS;
			g_last_raw_active = true;
			timeout           = MOUSE_POLL_INTERVAL_MS;
		} else {
			if (g_last_raw_active || g_mouse.next_poll == 0) {
				SDL_GetRelativeMouseState(nullptr, nullptr);
				g_mouse.vx        = 0.0;
				g_mouse.vy        = 0.0;
				g_mouse.still_ms  = 0;
				g_mouse.last_poll = now_before;
				g_mouse.next_poll = now_before + MOUSE_POLL_INTERVAL_MS;
				g_last_raw_active = false;
			}
			timeout = PollMouse(now_before);
		}
	}

	if (const int wheel_timeout = PollMouseWheel(now_before); wheel_timeout >= 0) {
		timeout = timeout < 0 ? wheel_timeout : std::min(timeout, wheel_timeout);
	}
	if (g_cursor_hide_at != 0 && !TouchPadModeActive()) {
		const int cursor_timeout =
		    now_before < g_cursor_hide_at ? static_cast<int>(g_cursor_hide_at - now_before) : 0;
		timeout = timeout < 0 ? cursor_timeout : std::min(timeout, cursor_timeout);
	}
	if (const int touch_timeout = PollGamepadTouchPad(now_before); touch_timeout >= 0) {
		timeout = timeout < 0 ? touch_timeout : std::min(timeout, touch_timeout);
	}
	if (const int swipe_timeout = PollTouchPadSwipe(now_before); swipe_timeout >= 0) {
		timeout = timeout < 0 ? swipe_timeout : std::min(timeout, swipe_timeout);
	}
	timeout              = timeout < 0 ? max_wait_ms : std::min(timeout, max_wait_ms);
	const bool has_event = SDL_WaitEventTimeout(event, timeout);

	if (Config::HideCursorEnabled() && !TouchPadModeActive()) {
		const auto now_ms = SDL_GetTicks();
		if (has_event && !g_mouse.enabled && IsCursorActivity(*event) &&
		    SDL_GetWindowFromEvent(event) == g_mouse_window) {
			SDL_ShowCursor();
			g_cursor_hide_at = now_ms + CURSOR_IDLE_HIDE_MS;
		} else if (g_cursor_hide_at != 0 && now_ms >= g_cursor_hide_at) {
			SDL_HideCursor();
			g_cursor_hide_at = 0;
		}
	}

	if (has_event && event->type == SDL_EVENT_WINDOW_FOCUS_LOST &&
	    g_mouse_window != nullptr &&
	    event->window.windowID == SDL_GetWindowID(g_mouse_window)) {
		ReleaseAllHostInputs();
		ResetMouseMotion();
		CenterMouseStick();
	}
	return has_event;
}

} // namespace Libs::Graphics
