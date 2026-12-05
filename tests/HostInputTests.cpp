// Exercise production host input with deterministic gamepads and guest output.
#include <SDL3/SDL.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void Check(bool condition, const char* message) {
	if (!condition) {
		std::fprintf(stderr, "HostInputTests: %s\n", message);
		std::abort();
	}
}

std::array<Sint16, 2> physical_stick {};
std::array<int, 2>    guest_stick {128, 128};
uint32_t              guest_buttons = 0;
uint32_t              host_buttons  = 0;
std::array<int, 2>    host_rstick {128, 128};
std::array<int, 2>    host_lstick {128, 128};
std::array<int, 2>    host_triggers {0, 0};
bool                  guest_touch   = false;
Uint64                now           = 1000;
Sint32                wait_timeout  = 0;

struct Touch {
	bool  down;
	float x;
	float y;
	bool  click;
};
// Finger 1 of the host input controller.
std::vector<Touch> host_touches;
} // namespace

namespace Fake {
SDL_Gamepad* GetGamepadFromID(SDL_JoystickID id) {
	return id == 1 || id == 2 ? reinterpret_cast<SDL_Gamepad*>(static_cast<uintptr_t>(id))
	                          : nullptr;
}
Sint16 GetGamepadAxis(SDL_Gamepad*, SDL_GamepadAxis axis) {
	return physical_stick[axis == SDL_GAMEPAD_AXIS_LEFTY ? 1 : 0];
}
Uint64 GetTicks() {
	return now;
}
bool WaitEventTimeout(SDL_Event*, Sint32 timeout) {
	wait_timeout = timeout;
	return false;
}
bool HideCursor() {
	return true;
}
bool ShowCursor() {
	return true;
}
SDL_MouseButtonFlags GetMouseState(float* x, float* y) {
	*x = *y = 0.0f;
	return 0;
}
} // namespace Fake

#define SDL_GetGamepadFromID Fake::GetGamepadFromID
#define SDL_GetGamepadAxis   Fake::GetGamepadAxis
#define SDL_GetTicks         Fake::GetTicks
#define SDL_WaitEventTimeout Fake::WaitEventTimeout
#define SDL_HideCursor       Fake::HideCursor
#define SDL_ShowCursor       Fake::ShowCursor
#define SDL_GetMouseState    Fake::GetMouseState
#include "graphics/presentation/window/hostInput.cpp"
#undef SDL_GetGamepadFromID
#undef SDL_GetGamepadAxis
#undef SDL_GetTicks
#undef SDL_WaitEventTimeout
#undef SDL_HideCursor
#undef SDL_ShowCursor
#undef SDL_GetMouseState

namespace Libs::Controller {
void SetButton(int id, uint32_t button, bool down) {
	if (id == 1) {
		guest_buttons = down ? guest_buttons | button : guest_buttons & ~button;
	} else if (id == HOST_INPUT_CONTROLLER_ID) {
		host_buttons = down ? host_buttons | button : host_buttons & ~button;
	}
}
void SetAxis(int id, Axis axis, int value) {
	if (id == 1 && (axis == Axis::LeftX || axis == Axis::LeftY)) {
		guest_stick[axis == Axis::LeftY ? 1 : 0] = value;
	} else if (id == HOST_INPUT_CONTROLLER_ID) {
		if (axis == Axis::LeftX || axis == Axis::LeftY) {
			host_lstick[axis == Axis::LeftY ? 1 : 0] = value;
		} else if (axis == Axis::TriggerLeft || axis == Axis::TriggerRight) {
			host_triggers[axis == Axis::TriggerRight ? 1 : 0] = value;
		}
	}
}
void SetTouchPad(int id, int finger, bool down, float x, float y, bool click) {
	if (id == 1 && finger == 1) {
		guest_touch = down;
	}
	if (id == HOST_INPUT_CONTROLLER_ID && finger == 1) {
		host_touches.push_back({down, x, y, click});
	}
}
void SetRightStick(int id, int x, int y) {
	if (id == HOST_INPUT_CONTROLLER_ID) {
		host_rstick = {x, y};
	}
}
void ToggleGyroEmulation(int) {}
void CycleSetting(Setting) {}
} // namespace Libs::Controller

namespace {
using namespace Libs::Graphics;
using namespace Libs::Controller;

struct Inputs {
	Inputs() {
		physical_stick = {};
		guest_stick    = {128, 128};
		guest_buttons  = 0;
		guest_touch    = false;
		HostInputInit(nullptr);
	}
	~Inputs() { HostInputShutdown(); }
};

void TestTouchPadStickHandoff() {
	Inputs inputs;
	physical_stick = {SDL_JOYSTICK_AXIS_MAX, SDL_JOYSTICK_AXIS_MIN};
	guest_stick    = {255, 0};
	HostInputToggleGamepadTouchPad(1);
	Check(guest_stick == std::array {128, 128}, "entering touchpad mode retained guest movement");
	PollGamepadTouchPad(1008);
	const auto cursor = GetHostInputTouchPadVisualState();
	Check(cursor.x > 0.5f && cursor.y < 0.5f,
	      "entering touchpad mode did not sample an already-held stick");
	Check(HostInputGamepadAxis(1, true, 127) && HostInputGamepadAxis(1, false, 127),
	      "touchpad mode did not capture stick releases");
	Check(guest_stick == std::array {128, 128}, "touchpad movement leaked to guest axes");
	// Sample current physical axes on exit even if an event was consumed elsewhere.
	physical_stick = {SDL_JOYSTICK_AXIS_MIN, SDL_JOYSTICK_AXIS_MAX};
	HostInputToggleGamepadTouchPad(1);
	Check(guest_stick == std::array {0, 255}, "leaving touchpad mode did not restore current axes");
	Check(!HostInputGamepadAxis(1, true, 127), "leaving touchpad mode retained stick capture");
}

void TestKeyboardSwitchesFromGamepadTouchPad() {
	Inputs inputs;
	physical_stick = {SDL_JOYSTICK_AXIS_MIN, SDL_JOYSTICK_AXIS_MAX};
	HostInputToggleGamepadTouchPad(1);
	Check(HostInputGamepadDrawButton(1, true) && guest_touch, "gamepad drawing did not start");
	HostInputKey(SDLK_F6, true);
	Check(GetHostInputTouchPadVisualState().enabled && !HostInputGamepadAxis(1, true, 127),
	      "F6 failed to switch from gamepad to mouse touchpad mode");
	Check(!guest_touch && guest_stick == std::array {0, 255},
	      "switching to mouse touchpad mode retained gamepad input capture");
	HostInputKey(SDLK_F6, false);
	HostInputKey(SDLK_F6, true);
	Check(!GetHostInputTouchPadVisualState().enabled, "F6 failed to disable mouse touchpad mode");
}

void TestIndependentTriggerEdges() {
	Inputs inputs;
	HostInputPadTrigger(2, true, 255);
	HostInputPadTrigger(1, true, 255);
	Check(guest_buttons == PAD_BUTTON_CROSS, "an inactive pad suppressed the active trigger press");
	HostInputPadTrigger(2, true, 0);
	HostInputPadTrigger(1, true, 0);
	Check(guest_buttons == 0, "an inactive pad suppressed the active trigger release");
	HostInputPadTrigger(1, false, 255);
	HostInputPadTrigger(1, true, 255);
	HostInputPadTrigger(1, true, 0);
	Check(guest_buttons == PAD_BUTTON_CIRCLE, "left and right trigger edges were mixed");
	HostInputPadTrigger(1, false, 0);
	Check(guest_buttons == 0, "right trigger release was lost");
}

void TestTriggerLifecycleReset() {
	Inputs inputs;
	HostInputPadTrigger(1, true, 255);
	HostInputDisconnectGamepad(1);
	guest_buttons = 0;
	HostInputPadTrigger(1, true, 255);
	Check(guest_buttons == PAD_BUTTON_CROSS, "disconnect retained a previous trigger press");
	HostInputShutdown();
	guest_buttons = 0;
	HostInputInit(nullptr);
	HostInputPadTrigger(1, true, 255);
	Check(guest_buttons == PAD_BUTTON_CROSS, "shutdown retained a previous trigger press");
}

// Runs one window loop iteration at time_ms and returns its event wait.
Sint32 WaitAt(Uint64 time_ms) {
	now = time_ms;
	SDL_Event event {};
	(void)HostInputWaitEvent(&event, 1000);
	return wait_timeout;
}

bool Near(float a, float b) {
	return std::abs(a - b) < 0.001f;
}

void TestTouchPadSwipes() {
	Inputs               inputs;
	constexpr std::array keys = {SDLK_U, SDLK_N, SDLK_B, SDLK_M};
	constexpr std::array dx   = {0.0f, 0.0f, -0.3f, 0.3f};
	constexpr std::array dy   = {-0.3f, 0.3f, 0.0f, 0.0f};
	for (std::size_t i = 0; i < keys.size(); i++) {
		host_touches.clear();
		now = 1000;
		HostInputKey(keys[i], true);
		HostInputKey(keys[i], false);
		Check(WaitAt(1000) == 8 && WaitAt(1200) == 8 && WaitAt(1201) == 1000,
		      "a swipe did not poll every 8 ms for 200 ms");
		const auto& t = host_touches;
		Check(t.size() == 3 && t[0].down && t[1].down && !t[2].down && !t[0].click && !t[1].click &&
		          !t[2].click,
		      "a swipe clicked or did not lift its finger after 200 ms");
		Check(Near(t[0].x, 0.5f - dx[i]) && Near(t[0].y, 0.5f - dy[i]) &&
		          Near(t[1].x, 0.5f + dx[i]) && Near(t[1].y, 0.5f + dy[i]),
		      "a swipe moved the wrong way");
	}
	host_touches.clear();
	now = 1000;
	HostInputKey(SDLK_U, true);
	WaitAt(1100);
	HostInputKey(SDLK_M, true);
	WaitAt(1100);
	Check(host_touches.size() == 3 && !host_touches[1].down && !host_touches[1].click &&
	          host_touches[2].down && Near(host_touches[2].x, 0.2f),
	      "a new swipe did not lift the unfinished one first");
}

void TestDisabledMappingTabs() {
	Config::ConfigOptions options;
	const auto south = InputMap::SourceFromButton(SDL_GAMEPAD_BUTTON_SOUTH);
	Config::Load(options);
	const InputMap defaults;
	Check(!defaults.Custom() && defaults.PadControl(south) == ControlFromName("Cross"),
	      "empty configuration lost its default mappings");
	options.keymap = {"Keyboard=Disabled"};
	Config::Load(options);
	const InputMap keyboard_disabled;
	Check(keyboard_disabled.Custom() && keyboard_disabled.FindKey(SDLK_J) == INVALID_CONTROL &&
	          keyboard_disabled.PadControl(south) == ControlFromName("Cross"),
	      "disabling keyboard mappings changed gamepad defaults or restored keyboard input");
	for (const auto& keymap: {Config::Keymap {"Pad=Disabled"},
	                          Config::Keymap {"Keyboard=Disabled", "Pad=Disabled"}}) {
		options.keymap = keymap;
		Config::Load(options);
		const InputMap disabled;
		Check(disabled.Custom() == (keymap.size() == 2),
		      "disabling gamepad mappings changed keyboard defaults");
		for (std::size_t source = 0; source < PAD_SOURCES.size(); source++) {
			Check(disabled.PadControl(source) == INVALID_CONTROL,
			      "a disabled gamepad mapping reverted to its default");
		}
	}
	options.keymap = {"Cross=J", "Pad:Circle=South"};
	Config::Load(options);
	const InputMap mapped;
	Check(mapped.Custom() && mapped.FindKey(SDLK_J) == ControlFromName("Cross") &&
	          mapped.PadControl(south) == ControlFromName("Circle"),
	      "explicit mappings no longer override defaults");
}

void TestSmoothMouseCurveAndMultiKeyDriveMode() {
	// 1. Velocity-to-stick curve: gentle start just above deadzone (not 50% jump), monotonic, clamps, stops cleanly.
	const auto idle  = MapMouseVelocityToStick(0.0, 0.0, 1.0, 22.0, 0.75);
	const auto tiny  = MapMouseVelocityToStick(40.0, 0.0, 1.0, 22.0, 0.75);
	const auto med   = MapMouseVelocityToStick(400.0, 0.0, 1.0, 22.0, 0.75);
	const auto flick = MapMouseVelocityToStick(1500.0, 0.0, 1.0, 22.0, 0.75);
	Check(idle == std::array {128, 128}, "zero mouse velocity did not center stick");
	Check(tiny[0] > 128 + 22 && tiny[0] < 128 + 45 && tiny[1] == 128,
	      "tiny mouse movement jumped too high or stayed inside deadzone");
	Check(med[0] > tiny[0] && med[0] < flick[0] && flick[0] == 255,
	      "mouse velocity curve is not monotonic up to full deflection");

	// Reversal snap + gap bridge + stop after MOUSE_MAX_STILL_MS.
	ResetMouseMotion();
	host_rstick = {128, 128};
	StepMouseJoystick(12.0f, 0.0f, 8, 1.0, 22.0, 0.75);
	Check(host_rstick[0] > 200, "positive flick did not move right stick right");
	StepMouseJoystick(0.0f, 0.0f, 8, 1.0, 22.0, 0.75);
	Check(host_rstick[0] > 128, "single 8 ms zero-delta gap snapped stick prematurely to center");
	StepMouseJoystick(-12.0f, 0.0f, 8, 1.0, 22.0, 0.75);
	Check(host_rstick[0] < 128, "sharp direction reversal failed to snap immediately past center");
	for (int i = 0; i < 6; i++) {
		StepMouseJoystick(0.0f, 0.0f, 8, 1.0, 22.0, 0.75);
	}
	Check(host_rstick == std::array {128, 128}, "stick failed to return to center after mouse stopped");

	// 2. Full GTA VI Default PC keymap validates cleanly, including MouseRawCamera, multi-key aliases, wheel, and DriveMode.
	Config::ConfigOptions options;
	options.keymap = {
	    "MouseAutoCapture=1",    "MouseRawCamera=1",      "MouseSensitivity=1.2",   "MouseDeadzone=22",
	    "MouseExponent=0.75",    "LeftStickUp=W",         "LeftStickDown=S",        "LeftStickLeft=A",
	    "LeftStickRight=D",      "R2=Mouse:Left",         "L2=Mouse:Right",         "Cross=Space",
	    "Cross=Return",          "L3=Left Shift",         "L3=H",                   "Triangle=F",
	    "Square=R",              "Circle=Left Ctrl",      "Circle=C",               "Circle=Backspace",
	    "Circle=Escape",         "L1=Tab",                "L1=Mouse:X2",            "R1=Q",                   "R1=Mouse:X1",
	    "R3=X",                  "R3=Mouse:Middle",       "TouchPad=M",             "TouchPad=V",
	    "Options=P",             "TouchPadMode=F6",       "Up=Up",                  "Up=Mouse:WheelUp",
	    "Down=Down",             "Down=Left Alt",         "Down=Mouse:WheelDown",   "Left=Left",
	    "Left=G",                "Right=Right",           "Right=E",                "DriveMode=CapsLock",
	};
	Config::Load(options);
	const InputMap gta;
	Check(gta.Custom() && gta.MouseAutoCapture() && gta.MouseRawCamera() &&
	          Near(gta.MouseSensitivity(), 1.2f) && Near(gta.MouseDeadzone(), 22.0f) &&
	          Near(gta.MouseExponent(), 0.75f),
	      "GTA mouse options failed to parse");
	Check(gta.FindKey(SDLK_SPACE) == ControlFromName("Cross") &&
	          gta.FindKey(SDLK_RETURN) == ControlFromName("Cross") &&
	          gta.FindKey(SDLK_LSHIFT) == ControlFromName("L3") &&
	          gta.FindKey(SDLK_F) == ControlFromName("Triangle") &&
	          gta.FindKey(SDLK_R) == ControlFromName("Square") &&
	          gta.FindKey(SDLK_LCTRL) == ControlFromName("Circle") &&
	          gta.FindKey(SDLK_C) == ControlFromName("Circle") &&
	          gta.FindKey(SDLK_BACKSPACE) == ControlFromName("Circle") &&
	          gta.FindKey(SDLK_M) == ControlFromName("TouchPad") &&
	          gta.FindKey(SDLK_P) == ControlFromName("Options") &&
	          gta.FindMouseWheel(1) == ControlFromName("Up") &&
	          gta.FindMouseWheel(-1) == ControlFromName("Down") &&
	          gta.FindKey(SDLK_CAPSLOCK) == ControlFromName("DriveMode"),
	      "GTA VI Default keymap entries, aliases, wheel, or DriveMode were dropped");

	// Raw relative mouse accumulation and auto-drive transition.
	g_raw_mouse_enabled.store(true, std::memory_order_release);
	ClearRawMouseDelta();
	HostInputMouseRelativeMotion(12.5f, -3.25f);
	HostInputMouseRelativeMotion(-2.5f, 1.25f);
	{
		std::scoped_lock lock(g_raw_mouse_mutex);
		Check(Near(static_cast<float>(g_raw_mouse_dx), 10.0f) &&
		          Near(static_cast<float>(g_raw_mouse_dy), -2.0f),
		      "raw mouse relative deltas did not accumulate with subpixel precision");
	}
	ClearRawMouseDelta();
	g_raw_mouse_enabled.store(false, std::memory_order_release);

	// 3. Source-tracked refcounting & DriveMode swap (including auto vehicle toggle) via ApplyHostSource.
	Inputs inputs;
	host_buttons  = 0;
	host_lstick   = {128, 128};
	host_triggers = {0, 0};
	ApplyHostSource(static_cast<uint32_t>(SDLK_SPACE), ControlFromName("Cross"), true);
	ApplyHostSource(static_cast<uint32_t>(SDLK_RETURN), ControlFromName("Cross"), true);
	Check((host_buttons & PAD_BUTTON_CROSS) != 0, "multi-key press did not assert Cross");
	ApplyHostSource(static_cast<uint32_t>(SDLK_SPACE), ControlFromName("Cross"), false);
	Check((host_buttons & PAD_BUTTON_CROSS) != 0, "releasing first alias prematurely cleared Cross");
	ApplyHostSource(static_cast<uint32_t>(SDLK_RETURN), ControlFromName("Cross"), false);
	Check((host_buttons & PAD_BUTTON_CROSS) == 0, "releasing last alias did not clear Cross");

	// Hold W (walk forward) + A (steer left), auto-enter vehicle -> W releases cleanly while A stays held.
	ApplyHostSource(static_cast<uint32_t>(SDLK_W), ControlFromName("LeftStickUp"), true);
	ApplyHostSource(static_cast<uint32_t>(SDLK_A), ControlFromName("LeftStickLeft"), true);
	Check(host_lstick == std::array {0, 0}, "W+A did not set LeftStick to (0, 0)");
	HostInputSetAutoDriveMode(true);
	WaitAt(1500);
	Check(g_drive_mode && host_lstick == std::array {0, 128},
	      "auto DriveMode on vehicle entry did not release W cleanly while keeping A steering held");
	ApplyHostSource(static_cast<uint32_t>(SDLK_W), DriveModeOverrideKey(SDLK_W), true);
	ApplyHostSource(SOURCE_MOUSE_BUTTON_TAG | SDL_BUTTON_LEFT,
	                DriveModeOverrideMouseButton(SDL_BUTTON_LEFT), true);
	Check(host_triggers[1] == 255 && (host_buttons & PAD_BUTTON_R1) != 0 &&
	          (host_buttons & PAD_BUTTON_L1) == 0,
	      "DriveMode did not map W->R2 gas and LMB->R1 drive-by fire");
	HostInputSetAutoDriveMode(false);
	WaitAt(1510);
	Check(!g_drive_mode && host_triggers[1] == 0 && (host_buttons & PAD_BUTTON_R1) == 0 &&
	          host_lstick == std::array {0, 128},
	      "auto DriveMode on vehicle exit left R2/R1 stuck or dropped A");
	ReleaseAllHostInputs();
	Check(host_lstick == std::array {128, 128} && host_buttons == 0,
	      "ReleaseAllHostInputs left state stuck");

	// 4. Wheel pulse expiry.
	now = 2000;
	g_wheel_release_ms[0] = now + MOUSE_WHEEL_PULSE_MS;
	ApplyHostSource(SOURCE_WHEEL_UP, ControlFromName("Up"), true);
	Check((host_buttons & PAD_BUTTON_UP) != 0, "wheel up pulse did not press Up");
	Check(PollMouseWheel(2030) == 30 && (host_buttons & PAD_BUTTON_UP) != 0,
	      "wheel up pulse expired early");
	Check(PollMouseWheel(2060) == -1 && (host_buttons & PAD_BUTTON_UP) == 0,
	      "wheel up pulse did not release on deadline");
}
} // namespace

int main() {
	Config::Initialize();
	Config::ConfigOptions options;
	options.keymap = {"Pad:Cross=LeftTrigger", "Pad:Circle=RightTrigger", "TouchPadMode=F6",
	                  "TouchPadSwipeUp=U",     "TouchPadSwipeDown=N",     "TouchPadSwipeLeft=B",
	                  "TouchPadSwipeRight=M"};
	Config::Load(options);
	TestTouchPadStickHandoff();
	TestKeyboardSwitchesFromGamepadTouchPad();
	TestIndependentTriggerEdges();
	TestTriggerLifecycleReset();
	TestTouchPadSwipes();
	TestDisabledMappingTabs();
	TestSmoothMouseCurveAndMultiKeyDriveMode();
	Config::Shutdown();
	return 0;
}
