/* On-board camera rescue policy. The host supplies virtual range and odor
 * readings and handles gait execution/clearance checks. No gait runs here. */
#ifndef FLY_RESCUE_POLICY_H
#define FLY_RESCUE_POLICY_H

struct FlyRescueState {
  fp_state_t pursuit;
  enum Phase { Seek, TurnRight, AlongWall, ClearCorner, TurnLeft, Cross, CrossClear, Reacquire };
  Phase phase = Seek;
  int remaining = 0;
  float previousOdor = -1.0f;
  int lostTurn = 0;
};

static void flyRescueReset(FlyRescueState &state) {
  fp_reset(&state.pursuit);
  state.phase = FlyRescueState::Seek;
  state.remaining = 0;
  state.previousOdor = -1.0f;
  state.lostTurn = 0;
}

static char flyRescueStep(FlyRescueState &state, const float *range, float odor,
                          bool visible, float bearing) {
  const float turn = fp_step(&state.pursuit, visible, -bearing * 0.01745329252f, 0.1f, 1.0f);
  const float previous = state.previousOdor;
  state.previousOdor = odor;
  using Phase = FlyRescueState::Phase;
  // Fixed rescue course detour. Match the Python training reference.
  if (state.phase == Phase::Seek && range[2] < 1.3f) {
    state.phase = Phase::TurnRight;
    state.remaining = 6;
  }
  if (state.phase == Phase::TurnRight) {
    if (--state.remaining == 0) state.phase = Phase::AlongWall;
    return 'R';
  }
  if (state.phase == Phase::AlongWall) {
    if (range[0] < 2.0f) return 'F';
    state.phase = Phase::ClearCorner;
    state.remaining = 6;
  }
  if (state.phase == Phase::ClearCorner) {
    if (--state.remaining == 0) {
      state.phase = Phase::TurnLeft;
      state.remaining = 6;
    }
    return 'F';
  }
  if (state.phase == Phase::TurnLeft) {
    if (--state.remaining == 0) state.phase = Phase::Cross;
    return 'L';
  }
  if (state.phase == Phase::Cross) {
    if (range[0] < 2.0f) return 'F';
    state.phase = Phase::CrossClear;
    state.remaining = 6;
  }
  if (state.phase == Phase::CrossClear) {
    if (--state.remaining == 0) state.phase = Phase::Reacquire;
    return 'F';
  }
  if (state.phase == Phase::Reacquire) {
    if (!visible) return 'L';
    state.phase = Phase::Seek;
  }
  if (visible) {
    state.lostTurn = 0;
    if (fabsf(bearing) <= 12.0f) return 'F';
    if (fabsf(turn) > 0.03f) return turn > 0.0f ? 'L' : 'R';
    return 'W';  // allow the pursuit circuit to settle before committing to a turn
  }
  if (previous >= 0.0f && odor + 0.02f < previous) state.lostTurn = 3;
  if (state.lostTurn > 0) {
    --state.lostTurn;
    return 'R';
  }
  return 'F';
}

static int flyRescueHex(const char *text, int count) {
  int value = 0;
  while (count-- > 0) {
    const char ch = *text++;
    const int digit = ch >= '0' && ch <= '9' ? ch - '0' :
                      ch >= 'a' && ch <= 'f' ? ch - 'a' + 10 : -1;
    if (digit < 0) return -1;
    value = 16 * value + digit;
  }
  return value;
}

static bool flyRescueInput(FlyRescueState &state, const char *text, int &seq, char &action) {
  size_t length = 0;
  while (length <= 16 && text[length] && text[length] != '~') ++length;
  if (length != 16) return false;
  seq = flyRescueHex(text, 1);
  const int odor = flyRescueHex(text + 11, 2);
  const int bearing = flyRescueHex(text + 13, 3);
  if (seq < 0 || odor < 0 || odor > 100 || bearing < 0 || (bearing > 360 && bearing != 4095))
    return false;
  float range[5];
  for (int i = 0; i < 5; ++i) {
    const int value = flyRescueHex(text + 1 + 2 * i, 2);
    if (value < 0 || value > 60) return false;
    range[i] = value / 10.0f;
  }
  action = flyRescueStep(state, range, odor / 100.0f, bearing != 4095, bearing - 180);
  return true;
}
#endif
