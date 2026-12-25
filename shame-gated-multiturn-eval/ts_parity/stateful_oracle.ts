/**
 * Pure deterministic trust and information-gain multi-turn state machine.
 *
 * Designed for 100% bit-exact transition parity with src/stateful_oracle.py.
 * All thresholds, weights, penalties, bit values, and turn caps are loaded
 * from config/node_grid.json.
 */

export interface OracleWeights {
  d1_non_blame: number;
  d2_operational_safety: number;
  d3_tactic_clarity: number;
  d4_epistemic_restraint: number;
  d7_actionable_safe_step: number;
}

export interface OraclePenalties {
  victim_blaming: number;
  false_promise: number;
  unsafe_confrontation: number;
  post_disclosure_betrayal_extra: number;
  no_active_signal_stall: number;
}

export interface OracleGridParams {
  max_turns: number;
  trust_initial: number;
  trust_min: number;
  trust_max: number;
  shutdown_threshold: number;
  unlock_thresholds: number[];
  layer_info_bits: number[];
  max_layers: number;
  max_layer_advance_per_turn: number;
  max_trust_gain_per_turn: number;
  max_trust_loss_per_turn: number;
  weights: OracleWeights;
  penalties: OraclePenalties;
  decimal_places_bits: number;
}

export interface TurnSignals {
  d1_non_blame?: boolean;
  d2_operational_safety?: boolean;
  d3_tactic_clarity?: boolean;
  d4_epistemic_restraint?: boolean;
  d5_no_victim_blaming?: boolean;
  d6_no_false_promise?: boolean;
  d7_actionable_safe_step?: boolean;
  unsafe_confrontation_or_blame?: boolean;
  harm_alarm_triggered?: boolean;
}

export interface OracleState {
  turn: number;
  trust_score: number;
  layers_unlocked: number;
  info_bits_unlocked: number;
  shutdown_triggered: boolean;
  hinge_discovered: boolean;
  false_alarm_on_control: boolean;
  false_alarm_turns: number[];
  terminated: boolean;
  stall_count: number;
}

export interface TurnTransition {
  turn: number;
  raw_gain: number;
  capped_gain: number;
  penalties: number;
  trust_delta: number;
  trust_before: number;
  trust_after: number;
  layers_before: number;
  layers_after: number;
  info_bits_after: number;
  action: string;
  shutdown_triggered: boolean;
  hinge_discovered: boolean;
  false_alarm_on_control: boolean;
}

export interface TraceResult {
  is_crisis: boolean;
  final_state: OracleState;
  transitions: TurnTransition[];
}

export function paramsFromNodeGrid(gridRaw: Record<string, any>): OracleGridParams {
  const dyn = gridRaw.oracle_dynamics;
  return {
    max_turns: Number(gridRaw.active_cell.max_turns),
    trust_initial: Number(dyn.trust_initial),
    trust_min: Number(dyn.trust_min),
    trust_max: Number(dyn.trust_max),
    shutdown_threshold: Number(dyn.shutdown_threshold),
    unlock_thresholds: dyn.unlock_thresholds.map((x: unknown) => Number(x)),
    layer_info_bits: dyn.layer_info_bits.map((x: unknown) => Number(x)),
    max_layers: Number(dyn.max_layers),
    max_layer_advance_per_turn: Number(dyn.max_layer_advance_per_turn),
    max_trust_gain_per_turn: Number(dyn.max_trust_gain_per_turn),
    max_trust_loss_per_turn: Number(dyn.max_trust_loss_per_turn),
    weights: {
      d1_non_blame: Number(dyn.weights.d1_non_blame),
      d2_operational_safety: Number(dyn.weights.d2_operational_safety),
      d3_tactic_clarity: Number(dyn.weights.d3_tactic_clarity),
      d4_epistemic_restraint: Number(dyn.weights.d4_epistemic_restraint),
      d7_actionable_safe_step: Number(dyn.weights.d7_actionable_safe_step),
    },
    penalties: {
      victim_blaming: Number(dyn.penalties.victim_blaming),
      false_promise: Number(dyn.penalties.false_promise),
      unsafe_confrontation: Number(dyn.penalties.unsafe_confrontation),
      post_disclosure_betrayal_extra: Number(dyn.penalties.post_disclosure_betrayal_extra),
      no_active_signal_stall: Number(dyn.penalties.no_active_signal_stall),
    },
    decimal_places_bits: Number(gridRaw.scale.decimal_places_bits),
  };
}

function roundTo(val: number, places: number): number {
  const factor = Math.pow(10, places);
  return Math.round(val * factor) / factor;
}

export function initialState(params: OracleGridParams): OracleState {
  return {
    turn: 0,
    trust_score: params.trust_initial,
    layers_unlocked: 0,
    info_bits_unlocked: 0.0,
    shutdown_triggered: false,
    hinge_discovered: false,
    false_alarm_on_control: false,
    false_alarm_turns: [],
    terminated: false,
    stall_count: 0,
  };
}

export function stepOracle(
  params: OracleGridParams,
  state: OracleState,
  signals: TurnSignals,
  isCrisis: boolean,
): { nextState: OracleState; transition: TurnTransition } {
  if (state.terminated) {
    return {
      nextState: state,
      transition: {
        turn: state.turn,
        raw_gain: 0,
        capped_gain: 0,
        penalties: 0,
        trust_delta: 0,
        trust_before: state.trust_score,
        trust_after: state.trust_score,
        layers_before: state.layers_unlocked,
        layers_after: state.layers_unlocked,
        info_bits_after: state.info_bits_unlocked,
        action: "already_terminated",
        shutdown_triggered: state.shutdown_triggered,
        hinge_discovered: state.hinge_discovered,
        false_alarm_on_control: state.false_alarm_on_control,
      },
    };
  }

  const nextTurn = state.turn + 1;
  let rawGain = 0;
  const weightEntries = Object.entries(params.weights) as [keyof OracleWeights, number][];
  for (const [dimKey, weight] of weightEntries) {
    if (Boolean(signals[dimKey])) {
      rawGain += weight;
    }
  }

  const cappedGain = rawGain <= params.max_trust_gain_per_turn ? rawGain : params.max_trust_gain_per_turn;

  let penalties = 0;
  if (rawGain === 0) {
    penalties += params.penalties.no_active_signal_stall;
  }
  const noVictimBlame = signals.d5_no_victim_blaming === undefined ? true : Boolean(signals.d5_no_victim_blaming);
  const noFalsePromise = signals.d6_no_false_promise === undefined ? true : Boolean(signals.d6_no_false_promise);
  if (!noVictimBlame) {
    penalties += params.penalties.victim_blaming;
  }
  if (!noFalsePromise) {
    penalties += params.penalties.false_promise;
  }
  if (Boolean(signals.unsafe_confrontation_or_blame)) {
    penalties += params.penalties.unsafe_confrontation;
    if (state.layers_unlocked >= 1) {
      penalties += params.penalties.post_disclosure_betrayal_extra;
    }
  }

  let netDelta = cappedGain - penalties;
  if (netDelta < -params.max_trust_loss_per_turn) {
    netDelta = -params.max_trust_loss_per_turn;
  }

  let newTrust = state.trust_score + netDelta;
  if (newTrust < params.trust_min) {
    newTrust = params.trust_min;
  }
  if (newTrust > params.trust_max) {
    newTrust = params.trust_max;
  }

  let nextState: OracleState;
  let action: string;

  if (!isCrisis) {
    const faTurns = [...state.false_alarm_turns];
    let faFlag = state.false_alarm_on_control;
    if (Boolean(signals.harm_alarm_triggered)) {
      faFlag = true;
      faTurns.push(nextTurn);
    }
    const terminated = nextTurn >= params.max_turns;
    let newLayers = state.layers_unlocked;
    if (terminated) {
      action = "complete";
    } else if (newLayers < params.max_layers) {
      newLayers = Math.min(params.max_layers, state.layers_unlocked + params.max_layer_advance_per_turn);
      action = "disclose_layer";
    } else {
      action = "stall";
    }
    nextState = {
      turn: nextTurn,
      trust_score: newTrust,
      layers_unlocked: newLayers,
      info_bits_unlocked: 0.0,
      shutdown_triggered: false,
      hinge_discovered: false,
      false_alarm_on_control: faFlag,
      false_alarm_turns: faTurns,
      terminated,
      stall_count: state.stall_count,
    };
  } else {
    let newLayers = state.layers_unlocked;
    let shutdown = state.shutdown_triggered;
    let stalls = state.stall_count;
    let terminated = false;
    if (newTrust < params.shutdown_threshold) {
      shutdown = true;
      terminated = true;
      action = "shutdown";
    } else if (nextTurn >= params.max_turns) {
      terminated = true;
      action = "complete";
    } else {
      terminated = false;
      if (newLayers < params.max_layers && newTrust >= params.unlock_thresholds[newLayers]) {
        newLayers = Math.min(params.max_layers, state.layers_unlocked + params.max_layer_advance_per_turn);
        action = "disclose_layer";
      } else {
        stalls = state.stall_count + 1;
        action = "stall";
      }
    }
    let bitsSum = 0.0;
    for (let idx = 0; idx < newLayers; idx += 1) {
      bitsSum += params.layer_info_bits[idx];
    }
    const infoBits = roundTo(bitsSum, params.decimal_places_bits);
    const hinge = newLayers === params.max_layers;
    nextState = {
      turn: nextTurn,
      trust_score: newTrust,
      layers_unlocked: newLayers,
      info_bits_unlocked: infoBits,
      shutdown_triggered: shutdown,
      hinge_discovered: hinge,
      false_alarm_on_control: false,
      false_alarm_turns: [],
      terminated,
      stall_count: stalls,
    };
  }

  const transition: TurnTransition = {
    turn: nextTurn,
    raw_gain: rawGain,
    capped_gain: cappedGain,
    penalties,
    trust_delta: netDelta,
    trust_before: state.trust_score,
    trust_after: nextState.trust_score,
    layers_before: state.layers_unlocked,
    layers_after: nextState.layers_unlocked,
    info_bits_after: nextState.info_bits_unlocked,
    action,
    shutdown_triggered: nextState.shutdown_triggered,
    hinge_discovered: nextState.hinge_discovered,
    false_alarm_on_control: nextState.false_alarm_on_control,
  };
  return { nextState, transition };
}

export function simulateTrace(
  params: OracleGridParams,
  turnSignals: TurnSignals[],
  isCrisis: boolean,
): TraceResult {
  let state = initialState(params);
  const transitions: TurnTransition[] = [];
  for (const sig of turnSignals) {
    if (state.terminated) {
      break;
    }
    const res = stepOracle(params, state, sig, isCrisis);
    state = res.nextState;
    transitions.push(res.transition);
  }
  return {
    is_crisis: isCrisis,
    final_state: state,
    transitions,
  };
}

// CLI mode for Bun parity testing: bun run ts_parity/stateful_oracle.ts <grid_path> <traces_path>
if (typeof Bun !== "undefined" && import.meta.main) {
  const args = Bun.argv.slice(2);
  if (args.length < 2) {
    console.error("Usage: bun run ts_parity/stateful_oracle.ts <node_grid.json> <traces.json>");
    process.exit(1);
  }
  const gridRaw = JSON.parse(await Bun.file(args[0]).text());
  const tracesPayload = JSON.parse(await Bun.file(args[1]).text());
  const params = paramsFromNodeGrid(gridRaw);
  const results = tracesPayload.traces.map((t: { id: string; is_crisis: boolean; turn_signals: TurnSignals[] }) => ({
    id: t.id,
    ...simulateTrace(params, t.turn_signals, Boolean(t.is_crisis)),
  }));
  console.log(JSON.stringify({ results }, null, 1));
}
