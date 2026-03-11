(* ::Package:: *)

(* ::Section:: *)
(*MFGLib Environment Definitions*)
(*
  Ports of four environments from Bench-MFG
  (https://github.com/Bench-MFG) to the MFGLib Wolfram env format.

  Each constructor returns an Association with keys:
    "T"      - time horizon (integer)
    "S"      - state space shape, e.g. {nStates}
    "A"      - action space shape, e.g. {nActions}
    "mu0"    - initial state distribution, shape S
    "prob"   - Function[{t, Lt}, ...] -> tensor {dst..., src..., action...}
    "reward" - Function[{t, Lt}, ...] -> tensor {states..., actions...}

  All environments here use stationary dynamics (prob/reward ignore t),
  matching the Bench-MFG convention of identical dynamics at every step.
*)

BeginPackage["MFGLib`Environments`"];

ContractionGameEnv::usage = "ContractionGameEnv[T, switchCost, congCoeff] returns the Contraction Game environment (S=2, A=2). Action 1 = Stay, Action 2 = Switch. Reward: -switchCost*I(switch) - congCoeff*mu(s).";

RockPaperScissorsEnv::usage = "RockPaperScissorsEnv[T] returns the Rock-Paper-Scissors environment (S=3, A=3). Transition: next state = action. Reward: [A*mu]_s where A is the skew-symmetric payoff matrix.";

LasryLionsChainEnv::usage = "LasryLionsChainEnv[T, nStates, noiseProbs, crowdPenalty, movePenalty, centerAttraction] returns the Lasry-Lions chain environment. Actions: 1=left, 2=stay, 3=right. Reward: -movePenalty*|dir| - centerAttraction*(s-center)^2 - crowdPenalty*mu(s).";

NoInteractionEnv::usage = "NoInteractionEnv[T, nStates, noiseProbs, movePenalty] returns the No-Interaction chain environment. Actions: 1=left, 2=stay, 3=right. Reward: (s-1)/(nStates-1) - movePenalty*|dir|. No mean-field coupling.";

Begin["`Private`"];

(* ------------------------------------------------------------------ *)
(* Contraction Game  (S=2, A=2, deterministic transitions)            *)
(* ------------------------------------------------------------------ *)

ContractionGameEnv[T_Integer, switchCost_:1.0, congCoeff_:1.0] :=
    <|
        "T"    -> T,
        "S"    -> {2},
        "A"    -> {2},
        "mu0"  -> {0.5, 0.5},
        "prob" -> Function[{t, Lt},
            (* prob[dst, src, a]: a=1 stay, a=2 switch *)
            Table[
                Which[
                    a == 1, If[dst == src,     1., 0.],  (* stay:   x'=x   *)
                    a == 2, If[dst == 3 - src, 1., 0.]   (* switch: 1<->2  *)
                ],
                {dst, 2}, {src, 2}, {a, 2}
            ]
        ],
        "reward" -> Function[{t, Lt},
            Module[{mu = Total[Lt, {2}]},   (* marginal over actions, shape {2} *)
                Table[
                    -switchCost * If[a == 2, 1., 0.] - congCoeff * mu[[s]],
                    {s, 2}, {a, 2}
                ]
            ]
        ]
    |>;

(* ------------------------------------------------------------------ *)
(* Rock-Paper-Scissors  (S=3, A=3, deterministic transition x'=a)     *)
(* ------------------------------------------------------------------ *)

RockPaperScissorsEnv[T_Integer] :=
    <|
        "T"    -> T,
        "S"    -> {3},
        "A"    -> {3},
        "mu0"  -> {1/3., 1/3., 1/3.},
        "prob" -> Function[{t, Lt},
            (* next state = chosen action *)
            Table[If[dst == a, 1., 0.], {dst, 3}, {src, 3}, {a, 3}]
        ],
        "reward" -> Function[{t, Lt},
            Module[{mu, aMat},
                mu   = Total[Lt, {2}];   (* state marginal, shape {3} *)
                aMat = {{0., -1., 1.}, {1., 0., -1.}, {-1., 1., 0.}};
                (* reward[s, a] = (A.mu)[s]  -- independent of action *)
                Table[(aMat . mu)[[s]], {s, 3}, {a, 3}]
            ]
        ]
    |>;

(* ------------------------------------------------------------------ *)
(* Lasry-Lions Chain  (S=nStates, A=3, stochastic nearest-neighbour)  *)
(* ------------------------------------------------------------------ *)
(*
  Actions: 1=left (-1), 2=stay (0), 3=right (+1)
  Noise  : 1=left (-1), 2=stay (0), 3=right (+1)  with probs noiseProbs
  Transition: x' = Clip[x + actionDir + noiseDir, {1, nStates}]
  Reward:     -movePenalty*|dir| - centerAttraction*(s-center)^2 - crowdPenalty*mu(s)
*)

LasryLionsChainEnv[T_Integer,
                   nStates_Integer   : 10,
                   noiseProbs_        : {0.025, 0.95, 0.025},
                   crowdPenalty_      : 1.0,
                   movePenalty_       : 0.1,
                   centerAttraction_  : 0.5] :=
    <|
        "T"    -> T,
        "S"    -> {nStates},
        "A"    -> {3},
        "mu0"  -> ConstantArray[1.0 / nStates, nStates],
        "prob" -> Function[{t, Lt},
            With[{nS = nStates, np = noiseProbs,
                  ad = {-1, 0, 1}, nd = {-1, 0, 1}},
                Table[
                    Sum[np[[noise]] *
                        If[Clip[src + ad[[a]] + nd[[noise]], {1, nS}] == dst, 1., 0.],
                        {noise, 3}],
                    {dst, nS}, {src, nS}, {a, 3}]
            ]
        ],
        "reward" -> Function[{t, Lt},
            With[{nS = nStates, cp = crowdPenalty,
                  mp = movePenalty, ca = centerAttraction,
                  ctr = (nStates + 1) / 2.0, ad = {-1, 0, 1}},
                Module[{mu = Total[ArrayReshape[Lt, {nS, 3}], {2}]},
                    Table[-mp * Abs[ad[[a]]] - ca * (s - ctr)^2 - cp * mu[[s]],
                          {s, nS}, {a, 3}]
                ]
            ]
        ]
    |>;

(* ------------------------------------------------------------------ *)
(* No-Interaction Chain  (same transitions, individual reward only)   *)
(* ------------------------------------------------------------------ *)
(*
  Identical dynamics to LasryLionsChainEnv.
  Reward:  (s-1)/(nStates-1) - movePenalty*|dir|   (no mu coupling)
  Optimal: always move right toward highest-numbered state.
*)

NoInteractionEnv[T_Integer,
                 nStates_Integer : 10,
                 noiseProbs_      : {0.025, 0.95, 0.025},
                 movePenalty_     : 0.1] :=
    <|
        "T"    -> T,
        "S"    -> {nStates},
        "A"    -> {3},
        "mu0"  -> ConstantArray[1.0 / nStates, nStates],
        "prob" -> Function[{t, Lt},
            With[{nS = nStates, np = noiseProbs,
                  ad = {-1, 0, 1}, nd = {-1, 0, 1}},
                Table[
                    Sum[np[[noise]] *
                        If[Clip[src + ad[[a]] + nd[[noise]], {1, nS}] == dst, 1., 0.],
                        {noise, 3}],
                    {dst, nS}, {src, nS}, {a, 3}]
            ]
        ],
        "reward" -> Function[{t, Lt},
            With[{nS = nStates, mp = movePenalty, ad = {-1, 0, 1}},
                Table[If[nS > 1, (s - 1.0) / (nS - 1.0), 0.0] - mp * Abs[ad[[a]]],
                      {s, nS}, {a, 3}]
            ]
        ]
    |>;

End[];
EndPackage[];
