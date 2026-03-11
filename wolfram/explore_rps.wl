(* ::Package:: *)

(*
  explore_rps.wl
  ---------------
  Interactive exploration of the Rock-Paper-Scissors MFG environment.

  Game: S=3 states (Rock=1, Paper=2, Scissors=3),
        A=3 actions (Rock=1, Paper=2, Scissors=3).
  Reward: [A_mat * mu]_s  where A_mat is the skew-symmetric payoff matrix.
          Reward depends on state only (independent of action taken).
  Transition: x' = a (deterministic; action determines next state).

  Key property: The uniform policy pi(s,a) = 1/3 for all s,a is a
  Nash Equilibrium => exploitability = 0 from the start.
  FP will maintain this equilibrium throughout.

  Usage:
    wolframscript -file wolfram/explore_rps.wl
  Or open in Mathematica and evaluate section by section.
*)

(* ------------------------------------------------------------------ *)
(* Setup                                                               *)
(* ------------------------------------------------------------------ *)

baseDir = If[$InputFileName =!= "",
    DirectoryName[$InputFileName],
    "/Users/ribeirrd/Documents/GitHub/MFGLib/wolfram"
];
plotDir = FileNameJoin[{baseDir, "plots"}];
If[!DirectoryQ[plotDir], CreateDirectory[plotDir]];

Get[FileNameJoin[{baseDir, "utils.wl"}]];
Get[FileNameJoin[{baseDir, "fictitious_play.wl"}]];
Get[FileNameJoin[{baseDir, "environments.wl"}]];

FP  = MFGLib`Algorithms`FictitiousPlay`FictitiousPlay;
Expl = MFGLib`Algorithms`FictitiousPlay`Exploitability;
QV  = MFGLib`Algorithms`FictitiousPlay`QValues;
MF  = MFGLib`Utils`MeanFieldFromPolicy;

UniformPolicy[env_] := ConstantArray[
    1.0 / Times @@ Flatten[{env["A"]}],
    Join[{env["T"] + 1}, Flatten[{env["S"]}], Flatten[{env["A"]}]]
];

(* ------------------------------------------------------------------ *)
(* Section 1 — Nash equilibrium verification                          *)
(* ------------------------------------------------------------------ *)

Print["\n=== Rock-Paper-Scissors: Nash Equilibrium Verification ==="];

env = RockPaperScissorsEnv[5];
pi0 = UniformPolicy[env];

(* Uniform policy is Nash: exploitability should be ~0 *)
expl0 = N[Expl[pi0, env]];
Print["Exploitability of uniform (initial) policy: ", ToString[NumberForm[expl0, {8,6}]]];
Print["(Expected: ~0, uniform is Nash for symmetric RPS)"];

(* Check Q-values under uniform mean field *)
Print["\n--- Q-values under uniform policy mean field ---"];
Print["(Should be equal across all actions at each state — no incentive to deviate)"];

L  = MF[pi0, env];
Q  = QV[env, L];
Qf = ArrayReshape[Q[[1]], {3, 3}];  (* t=0: {nS=3, nA=3} *)
stateNames  = {"Rock", "Paper", "Scissors"};
actionNames = {"Rock", "Paper", "Scissors"};

Print["Q[t=0, s, a]:"];
Print[StringPadRight["state \\ action", 15],
      StringPadLeft["Rock", 10], StringPadLeft["Paper", 10], StringPadLeft["Scissors", 10]];
Do[
    Print[StringPadRight[stateNames[[s]], 15],
          StringPadLeft[ToString[NumberForm[Qf[[s, 1]], {5,4}]], 10],
          StringPadLeft[ToString[NumberForm[Qf[[s, 2]], {5,4}]], 10],
          StringPadLeft[ToString[NumberForm[Qf[[s, 3]], {5,4}]], 10]]
, {s, 3}];

(* ------------------------------------------------------------------ *)
(* Section 2 — FP iterations: exploitability stays ~0                 *)
(* ------------------------------------------------------------------ *)

Print["\n=== FP Iterations: Exploitability Stays Near 0 ==="];

checkpoints = Range[10];
expls = Table[
    N[Expl[FP[env, pi0, n], env]]
, {n, checkpoints}];

Print["iter | exploitability"];
Print[StringRepeat["-", 30]];
MapThread[
    Print[StringPadRight["  " <> ToString[#1], 6], "  ",
          ToString[NumberForm[#2, {8,6}]]] &,
    {checkpoints, expls}
];

expl50 = N[Expl[FP[env, pi0, 50], env]];
Print["\nexpl @ 50 iters: ", ToString[NumberForm[expl50, {8,6}]]];

(* ------------------------------------------------------------------ *)
(* Section 3 — Payoff structure and mean-field reward                 *)
(* ------------------------------------------------------------------ *)

Print["\n=== Payoff Structure ==="];
Print["A_mat (payoff matrix A[i,j] = reward for state i vs opponent j):"];
aMat = {{0., -1., 1.}, {1., 0., -1.}, {-1., 1., 0.}};
Print["  Rock:     ", aMat[[1]]];
Print["  Paper:    ", aMat[[2]]];
Print["  Scissors: ", aMat[[3]]];

Print["\nReward = (A_mat . mu)[s]  -- depends on state marginal, not action."];
Print["Under uniform mu = {1/3, 1/3, 1/3}:"];
muUniform = {1/3., 1/3., 1/3.};
rwdUniform = aMat . muUniform;
Print["  r(Rock)     = ", ToString[NumberForm[rwdUniform[[1]], {5,4}]]];
Print["  r(Paper)    = ", ToString[NumberForm[rwdUniform[[2]], {5,4}]]];
Print["  r(Scissors) = ", ToString[NumberForm[rwdUniform[[3]], {5,4}]]];
Print["All equal => no state is strictly preferred => Nash."];

(* ------------------------------------------------------------------ *)
(* Section 4 — Non-uniform initial policy: FP converges to Nash       *)
(* ------------------------------------------------------------------ *)

Print["\n=== Non-Uniform Initial Policy: Convergence to Nash ==="];
Print["Start from a biased policy (all probability on Rock at t=0)."];

T   = 5;
nS  = 3;
nA  = 3;

(* Biased initial: state 1 plays Rock with prob 0.9, others uniform *)
piBiased = Table[
    If[t == 1 && s == 1,
        {0.9, 0.05, 0.05},
        {1/3., 1/3., 1/3.}
    ]
, {t, T + 1}, {s, nS}];

Print["Exploitability of biased initial policy: ",
      ToString[NumberForm[N[Expl[piBiased, env]], {6,5}]]];

biasedCheckpoints = {1, 5, 10, 20, 30, 50, 100};
biasedExpls = Table[
    N[Expl[FP[env, piBiased, n], env]]
, {n, biasedCheckpoints}];

Print["iter | exploitability"];
Print[StringRepeat["-", 30]];
MapThread[
    Print[StringPadRight["  " <> ToString[#1], 6], "  ",
          ToString[NumberForm[#2, {8,6}]]] &,
    {biasedCheckpoints, biasedExpls}
];

(* ------------------------------------------------------------------ *)
(* Section 5 — Policy evolution: approach to uniform from biased start *)
(* ------------------------------------------------------------------ *)

Print["\n=== Policy Slice at t=0 after FP Iterations (biased start) ==="];
Print["pi[0, s=Rock, :] — should approach {1/3, 1/3, 1/3}"];

Do[
    piN   = FP[env, piBiased, n];
    piRow = ArrayReshape[piN, {T + 1, nS, nA}][[1, 1, All]];
    Print["n=", StringPadRight[ToString[n], 4],
          "  pi(Rock->Rock)=",     ToString[NumberForm[piRow[[1]], {5,4}]],
          "  pi(Rock->Paper)=",    ToString[NumberForm[piRow[[2]], {5,4}]],
          "  pi(Rock->Scissors)=", ToString[NumberForm[piRow[[3]], {5,4}]]]
, {n, {1, 5, 10, 30, 100}}];

(* ------------------------------------------------------------------ *)
(* Section 6 — Time horizon T sensitivity                             *)
(* ------------------------------------------------------------------ *)

Print["\n=== Time Horizon Sensitivity ==="];
Print["Exploitability of uniform policy across different T:"];
Do[
    envT = RockPaperScissorsEnv[Tv];
    piU  = UniformPolicy[envT];
    Print["T=", Tv, "  expl(uniform)=", ToString[NumberForm[N[Expl[piU, envT]], {8,6}]]]
, {Tv, {1, 2, 5, 10, 20}}];

(* ------------------------------------------------------------------ *)
(* Section 7 — Plots                                                   *)
(* ------------------------------------------------------------------ *)

(* Plot 1: Policy convergence from biased start -- pi(t=0, s, a=s) -> 1/3 *)
(* Track the "matching" action probability for each state: Rock->Rock, Paper->Paper, Scissors->Scissors *)
policyConvIters = {1, 2, 3, 5, 8, 13, 21, 34, 55, 89};
policyConvData = Table[
    piN    = FP[env, piBiased, n];
    piFlat = ArrayReshape[piN, {T + 1, nS, nA}];
    {n, piFlat[[1, 1, 1]], piFlat[[1, 2, 2]], piFlat[[1, 3, 3]]}
, {n, policyConvIters}];

policyConvPlot = ListLinePlot[
    {Table[{d[[1]], d[[2]]}, {d, policyConvData}],
     Table[{d[[1]], d[[3]]}, {d, policyConvData}],
     Table[{d[[1]], d[[4]]}, {d, policyConvData}]},
    PlotLegends -> {"pi(Rock | Rock)", "pi(Paper | Paper)", "pi(Scissors | Scissors)"},
    PlotMarkers -> Automatic,
    Epilog -> {Dashed, Gray, Line[{{1, 1/3.}, {89, 1/3.}}]},
    AxesLabel -> {"FP Iteration", "Action Probability"},
    PlotLabel -> "RPS: Policy Convergence from Biased Start\n(all -> 1/3 = Nash equilibrium)",
    GridLines -> Automatic, Frame -> True, PlotRange -> {All, {0, 1}},
    ImageSize -> 600
];
Export[FileNameJoin[{plotDir, "rps_convergence.png"}], policyConvPlot, ImageResolution -> 150];
Print["\nSaved: rps_convergence.png"];

(* Plot 2: Q-values under Rock-heavy biased mean field *)
(* With mu = {0.7, 0.15, 0.15}: Paper state earns ~+0.55 (beats Rock), *)
(*   Scissors earns ~-0.55 (loses to Rock), Rock earns ~0 (ties itself). *)
envBiased = <|"T" -> T, "S" -> {3}, "A" -> {3},
    "mu0" -> {0.7, 0.15, 0.15},
    "prob" -> env["prob"], "reward" -> env["reward"]|>;
piBiasedState = UniformPolicy[envBiased];
LBiased  = MF[piBiasedState, envBiased];
QBiased  = QV[envBiased, LBiased];
QfBiased = ArrayReshape[QBiased[[1]], {3, 3}];

Print["\nQ-values at t=0 under Rock-heavy mean field mu={0.7, 0.15, 0.15}:"];
Print["(reward is action-independent; varies across states by payoff structure)"];
Print["Q[t=0, s, a]:"];
Print[StringPadRight["state \\ action", 15],
      StringPadLeft["Rock", 10], StringPadLeft["Paper", 10], StringPadLeft["Scissors", 10]];
Do[
    Print[StringPadRight[stateNames[[s]], 15],
          StringPadLeft[ToString[NumberForm[QfBiased[[s, 1]], {5,4}]], 10],
          StringPadLeft[ToString[NumberForm[QfBiased[[s, 2]], {5,4}]], 10],
          StringPadLeft[ToString[NumberForm[QfBiased[[s, 3]], {5,4}]], 10]]
, {s, 3}];

qBiasedPlot = MatrixPlot[QfBiased,
    FrameTicks -> {
        Thread[{Range[3], {"Rock", "Paper", "Scissors"}}],
        Thread[{Range[3], {"Rock", "Paper", "Scissors"}}]
    },
    FrameLabel -> {"Action", "State"},
    PlotLabel -> "RPS Q-values Q[t=0, s, a] under Rock-heavy mean field (mu={0.7,0.15,0.15})\n(Paper state rewarded; Scissors penalised -- action-independent per state)",
    ColorFunction -> "TemperatureMap",
    PlotLegends -> Automatic,
    ImageSize -> 500
];
Export[FileNameJoin[{plotDir, "rps_qvalues.png"}], qBiasedPlot, ImageResolution -> 150];
Print["Saved: rps_qvalues.png"];

Print["\n=== Done. Plots saved to: ", plotDir, " ==="];
