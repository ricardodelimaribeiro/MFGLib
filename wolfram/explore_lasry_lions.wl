(* ::Package:: *)

(*
  explore_lasry_lions.wl
  -----------------------
  Interactive exploration of the Lasry-Lions Chain MFG environment.

  Game: S=nStates chain (1=leftmost, nStates=rightmost).
        A=3 actions: 1=Left, 2=Stay, 3=Right.
  Transition: stochastic nearest-neighbour with noise (left/stay/right
              with probs noiseProbs), clipped at boundaries.
  Reward: -movePenalty*|dir| - centerAttraction*(s - center)^2 - crowdPenalty*mu(s)

  Key tension:
    - Center attraction pulls all agents to the middle.
    - Crowd aversion (crowdPenalty) pushes agents apart.
    - Result: bimodal equilibrium distribution symmetric about the center.

  Usage:
    wolframscript -file wolfram/explore_lasry_lions.wl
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

(* State marginal mu_t(s) at each time step *)
StateMarginals[pi_, env_] := Module[{L, nS, nA, T},
    T  = env["T"];
    nS = Times @@ Flatten[{env["S"]}];
    nA = Times @@ Flatten[{env["A"]}];
    L  = MF[pi, env];
    Table[Total[ArrayReshape[L[[t]], {nS, nA}], {2}], {t, T + 1}]
];

(* Action marginal pi_t(s, :) averaged over state *)
ActionFrequencies[pi_, env_] := Module[{T, nS, nA, piFlat},
    T  = env["T"];
    nS = Times @@ Flatten[{env["S"]}];
    nA = Times @@ Flatten[{env["A"]}];
    piFlat = ArrayReshape[pi, {T + 1, nS, nA}];
    (* Return mean over states for each t *)
    Table[Mean[piFlat[[t]]], {t, T + 1}]
];

(* ------------------------------------------------------------------ *)
(* Section 1 — Convergence: exploitability vs iterations              *)
(* ------------------------------------------------------------------ *)

Print["\n=== Lasry-Lions Chain: Convergence Analysis ==="];

checkpoints = {1, 2, 5, 10, 20, 30, 50, 75, 100};
env = LasryLionsChainEnv[5, 10];

explCurve = Table[
    {n, N[Expl[FP[env, UniformPolicy[env], n], env]]}
, {n, checkpoints}];

Print["iter | exploitability"];
Print[StringRepeat["-", 30]];
Do[Print[StringPadRight["  " <> ToString[d[[1]]], 6], "  ",
         ToString[NumberForm[d[[2]], {6,5}]]]
, {d, explCurve}];

(* ------------------------------------------------------------------ *)
(* Section 2 — Bimodal distribution: crowd aversion effect            *)
(* ------------------------------------------------------------------ *)

Print["\n=== Bimodal Distribution: Crowd Aversion Effect ==="];
Print["Final-step state marginal mu_T(s) for varying crowdPenalty"];
Print["(T=5, nStates=10, centerAttraction=0.5, 50 iters)"];

crowdPenalties = {0.0, 0.5, 1.0, 2.0, 5.0};

crowdData = Table[
    env2 = LasryLionsChainEnv[5, 10, {0.025, 0.95, 0.025}, cp, 0.1, 0.5];
    pi0  = UniformPolicy[env2];
    pi   = FP[env2, pi0, 50];
    mus  = StateMarginals[pi, env2];
    {cp, mus[[-1]]}   (* final step marginal *)
, {cp, crowdPenalties}];

Print["\nState:        ", StringRiffle[StringPadLeft[ToString[#], 7] & /@ Range[10], ""]];
Print[StringRepeat["-", 80]];
Do[
    {cp, mu} = d;
    Print["cp=", StringPadRight[ToString[cp], 5], "   ",
          StringRiffle[StringPadLeft[ToString[NumberForm[#, {4,3}]], 7] & /@ mu, ""]]
, {d, crowdData}];

(* Bimodal distribution plot *)
bimodalPlot = ListLinePlot[
    Table[{cp, mu} = d; Thread[{Range[10], mu}], {d, crowdData}],
    PlotLegends -> ("crowdPenalty=" <> ToString[#] & /@ crowdPenalties),
    PlotMarkers -> Automatic,
    AxesLabel -> {"State", "Probability"},
    PlotLabel -> "Lasry-Lions: Final-Step State Marginal μ_T(s)\nfor varying crowd penalty (T=5, nS=10, 50 FP iters)",
    GridLines -> Automatic, Frame -> True, PlotRange -> {0, All},
    ImageSize -> 700
];
Export[FileNameJoin[{plotDir, "ll_bimodal.png"}], bimodalPlot, ImageResolution -> 150];
Print["\nSaved: ll_bimodal.png"];

(* ------------------------------------------------------------------ *)
(* Section 3 — Mean field evolution over time                         *)
(* ------------------------------------------------------------------ *)

Print["\n=== Mean Field Evolution Over Time ==="];
Print["State marginal mu_t(s) at each time step t=0..T (50 iters, default params)"];

env = LasryLionsChainEnv[5, 10];
pi0 = UniformPolicy[env];
pi  = FP[env, pi0, 50];
mus = StateMarginals[pi, env];   (* List of length T+1, each shape {10} *)

Print["\nTime step | State marginals (s=1..10)"];
Print[StringRepeat["-", 80]];
Do[
    Print["t=", StringPadRight[ToString[t - 1], 3], "  ",
          StringRiffle[StringPadLeft[ToString[NumberForm[mus[[t, #]], {4,3}]], 7] & /@ Range[10], ""]]
, {t, 6}];

(* Mean field heatmap over (t, s) *)
muMatrix = Table[mus[[t, s]], {t, 6}, {s, 10}];

mfHeatmap = MatrixPlot[muMatrix,
    FrameTicks -> {
        Thread[{Range[10], ToString /@ Range[10]}],
        Thread[{Range[6], "t=" <> ToString[# - 1] & /@ Range[6]}]
    },
    FrameLabel -> {"State s", "Time step t"},
    PlotLabel -> "Lasry-Lions: Mean field μ_t(s) heatmap\n(T=5, nS=10, crowdPenalty=1, 50 iters)",
    ColorFunction -> "SunsetColors",
    PlotLegends -> Automatic,
    ImageSize -> 600
];
Export[FileNameJoin[{plotDir, "ll_meanfield_heatmap.png"}], mfHeatmap, ImageResolution -> 150];
Print["Saved: ll_meanfield_heatmap.png"];

(* ------------------------------------------------------------------ *)
(* Section 4 — Optimal policy: action probabilities                   *)
(* ------------------------------------------------------------------ *)

Print["\n=== Optimal Policy: Action Probabilities at Convergence ==="];
Print["pi[t, s, a] at t=0 (50 iters, default params)"];
Print["Rows=states, Cols=actions {Left, Stay, Right}"];

env = LasryLionsChainEnv[5, 10];
pi0 = UniformPolicy[env];
pi  = FP[env, pi0, 50];
piFlat = ArrayReshape[pi, {6, 10, 3}];

Print["\nt=0 policy pi[0, s, :]:"];
Print[StringPadRight["s", 4], StringPadLeft["Left", 8], StringPadLeft["Stay", 8], StringPadLeft["Right", 8]];
Do[
    Print[StringPadRight[ToString[s], 4],
          StringPadLeft[ToString[NumberForm[piFlat[[1, s, 1]], {4,3}]], 8],
          StringPadLeft[ToString[NumberForm[piFlat[[1, s, 2]], {4,3}]], 8],
          StringPadLeft[ToString[NumberForm[piFlat[[1, s, 3]], {4,3}]], 8]]
, {s, 10}];

(* Action probability heatmap at t=0 *)
policyPlot = MatrixPlot[piFlat[[1]],
    FrameTicks -> {
        {{1, "Left"}, {2, "Stay"}, {3, "Right"}},
        Thread[{Range[10], ToString /@ Range[10]}]
    },
    FrameLabel -> {"Action", "State"},
    PlotLabel -> "Lasry-Lions: Policy π[t=0, s, a] after 50 FP iters\n(crowdPenalty=1, centerAttraction=0.5)",
    ColorFunction -> "TemperatureMap",
    ColorFunctionScaling -> False,
    PlotRange -> {0, 1},
    PlotLegends -> Automatic,
    ImageSize -> 500
];
Export[FileNameJoin[{plotDir, "ll_policy.png"}], policyPlot, ImageResolution -> 150];
Print["\nSaved: ll_policy.png"];

(* ------------------------------------------------------------------ *)
(* Section 5 — Center attraction sensitivity                          *)
(* ------------------------------------------------------------------ *)

Print["\n=== Center Attraction Sensitivity ==="];
Print["Exploitability after 50 iters for varying centerAttraction"];
Print["(T=5, nS=10, crowdPenalty=1.0, movePenalty=0.1)"];

centerAttractions = {0.0, 0.1, 0.25, 0.5, 1.0, 2.0};
Do[
    env2 = LasryLionsChainEnv[5, 10, {0.025, 0.95, 0.025}, 1.0, 0.1, ca];
    pi0  = UniformPolicy[env2];
    pi   = FP[env2, pi0, 50];
    mus  = StateMarginals[pi, env2];
    muFinal = mus[[-1]];
    meanState = Total[Range[10] * muFinal];
    expl = N[Expl[pi, env2]];
    Print["  ca=", StringPadRight[ToString[ca], 5],
          "  expl=", StringPadLeft[ToString[NumberForm[expl, {5,4}]], 8],
          "  E[s_T]=", StringPadLeft[ToString[NumberForm[meanState, {5,3}]], 7],
          "  mode=s", StringPadLeft[ToString[Position[muFinal, Max[muFinal]][[1, 1]]], 3]]
, {ca, centerAttractions}];

(* ------------------------------------------------------------------ *)
(* Section 6 — State size scaling: nStates sensitivity                *)
(* ------------------------------------------------------------------ *)

Print["\n=== State Space Scaling: nStates sensitivity ==="];
Print["Exploitability after 50 iters for varying nStates (T=5)"];

Do[
    env2 = LasryLionsChainEnv[5, nS];
    pi0  = UniformPolicy[env2];
    pi   = FP[env2, pi0, 50];
    expl = N[Expl[pi, env2]];
    Print["  nS=", StringPadRight[ToString[nS], 4],
          "  expl=", ToString[NumberForm[expl, {6,5}]]]
, {nS, {5, 10, 15, 20}}];

(* ------------------------------------------------------------------ *)
(* Section 7 — Convergence curves for varying crowd penalty           *)
(* ------------------------------------------------------------------ *)

convCurves = Table[
    env2 = LasryLionsChainEnv[5, 10, {0.025, 0.95, 0.025}, cp, 0.1, 0.5];
    pi0  = UniformPolicy[env2];
    {cp, Table[{n, N[Expl[FP[env2, pi0, n], env2]]}, {n, checkpoints}]}
, {cp, {0.5, 1.0, 2.0, 5.0}}];

convPlot = ListLogPlot[
    Table[{cp, data} = c; data, {c, convCurves}],
    Joined -> True,
    PlotLegends -> ("crowdPenalty=" <> ToString[#] & /@ {0.5, 1.0, 2.0, 5.0}),
    PlotMarkers -> Automatic,
    AxesLabel -> {"FP Iteration", "Exploitability"},
    PlotLabel -> "Lasry-Lions: Convergence for varying crowd penalty\n(T=5, nS=10)",
    GridLines -> Automatic, Frame -> True, PlotRange -> All,
    ImageSize -> 600
];
Export[FileNameJoin[{plotDir, "ll_convergence.png"}], convPlot, ImageResolution -> 150];
Print["\nSaved: ll_convergence.png"];

Print["\n=== Done. Plots saved to: ", plotDir, " ==="];
