(* ::Package:: *)

(*
  explore_contraction_game.wl
  ----------------------------
  Interactive exploration of the Contraction Game MFG environment.

  Game: S=2 states (position 1 or 2), A=2 actions (Stay / Switch).
  Reward: -switchCost * I[a=Switch] - congCoeff * mu(s)
  Transition: deterministic; Stay keeps state, Switch flips 1<->2.
  Nash: agents balance switching cost against congestion avoidance.

  Usage:
    wolframscript -file wolfram/explore_contraction_game.wl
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

(* Collect exploitability at each of the given iteration counts *)
ExplCurve[env_, checkpoints_] := Module[{pi0},
    pi0 = UniformPolicy[env];
    Table[{n, N[Expl[FP[env, pi0, n], env]]}, {n, checkpoints}]
];

(* State marginal mu_t(s) = Sum_a L[t,s,a] for each time step *)
StateMarginals[pi_, env_] := Module[{L, nS, nA, T},
    T  = env["T"];
    nS = Times @@ Flatten[{env["S"]}];
    nA = Times @@ Flatten[{env["A"]}];
    L  = MF[pi, env];
    Table[Total[ArrayReshape[L[[t]], {nS, nA}], {2}], {t, T + 1}]
];

(* ------------------------------------------------------------------ *)
(* Section 1 — Convergence: exploitability vs FP iterations           *)
(* ------------------------------------------------------------------ *)

Print["\n=== Contraction Game: Convergence Analysis ==="];

checkpoints = {1, 2, 3, 5, 8, 13, 21, 34, 50, 75, 100};

(* Sweep over congestion coefficients *)
congCoeffs = {0.25, 0.5, 1.0, 2.0, 4.0};
envBase    = "T=5, switchCost=1";

curves = Table[
    env = ContractionGameEnv[5, 1.0, cc];
    {cc, ExplCurve[env, checkpoints]}
, {cc, congCoeffs}];

Print["congCoeff | expl@1  | expl@8  | expl@50 | expl@100"];
Print[StringRepeat["-", 60]];
Do[
    {cc, data} = c;
    e1   = SelectFirst[data, #[[1]] == 1   &][[2]];
    e8   = SelectFirst[data, #[[1]] == 8   &][[2]];
    e50  = SelectFirst[data, #[[1]] == 50  &][[2]];
    e100 = SelectFirst[data, #[[1]] == 100 &][[2]];
    Print[StringPadRight[ToString[cc], 10],
          StringPadLeft[ToString[NumberForm[e1,   {5,4}]], 9],
          StringPadLeft[ToString[NumberForm[e8,   {5,4}]], 9],
          StringPadLeft[ToString[NumberForm[e50,  {5,4}]], 9],
          StringPadLeft[ToString[NumberForm[e100, {5,4}]], 9]]
, {c, curves}];

(* Convergence plot *)
convPlot = ListLogPlot[
    Table[{cc, data} = c; data, {c, curves}],
    Joined -> True,
    PlotLegends -> ("congCoeff=" <> ToString[#] & /@ congCoeffs),
    PlotMarkers -> Automatic,
    AxesLabel -> {"FP Iteration", "Exploitability"},
    PlotLabel -> "Contraction Game: Exploitability Convergence",
    PlotRange -> All,
    GridLines -> Automatic,
    Frame -> True,
    ImageSize -> 600
];
Export[FileNameJoin[{plotDir, "cg_convergence.png"}], convPlot, ImageResolution -> 150];
Print["Saved: cg_convergence.png"];

(* ------------------------------------------------------------------ *)
(* Section 2 — Policy at convergence (50 iters)                       *)
(* ------------------------------------------------------------------ *)

Print["\n=== Policy at Convergence (50 iterations) ==="];
Print["Rows = states {1,2}, Cols = actions {Stay, Switch}"];
Print["Each panel = one time step t = 0 .. T"];

Do[
    env = ContractionGameEnv[5, 1.0, cc];
    pi0 = UniformPolicy[env];
    pi  = FP[env, pi0, 50];
    piFlat = ArrayReshape[pi, {6, 2, 2}];  (* T+1=6, nS=2, nA=2 *)

    Print["\ncongCoeff = ", cc];
    Print["t  | pi(s=1,Stay)  pi(s=1,Switch) | pi(s=2,Stay)  pi(s=2,Switch)"];
    Do[
        Print[StringPadRight["t=" <> ToString[t - 1], 4],
              "  ",
              StringPadLeft[ToString[NumberForm[piFlat[[t, 1, 1]], {4,3}]], 14],
              StringPadLeft[ToString[NumberForm[piFlat[[t, 1, 2]], {4,3}]], 16],
              "  |",
              StringPadLeft[ToString[NumberForm[piFlat[[t, 2, 1]], {4,3}]], 14],
              StringPadLeft[ToString[NumberForm[piFlat[[t, 2, 2]], {4,3}]], 16]
        ]
    , {t, 6}]
, {cc, {0.5, 1.0, 2.0}}];

(* Policy heatmap for default parameters *)
env = ContractionGameEnv[5, 1.0, 1.0];
pi0 = UniformPolicy[env];
pi  = FP[env, pi0, 50];
piFlat = ArrayReshape[pi, {6, 2, 2}];

policyHeatmap = GraphicsGrid[
    Table[
        MatrixPlot[piFlat[[t]],
            ColorFunction -> ColorData["Blues"],
            PlotLabel -> "t=" <> ToString[t - 1],
            FrameTicks -> {{{1, "Stay"}, {2, "Switch"}}, {{1, "s=1"}, {2, "s=2"}}},
            ColorFunctionScaling -> False, PlotRange -> {0, 1}
        ]
    , {t, 1, 6}] ~Partition~ 3,
    ImageSize -> 700,
    PlotLabel -> "Contraction Game Policy π[t,s,a] after 50 FP iterations\n(congCoeff=1)"
];
Export[FileNameJoin[{plotDir, "cg_policy_heatmap.png"}], policyHeatmap, ImageResolution -> 150];
Print["\nSaved: cg_policy_heatmap.png"];

(* ------------------------------------------------------------------ *)
(* Section 3 — Mean field evolution                                    *)
(* ------------------------------------------------------------------ *)

Print["\n=== Mean Field Evolution ==="];
Print["mu_t(s): fraction of population in each state at each time step"];

env = ContractionGameEnv[5, 1.0, 1.0];
pi0 = UniformPolicy[env];
pi  = FP[env, pi0, 50];
mus = StateMarginals[pi, env];

Print["\ncongCoeff=1.0:"];
Print["t  | mu(s=1)  mu(s=2)"];
Do[Print[StringPadRight["t=" <> ToString[t - 1], 4], "  ",
    StringPadLeft[ToString[NumberForm[mus[[t, 1]], {5,4}]], 10],
    StringPadLeft[ToString[NumberForm[mus[[t, 2]], {5,4}]], 10]
], {t, 6}];

(* Mean field evolution: mu_t(s) for each state over time *)
mfPlot = ListLinePlot[
    Table[Thread[{Range[0, 5], Transpose[mus][[s]]}], {s, 2}],
    PlotLegends -> {"s=1", "s=2"},
    PlotMarkers -> Automatic,
    AxesLabel -> {"Time step t", "Probability"},
    PlotLabel -> "Contraction Game: State Marginal μ_t(s) over time\n(congCoeff=1, 50 FP iters)",
    GridLines -> Automatic, Frame -> True, PlotRange -> {0, 1},
    ImageSize -> 600
];
Export[FileNameJoin[{plotDir, "cg_mean_field.png"}], mfPlot, ImageResolution -> 150];
Print["Saved: cg_mean_field.png"];

(* ------------------------------------------------------------------ *)
(* Section 4 — Q-values at convergence                                 *)
(* ------------------------------------------------------------------ *)

Print["\n=== Q-Values at Convergence (50 iters, congCoeff=1) ==="];
Print["Q[t, s, a]: value of taking action a in state s at time t"];

env = ContractionGameEnv[5, 1.0, 1.0];
pi0 = UniformPolicy[env];
pi  = FP[env, pi0, 50];
L   = MF[pi, env];
Q   = QV[env, L];
Qf  = ArrayReshape[Q, {6, 2, 2}];  (* T+1=6, nS=2, nA=2 *)

Print["t  | Q(s=1,Stay)  Q(s=1,Sw) | Q(s=2,Stay)  Q(s=2,Sw)"];
Do[
    Print[StringPadRight["t=" <> ToString[t - 1], 4], "  ",
          StringPadLeft[ToString[NumberForm[Qf[[t, 1, 1]], {5,3}]], 14],
          StringPadLeft[ToString[NumberForm[Qf[[t, 1, 2]], {5,3}]], 12],
          "  |",
          StringPadLeft[ToString[NumberForm[Qf[[t, 2, 1]], {5,3}]], 14],
          StringPadLeft[ToString[NumberForm[Qf[[t, 2, 2]], {5,3}]], 12]
    ]
, {t, 6}];

(* ------------------------------------------------------------------ *)
(* Section 5 — Switch cost vs congestion coefficient phase diagram    *)
(* ------------------------------------------------------------------ *)

Print["\n=== Phase Diagram: switchCost vs congCoeff (expl after 100 iters) ==="];

switchCosts = {0.25, 0.5, 1.0, 2.0};
congCoeffs2 = {0.25, 0.5, 1.0, 2.0, 4.0};

explMatrix = Table[
    env = ContractionGameEnv[5, sc, cc];
    pi0 = UniformPolicy[env];
    N[Expl[FP[env, pi0, 100], env]]
, {sc, switchCosts}, {cc, congCoeffs2}];

Print["switch\\cong | ", StringRiffle[ToString /@ congCoeffs2, "  "]];
Do[
    Print[StringPadRight[ToString[switchCosts[[i]]], 11],
          StringRiffle[ToString[NumberForm[#, {5,4}]] & /@ explMatrix[[i]], "  "]]
, {i, Length[switchCosts]}];

phasePlot = MatrixPlot[explMatrix,
    FrameTicks -> {
        Thread[{Range[Length[congCoeffs2]], ToString /@ congCoeffs2}],
        Thread[{Range[Length[switchCosts]], ToString /@ switchCosts}]
    },
    FrameLabel -> {"Congestion Coefficient", "Switch Cost"},
    PlotLabel -> "Exploitability after 100 FP iters\n(Contraction Game, T=5)",
    ColorFunction -> "TemperatureMap",
    PlotLegends -> Automatic,
    ImageSize -> 500
];
Export[FileNameJoin[{plotDir, "cg_phase_diagram.png"}], phasePlot, ImageResolution -> 150];
Print["Saved: cg_phase_diagram.png"];

Print["\n=== Done. Plots saved to: ", plotDir, " ==="];
