(* ::Package:: *)

(*
  explore_no_interaction.wl
  --------------------------
  Interactive exploration of the No-Interaction Chain MFG environment.

  Game: S=nStates chain (1=leftmost, nStates=rightmost).
        A=3 actions: 1=Left, 2=Stay, 3=Right.
  Transition: identical stochastic dynamics to LasryLionsChain.
  Reward: (s-1)/(nStates-1) - movePenalty*|dir|
          Pure individual optimization — no mean-field coupling.

  Key property: With no crowd interaction, every agent independently
  maximises by moving right toward the highest-reward state.
  FP converges very fast; the mean field shifts rightward over time.
  Comparison with Lasry-Lions reveals the sole effect of crowd aversion.

  Usage:
    wolframscript -file wolfram/explore_no_interaction.wl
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

StateMarginals[pi_, env_] := Module[{L, nS, nA, T},
    T  = env["T"];
    nS = Times @@ Flatten[{env["S"]}];
    nA = Times @@ Flatten[{env["A"]}];
    L  = MF[pi, env];
    Table[Total[ArrayReshape[L[[t]], {nS, nA}], {2}], {t, T + 1}]
];

(* ------------------------------------------------------------------ *)
(* Section 1 — Reward structure                                        *)
(* ------------------------------------------------------------------ *)

Print["\n=== No-Interaction Chain: Reward Structure ==="];
Print["Reward(s, a) = (s-1)/(nStates-1) - movePenalty*|dir(a)|"];
Print["nStates=10, movePenalty=0.1:"];
Print["\ns    | r(Left)  r(Stay)  r(Right)"];
Print[StringRepeat["-", 45]];
nS = 10; mp = 0.1;
Do[
    rL = (s - 1.0)/(nS - 1.0) - mp * 1;  (* Left  -> cost 1 *)
    rS = (s - 1.0)/(nS - 1.0) - mp * 0;  (* Stay  -> cost 0 *)
    rR = (s - 1.0)/(nS - 1.0) - mp * 1;  (* Right -> cost 1 *)
    Print["s=", StringPadRight[ToString[s], 3], " | ",
          StringPadLeft[ToString[NumberForm[rL, {5,3}]], 8],
          StringPadLeft[ToString[NumberForm[rS, {5,3}]], 9],
          StringPadLeft[ToString[NumberForm[rR, {5,3}]], 9]]
, {s, 10}];
Print["\nNote: Right is preferred only when s < nStates (boundary effect)."];
Print["At s=nStates: Stay = Right (clipped), so any rightward action is equivalent."];

(* ------------------------------------------------------------------ *)
(* Section 2 — Fast convergence: exploitability vs iterations         *)
(* ------------------------------------------------------------------ *)

Print["\n=== Convergence: Exploitability vs FP Iterations ==="];

env  = NoInteractionEnv[5, 10];
pi0  = UniformPolicy[env];
checkpoints = {1, 2, 3, 4, 5, 8, 10, 15, 20, 30, 50};

explCurve = Table[{n, N[Expl[FP[env, pi0, n], env]]}, {n, checkpoints}];

Print["iter | exploitability"];
Print[StringRepeat["-", 30]];
Do[Print[StringPadRight["  " <> ToString[d[[1]]], 6], "  ",
         ToString[NumberForm[d[[2]], {6,5}]]]
, {d, explCurve}];

(* ------------------------------------------------------------------ *)
(* Section 3 — Mean field shift toward higher states                  *)
(* ------------------------------------------------------------------ *)

Print["\n=== Mean Field Shift: Agents Move Right ==="];
Print["State marginal mu_t(s) at each time step (50 iters)"];

env = NoInteractionEnv[5, 10];
pi0 = UniformPolicy[env];
pi  = FP[env, pi0, 50];
mus = StateMarginals[pi, env];

Print["\nTime | Mean state E[s_t] | State marginals (s=1..10)"];
Print[StringRepeat["-", 90]];
Do[
    meanS = Total[Range[10] * mus[[t]]];
    Print["t=", StringPadRight[ToString[t - 1], 2], " | ",
          StringPadLeft[ToString[NumberForm[meanS, {5,3}]], 17], " | ",
          StringRiffle[StringPadLeft[ToString[NumberForm[mus[[t, #]], {4,3}]], 7] & /@ Range[10], ""]]
, {t, 6}];

Print["\nMean state at t=0: ", ToString[NumberForm[Total[Range[10] * mus[[1]]], {5,3}]]];
Print["Mean state at t=T: ", ToString[NumberForm[Total[Range[10] * mus[[6]]], {5,3}]]];

(* Mean field heatmap *)
muMatrix = Table[mus[[t, s]], {t, 6}, {s, 10}];

mfHeatmap = MatrixPlot[muMatrix,
    FrameTicks -> {
        Thread[{Range[10], ToString /@ Range[10]}],
        Thread[{Range[6], "t=" <> ToString[# - 1] & /@ Range[6]}]
    },
    FrameLabel -> {"State s", "Time step t"},
    PlotLabel -> "No-Interaction Chain: Mean field μ_t(s)\n(T=5, nS=10, 50 iters — agents shift right)",
    ColorFunction -> "SunsetColors",
    PlotLegends -> Automatic,
    ImageSize -> 600
];
Export[FileNameJoin[{plotDir, "ni_meanfield_heatmap.png"}], mfHeatmap, ImageResolution -> 150];
Print["\nSaved: ni_meanfield_heatmap.png"];

(* ------------------------------------------------------------------ *)
(* Section 4 — Optimal policy: strongly prefer Right                  *)
(* ------------------------------------------------------------------ *)

Print["\n=== Optimal Policy at Convergence ==="];
Print["pi[t=0, s, a] after 50 iters (actions: Left/Stay/Right)"];

env    = NoInteractionEnv[5, 10];
pi0    = UniformPolicy[env];
pi     = FP[env, pi0, 50];
piFlat = ArrayReshape[pi, {6, 10, 3}];

Print["\nt=0 policy:"];
Print[StringPadRight["s", 4], StringPadLeft["Left", 9], StringPadLeft["Stay", 9], StringPadLeft["Right", 9]];
Do[
    Print[StringPadRight[ToString[s], 4],
          StringPadLeft[ToString[NumberForm[piFlat[[1, s, 1]], {4,3}]], 9],
          StringPadLeft[ToString[NumberForm[piFlat[[1, s, 2]], {4,3}]], 9],
          StringPadLeft[ToString[NumberForm[piFlat[[1, s, 3]], {4,3}]], 9]]
, {s, 10}];

(* Policy heatmap *)
policyPlot = MatrixPlot[piFlat[[1]],
    FrameTicks -> {
        {{1, "Left"}, {2, "Stay"}, {3, "Right"}},
        Thread[{Range[10], ToString /@ Range[10]}]
    },
    FrameLabel -> {"Action", "State"},
    PlotLabel -> "No-Interaction: Policy π[t=0, s, a] after 50 FP iters\n(agents prefer Right; boundary effect at s=10)",
    ColorFunction -> "TemperatureMap",
    ColorFunctionScaling -> False, PlotRange -> {0, 1},
    PlotLegends -> Automatic,
    ImageSize -> 500
];
Export[FileNameJoin[{plotDir, "ni_policy.png"}], policyPlot, ImageResolution -> 150];
Print["\nSaved: ni_policy.png"];

(* ------------------------------------------------------------------ *)
(* Section 5 — Q-values: clear rightward incentive                    *)
(* ------------------------------------------------------------------ *)

Print["\n=== Q-Values under Converged Policy ==="];
Print["Q[t=0, s, a] after 50 iters (Right should dominate)"];

L    = MF[pi, env];
Q    = QV[env, L];
Qf0  = ArrayReshape[Q[[1]], {10, 3}];  (* t=0 *)

Print["\nt=0 Q-values:"];
Print[StringPadRight["s", 4], StringPadLeft["Left", 9], StringPadLeft["Stay", 9], StringPadLeft["Right", 9]];
Do[
    Print[StringPadRight[ToString[s], 4],
          StringPadLeft[ToString[NumberForm[Qf0[[s, 1]], {5,3}]], 9],
          StringPadLeft[ToString[NumberForm[Qf0[[s, 2]], {5,3}]], 9],
          StringPadLeft[ToString[NumberForm[Qf0[[s, 3]], {5,3}]], 9]]
, {s, 10}];

(* ------------------------------------------------------------------ *)
(* Section 6 — Move penalty sensitivity                               *)
(* ------------------------------------------------------------------ *)

Print["\n=== Move Penalty Sensitivity ==="];
Print["How move penalty affects convergence and final mean state"];
Print["(T=5, nS=10, 50 FP iters)"];

Do[
    env2 = NoInteractionEnv[5, 10, {0.025, 0.95, 0.025}, mpv];
    pi0  = UniformPolicy[env2];
    pi2  = FP[env2, pi0, 50];
    mus2 = StateMarginals[pi2, env2];
    meanFinal = Total[Range[10] * mus2[[-1]]];
    expl2 = N[Expl[pi2, env2]];
    Print["movePenalty=", StringPadRight[ToString[mpv], 5],
          "  expl@50=", StringPadLeft[ToString[NumberForm[expl2, {5,4}]], 8],
          "  E[s_T]=", StringPadLeft[ToString[NumberForm[meanFinal, {5,3}]], 7]]
, {mpv, {0.0, 0.05, 0.1, 0.2, 0.5, 1.0}}];

(* ------------------------------------------------------------------ *)
(* Section 7 — Comparison: No-Interaction vs Lasry-Lions              *)
(* ------------------------------------------------------------------ *)

Print["\n=== Comparison: No-Interaction vs Lasry-Lions ==="];
Print["Final-step state marginal mu_T(s) after 50 iters (T=5, nS=10)"];
Print["Lasry-Lions: crowd aversion produces bimodal; No-Interaction: unimodal (right)"];

envNI = NoInteractionEnv[5, 10];
envLL = LasryLionsChainEnv[5, 10];

piNI   = FP[envNI, UniformPolicy[envNI], 50];
piLL   = FP[envLL, UniformPolicy[envLL], 50];
musNI  = StateMarginals[piNI, envNI];
musLL  = StateMarginals[piLL, envLL];

Print["\nState:     ", StringRiffle[StringPadLeft[ToString[#], 7] & /@ Range[10], ""]];
Print[StringRepeat["-", 85]];
Print["NoInteract ", StringRiffle[StringPadLeft[ToString[NumberForm[musNI[[-1, #]], {4,3}]], 7] & /@ Range[10], ""]];
Print["LasryLions ", StringRiffle[StringPadLeft[ToString[NumberForm[musLL[[-1, #]], {4,3}]], 7] & /@ Range[10], ""]];

(* Comparison plot *)
compPlot = ListLinePlot[
    {Thread[{Range[10], musNI[[-1]]}],
     Thread[{Range[10], musLL[[-1]]}]},
    PlotLegends -> {"No-Interaction (unimodal, rightward)", "Lasry-Lions (bimodal, symmetric)"},
    PlotMarkers -> Automatic,
    AxesLabel -> {"State", "Probability"},
    PlotLabel -> "Final-step State Marginal μ_T(s): NoInteraction vs Lasry-Lions\n(T=5, nS=10, 50 FP iters)",
    GridLines -> Automatic, Frame -> True,
    PlotRange -> {0, All},
    ImageSize -> 700
];
Export[FileNameJoin[{plotDir, "ni_vs_ll_comparison.png"}], compPlot, ImageResolution -> 150];
Print["\nSaved: ni_vs_ll_comparison.png"];

(* ------------------------------------------------------------------ *)
(* Section 8 — Time horizon T sensitivity                             *)
(* ------------------------------------------------------------------ *)

Print["\n=== Time Horizon T Sensitivity ==="];
Print["Mean final state E[s_T] and exploitability for varying T (nS=10, 50 iters)"];

Do[
    env2 = NoInteractionEnv[Tv, 10];
    pi0  = UniformPolicy[env2];
    pi2  = FP[env2, pi0, 50];
    mus2 = StateMarginals[pi2, env2];
    meanFinal = Total[Range[10] * mus2[[-1]]];
    expl2 = N[Expl[pi2, env2]];
    Print["T=", StringPadRight[ToString[Tv], 3],
          "  E[s_T]=", StringPadLeft[ToString[NumberForm[meanFinal, {5,3}]], 7],
          "  expl@50=", StringPadLeft[ToString[NumberForm[expl2, {5,4}]], 8]]
, {Tv, {1, 2, 5, 10, 20}}];

(* Convergence comparison with Lasry-Lions *)
convNI = Table[{n, N[Expl[FP[envNI, UniformPolicy[envNI], n], envNI]]}, {n, {1,2,3,5,8,13,21,34,50}}];
convLL = Table[{n, N[Expl[FP[envLL, UniformPolicy[envLL], n], envLL]]}, {n, {1,2,3,5,8,13,21,34,50}}];

convCompPlot = ListLogPlot[
    {convNI, convLL},
    PlotLegends -> {"No-Interaction (no MF coupling)", "Lasry-Lions (crowd aversion)"},
    Joined -> True, PlotMarkers -> Automatic,
    AxesLabel -> {"FP Iteration", "Exploitability"},
    PlotLabel -> "Convergence Comparison: No-Interaction vs Lasry-Lions\n(T=5, nS=10)",
    GridLines -> Automatic, Frame -> True, PlotRange -> All,
    ImageSize -> 600
];
Export[FileNameJoin[{plotDir, "ni_vs_ll_convergence.png"}], convCompPlot, ImageResolution -> 150];
Print["\nSaved: ni_vs_ll_convergence.png"];

Print["\n=== Done. Plots saved to: ", plotDir, " ==="];
