(* ::Package:: *)

(*
  test_bench_envs.wl
  ------------------
  Tests for the four Bench-MFG environments ported to Wolfram.
  Adapted from Bench-MFG/test/jax_python_compatibilty.py.

  Checks per environment:
    1. Policy validity     : rows of pi sum to 1 at all (t, s)
    2. Mean-field validity : L marginal (summed over actions) sums to 1 at each t
    3. Exploitability >= 0
    4. Exploitability decreases from 10 -> 50 iterations of FictitiousPlay
    5. Environment-specific convergence assertions
*)

baseDir = If[$InputFileName =!= "",
    DirectoryName[$InputFileName],
    "/Users/ribeirrd/Documents/GitHub/MFGLib/wolfram"
];

Get[FileNameJoin[{baseDir, "utils.wl"}]];
Get[FileNameJoin[{baseDir, "fictitious_play.wl"}]];
Get[FileNameJoin[{baseDir, "environments.wl"}]];

(* ------------------------------------------------------------------ *)
(* Test helpers                                                        *)
(* ------------------------------------------------------------------ *)

pass[label_] := Print["  PASS  ", label];
fail[label_, info_] := Print["  FAIL  ", label, "  --  ", info];

check[label_, cond_] :=
    If[TrueQ[cond], pass[label], fail[label, "condition was False"]];

checkClose[label_, residual_, tol_] :=
    If[N[Abs[residual]] < tol,
        pass[label],
        fail[label, "residual = " <> ToString[N[residual]] <> "  (tol=" <> ToString[tol] <> ")"]];

(* Uniform initial policy for env *)
UniformPolicy[env_] :=
    ConstantArray[1.0 / Times @@ Flatten[{env["A"]}],
                  Join[{env["T"] + 1}, Flatten[{env["S"]}], Flatten[{env["A"]}]]];

(* Run a suite of standard checks on any env *)
RunEnvTests[label_, env_, nIterShort_:10, nIterLong_:50] := Module[
    {pi0, piShort, piLong, L, T, nS, nA,
     rowSums, tSums, explShort, explLong},

    Print["\n=== ", label, " ==="];

    T  = env["T"];
    nS = Times @@ Flatten[{env["S"]}];
    nA = Times @@ Flatten[{env["A"]}];
    pi0 = UniformPolicy[env];

    (* ---- 1. Policy validity (initial uniform) ---- *)
    L = MFGLib`Utils`MeanFieldFromPolicy[pi0, env];
    rowSums = Total[ArrayReshape[pi0, {T + 1, nS, nA}], {3}];
    checkClose["Initial policy rows sum to 1",
        Max[Abs[rowSums - 1]], 1*^-12];

    (* ---- 2. Mean-field validity ---- *)
    tSums = Total[ArrayReshape[L, {T + 1, nS * nA}], {2}];
    checkClose["Mean-field marginal sums to 1 at each t",
        Max[Abs[tSums - 1]], 1*^-12];

    (* ---- 3 & 4. Exploitability is >= 0 and decreases ---- *)
    piShort = MFGLib`Algorithms`FictitiousPlay`FictitiousPlay[env, pi0, nIterShort];
    piLong  = MFGLib`Algorithms`FictitiousPlay`FictitiousPlay[env, pi0, nIterLong];

    explShort = MFGLib`Algorithms`FictitiousPlay`Exploitability[piShort, env];
    explLong  = MFGLib`Algorithms`FictitiousPlay`Exploitability[piLong,  env];

    check["Exploitability >= 0 after " <> ToString[nIterShort] <> " iters",
        explShort >= -1*^-10];
    check["Exploitability >= 0 after " <> ToString[nIterLong]  <> " iters",
        explLong  >= -1*^-10];
    check["Exploitability decreases: " <>
          ToString[nIterShort] <> " -> " <> ToString[nIterLong] <> " iters",
        explLong <= explShort + 1*^-10];

    (* ---- 5. Policy rows still sum to 1 after FP ---- *)
    rowSums = Total[ArrayReshape[piLong, {T + 1, nS, nA}], {3}];
    checkClose["Policy rows sum to 1 after " <> ToString[nIterLong] <> " iters",
        Max[Abs[rowSums - 1]], 1*^-10];

    Print["  exploitability: ", nIterShort, " iters = ", N[explShort, 4],
          ", ", nIterLong, " iters = ", N[explLong, 4]];
];

(* ------------------------------------------------------------------ *)
(* Contraction Game                                                    *)
(* ------------------------------------------------------------------ *)

RunEnvTests["Contraction Game (T=5, S=2, A=2, switchCost=1, congCoeff=1)",
    ContractionGameEnv[5]];

(* ---- Extra: varying congestion coefficient ---- *)
Module[{env, pi0, pi, expl},
    Print["\n=== Contraction Game: congestion sensitivity ==="];
    Do[
        env  = ContractionGameEnv[5, 1.0, cong];
        pi0  = UniformPolicy[env];
        pi   = MFGLib`Algorithms`FictitiousPlay`FictitiousPlay[env, pi0, 30];
        expl = MFGLib`Algorithms`FictitiousPlay`Exploitability[pi, env];
        Print["  congCoeff=", cong, "  expl=", N[expl, 4]];
    , {cong, {0.5, 1.0, 2.0, 5.0}}]
];

(* ------------------------------------------------------------------ *)
(* Rock-Paper-Scissors                                                 *)
(* ------------------------------------------------------------------ *)

RunEnvTests["Rock-Paper-Scissors (T=5, S=3, A=3)", RockPaperScissorsEnv[5]];

(* ---- Extra: Nash equilibrium check -- uniform policy is Nash ---- *)
Module[{env, pi0, expl},
    Print["\n=== RPS: uniform policy is Nash (expl should be ~0) ==="];
    env  = RockPaperScissorsEnv[5];
    pi0  = UniformPolicy[env];
    expl = MFGLib`Algorithms`FictitiousPlay`Exploitability[pi0, env];
    checkClose["RPS uniform policy exploitability ~0", expl, 1*^-10];
];

(* ------------------------------------------------------------------ *)
(* Lasry-Lions Chain                                                   *)
(* ------------------------------------------------------------------ *)

RunEnvTests["Lasry-Lions Chain (T=5, S=10, A=3)",
    LasryLionsChainEnv[5, 10]];

(* ---- Extra: verify mean field forms bimodal distribution away from center ---- *)
Module[{env, pi0, pi, L, mu},
    Print["\n=== Lasry-Lions: crowd aversion forms bimodal distribution ==="];
    env = LasryLionsChainEnv[5, 10, {0.025, 0.95, 0.025}, 2.0, 0.1, 0.5];
    pi0 = UniformPolicy[env];
    pi  = MFGLib`Algorithms`FictitiousPlay`FictitiousPlay[env, pi0, 50];
    L   = MFGLib`Utils`MeanFieldFromPolicy[pi, env];
    mu  = Total[ArrayReshape[L[[-1]], {10, 3}], {2}];
    (* Center is between states 5 and 6 (1-indexed); crowd aversion + center
       attraction produces a bimodal distribution -- mode is off-center *)
    check["Mean field mode is not at center (bimodal crowd aversion)",
        mu[[5]] < Max[mu] && mu[[6]] < Max[mu]];
    check["Distribution is symmetric (left half mirrors right half)",
        Abs[Total[mu[[1;;5]]] - Total[mu[[6;;10]]]] < 0.05];
    Print["  Final-step state marginal: ", N[mu, 3]];
];

(* ------------------------------------------------------------------ *)
(* No-Interaction Chain                                                *)
(* ------------------------------------------------------------------ *)

RunEnvTests["No-Interaction Chain (T=5, S=10, A=3)",
    NoInteractionEnv[5, 10]];

(* ---- Extra: mean field should shift toward higher-valued states ---- *)
Module[{env, pi0, pi, L, mu0mean, muFmean},
    Print["\n=== No-Interaction: mean field shifts toward higher states ==="];
    env    = NoInteractionEnv[5, 10];
    pi0    = UniformPolicy[env];
    pi     = MFGLib`Algorithms`FictitiousPlay`FictitiousPlay[env, pi0, 50];
    L      = MFGLib`Utils`MeanFieldFromPolicy[pi, env];
    (* State marginal at t=0 and t=T *)
    mu0mean = Total[Range[10] * Total[ArrayReshape[L[[1]],  {10, 3}], {2}]];
    muFmean = Total[Range[10] * Total[ArrayReshape[L[[-1]], {10, 3}], {2}]];
    check["Mean state at t=T is higher than at t=0 (agents moved right)",
        muFmean > mu0mean];
    Print["  Mean state: t=0 -> ", N[mu0mean, 4], ",  t=T -> ", N[muFmean, 4]];
];

Print["\n=== All tests complete ==="];
