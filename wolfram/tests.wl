(* ::Package:: *)

(*
  tests.wl
  --------
  MFGLib Wolfram Test Suite.
  Mirrors the structure and coverage of the Python test suite in tests/.

  Sections:
    1. Environment structure  -- shapes, stochasticity, mu0 validity
    2. Mean field computation -- known values, policy-MF consistency
    3. Q-values               -- shape, finiteness, RPS/NI properties
    4. Exploitability         -- known values, non-negativity
    5. Fictitious Play        -- policy validity, convergence

  Usage:
    wolframscript -file wolfram/tests.wl
*)

(* ------------------------------------------------------------------ *)
(* Setup                                                               *)
(* ------------------------------------------------------------------ *)

baseDir = If[$InputFileName =!= "",
    DirectoryName[$InputFileName],
    "/Users/ribeirrd/Documents/GitHub/MFGLib/wolfram"
];

Get[FileNameJoin[{baseDir, "utils.wl"}]];
Get[FileNameJoin[{baseDir, "fictitious_play.wl"}]];
Get[FileNameJoin[{baseDir, "environments.wl"}]];

FP   = MFGLib`Algorithms`FictitiousPlay`FictitiousPlay;
Expl = MFGLib`Algorithms`FictitiousPlay`Exploitability;
QV   = MFGLib`Algorithms`FictitiousPlay`QValues;
MF   = MFGLib`Utils`MeanFieldFromPolicy;

(* ------------------------------------------------------------------ *)
(* Test Framework                                                      *)
(* ------------------------------------------------------------------ *)

passCount = 0; failCount = 0; failNames = {};

RunTest[name_String, condition_] := (
    If[TrueQ[condition],
        passCount++;
        Print["  PASS  ", name],
        failCount++;
        AppendTo[failNames, name];
        Print["  FAIL  ", name]
    ]
);

(* Maximum absolute difference across all elements *)
AllClose[a_, b_, tol_:1*^-8] :=
    Max[Abs[Flatten[N[a]] - Flatten[N[b]]]] < tol;

(* ------------------------------------------------------------------ *)
(* Helpers                                                             *)
(* ------------------------------------------------------------------ *)

UniformPolicy[env_] := ConstantArray[
    1.0 / Times @@ Flatten[{env["A"]}],
    Join[{env["T"] + 1}, Flatten[{env["S"]}], Flatten[{env["A"]}]]
];

(* Uniform mean-field at one time step, shape {nS, nA} *)
UniformLt[nS_, nA_] := ConstantArray[1.0 / (nS * nA), {nS, nA}];

NS[env_] := Times @@ Flatten[{env["S"]}];
NA[env_] := Times @@ Flatten[{env["A"]}];

(* ------------------------------------------------------------------ *)
(* 1. Environment Structure Tests                                      *)
(* ------------------------------------------------------------------ *)

Print["\n", StringRepeat["-", 60]];
Print["1. Environment Structure Tests"];
Print[StringRepeat["-", 60]];

envCases = {
    {"ContractionGame[T=5]",   ContractionGameEnv[5, 1.0, 1.0]},
    {"RockPaperScissors[T=5]", RockPaperScissorsEnv[5]},
    {"LasryLions[T=5,nS=10]",  LasryLionsChainEnv[5, 10]},
    {"NoInteraction[T=5,nS=10]", NoInteractionEnv[5, 10]}
};

Do[
    {lbl, env} = ec;
    numS = NS[env]; numA = NA[env];
    Lt   = UniformLt[numS, numA];

    RunTest[lbl <> " has required keys",
        AllTrue[{"T","S","A","mu0","prob","reward"}, KeyExistsQ[env, #]&]];

    RunTest[lbl <> " T is positive integer",
        IntegerQ[env["T"]] && env["T"] > 0];

    RunTest[lbl <> " mu0 non-negative",
        Min[Flatten[env["mu0"]]] >= 0.0];

    RunTest[lbl <> " mu0 sums to 1",
        AllClose[{Total[Flatten[env["mu0"]]]}, {1.0}]];

    RunTest[lbl <> " mu0 length matches S",
        Length[Flatten[env["mu0"]]] == numS];

    prob     = env["prob"][0, Lt];
    probFlat = ArrayReshape[prob, {numS, numS, numA}];

    RunTest[lbl <> " prob shape {nS,nS,nA}",
        Dimensions[probFlat] == {numS, numS, numA}];

    RunTest[lbl <> " prob non-negative",
        Min[Flatten[probFlat]] >= 0.0];

    (* For each (src,a), the probabilities over dst must sum to 1 *)
    colSums = Table[
        Sum[probFlat[[dst, src, a]], {dst, numS}],
        {src, numS}, {a, numA}
    ];
    RunTest[lbl <> " prob stochastic (columns sum to 1)",
        AllClose[colSums, ConstantArray[1.0, {numS, numA}]]];

    rew     = env["reward"][0, Lt];
    rewFlat = ArrayReshape[rew, {numS, numA}];

    RunTest[lbl <> " reward shape {nS,nA}",
        Dimensions[rewFlat] == {numS, numA}];

    RunTest[lbl <> " reward all numeric",
        AllTrue[Flatten[rewFlat], NumberQ]];

, {ec, envCases}];

(* ------------------------------------------------------------------ *)
(* 2. Mean Field Computation Tests                                     *)
(* ------------------------------------------------------------------ *)

Print["\n", StringRepeat["-", 60]];
Print["2. Mean Field Computation Tests"];
Print[StringRepeat["-", 60]];

(* 2.1  Shape, non-negativity, and total-probability for each env *)
Do[
    {lbl, env} = ec;
    pi0  = UniformPolicy[env];
    L    = MF[pi0, env];
    T    = env["T"]; numS = NS[env]; numA = NA[env];
    LF   = ArrayReshape[L, {T + 1, numS, numA}];

    RunTest[lbl <> " MF shape {T+1,nS,nA}",
        Dimensions[LF] == {T + 1, numS, numA}];

    RunTest[lbl <> " MF non-negative",
        Min[Flatten[LF]] >= 0.0];

    RunTest[lbl <> " MF sums to 1 at each t",
        AllClose[
            Table[Total[Flatten[LF[[t]]]], {t, T + 1}],
            ConstantArray[1.0, T + 1]
        ]];

, {ec, envCases}];

(* 2.2  Known MF computation: Contraction Game with uniform policy    *)
(*      mu0={0.5,0.5}, pi=uniform => L[t,s,a] = 1/4 at every t       *)
envCG2 = ContractionGameEnv[2, 1.0, 1.0];
pi0CG2 = UniformPolicy[envCG2];
LCG2   = ArrayReshape[MF[pi0CG2, envCG2], {3, 2, 2}];

RunTest["CG[T=2] uniform pi: L[0] = 1/4 everywhere",
    AllClose[LCG2[[1]], {{1/4., 1/4.}, {1/4., 1/4.}}]];

RunTest["CG[T=2] uniform pi: L constant over time",
    AllClose[LCG2[[1]], LCG2[[2]]] && AllClose[LCG2[[2]], LCG2[[3]]]];

(* 2.3  Known MF computation: RPS uniform policy is a fixed point      *)
(*      mu0=1/3, transition x'=a, pi=1/9 => L[t,s,a] = 1/9 always     *)
envRPS2 = RockPaperScissorsEnv[3];
pi0RPS2 = UniformPolicy[envRPS2];
LRPS2   = ArrayReshape[MF[pi0RPS2, envRPS2], {4, 3, 3}];

RunTest["RPS[T=3] uniform pi: L[0] = 1/9 everywhere",
    AllClose[LRPS2[[1]], ConstantArray[1/9., {3, 3}]]];

RunTest["RPS[T=3] uniform pi: L invariant over t",
    AllClose[LRPS2[[1]], LRPS2[[4]]]];

(* 2.4  Policy-MF consistency: pi_t(s,a) = L_t(s,a) / sum_a L_t(s,a) *)
(*      wherever the state is reachable                                 *)
Do[
    {lbl, env} = ec;
    pi0  = UniformPolicy[env];
    L    = MF[pi0, env];
    T    = env["T"]; numS = NS[env]; numA = NA[env];
    LF   = ArrayReshape[L, {T + 1, numS, numA}];
    piF  = ArrayReshape[pi0, {T + 1, numS, numA}];

    consistent = And @@ Flatten[Table[
        mu = Total[LF[[t, s]]];
        If[mu > 1*^-12,
            piRecovered = LF[[t, s]] / mu;
            Max[Abs[piRecovered - piF[[t, s]]]] < 1*^-8,
            True   (* unreachable state -- skip *)
        ],
        {t, T + 1}, {s, numS}
    ]];

    RunTest[lbl <> " policy-MF consistency (L/sum = pi)",
        consistent];

, {ec, envCases}];

(* ------------------------------------------------------------------ *)
(* 3. Q-Values Tests                                                   *)
(* ------------------------------------------------------------------ *)

Print["\n", StringRepeat["-", 60]];
Print["3. Q-Values Tests"];
Print[StringRepeat["-", 60]];

(* 3.1  Shape and finiteness for each env *)
Do[
    {lbl, env} = ec;
    pi0 = UniformPolicy[env];
    L   = MF[pi0, env];
    Q   = QV[env, L];
    T   = env["T"]; numS = NS[env]; numA = NA[env];
    QF  = ArrayReshape[Q, {T + 1, numS, numA}];

    RunTest[lbl <> " Q-values shape {T+1,nS,nA}",
        Dimensions[QF] == {T + 1, numS, numA}];

    RunTest[lbl <> " Q-values all numeric",
        AllTrue[Flatten[QF], NumberQ]];

, {ec, envCases}];

(* 3.2  RPS: reward is action-independent => Q[t,s,a] equal for all a *)
(*      at each (t, s)                                                  *)
envRPS3 = RockPaperScissorsEnv[5];
pi0RPS3 = UniformPolicy[envRPS3];
LRPS3   = MF[pi0RPS3, envRPS3];
QRPS3   = ArrayReshape[QV[envRPS3, LRPS3], {6, 3, 3}];

RunTest["RPS: Q-values equal across actions at each (t,s)",
    Max[Table[
        Max[QRPS3[[t, s]]] - Min[QRPS3[[t, s]]],
        {t, 6}, {s, 3}
    ]] < 1*^-10];

(* 3.3  NI: higher-numbered states have higher max Q-value (reward increases with s) *)
envNI3 = NoInteractionEnv[5, 10];
pi0NI3 = UniformPolicy[envNI3];
LNI3   = MF[pi0NI3, envNI3];
QNI3   = ArrayReshape[QV[envNI3, LNI3], {6, 10, 3}];

RunTest["NI: max_a Q[t=0,s=10,a] > max_a Q[t=0,s=1,a] (higher state = higher value)",
    Max[QNI3[[1, 10]]] > Max[QNI3[[1, 1]]]];

RunTest["NI: Q-values span a meaningful range (not all equal)",
    Max[Flatten[QNI3]] - Min[Flatten[QNI3]] > 1.0];

(* 3.4  LL: Q-values at center states (s=5,6) should be higher than corners *)
(*      because center attraction dominates at the center                    *)
envLL3 = LasryLionsChainEnv[5, 10];
pi0LL3 = UniformPolicy[envLL3];
LLL3   = MF[pi0LL3, envLL3];
QLL3   = ArrayReshape[QV[envLL3, LLL3], {6, 10, 3}];

(* Under uniform MF, staying is better than moving at the center *)
(* Q[t=0, center=5, Stay] >= Q[t=0, s=1, Stay] (center rewarded) *)
RunTest["LL: Q[t=0,s=5,Stay] > Q[t=0,s=1,Stay] (center attraction)",
    QLL3[[1, 5, 2]] > QLL3[[1, 1, 2]]];

(* ------------------------------------------------------------------ *)
(* 4. Exploitability Tests                                             *)
(* ------------------------------------------------------------------ *)

Print["\n", StringRepeat["-", 60]];
Print["4. Exploitability Tests"];
Print[StringRepeat["-", 60]];

(* 4.1  Exploitability >= 0 for all environments (by definition) *)
Do[
    {lbl, env} = ec;
    expl = N[Expl[UniformPolicy[env], env]];
    RunTest[lbl <> " Exploitability(uniform) >= 0",
        expl >= -1*^-10];
, {ec, envCases}];

(* 4.2  RPS: uniform policy is the unique Nash => expl = 0 *)
envRPS4 = RockPaperScissorsEnv[5];
pi0RPS4 = UniformPolicy[envRPS4];
RunTest["RPS: exploitability of uniform policy = 0",
    Abs[N[Expl[pi0RPS4, envRPS4]]] < 1*^-10];

(* 4.3  RPS: expl stays 0 after FP iterations *)
Do[
    piN = FP[envRPS4, pi0RPS4, n];
    RunTest["RPS: expl = 0 at iter " <> ToString[n],
        Abs[N[Expl[piN, envRPS4]]] < 1*^-10];
, {n, {1, 5, 10, 50}}];

(* 4.4  NI and LL: uniform policy is NOT Nash => expl > 0 *)
RunTest["NI: exploitability of uniform > 0 (not at Nash)",
    N[Expl[UniformPolicy[NoInteractionEnv[5, 10]], NoInteractionEnv[5, 10]]] > 0.0];

RunTest["LL: exploitability of uniform > 0",
    N[Expl[UniformPolicy[LasryLionsChainEnv[5, 10]], LasryLionsChainEnv[5, 10]]] > 0.0];

(* ------------------------------------------------------------------ *)
(* 5. Fictitious Play Tests                                            *)
(* ------------------------------------------------------------------ *)

Print["\n", StringRepeat["-", 60]];
Print["5. Fictitious Play Tests"];
Print[StringRepeat["-", 60]];

(* 5.1  FP output: correct shape, non-negative, sums to 1 over actions *)
Do[
    {lbl, env} = ec;
    pi0 = UniformPolicy[env];
    pi5 = FP[env, pi0, 5];
    T   = env["T"]; numS = NS[env]; numA = NA[env];
    piF = ArrayReshape[pi5, {T + 1, numS, numA}];

    RunTest[lbl <> " FP output shape {T+1,nS,nA}",
        Dimensions[piF] == {T + 1, numS, numA}];

    RunTest[lbl <> " FP output non-negative",
        Min[Flatten[piF]] >= -1*^-10];

    RunTest[lbl <> " FP output sums to 1 over actions",
        AllClose[
            Table[Total[piF[[t, s]]], {t, T + 1}, {s, numS}],
            ConstantArray[1.0, {T + 1, numS}]
        ]];

, {ec, envCases}];

(* 5.2  FP reduces exploitability monotonically (NI: fast convergence) *)
envNI5 = NoInteractionEnv[5, 10];
pi0NI5 = UniformPolicy[envNI5];

expl1NI  = N[Expl[FP[envNI5, pi0NI5, 1],  envNI5]];
expl10NI = N[Expl[FP[envNI5, pi0NI5, 10], envNI5]];
expl50NI = N[Expl[FP[envNI5, pi0NI5, 50], envNI5]];

RunTest["NI: expl(10 iters) < expl(1 iter)",   expl10NI < expl1NI];
RunTest["NI: expl(50 iters) < expl(10 iters)", expl50NI < expl10NI];
RunTest["NI: expl < 0.1 after 50 iters",       expl50NI < 0.1];

(* 5.3  LL: bimodal equilibrium -- converges, expl < 0.2 @ 50 iters *)
envLL5 = LasryLionsChainEnv[5, 10];
pi0LL5 = UniformPolicy[envLL5];

expl1LL  = N[Expl[FP[envLL5, pi0LL5, 1],  envLL5]];
expl50LL = N[Expl[FP[envLL5, pi0LL5, 50], envLL5]];

RunTest["LL: expl(50 iters) < expl(1 iter)", expl50LL < expl1LL];
RunTest["LL: expl < 0.2 after 50 iters",     expl50LL < 0.2];

(* 5.4  CG: convergence with varying congestion coefficients *)
Do[
    envCGcc = ContractionGameEnv[5, 1.0, cc];
    pi0cc   = UniformPolicy[envCGcc];
    expl100 = N[Expl[FP[envCGcc, pi0cc, 100], envCGcc]];
    RunTest["CG[congCoeff=" <> ToString[cc] <> "]: expl < 0.1 @ 100 iters",
        expl100 < 0.1];
, {cc, {0.5, 1.0, 2.0}}];

(* 5.5  FP with biased start: LL bimodal state dist at convergence     *)
(*      With crowd aversion, final mean field should be bimodal:         *)
(*      mu_T(s=4 or 5) > mu_T(s=1) and mu_T(s=9 or 10) > mu_T(s=1)   *)
envLL5b = LasryLionsChainEnv[5, 10, {0.025, 0.95, 0.025}, 2.0, 0.1, 0.5];
pi50LL5b = FP[envLL5b, UniformPolicy[envLL5b], 50];
L50LL5b  = MF[pi50LL5b, envLL5b];
LF50LL5b = ArrayReshape[L50LL5b, {6, 10, 3}];
muT      = Total[LF50LL5b[[-1]], {2}];   (* state marginal at t=T *)

RunTest["LL[cp=2]: bimodal -- mu_T peaks away from boundary (mu(5)>mu(1))",
    muT[[5]] > muT[[1]]];

RunTest["LL[cp=2]: bimodal -- mu_T(9) > mu_T(5) (right peak at s=9)",
    muT[[9]] > muT[[5]]];

(* 5.6  FP with constant learning rate *)
envCGa = ContractionGameEnv[5, 1.0, 1.0];
pi0CGa = UniformPolicy[envCGa];
piCGa  = FP[envCGa, pi0CGa, 50, 0.1];
piFCGa = ArrayReshape[piCGa, {6, 2, 2}];

RunTest["CG: FP with alpha=0.1 produces valid policy",
    AllClose[
        Table[Total[piFCGa[[t, s]]], {t, 6}, {s, 2}],
        ConstantArray[1.0, {6, 2}]
    ]];

RunTest["CG: FP with alpha=0.1 reduces exploitability",
    N[Expl[piCGa, envCGa]] < N[Expl[pi0CGa, envCGa]]];

(* 5.7  FP preserves symmetry in RPS *)
envRPS7 = RockPaperScissorsEnv[5];
piRPS7  = FP[envRPS7, UniformPolicy[envRPS7], 20];
piFRPS7 = ArrayReshape[piRPS7, {6, 3, 3}];

RunTest["RPS: FP from uniform stays uniform (1/3 everywhere)",
    AllClose[piFRPS7, ConstantArray[1/3., {6, 3, 3}], 1*^-6]];

(* ------------------------------------------------------------------ *)
(* 6. Cross-Validation with Python Reference Values                    *)
(* ------------------------------------------------------------------ *)

Print["\n", StringRepeat["-", 60]];
Print["6. Cross-Validation with Python Reference Values"];
Print[StringRepeat["-", 60]];

(* 6.1  CG: transition matrix is correct (deterministic, identity for Stay, swap for Switch) *)
envCGx = ContractionGameEnv[3, 1.0, 1.0];
LtU    = UniformLt[2, 2];
probCGFlat = ArrayReshape[envCGx["prob"][0, LtU], {2, 2, 2}];

RunTest["CG: Stay transition is identity",
    AllClose[probCGFlat[[All, All, 1]], {{1., 0.}, {0., 1.}}]];

RunTest["CG: Switch transition swaps states",
    AllClose[probCGFlat[[All, All, 2]], {{0., 1.}, {1., 0.}}]];

(* 6.2  RPS: transition matrix (next state = action) *)
probRPS = ArrayReshape[RockPaperScissorsEnv[3]["prob"][0, UniformLt[3, 3]], {3, 3, 3}];

RunTest["RPS: prob[dst=1,src=any,a=1] = 1 (action Rock -> state Rock)",
    AllClose[probRPS[[1, All, 1]], {1., 1., 1.}]];

RunTest["RPS: prob[dst=2,src=any,a=1] = 0 (action Rock -> NOT state Paper)",
    AllClose[probRPS[[2, All, 1]], {0., 0., 0.}]];

(* 6.3  RPS: reward under uniform mean field should be 0 *)
rewRPS = RockPaperScissorsEnv[3]["reward"][0, ConstantArray[1/9., {3, 3}]];
RunTest["RPS: reward under uniform MF is all zeros",
    AllClose[rewRPS, ConstantArray[0., {3, 3}]]];

(* 6.4  CG reward structure: stay has no cost, switch has switchCost *)
envCGr = ContractionGameEnv[3, 2.0, 0.0];  (* zero congestion *)
rewCG  = envCGr["reward"][0, ConstantArray[0., {2, 2}]];  (* zero mean field *)
RunTest["CG: reward[s,Stay] = 0 with zero congestion and zero MF",
    AllClose[{rewCG[[1, 1]], rewCG[[2, 1]]}, {0., 0.}]];
RunTest["CG: reward[s,Switch] = -switchCost",
    AllClose[{rewCG[[1, 2]], rewCG[[2, 2]]}, {-2., -2.}]];

(* 6.5  PolicyFromMeanField round-trip *)
PFM = MFGLib`Utils`PolicyFromMeanField;
envRT = ContractionGameEnv[2, 1.0, 1.0];
piRT  = UniformPolicy[envRT];
LRT   = MF[piRT, envRT];
piRT2 = PFM[LRT, envRT];

RunTest["CG: PolicyFromMeanField(MeanFieldFromPolicy(pi)) = pi (round-trip)",
    AllClose[piRT, piRT2]];

(* 6.6  NI: reward is independent of mean field *)
envNIr = NoInteractionEnv[3, 5];
rew1 = envNIr["reward"][0, ConstantArray[1/15., {5, 3}]];
rew2 = envNIr["reward"][0, ConstantArray[0., {5, 3}]];
RunTest["NI: reward independent of mean field",
    AllClose[rew1, rew2]];

(* ------------------------------------------------------------------ *)
(* Summary                                                             *)
(* ------------------------------------------------------------------ *)

Print["\n", StringRepeat["=", 60]];
Print["Test Summary"];
Print[StringRepeat["=", 60]];
totalCount = passCount + failCount;
Print["Passed: ", passCount, " / ", totalCount];
Print["Failed: ", failCount, " / ", totalCount];
If[failCount > 0,
    Print["\nFailed tests:"];
    Do[Print["  - ", fn], {fn, failNames}]
];
Print[StringRepeat["=", 60]];
If[failCount == 0,
    Print["All tests passed."],
    Print["SOME TESTS FAILED."];
    Exit[1]
];
