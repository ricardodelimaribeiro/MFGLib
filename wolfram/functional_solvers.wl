(* ::Package:: *)

(* ::Section:: *)
(*Functional MFG Solvers (Wolfram) *)

(*
  This package provides functional-programming implementations of several
  Mean Field Game (MFG) solvers for the MFGLib Wolfram environment format.

  Design goals:
    1) Avoid imperative iteration constructs (For/While) in solver code.
    2) Keep all update rules explicit and composable.
    3) Make every transformation (policy -> mean field -> Q -> update)
       inspectable and easy to extend.

  Expected environment schema:
    env["T"]      : horizon (integer, >= 1)
    env["S"]      : state shape (integer or list)
    env["A"]      : action shape (integer or list)
    env["mu0"]    : initial state distribution
    env["prob"]   : Function[{t, Lt}, tensor {dst..., src..., act...}]
    env["reward"] : Function[{t, Lt}, tensor {states..., actions...}]
*)

BeginPackage["MFGLib`Algorithms`FunctionalSolvers`"];

QValuesFunctional::usage =
"QValuesFunctional[env, L] computes Q-values by backward induction using a functional style (FoldList), returning shape {T+1, nS, nA}.";

ExploitabilityFunctional::usage =
"ExploitabilityFunctional[pi, env] returns V_opt - V_pi under the mean field induced by pi, using QValuesFunctional.";

GreedyPolicyFunctional::usage =
"GreedyPolicyFunctional[env, L] computes a deterministic best-response policy with uniform tie-breaking at each (t,s).";

LogitBestResponsePolicy::usage =
"LogitBestResponsePolicy[env, L, beta] computes a soft best response via row-wise softmax of beta*Q.";

FictitiousPlayFunctional::usage =
"FictitiousPlayFunctional[env, pi0, maxIter, alpha] runs functional-style fictitious play. If alpha=0., the step size is 1/(k+2) at iteration k.";

LogitFictitiousPlayFunctional::usage =
"LogitFictitiousPlayFunctional[env, pi0, maxIter, beta, alpha] runs a logit-response version of fictitious play.";

MirrorDescentFunctional::usage =
"MirrorDescentFunctional[env, pi0, maxIter, stepSize] runs exponentiated-gradient mirror descent in policy space.";

Begin["`Private`"];

Needs["MFGLib`Utils`"];

(* ------------------------------------------------------------------ *)
(* Basic shape helpers                                                 *)
(* ------------------------------------------------------------------ *)

UnboxDims[x_] := If[IntegerQ[x], {x}, x];
NumStates[env_] := Times @@ UnboxDims[env["S"]];
NumActions[env_] := Times @@ UnboxDims[env["A"]];

(* ------------------------------------------------------------------ *)
(* Numerically-safe row operations                                     *)
(* ------------------------------------------------------------------ *)

(* Normalize a matrix row-wise. Any zero-mass row is replaced by uniform. *)
SafeRowNormalize[matrix_, nA_Integer] := Module[{rowSums},
    rowSums = Total[matrix, {2}];
    MapThread[
        Function[{row, s},
            If[s <= 0.0, ConstantArray[1.0/nA, nA], N[row/s]]
        ],
        {matrix, rowSums}
    ]
];

(* Convert unbounded division artifacts to a fixed fallback value. *)
SafeDivideWithFallback[numer_, denom_, fallback_] :=
    Quiet[numer/denom] /. {
        Indeterminate -> fallback,
        ComplexInfinity -> fallback,
        DirectedInfinity[_] -> fallback
    };

(* ------------------------------------------------------------------ *)
(* Transition tensor reshaping                                          *)
(* ------------------------------------------------------------------ *)

(*
  Convert env["prob"][t, Lt] from canonical shape:
      {dst state axes..., src state axes..., action axes...}
  into a 2D matrix:
      {(src,action), dst}
  so that matrix-vector products with maxQ over dst are straightforward.
*)
TransitionProbabilitiesFlat[env_, t_, Lt_] := Module[
    {S, A, nS, nA, pt, perm},
    S = UnboxDims[env["S"]];
    A = UnboxDims[env["A"]];
    nS = Times @@ S;
    nA = Times @@ A;

    pt = env["prob"][t, Lt];
    perm = Join[
        Range[Length[S] + 1, 2*Length[S]],
        Range[2*Length[S] + 1, 2*Length[S] + Length[A]],
        Range[1, Length[S]]
    ];

    ArrayReshape[Transpose[pt, perm], {nS*nA, nS}]
];

(* ------------------------------------------------------------------ *)
(* Q-values and policy extraction                                      *)
(* ------------------------------------------------------------------ *)

QValuesFunctional[env_, L_] := Module[
    {T, nS, nA, qTerminal, stepTimes, stepFn, qReversed},
    T = env["T"];
    nS = NumStates[env];
    nA = NumActions[env];

    (* Terminal condition: Q_T(s,a) = r(T, s, a). *)
    qTerminal = ArrayReshape[env["reward"][T, L[[T + 1]]], {nS, nA}];

    (*
      Fold backward from t=T-1 to t=0.
      Accumulator is qNext = Q_{t+1}.
    *)
    stepTimes = Reverse[Range[0, T - 1]];
    stepFn = Function[{qNext, t},
        Module[{reward, maxQ, trans, continuation},
            reward = ArrayReshape[env["reward"][t, L[[t + 1]]], {nS, nA}];
            maxQ = Max /@ qNext;
            trans = TransitionProbabilitiesFlat[env, t, L[[t + 1]]];
            continuation = ArrayReshape[trans . maxQ, {nS, nA}];
            reward + continuation
        ]
    ];

    (* FoldList gives {Q_T, Q_{T-1}, ..., Q_0}; reverse to chronological order. *)
    qReversed = FoldList[stepFn, qTerminal, stepTimes];
    Reverse[qReversed]
];

(* Uniform tie-breaking greedy map at one time slice. *)
GreedySlice[qSlice_, nA_Integer] := Module[{maxPerState, mask},
    maxPerState = Max /@ qSlice;
    mask = Boole[MapThread[Thread[Equal[#1, #2]] &, {qSlice, maxPerState}]];
    SafeRowNormalize[mask, nA]
];

GreedyPolicyFunctional[env_, L_] := Module[
    {S, A, T, nS, nA, q, piFlat},
    S = UnboxDims[env["S"]];
    A = UnboxDims[env["A"]];
    T = env["T"];
    nS = NumStates[env];
    nA = NumActions[env];

    q = QValuesFunctional[env, L];
    piFlat = GreedySlice[#, nA] & /@ q;
    ArrayReshape[piFlat, Join[{T + 1}, S, A]]
];

(* Row-wise stable softmax at inverse temperature beta. *)
SoftmaxRow[row_, beta_Real] := Module[{shifted, w, z},
    shifted = beta*(row - Max[row]);
    w = Exp[shifted];
    z = Total[w];
    If[z <= 0.0, ConstantArray[1.0/Length[row], Length[row]], N[w/z]]
];

LogitBestResponsePolicy[env_, L_, beta_Real:5.0] := Module[
    {S, A, T, q, piFlat},
    S = UnboxDims[env["S"]];
    A = UnboxDims[env["A"]];
    T = env["T"];

    q = QValuesFunctional[env, L];
    piFlat = (SoftmaxRow[#, beta] & /@ #) & /@ q;
    ArrayReshape[piFlat, Join[{T + 1}, S, A]]
];

(* ------------------------------------------------------------------ *)
(* Exploitability                                                      *)
(* ------------------------------------------------------------------ *)

ExploitabilityFunctional[pi_, env_] := Module[
    {L, Q, Q0, pi0Flat, mu0},
    L = MeanFieldFromPolicy[pi, env];
    Q = QValuesFunctional[env, L];
    Q0 = Q[[1]];
    pi0Flat = ArrayReshape[pi[[1]], Dimensions[Q0]];
    mu0 = Flatten[env["mu0"]];

    Total[mu0*(Max /@ Q0)] - Total[mu0*Total[pi0Flat*Q0, {2}]]
];

(* ------------------------------------------------------------------ *)
(* Shared policy update primitives                                     *)
(* ------------------------------------------------------------------ *)

LearningRateAt[k_Integer, alpha_Real] := If[alpha == 0.0, 1.0/(k + 2.0), alpha];

(*
  Mass-aware policy averaging:
    - Compute current and candidate joint distributions (L, Lcand).
    - Average joint masses, then recover conditional policy.
  This preserves proper behavior in low-probability / unreachable states.
*)
MassAwarePolicyAverage[pi_, piCand_, L_, LCand_, env_, alphaNow_Real] := Module[
    {T, S, A, nS, nA, piFlat, candFlat, mu, muCand, muExp, muCandExp,
     numer, denom, outFlat},
    T = env["T"];
    S = UnboxDims[env["S"]];
    A = UnboxDims[env["A"]];
    nS = NumStates[env];
    nA = NumActions[env];

    piFlat = ArrayReshape[pi, {T + 1, nS, nA}];
    candFlat = ArrayReshape[piCand, {T + 1, nS, nA}];

    mu = Total[ArrayReshape[L, {T + 1, nS, nA}], {3}];
    muCand = Total[ArrayReshape[LCand, {T + 1, nS, nA}], {3}];
    muExp = Map[ConstantArray[#, nA] &, mu, {2}];
    muCandExp = Map[ConstantArray[#, nA] &, muCand, {2}];

    numer = (1.0 - alphaNow)*muExp*piFlat + alphaNow*muCandExp*candFlat;
    denom = (1.0 - alphaNow)*muExp + alphaNow*muCandExp;

    outFlat = SafeDivideWithFallback[numer, denom, 1.0/nA];
    ArrayReshape[outFlat, Join[{T + 1}, S, A]]
];

(* ------------------------------------------------------------------ *)
(* Solver 1: Fictitious Play (greedy best response)                   *)
(* ------------------------------------------------------------------ *)

FictitiousPlayFunctional[env_, pi0_, maxIter_Integer, alpha_Real:0.0] :=
    Fold[
        Function[{pi, k},
            Module[{L, piBR, LBR, alphaNow},
                L = MeanFieldFromPolicy[pi, env];
                piBR = GreedyPolicyFunctional[env, L];
                LBR = MeanFieldFromPolicy[piBR, env];
                alphaNow = LearningRateAt[k, alpha];
                MassAwarePolicyAverage[pi, piBR, L, LBR, env, alphaNow]
            ]
        ],
        pi0,
        Range[0, maxIter - 1]
    ];

(* ------------------------------------------------------------------ *)
(* Solver 2: Logit Fictitious Play (soft best response)               *)
(* ------------------------------------------------------------------ *)

LogitFictitiousPlayFunctional[
    env_, pi0_, maxIter_Integer, beta_Real:5.0, alpha_Real:0.0] :=
    Fold[
        Function[{pi, k},
            Module[{L, piBR, LBR, alphaNow},
                L = MeanFieldFromPolicy[pi, env];
                piBR = LogitBestResponsePolicy[env, L, beta];
                LBR = MeanFieldFromPolicy[piBR, env];
                alphaNow = LearningRateAt[k, alpha];
                MassAwarePolicyAverage[pi, piBR, L, LBR, env, alphaNow]
            ]
        ],
        pi0,
        Range[0, maxIter - 1]
    ];

(* ------------------------------------------------------------------ *)
(* Solver 3: Mirror Descent in policy simplex                         *)
(* ------------------------------------------------------------------ *)

(*
  Exponentiated-gradient update at each (t,s):
      pi_new(a) ∝ pi_old(a) * exp(stepSize * Q(a))
  followed by row normalization. This keeps probabilities positive and
  stays in the simplex without explicit projections.
*)
MirrorDescentSlice[piSlice_, qSlice_, stepSize_Real] := Module[{raw},
    raw = MapThread[
        Function[{piRow, qRow},
            Module[{scaled},
                scaled = stepSize*(qRow - Max[qRow]);
                piRow*Exp[scaled]
            ]
        ],
        {piSlice, qSlice}
    ];
    SafeRowNormalize[raw, Dimensions[piSlice][[2]]]
];

MirrorDescentFunctional[env_, pi0_, maxIter_Integer, stepSize_Real:0.1] :=
    Fold[
        Function[{pi, _k},
            Module[{T, S, A, nS, nA, L, q, piFlat, piNewFlat},
                T = env["T"];
                S = UnboxDims[env["S"]];
                A = UnboxDims[env["A"]];
                nS = NumStates[env];
                nA = NumActions[env];

                L = MeanFieldFromPolicy[pi, env];
                q = QValuesFunctional[env, L];
                piFlat = ArrayReshape[pi, {T + 1, nS, nA}];

                piNewFlat = MapThread[
                    MirrorDescentSlice[#1, #2, stepSize] &,
                    {piFlat, q}
                ];

                ArrayReshape[piNewFlat, Join[{T + 1}, S, A]]
            ]
        ],
        pi0,
        Range[maxIter]
    ];

End[];
EndPackage[];
